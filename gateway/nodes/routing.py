"""Node 7: route_model. Owner: Naivy.

Selects the lowest qualifying model tier using configured intent and risk
requirements. Chooses the cheapest available model within that tier, excluding
failed models, and moves to higher tiers when needed. 

Cost estimates cover input tokens only 

If there is no model left to try, route_model returns an empty model_id.
Then the graph skips generate_response and goes straight to finalize_audit.
"""
from gateway import settings
from gateway.nodes._base import decision, safe_node
from gateway.nodes.generate import ollama_inventory, ollama_model_tag, provider_available, provider_model_id


def pick_model(minimum_tier: str, failed: list[str]) -> dict:
    """Choose the cheapest available model in the lowest qualifying tier"""
    cfg = settings.get("routing")
    tiers = cfg["tier_order"]
    
    #finds where to begin
    start_tier = tiers.index(minimum_tier)
    
    simulated = settings.generation_simulated()
    models = settings.generation_models()
    for tier in tiers[start_tier:]:
        candidates = [
            model for model in models
            if model["tier"] == tier and model["id"] not in failed
            and (
                (not (model.get("api_env") or model.get("unless_env")) or provider_model_id(model))
                if simulated else provider_available(model)
            )
        ]
        
        if candidates:
            return min(candidates, key=lambda model: model.get("price", cfg["default_price_per_1m_input"],),)

    raise RuntimeError(f"no models left to try (failed: {failed})")


def estimate_cost(model: dict, input_tokens: int) -> float:
    price = model.get("price", settings.get("routing")["default_price_per_1m_input"])
    return round(input_tokens * price / 1_000_000, 8)


def _fallback(state):
    # Never lower the tier or retry an excluded model when routing fails.
    return {"model_id": "", "model_tier": None, "cost_estimate": 0.0}


def minimum_tier_for_intent(intent: str) -> str:
    cfg = settings.get("routing")
    return cfg["intent_min_tier"].get(intent, cfg["unknown_intent_tier"],)

def minimum_tier_for_risk(risk_score: float) -> str:
    cfg = settings.get("routing")
    tiers = cfg["tier_order"]
    
    qualifying_tiers = [
        rule["tier"]
        for rule in cfg["risk_tier_rules"]
        if risk_score >= rule["min_score"]
    ]
    
    return max(qualifying_tiers, key=tiers.index)


def local_candidates(state, inventory):
    """Apply the demo profile to the same intent and risk floors used for hosted routing."""
    cfg = settings.get("generation")["local_demo"]
    tiers = settings.get("routing")["tier_order"]
    intent_tier = minimum_tier_for_intent(state.get("intent", "unknown"))
    risk_tier = minimum_tier_for_risk(state.get("risk_score", 0))
    tokens = state.get("original_tokens", 0)
    detailed = tokens >= cfg["detailed_prompt_tokens"]
    minimum = max(intent_tier, risk_tier, "Medium" if detailed else "Small", key=tiers.index)
    oversized = len(state.get("prompt_for_model", "").encode()) > cfg["max_prompt_bytes"]
    installed = inventory.get("models", {})
    eligible, excluded = [], {}
    for model in settings.generation_models():
        tag = model["api"]
        if inventory.get("error"):
            excluded[tag] = inventory["error"]
        elif ollama_model_tag(tag) not in installed:
            excluded[tag] = "model is not installed"
        elif oversized:
            excluded[tag] = "prepared prompt exceeds the local context limit"
        elif tiers.index(model["tier"]) < tiers.index(minimum):
            excluded[tag] = f"below the {minimum} demo tier floor"
        elif model["id"] in state.get("failed_models", []):
            excluded[tag] = "generation already failed in this request"
        else:
            eligible.append(model)
    eligible.sort(key=lambda model: tiers.index(model["tier"]))
    return eligible, {
        "minimum_tier": minimum, "intent_tier": intent_tier, "risk_tier": risk_tier,
        "detailed_prompt": detailed, "eligible_models": [model["api"] for model in eligible],
        "excluded_models": excluded, "profile": "local_demo",
    }


def _route_local(state):
    inventory = state.get("local_inventory")
    if inventory is None:
        inventory = ollama_inventory()
    eligible, metrics = local_candidates(state, inventory)
    floor = metrics["minimum_tier"]
    if not eligible:
        reason = inventory.get("error") or f"No installed, untried local model can satisfy the {floor} demo tier"
        if len(metrics["excluded_models"]) == 1 and not inventory.get("error"):
            tag, exclusion = next(iter(metrics["excluded_models"].items()))
            reason += f". {tag}: {exclusion}"
        return {**_fallback(state), "decision_log": [decision("no_eligible_model", reason, **metrics)]}
    model = eligible[0]
    reason = (f"Intent requires {metrics['intent_tier']}; risk requires {metrics['risk_tier']}; "
              f"{'prompt length raised the floor; ' if metrics['detailed_prompt'] else ''}"
              f"selected {model['api']} for the {floor} demo tier.")
    return {"model_id": model["id"], "model_tier": model["tier"], "cost_estimate": 0.0,
            "decision_log": [decision(model["id"], reason, **metrics, selected_model=model["api"],
                                      tier=model["tier"], input_price_per_million=0)]}


def model_options() -> list[dict]:
    """Every model the current generation mode can use, and whether it can be picked right now."""
    local = settings.generation_local()
    simulated = settings.generation_simulated()
    installed = ollama_inventory() if local else {}
    options = []
    for model in settings.generation_models():
        if local:
            available = not installed.get("error") and ollama_model_tag(model["api"]) in installed.get("models", {})
            why = installed.get("error") or ("" if available else "not installed")
        elif simulated:
            available = not (model.get("api_env") or model.get("unless_env")) or bool(provider_model_id(model))
            why = "" if available else "not configured"
        else:
            available = provider_available(model)
            why = "" if available else "no API key or model id configured"
        options.append({"id": model["id"], "name": model["api"] if local else model["id"], "tier": model["tier"],
                        "provider": model["provider"], "price": model.get("price"),
                        "available": bool(available), "unavailable_reason": why})
    return options


def _required_tier(state) -> tuple[str, dict]:
    """The tier automatic routing would require, and the facts behind it."""
    if settings.generation_local():
        inventory = state.get("local_inventory") or ollama_inventory()
        _, metrics = local_candidates({**state, "failed_models": []}, inventory)
        return metrics["minimum_tier"], {"intent_tier": metrics["intent_tier"], "risk_tier": metrics["risk_tier"]}
    tiers = settings.get("routing")["tier_order"]
    intent_tier = minimum_tier_for_intent(state.get("intent", "unknown"))
    risk_tier = minimum_tier_for_risk(state.get("risk_score", 0))
    return max(intent_tier, risk_tier, key=tiers.index), {"intent_tier": intent_tier, "risk_tier": risk_tier}


def _route_manual(state, choice: str):
    """Manual mode: use the model the user picked, and record how it compares with automatic routing."""
    model = next((m for m in settings.generation_models() if m["id"] == choice), None)
    option = next((o for o in model_options() if o["id"] == choice), None)
    if model is None or not option["available"]:
        why = "is not configured for this generation mode" if model is None else option["unavailable_reason"]
        return {**_fallback(state), "decision_log": [decision(
            "no_eligible_model", f"your chosen model {choice} {why}", user_selected=True, chosen_model=choice)]}
    if settings.generation_local() and len(state.get("prompt_for_model", "").encode()) > \
            settings.get("generation")["local_demo"]["max_prompt_bytes"]:
        return {**_fallback(state), "decision_log": [decision(
            "no_eligible_model", f"your chosen model {model['api']}: prepared prompt exceeds the local context limit",
            user_selected=True, chosen_model=choice)]}
    tiers = settings.get("routing")["tier_order"]
    required, why = _required_tier(state)
    tokens = state.get("model_input_tokens", state.get("original_tokens", 0))
    cost = 0.0 if settings.generation_local() else estimate_cost(model, tokens)
    below = tiers.index(model["tier"]) < tiers.index(required)
    name = model["api"] if settings.generation_local() else model["id"]
    reason = (f"manual mode: you chose {name} ({model['tier']}); automatic routing would require at least "
              f"{required} (intent {why['intent_tier']}, risk {why['risk_tier']})"
              + ("; your choice is BELOW that tier" if below else ""))
    return {"model_id": model["id"], "model_tier": model["tier"], "cost_estimate": cost,
            "decision_log": [decision(model["id"], reason, user_selected=True, selected_model=name,
                                      tier=model["tier"], required_tier=required, below_required_tier=below,
                                      **why, input_tokens=tokens, cost_estimate=cost,
                                      input_price_per_million=0 if settings.generation_local() else model.get("price"),
                                      profile="manual")]}


@safe_node("route_model", fallback=_fallback)
def route_model(state):
    choice = state.get("model_choice")
    if choice and choice not in state.get("failed_models", []):
        return _route_manual(state, choice)
    out = _route_local(state) if settings.generation_local() else _route_auto(state)
    if choice:   # the user's model failed during generation: fall back to automatic routing
        entry = out["decision_log"][0]
        entry["reason"] = f"your chosen model {choice} failed; fell back to automatic routing. " + entry["reason"]
        entry["metrics"]["user_choice_failed"] = choice
    return out


def _route_auto(state):
    failed = state.get("failed_models", [])
    intent = state.get("intent", "unknown")
    
    cfg = settings.get("routing")
    tiers = cfg["tier_order"]
    
    intent_tier = minimum_tier_for_intent(intent)
    
    risk_score = state["risk_score"]
    if not 0 <= risk_score <= 1:
        raise ValueError("risk_score must be between 0 and 1")
    risk_tier = minimum_tier_for_risk(risk_score)
    minimum_tier = max(intent_tier, risk_tier, key=tiers.index)
    
    tokens = state.get("model_input_tokens", state.get("original_tokens", 0))
    try:
        model = pick_model(minimum_tier, failed)
    except RuntimeError:
        # pick_model raises this when every model it could use has already failed.
        # Return an empty model_id so the graph skips generate_response.
        reason = f"no model in tier {minimum_tier} or above can be tried"
        return {
            "model_id": "",
            "model_tier": None,
            "cost_estimate": 0.0,
            "decision_log": [decision("no_eligible_model", reason, failed_models=failed)],
        }
    cost = estimate_cost(model, tokens)
    reason = (
        f"intent '{intent}' requires at least {intent_tier}; " 
        f"risk_score {risk_score} requires {risk_tier}; "
        f"minimum tier {minimum_tier}; "
        f"selected cheapest available model in {model['tier']}"
    )
    if failed:
        reason += f"; excluded failed models: {failed}"
    return {
        "model_id": model["id"],
        "model_tier": model["tier"],
        "cost_estimate": cost,
        "decision_log": [
            decision(
                model["id"], 
                reason, 
                intent=intent, 
                intent_tier=intent_tier,
                risk_score=risk_score,
                risk_tier=risk_tier,
                minimum_tier=minimum_tier,
                tier=model["tier"], 
                input_tokens=tokens,
                cost_estimate=cost,
                input_price_per_million=model.get("price"),
                profile="standard",
                )],
    }
