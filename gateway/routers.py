"""Conditional-edge functions (README §5).

A router only reads state and returns a branch label; graph.py maps each label to a node.
The labels are what appear on the edges in the diagram.
"""
from gateway import settings


def after_risk(state) -> str:
    # Anything other than an explicit "safe" goes to handle_unsafe (fail closed).
    return "safe" if state.get("risk_label") == "safe" else "unsafe / redirect"


def after_fidelity(state) -> str:
    if state.get("awaiting_fidelity_review"):
        return "fail, awaiting review"
    if (not state.get("fidelity_passed") and state.get("fidelity_choice") != "original"
            and state.get("optimization_attempts", 0) < settings.get("optimizer")["max_attempts"]):
        return "fail, retry left"
    return "screen changed prompt" if state["prompt_for_model"] != state["original_prompt"] else "unchanged prompt"


def after_cache(state) -> str:
    return "hit" if state.get("cache_hit") else "miss"


def after_route(state) -> str:
    # route_model gives an empty model_id when there is no model left to try
    if state.get("model_id"):
        return "model chosen"
    return "no eligible model"


def after_generate(state) -> str:
    if not state.get("generation_error"):
        return "ok"
    if (state.get("model_id")
            and len(state.get("failed_models", [])) <= settings.get("routing")["max_model_fallbacks"]):
        return "error, fallback left"
    return "error, no fallback"
