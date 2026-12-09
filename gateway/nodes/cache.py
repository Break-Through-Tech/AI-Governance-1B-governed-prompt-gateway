"""Vanessa's semantic cache for nodes 6 and 9.

The FAISS backend finds similar questions after risk screening. The stub
backend uses in-memory exact matches.
"""
import importlib.util
import re
from pathlib import Path
from threading import Lock

from gateway import settings
from gateway.nodes._base import decision, safe_node
from gateway.nodes.generate import ollama_inventory, ollama_model_tag, provider_available, provider_model_id
from gateway.nodes.intent import UNKNOWN, extract_question
from gateway.nodes.optimizer import entities
from gateway.nodes.routing import local_candidates, minimum_tier_for_intent, minimum_tier_for_risk

_STORE: dict[tuple, tuple[str, dict]] = {}
_SEMANTIC = None
_INIT_LOCK = Lock()
_NEGATIONS = re.compile(r"\b(?:no|not|never|without|cannot|except)\b|n['’]t\b", re.I)


def _key(prompt: str) -> str:
    return " ".join(prompt.lower().split())


def _generation_scope(state):
    if settings.generation_local():
        inventory = state["local_inventory"]
        # A successful fallback is eligible under the same initial routing requirements.
        eligible, policy = local_candidates({**state, "failed_models": []}, inventory)
        return ("local", policy["minimum_tier"], tuple(
            (model["tier"], model["api"], inventory["models"][ollama_model_tag(model["api"])])
            for model in eligible
        ))
    if settings.generation_simulated():
        return ("simulated",)
    return ("hosted", minimum_tier_for_intent(state.get("intent", UNKNOWN)),
            minimum_tier_for_risk(state.get("risk_score", 0)), tuple(
        (model["provider"], model["id"], provider_model_id(model))
        for model in settings.generation_models() if provider_available(model)
    ))


def _exact_scope(state):
    prompt = state["original_prompt"] if settings.generation_local() else state["prompt_for_model"]
    return _generation_scope(state), _key(prompt)


def _get_semantic():
    """Create the SemanticCache on first use, so the encoder doesn't load at import time."""
    global _SEMANTIC
    with _INIT_LOCK:
        if _SEMANTIC is None:
            path = Path(__file__).resolve().parents[2] / "toxicity-detection-api" / "cache.py"
            spec = importlib.util.spec_from_file_location("semantic_cache_impl", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _SEMANTIC = module.SemanticCache()
        return _SEMANTIC


def clear():
    """Empty both caches without loading the embedding model."""
    with _INIT_LOCK:
        _STORE.clear()
        if _SEMANTIC is not None:
            _SEMANTIC.clear()


def _semantic_query(state):
    original = state["original_prompt"].strip()
    question = extract_question(original)
    context = original.removesuffix(question)
    # Match only within the same original context and intent. Use the original
    # question so compression cannot erase a material difference before lookup.
    intent = state.get("intent", UNKNOWN)
    scope = (context, intent, question if intent == UNKNOWN else None,
             frozenset(entities(question)), tuple(match.lower() for match in _NEGATIONS.findall(question)),
             settings.get("risk")["backend"], _generation_scope(state))
    return question, scope


def _check_backend():
    backend = settings.get("cache")["backend"]
    if backend not in ("stub", "semantic"):
        raise NotImplementedError(f"cache backend {backend!r} is not supported")
    return backend


# Fail open: a broken cache only costs money, so treat it as a miss.
@safe_node("cache_lookup", fallback=lambda s: {"cache_hit": False})
def cache_lookup(state):
    backend = _check_backend()
    if state.get("risk_label") != "safe":
        return {"cache_hit": False, "decision_log": [decision("skipped", "requires safe screening")]}
    if state.get("fidelity_override") or state.get("fidelity_choice") == "original":
        return {"cache_hit": False, "decision_log": [decision(
            "skipped", "explicit fidelity choice requires a fresh response"
        )]}
    result = {}
    if settings.generation_local():
        inventory = ollama_inventory()
        result["local_inventory"] = inventory
        state = {**state, "local_inventory": inventory}
        scope = _generation_scope(state)
        if not scope[2] or any(digest is None for _, _, digest in scope[2]):
            return {**result, "cache_hit": False, "decision_log": [
                decision("skipped", "no verified local model revision for cache reuse")
            ]}
    threshold = None
    if backend == "semantic":
        threshold = settings.get("cache")["min_similarity"]
        prompt, scope = _semantic_query(state)
        hit, score = _get_semantic().lookup_with_score(
            prompt, scope=scope, threshold=threshold
        )
    else:
        hit = _STORE.get(_exact_scope(state))
        score = 1.0 if hit is not None else 0.0
    result["cache_hit"] = hit is not None
    if score is not None:
        result["cache_similarity"] = score
    if hit is not None:
        result["response"], result["response_source"] = hit
    outcome = "hit" if hit is not None else "miss"
    return {**result, "decision_log": [decision(
        outcome, f"{backend} cache {outcome}", backend=backend, cache_similarity=score,
        min_similarity=threshold
    )]}


@safe_node("cache_store", fallback=lambda s: {})
def cache_store(state):
    backend = _check_backend()
    if state.get("generation_error") or state.get("risk_label") != "safe" or not state.get("response", "").strip():
        return {"decision_log": [decision("skipped", "only successful, safe responses are cached")]}
    if state.get("fidelity_override") or state.get("fidelity_choice") == "original":
        return {"decision_log": [decision("skipped", "explicit fidelity choice is isolated from the shared cache")]}
    if settings.generation_local():
        if "local_inventory" not in state:
            return {"decision_log": [decision("skipped", "local model revision unavailable for cache storage")]}
        scope = _generation_scope(state)
        generation = next(e for e in reversed(state["decision_log"]) if e["node"] == "generate_response")
        if any(digest is None for _, _, digest in scope[2]) or generation["metrics"].get("finish_reason") != "stop":
            return {"decision_log": [decision("skipped", "local cache requires a verified model revision and complete answer")]}
    entry = (state["response"], state.get("response_source", {}))
    if backend == "semantic":
        cache = _get_semantic()
        question, scope = _semantic_query(state)
        cache.store(question, entry, scope=scope)
        size = len(cache.results)
        reason = "saved response in the semantic cache"
    else:
        _STORE[_exact_scope(state)] = entry
        size = len(_STORE)
        reason = "STUB: saved response for exact-match reuse"
    return {"decision_log": [decision("stored", reason, cache_size=size, backend=backend)]}
