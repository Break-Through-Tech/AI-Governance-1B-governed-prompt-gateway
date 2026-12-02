"""Nodes 6 and 9: cache_lookup and cache_store. Owner: Vanessa.

cache_lookup: checks whether a semantically similar prompt has been answered before.
cache_store:  saves a new response so future similar prompts can get a cache hit.

The default backend uses FAISS. The "stub" backend uses an in-memory exact-match dict.

The graph only looks up prompts that passed risk screening.
"""
import importlib.util
import re
from pathlib import Path
from threading import Lock

from gateway import settings
from gateway.nodes._base import decision, safe_node
from gateway.nodes.intent import UNKNOWN, extract_question
from gateway.nodes.optimizer import entities

_STORE: dict[str, str] = {}
_SEMANTIC = None
_INIT_LOCK = Lock()
_NEGATIONS = re.compile(r"\b(?:no|not|never|without|cannot|except)\b|n['’]t\b", re.I)


def _key(prompt: str) -> str:
    return " ".join(prompt.lower().split())


def clear():
    """Empty the stub cache (used by tests)."""
    _STORE.clear()


def _get_semantic():
    """Return the shared SemanticCache instance (created on first call)."""
    global _SEMANTIC
    with _INIT_LOCK:
        if _SEMANTIC is None:
            path = Path(__file__).resolve().parents[2] / "toxicity-detection-api" / "cache.py"
            spec = importlib.util.spec_from_file_location("gateway_semantic_cache", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _SEMANTIC = module.SemanticCache()
        return _SEMANTIC


def _semantic_query(state):
    original = state["original_prompt"].strip()
    question = extract_question(original)
    context = original.removesuffix(question)
    intent = state.get("intent", UNKNOWN)
    scope = (
        context, intent, question if intent == UNKNOWN else None,
        frozenset(entities(question)),
        tuple(match.lower() for match in _NEGATIONS.findall(question)),
        settings.get("risk")["backend"], settings.get("generation")["simulate"],
    )
    return question, scope


def _backend():
    backend = settings.get("cache")["backend"]
    if backend not in ("stub", "semantic"):
        raise ValueError(f"unsupported cache backend {backend!r}")
    return backend


# Fail open: a broken cache only costs money, so treat it as a miss.
@safe_node("cache_lookup", fallback=lambda s: {"cache_hit": False})
def cache_lookup(state):
    if state.get("risk_label") != "safe":
        return {"cache_hit": False, "decision_log": [decision("skipped", "requires safe screening")]}
    prompt = state["prompt_for_model"]
    backend = _backend()

    if backend == "semantic":
        question, scope = _semantic_query(state)
        threshold = settings.get("cache")["min_similarity"]
        response, score = _get_semantic().lookup_with_score(question, scope=scope, threshold=threshold)
        if response is not None:
            return {"cache_hit": True, "cache_similarity": score, "response": response,
                    "decision_log": [decision("hit", "semantic cache hit; skipping the model",
                                              cache_similarity=score)]}
        return {"cache_hit": False, "cache_similarity": score,
                "decision_log": [decision("miss", "no eligible semantic match",
                                          cache_similarity=score)]}

    # stub backend
    hit = _STORE.get(_key(prompt))
    if hit is None:
        return {"cache_hit": False, "cache_similarity": 0.0,
                "decision_log": [decision("miss", "STUB: no exact match")]}
    return {"cache_hit": True, "cache_similarity": 1.0, "response": hit,
            "decision_log": [decision("hit", "STUB: exact match; skipping the model", cache_similarity=1.0)]}


@safe_node("cache_store", fallback=lambda s: {})
def cache_store(state):
    if state.get("generation_error") or state.get("risk_label") != "safe" or not state.get("response"):
        return {"decision_log": [decision("skipped", "only successful, safe responses are cached")]}
    prompt, response = state["prompt_for_model"], state["response"]
    backend = _backend()

    if backend == "semantic":
        question, scope = _semantic_query(state)
        _get_semantic().store(question, response, scope=scope)
        return {"decision_log": [decision("stored", "saved to semantic cache")]}

    # stub backend
    _STORE[_key(prompt)] = response
    return {"decision_log": [decision("stored", "STUB: saved response for exact-match reuse",
                                      cache_size=len(_STORE))]}
