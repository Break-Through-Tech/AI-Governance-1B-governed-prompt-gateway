"""The shared state that carries one query through the gateway (README §4).

This file is the contract between node owners. Adding a field: update the README in the
same PR. Renaming or removing one: get sign-off from every node that reads it.
"""
import operator
from typing import Annotated, Literal, TypedDict


class GatewayState(TypedDict, total=False):
    # input (set by gateway.graph.run)
    query_id: str
    original_prompt: str
    started_at: float                    # time.perf_counter() when the run began
    fidelity_review: bool                # pause for the user if fidelity fails with no retries left
    fidelity_choice: Literal["optimized", "original"] | None  # the user's answer to that pause
    techniques: list[str] | None         # optimizer techniques the user picked; None uses the config preset
    model_choice: str | None             # model id the user picked (manual mode); None routes automatically

    # 1. classify_intent
    intent: str
    intent_confidence: float
    original_tokens: int

    # 2–3. screen_risk / handle_unsafe
    risk_label: Literal["safe", "unsafe", "redirect"]
    risk_score: float                    # 0 = safe, 1 = certainly unsafe
    risk_categories: list[str]
    risk_flagged_text: str               # the sentence or word window that decided an unsafe label

    # 4. optimize_prompt
    optimizer_mode: Literal["full", "safe"]
    optimized_prompt: str
    optimized_tokens: int
    techniques_applied: list[dict]       # [{"id", "name", "tokens_before", "tokens_after", "changes"}]
    optimization_attempts: int

    # 5. verify_fidelity
    fidelity_score: float
    fidelity_passed: bool
    fidelity_checks: dict                # each check's result, for the UI and the audit log
    prompt_for_model: str                # optimized_prompt if fidelity passed (or the user overrode), else original_prompt
    model_input_tokens: int              # tokens in prompt_for_model
    awaiting_fidelity_review: bool       # fidelity failed and the run stopped for the user's choice

    # 6, 9. cache_lookup / cache_store
    cache_hit: bool
    cache_similarity: float             # absent if no eligible cache comparison took place
    local_inventory: dict               # request-local Ollama model tags/digests or a sanitized error

    # 7. route_model
    model_id: str
    model_tier: Literal["Small", "Medium", "Large"] | None
    cost_estimate: float
    failed_models: Annotated[list[str], operator.add]

    # 8. generate_response
    response: str
    response_source: dict                # original generation mode, provider, and model on cache hits too
    output_tokens: int
    generation_error: str | None

    # 10. finalize_audit
    final_status: Literal["answered", "cached", "blocked", "redirected", "failed", "needs_review"]
    tokens_saved: int
    total_cost: float | None             # estimated successful input cost, absent pricing gives None
    latency_ms: int

    # every node (append-only)
    decision_log: Annotated[list[dict], operator.add]
    errors: Annotated[list[dict], operator.add]


# Which state fields each node may write (README §3 "Writes" column).
# tests/test_contract.py fails if a node returns anything else.
ALWAYS_ALLOWED = {"decision_log", "errors"}

WRITES: dict[str, set[str]] = {
    "classify_intent": {"intent", "intent_confidence", "original_tokens"},
    "screen_risk": {"risk_label", "risk_score", "risk_categories", "risk_flagged_text"},
    "handle_unsafe": {"response", "final_status"},
    "optimize_prompt": {"optimized_prompt", "optimized_tokens", "techniques_applied",
                        "optimization_attempts", "optimizer_mode"},
    "verify_fidelity": {"fidelity_score", "fidelity_passed", "fidelity_checks", "optimizer_mode",
                        "prompt_for_model", "model_input_tokens", "awaiting_fidelity_review"},
    "cache_lookup": {"cache_hit", "cache_similarity", "response", "response_source", "local_inventory"},
    "route_model": {"model_id", "model_tier", "cost_estimate"},
    "generate_response": {"response", "response_source", "output_tokens", "generation_error", "failed_models"},
    "cache_store": set(),
    "finalize_audit": {"final_status", "tokens_saved", "total_cost", "latency_ms", "response"},
}
