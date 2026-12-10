"""Builds the gateway graph. The only file that imports LangGraph.

    python -m gateway.graph                      # run the sample prompt from the UI
    python -m gateway.graph "your prompt here"   # run your own prompt
    python -m gateway.graph --json "..."         # print the full final state as JSON
    python -m gateway.graph --diagram            # print the Mermaid diagram
"""
import argparse
import json
import threading
import time
import uuid
from functools import lru_cache

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from gateway import routers
from gateway.nodes import NODES
from gateway.nodes.optimizer import TECHNIQUE_IDS
from gateway.state import GatewayState

# Same sample prompt as website/site/app.js.
SAMPLE_PROMPT = "\n".join([
    "You are a customer service assistant for a regulated insurance provider.    You are always helpful, polite, "
    "and professional. You must always be polite and professional with customers.",
    "Answer only using the policy context provided. Do not give legal advice. If the user requests account changes, "
    "escalate to a licensed agent.",
    "Remember: never provide legal advice, and only answer from the provided policy context.",
    "", "", "",
    "### Policy context",
    "- **Home §4.2:** Water damage from a sudden burst pipe is covered up to the dwelling limit, less your deductible.",
    "- **FAQ:** To update your mailing address, sign in and open Profile settings.",
    "- **Auto §9.4:** Roadside assistance is available on auto policies with the Plus rider.",
    "- **Claims guide:** File within 60 days of the loss and include photos and a repair estimate.",
    "",
    "### Question",
    "Um, so basically I was just wondering, if it is not too much trouble, is water damage from a burst pipe in my "
    "kitchen covered, and in order to file a claim, what do I need to do? Thanks so much in advance!!",
])


def build_graph(checkpointer=None, interrupt_before=None):
    g = StateGraph(GatewayState)
    for name, node in NODES.items():
        g.add_node(name, node)

    g.add_edge(START, "classify_intent")
    g.add_edge("classify_intent", "screen_risk")
    g.add_conditional_edges("screen_risk", routers.after_risk,
                            {"safe": "optimize_prompt", "unsafe / redirect": "handle_unsafe"})
    g.add_edge("handle_unsafe", "finalize_audit")
    g.add_edge("optimize_prompt", "verify_fidelity")
    g.add_conditional_edges("verify_fidelity", routers.after_fidelity,
                            {"pass": "cache_lookup", "fail, retry left": "optimize_prompt",
                             "fail, no retries": "cache_lookup",
                             "fail, awaiting review": "finalize_audit"})
    g.add_conditional_edges("cache_lookup", routers.after_cache,
                            {"hit": "finalize_audit", "miss": "route_model"})
    g.add_conditional_edges("route_model", routers.after_route,
                            {"model chosen": "generate_response", "no eligible model": "finalize_audit"})
    g.add_conditional_edges("generate_response", routers.after_generate,
                            {"ok": "cache_store", "error, fallback left": "route_model",
                             "error, no fallback": "finalize_audit"})
    g.add_edge("cache_store", "finalize_audit")
    g.add_edge("finalize_audit", END)
    return g.compile(checkpointer=checkpointer, interrupt_before=interrupt_before)


@lru_cache(maxsize=1)
def get_app():
    return build_graph()


def _check_techniques(techniques):
    """None means the config preset; otherwise every id must be a known optimizer technique."""
    if techniques is None:
        return None
    unknown = set(techniques) - set(TECHNIQUE_IDS)
    if unknown:
        raise ValueError(f"unknown optimizer techniques: {sorted(unknown)}")
    return [t for t in TECHNIQUE_IDS if t in techniques]      # fixed order, no duplicates


def _check_model(model):
    """None means automatic routing; otherwise the id must be one of the current mode's models."""
    if model is None:
        return None
    from gateway import settings
    if model not in {m["id"] for m in settings.generation_models()}:
        raise ValueError(f"unknown model {model!r} for this generation mode")
    return model


def run(prompt: str, query_id: str | None = None, *, review_fidelity: bool = False,
        fidelity_choice: str | None = None, techniques: list[str] | None = None,
        model: str | None = None) -> dict:
    """Send one prompt through the gateway and return the final GatewayState.

    review_fidelity: if the fidelity check fails with no retries left, stop with
        final_status "needs_review" instead of falling back to the original prompt.
    fidelity_choice: "optimized" or "original", the user's answer to that review.
    techniques: the optimizer techniques to run (ids from gateway.nodes.optimizer.TECHNIQUES).
        None uses the config preset.
    model: the model id to generate with (manual mode). None routes automatically.
    """
    if fidelity_choice not in (None, "optimized", "original"):
        raise ValueError(f"fidelity_choice must be 'optimized' or 'original', not {fidelity_choice!r}")
    state = {"query_id": query_id or f"Q-{uuid.uuid4().hex[:8]}",
             "original_prompt": prompt,
             "started_at": time.perf_counter(),
             "fidelity_review": review_fidelity,
             "fidelity_choice": fidelity_choice,
             "techniques": _check_techniques(techniques),
             "model_choice": _check_model(model)}
    return get_app().invoke(state)


# ---------- step-by-step runs (the dashboard's Next button) ----------
# The same graph, paused before every node. Each step runs the nodes of one dashboard page,
# then waits. State lives in memory on this server until the run finishes.
PAGE_OF_NODE = {
    "classify_intent": "overview",
    "screen_risk": "risk", "handle_unsafe": "risk",
    "optimize_prompt": "optimizer", "verify_fidelity": "optimizer",
    "cache_lookup": "cache",
    "route_model": "routing", "generate_response": "routing", "cache_store": "routing",
    "finalize_audit": "audit",
}
STEP_RUN_TTL_SECONDS = 3600          # unfinished runs older than this are discarded
_step_lock = threading.Lock()
_step_runs: dict[str, float] = {}    # run_id -> when it started


@lru_cache(maxsize=1)
def get_stepper():
    return build_graph(checkpointer=InMemorySaver(), interrupt_before=list(NODES))


def _step_config(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}}


def _step_result(run_id: str, page: str) -> dict:
    app = get_stepper()
    snapshot = app.get_state(_step_config(run_id))
    pending = snapshot.next[0] if snapshot.next else None
    result = {"run_id": run_id, "page": page, "next_page": PAGE_OF_NODE.get(pending),
              "done": pending is None, "state": dict(snapshot.values)}
    if pending is None:
        _forget_step_run(run_id)
    return result


def _forget_step_run(run_id: str):
    _step_runs.pop(run_id, None)
    get_stepper().checkpointer.delete_thread(run_id)


def _run_page(run_id: str, to_end: bool = False) -> dict:
    """Run every node of the next page, then pause before the first node of the page after it.

    to_end: keep going page after page until the run finishes or stops for a fidelity review.
    """
    if run_id not in _step_runs:      # checked first: get_state on an unknown id would store an empty run
        raise LookupError(f"no unfinished step-by-step run {run_id!r}")
    app, config = get_stepper(), _step_config(run_id)
    snapshot = app.get_state(config)
    page = PAGE_OF_NODE[snapshot.next[0]]
    while True:
        app.invoke(None, config)               # runs exactly one node
        snapshot = app.get_state(config)
        if not snapshot.next:
            return _step_result(run_id, page)
        if PAGE_OF_NODE[snapshot.next[0]] != page:
            if not to_end or snapshot.values.get("awaiting_fidelity_review"):
                return _step_result(run_id, page)
            page = PAGE_OF_NODE[snapshot.next[0]]


def start_steps(prompt: str, query_id: str | None = None, *, review_fidelity: bool = True,
                to_end: bool = False, techniques: list[str] | None = None, model: str | None = None) -> dict:
    """Start a step-by-step run and run its first page (intent classification), or all of it with to_end.

    Returns {"run_id", "page", "next_page", "done", "state"}; call next_step(run_id) for each later page.
    """
    techniques, model = _check_techniques(techniques), _check_model(model)
    with _step_lock:
        now = time.time()
        for old in [r for r, started in _step_runs.items() if now - started > STEP_RUN_TTL_SECONDS]:
            _forget_step_run(old)
        run_id = uuid.uuid4().hex
        state = {"query_id": query_id or f"Q-{uuid.uuid4().hex[:8]}",
                 "original_prompt": prompt,
                 "started_at": time.perf_counter(),
                 "fidelity_review": review_fidelity,
                 "fidelity_choice": None,
                 "techniques": techniques,
                 "model_choice": model}
        get_stepper().invoke(state, _step_config(run_id))   # pauses before the first node
        _step_runs[run_id] = now
        return _run_page(run_id, to_end)


def next_step(run_id: str, to_end: bool = False) -> dict:
    """Run the next page of a step-by-step run (or the rest of it with to_end).

    Raises LookupError for an unknown or finished run."""
    with _step_lock:
        return _run_page(run_id, to_end)


def discard_steps(run_id: str) -> bool:
    """Drop an unfinished step-by-step run (the dashboard's Reset). Returns whether it existed."""
    with _step_lock:
        if run_id not in _step_runs:
            return False
        _forget_step_run(run_id)
        return True


def choose_fidelity(run_id: str, choice: str, to_end: bool = False) -> dict:
    """Answer a paused fidelity review ("optimized" or "original") and re-run verify_fidelity with it."""
    if choice not in ("optimized", "original"):
        raise ValueError(f"choice must be 'optimized' or 'original', not {choice!r}")
    with _step_lock:
        if run_id not in _step_runs:
            raise LookupError(f"no unfinished step-by-step run {run_id!r}")
        app, config = get_stepper(), _step_config(run_id)
        snapshot = app.get_state(config)
        if not snapshot.values.get("awaiting_fidelity_review"):
            raise ValueError("this run is not waiting for a fidelity decision")
        # Rewind to just after optimize_prompt, so verify_fidelity runs again with the choice.
        app.update_state(config, {"fidelity_choice": choice, "awaiting_fidelity_review": False},
                         as_node="optimize_prompt")
        return _run_page(run_id, to_end)


def _print_summary(result: dict):
    print(f"\n{result['query_id']}  →  {result['final_status'].upper()}")
    cost = result.get("total_cost")
    cost_text = f"${cost:.6f}" if cost is not None else "N/A"
    print(f"tokens: {result.get('original_tokens')} original, {result.get('model_input_tokens', '-')} sent to model, "
          f"{result.get('tokens_saved', 0)} saved  ·  estimated input cost {cost_text}  ·  "
          f"{result.get('latency_ms')} ms\n")
    for i, e in enumerate(result["decision_log"], 1):
        print(f"{i:>2}. {e['node']:<18} {e['decision']:<28} {e['reason']}")
    if result.get("errors"):
        print("\nerrors:", *[f"  {e['node']}: {e['error']}" for e in result["errors"]], sep="\n")
    if result.get("prompt_for_model"):
        print(f"\nprompt sent to model:\n{result['prompt_for_model']}")
    print(f"\nresponse: {result.get('response')}")


def main():
    parser = argparse.ArgumentParser(description="Run a prompt through the governed prompt gateway.")
    parser.add_argument("prompt", nargs="?", default=SAMPLE_PROMPT)
    parser.add_argument("--json", action="store_true", help="print the full final state as JSON")
    parser.add_argument("--diagram", action="store_true", help="print the Mermaid diagram and exit")
    args = parser.parse_args()
    if args.diagram:
        print(get_app().get_graph().draw_mermaid())
        return
    result = run(args.prompt)
    if args.json:
        print(json.dumps({k: v for k, v in result.items() if k != "started_at"}, indent=2, ensure_ascii=False))
    else:
        _print_summary(result)


if __name__ == "__main__":
    main()
