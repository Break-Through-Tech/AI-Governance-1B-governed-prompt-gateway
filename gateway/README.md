# Gateway Backend: LangGraph Framework

The gateway runs ten LangGraph nodes for safety screening, intent, prompt optimization,
fidelity, semantic caching, routing, generation, and audit. Follow [RUN_DEMO.md](../RUN_DEMO.md)
to install dependencies, start FastAPI, and run the regression tests.

From the repository root, run `python -m gateway.evals.risk_eval` to evaluate the risk screen
or `python -m gateway.evals.cache_eval` to evaluate semantic cache matches. The evaluation
sources and teammate results are in [gateway/evals](evals/).

```bash
python -m gateway.graph --json "Is hail damage covered?"
python -m gateway.graph --diagram
```

---

## 1. Core concepts

| Concept | What it is in our project | Rule |
|---|---|---|
| **State** | One `GatewayState` dictionary that carries a single query through the whole pipeline. | The schema in §4 is the only contract between teammates. |
| **Node** | One pipeline step: a plain Python function `def node(state) -> dict`. | Returns **only the fields it changed**. It never calls another node or imports another owner's code. |
| **Edge** | A connection between two nodes. | A **normal edge** always goes to the next node. A **conditional edge** reads a field from state and picks the next node. |
| **Router function** | The small function behind a conditional edge. | It only *reads* state and returns a branch name. It never computes or changes anything. The node makes the decision (e.g. writes `risk_label`) and the router just follows it. |
| **Decision log** | `state["decision_log"]`, a list that each node appends one entry to. | This is our audit trail and powers the UI's **Audit log** page. |
| **Config** | `gateway/config.yaml` holds every threshold, model list and price. | Thresholds are never hardcoded in a node or a router. |

Why it's set up this way: you can unit-test a node without LangGraph, swap it for a stub, or rewrite it,
and nothing else in the system changes as long as it reads and writes the fields listed in §4.

---

## 2. The graph

**10 nodes** in total (plus LangGraph's built-in `START` and `END`).

```mermaid
flowchart TD
    START([START]) --> classify_intent
    classify_intent --> screen_risk
    screen_risk -- "unsafe / redirect" --> handle_unsafe
    screen_risk -- "safe" --> optimize_prompt
    handle_unsafe --> finalize_audit
    optimize_prompt --> verify_fidelity
    verify_fidelity -- "pass" --> cache_lookup
    verify_fidelity -- "fail, retry left" --> optimize_prompt
    verify_fidelity -- "fail, no retries" --> cache_lookup
    verify_fidelity -- "fail, awaiting review" --> finalize_audit
    cache_lookup -- "hit" --> finalize_audit
    cache_lookup -- "miss" --> route_model
    route_model -- "model chosen" --> generate_response
    route_model -- "no eligible model" --> finalize_audit
    generate_response -- "ok" --> cache_store
    generate_response -- "error, fallback left" --> route_model
    generate_response -- "error, no fallback" --> finalize_audit
    cache_store --> finalize_audit
    finalize_audit --> END([END])
```

(If the fidelity check fails with no retries left, the optimized prompt is thrown away and the **original**
prompt continues to the cache. See §6.)

---

## 3. Nodes

| # | Node | UI page | Reads | Writes | Owner |
|---|---|---|---|---|---|
| 1 | `classify_intent` | Overview | `original_prompt` | `intent`, `intent_confidence`, `original_tokens` | _TBD_ |
| 2 | `screen_risk` | Risk screening | `original_prompt`, `intent` | `risk_label`, `risk_score`, `risk_categories` | Juee / Daniel (wraps `toxicity-detection-api/pipeline.py`) |
| 3 | `handle_unsafe` | Risk screening | `risk_label`, `risk_categories` | `response`, `final_status` | Juee / Daniel |
| 4 | `optimize_prompt` | Token optimizer | `original_prompt`, `optimizer_mode` | `optimized_prompt`, `optimized_tokens`, `techniques_applied`, `optimization_attempts` | **Riya Zingade** |
| 5 | `verify_fidelity` | Token optimizer | `original_prompt`, `optimized_prompt` | `fidelity_score`, `fidelity_passed`, `fidelity_checks`, `optimizer_mode`, `prompt_for_model`, `model_input_tokens` | **Riya Zingade** |
| 6 | `cache_lookup` | Semantic cache | `prompt_for_model` | `cache_hit`, `cache_similarity`, `response`, `response_source` (on hit), `local_inventory` (local mode) | Vanessa (wraps `toxicity-detection-api/cache.py`) |
| 7 | `route_model` | Model routing | `intent`, `risk_score`, `model_input_tokens`, `failed_models` | `model_id`, `model_tier`, `cost_estimate` | Naivy |
| 8 | `generate_response` | Overview | `prompt_for_model`, `model_id` | `response`, `response_source`, `output_tokens`, `generation_error`, `failed_models` | _TBD_ |
| 9 | `cache_store` | Semantic cache | `prompt_for_model`, `response` | _(writes to the cache store, not state)_ | Vanessa |
| 10 | `finalize_audit` | Audit log | everything | `final_status`, `total_cost`, `tokens_saved`, `latency_ms`, `response` (only when `failed`) | _TBD_ (integration owner) |

**Workstreams (6):** intent · risk/safety · token optimization · caching · model routing · response + integration.
One person can own more than one workstream, and a workstream can be shared. A workstream is a set of
related pipeline steps, not tied to one person.

### Node notes

- **`classify_intent`**: labels the customer-service intent (claims, billing, policy question, etc.).
  It also counts `original_tokens` so every later node has a baseline.
- **`screen_risk`**: runs the toxicity/jailbreak classifier (`notebooks/classification_jbb_finetune_v2_ran.ipynb`)
  on the **original** prompt. It always runs before optimization, because compressing first could hide or
  remove jailbreak wording, and there's no reason to optimize a prompt that's going to be blocked.
  With `risk.segment_scoring` on, it also scores each sentence and line on its own and keeps the highest
  score, so one harmful sentence can't be diluted by a long harmless prompt around it.
  With `risk.window_scoring` on, it also scores every run of `risk.window_words` words, so a harmful phrase
  inside a long harmless sentence (or glued onto other words) is still caught. This leans toward false
  positives on purpose.
- **`handle_unsafe`**: a terminal branch. `unsafe` gets a policy refusal. When one sentence or word window decided the block,
  the refusal quotes it and asks the user to rephrase (`risk.messages.rephrase`). `redirect` gets a safe handoff
  message (e.g. "routing you to a licensed agent"). The prompt never reaches a model.
- **`optimize_prompt`**: applies the optimizer techniques (whitespace, markup, filler, concise rewriting,
  dedup, plus the risky ones: context pruning and article dropping). In `safe` mode it skips the techniques
  marked `risk: true`. If the user picked techniques before the run (`techniques` in the state, from the
  dashboard's methods dialog or the API), it runs only those; a `safe`-mode retry drops the risky ones from
  that pick. `techniques: None` uses the `optimizer.techniques` presets in `config.yaml`.
- **Auto vs Manual mode (dashboard).** Auto sends neither field, so the gateway picks the techniques and the
  model. Manual sends `techniques` and `model` (ids from `GET /gateway/techniques` and `GET /gateway/models`).
  In manual mode `route_model` uses the chosen model, logs the tier automatic routing would have required,
  and flags a choice below it. If that model fails, routing falls back to automatic. Cached answers are
  only reused for the same manual model choice.
- **`verify_fidelity`**: runs three checks, and all three must pass:
  1. **Similarity**: original vs optimized, at least `min_similarity`. The `lexical` backend (default, no
     dependencies) is cosine similarity over content words. `embedding` uses sentence-transformers.
  2. **Entity recall**: every number, amount, date, section or policy ID (anything containing a digit, e.g.
     `§4.2`, `$1,500`, `HO-12345`) must survive, up to `min_entity_recall`.
  3. **Question entities**: every entity in the user's actual question must survive.
  4. **Meaning, line by line (NLI)**, `optimizer.fidelity.nli`: each changed line of the optimized prompt is
     paired with the original line it came from, and a small entailment model
     (`cross-encoder/nli-deberta-v3-xsmall`, ~290 MB, CPU, about 20–70 ms per prompt) checks both directions.
     It fails if a line **contradicts** its original (a dropped "not" or "never") or **says something the
     original doesn't**. A line that **loses detail** is reported but allowed, unless `require_no_loss: true`:
     the model can't tell a harmless cut ("really really long" → "long") from a real one ("only" dropped).
     If the model can't load, the check fails with `nli_error` rather than guessing. Results are in
     `fidelity_checks` (`nli_ok`, `nli_flags`, ...), and the dashboard lists each flagged line.
     Download the model before an offline demo:
     `python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/nli-deberta-v3-xsmall')"`.

  It sets `prompt_for_model`, the prompt every later node uses, and `model_input_tokens`.

  **User review.** When the checks fail with no retries left, the gateway uses the original prompt by
  default. If the run sets `review_fidelity` (the dashboard does), it instead stops with
  `awaiting_fidelity_review = True` and `final_status = "needs_review"`, before the cache and the model.
  The dashboard shows the failed checks and both prompts. The user's answer comes back on a new run as
  `fidelity_choice`: `"optimized"` sends the optimized prompt anyway (logged as a user override with
  `user_override: true`; `fidelity_passed` stays `False`), and `"original"` sends the original prompt.
  `gateway.graph.run(prompt, review_fidelity=True, fidelity_choice=...)` and `POST /gateway/run`
  (`{"text", "review_fidelity", "fidelity_choice"}`) both accept these.

**Step-by-step runs (the dashboard's Next button).** The dashboard runs the graph one page at a time,
using the same graph compiled with an in-memory checkpointer and `interrupt_before` every node
(`gateway.graph.start_steps` / `next_step` / `choose_fidelity`):

| Endpoint | Runs |
|---|---|
| `POST /gateway/steps` `{"text"}` | starts a run and runs the Overview page (`classify_intent`) |
| `POST /gateway/steps` `{"text", "run_all": true}` | the dashboard's **Run whole gateway**: every page, stopping only for a fidelity review |
| `POST /gateway/steps/{run_id}/next` | the next page's nodes (`PAGE_OF_NODE` in `graph.py`), then pauses |
| `POST /gateway/steps/{run_id}/next` `{"run_all": true}` | the rest of the run (**Run the rest**) |
| `DELETE /gateway/steps/{run_id}` | the dashboard's **Reset**: drops an unfinished run |
| `POST /gateway/steps/{run_id}/fidelity` `{"choice"}` | answers a paused fidelity review and re-runs `verify_fidelity` in the same run (`run_all` continues to the end) |

Each reply is `{"run_id", "page", "next_page", "done", "state"}`. Runs live in the server's memory: they
are lost on restart, forgotten when finished, and discarded after an hour unfinished. An unknown or finished
`run_id` gets 404. `/gateway/run` still runs the whole graph in one call.
  On the UI's sample prompt, full mode reaches −50% but context pruning drops the `Auto §9.4` line, so check 2
  fails. The retry in safe mode reaches −29% and passes.
- **`cache_lookup` / `cache_store`**: the default process-local FAISS cache embeds the original question.
  Reuse requires matching context, intent, numeric entities, and negation markers. Unknown intents
  require an exact question match. Lookup runs after risk screening, and only safe, successful
  responses are stored. The default similarity cutoff is `0.90`. Generation modes use separate
  cache scopes. Local reuse also requires a matching demo tier and installed model revisions.
- **`route_model`**: picks the cheapest tier (Small / Medium / Large, using the model list in the UI) that
  meets the intent's complexity and risk requirements. It skips any model in
  `failed_models`.
  Takes the higher of the intent-required and risk-required tiers. Mapping and
  risk thresholds are proposed defaults awaiting team evaluation, node 2 handles
  blocking and redirection 
- **`generate_response`**: calls Groq, OpenRouter, or Google AI Studio in hosted mode and Ollama in local mode. The audit records
  the requested provider model, attempts, and token counts when the provider reports them. The launcher
  supports `--local`, `--live`, and `--simulate`. See [the demo setup](../RUN_DEMO.md) for model selection and credentials.
- **`finalize_audit`**: always the last node, no matter which path the query took. It computes the totals
  the dashboard shows and closes the decision log.

---

## 4. Shared state (the contract)

```python
from typing import Annotated, Literal, TypedDict
import operator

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

    # 4. optimize_prompt
    optimizer_mode: Literal["full", "safe"]
    optimized_prompt: str
    optimized_tokens: int
    techniques_applied: list[dict]       # [{"id", "name", "tokens_before", "tokens_after", "changes"}]
    optimization_attempts: int

    # 5. verify_fidelity
    fidelity_score: float
    fidelity_passed: bool
    fidelity_checks: dict                # each check's result and threshold, for the UI and the audit log
    prompt_for_model: str                # optimized_prompt if fidelity passed (or the user overrode), else original_prompt
    model_input_tokens: int              # tokens in prompt_for_model
    awaiting_fidelity_review: bool       # fidelity failed and the run stopped for the user's choice

    # 6, 9. cache_lookup / cache_store
    cache_hit: bool
    cache_similarity: float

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
```

The source of truth is `gateway/state.py`, which also has the `WRITES` table (who may write each field).

`Annotated[..., operator.add]` tells LangGraph to **append** what a node returns to the list instead of
replacing the list. A node returns `{"decision_log": [entry]}` and the entry is added to the end.

### Decision log entry format

Every node appends exactly one entry:

```python
{
    "node": "screen_risk",
    "decision": "safe",                 # the outcome the next edge will act on
    "reason": "risk_score 0.07 < block threshold 0.80",
    "metrics": {"risk_score": 0.07},
    "duration_ms": 41,
}
```

### Changing the schema

You can add a field in a PR that updates this README too. Renaming or removing a field needs a
sign-off from every owner who reads it (see the "Reads" column in §3).

---

## 5. Edges

| From | Router reads | Condition (thresholds from `config.yaml`) | Goes to |
|---|---|---|---|
| `START` | | always | `classify_intent` |
| `classify_intent` | | always | `screen_risk` |
| `screen_risk` | `risk_label` | `safe` | `optimize_prompt` |
| | | `unsafe` or `redirect` | `handle_unsafe` |
| `handle_unsafe` | | always | `finalize_audit` |
| `optimize_prompt` | | always | `verify_fidelity` |
| `verify_fidelity` | `fidelity_passed`, `optimization_attempts` | passed | `cache_lookup` |
| | | failed and `optimization_attempts < optimizer.max_attempts` | `optimize_prompt` (retry in `safe` mode) |
| | `awaiting_fidelity_review` | failed, no retries left, and the run asked for review (`fidelity_review`) with no `fidelity_choice` yet | `finalize_audit` (`final_status = "needs_review"`) |
| | | failed and no retries left | `cache_lookup` (with the original prompt, or the optimized one if `fidelity_choice = "optimized"`) |
| `cache_lookup` | `cache_hit` | `True` | `finalize_audit` |
| | | `False` | `route_model` |
| `route_model` | `model_id` | a model was chosen | `generate_response` |
| | | `model_id` is empty (no eligible model left, or routing crashed) | `finalize_audit` (skips generation) |
| `generate_response` | `generation_error`, `failed_models` | no error | `cache_store` |
| | | error and `len(failed_models) <= routing.max_model_fallbacks` | `route_model` (choose another model) |
| | | error and no fallbacks left | `finalize_audit` |
| `cache_store` | | always | `finalize_audit` |
| `finalize_audit` | | always | `END` |

The router functions are in `gateway/routers.py`. Each one returns the branch label shown above, and `graph.py` maps the label to a node.

How `screen_risk` sets `risk_label`:
`risk_score >= risk.block_threshold` → `unsafe`, `risk_score >= risk.redirect_threshold` → `redirect`, otherwise `safe`.
With `risk.segment_scoring` and `risk.window_scoring`, `risk_score` is the highest of the whole-prompt score,
each sentence's score and each word window's score; the decision log records `whole_prompt_score` and, when a
sentence or window decided it, `flagged_segment` and `flagged_by` (`sentence` or `window`).

---

## 6. Fallbacks and failure handling

There are two kinds of fallback. **Planned branches** are part of the graph (the edges in §5).
**Crash handling** covers a node that raises an exception.

### Planned branches

| Situation | What happens |
|---|---|
| Optimized prompt changed the meaning | Retry once in `safe` mode (no context pruning / article dropping). If it still fails, send the **original** prompt. We give up the token savings rather than risk a wrong answer. |
| Risk classifier is unsure (score between the two thresholds) | `redirect`: the query goes to a human handoff, never to a model. |
| Model call fails (rate limit, timeout, provider down) | Add the model to `failed_models` and go back to `route_model`, which picks the next-cheapest model that qualifies (same tier first, then one tier up). With `max_model_fallbacks: 2`, a query gets 3 tries in total, then `final_status = "failed"` and the user gets the polite message in `audit.messages.failed`. |
| No eligible model left (all qualifying models failed, or none has a provider key) | `route_model` returns an empty `model_id` and logs `no_eligible_model`. The query skips `generate_response`, so a failed model is never retried, and goes straight to `finalize_audit`: `final_status = "failed"`, and the user gets the message in `audit.messages.failed`. |
| Cache hit | Skip routing and generation completely, at zero model cost. |

### Crash handling: fail closed for safety, fail open for savings

Every node is wrapped by the shared `safe_node` decorator (in `gateway/nodes/_base.py`). If the node raises
an exception, the decorator logs it to `errors` and `decision_log` and returns that node's **default
output** below, so a bug in one node never crashes the whole gateway.

| Node | If it crashes | Why |
|---|---|---|
| `classify_intent` | `intent = "unknown"` | Routing treats unknown intent as needing at least the Medium tier. |
| `screen_risk` | `risk_label = "redirect"` | **Fail closed.** We never let a prompt through because a safety check broke. |
| `handle_unsafe` | generic refusal message | |
| `optimize_prompt` | `optimized_prompt = original_prompt` | **Fail open.** We lose the savings but the answer is unaffected. |
| `verify_fidelity` | `fidelity_passed = False` → use the original prompt | If we can't confirm the meaning survived, we don't trust the compression. |
| `cache_lookup` | `cache_hit = False` | A cache problem only costs money. |
| `route_model` | Empty `model_id` → skips generation → `finalize_audit` marks the query `failed` | Never fall back to a model that already failed. |
| `generate_response` | `generation_error` set → model fallback branch | |
| `cache_store` | skip (logged) | |
| `finalize_audit` | minimal summary with `final_status` (and the failure message if `failed`) | |

---

## 7. Folder layout

```
gateway/
├── README.md              ← this file
├── requirements.txt       ← langgraph, pyyaml, pytest (+ optional extras)
├── config.yaml            ← thresholds, model list, prices, simulate flag; one section per owner
├── settings.py            ← loads config.yaml; settings.override(...) for tests
├── state.py               ← GatewayState (§4) + WRITES ownership table
├── tokens.py              ← shared token counter (estimate | spacy | hf:<repo>)
├── graph.py               ← the only file that imports LangGraph; also the CLI
├── routers.py             ← the conditional-edge functions from §5
├── nodes/
│   ├── __init__.py        ← NODES: name → function, in pipeline order
│   ├── _base.py           ← safe_node decorator, decision() log helper
│   ├── intent.py          ← classify_intent                      fine-tuned RoBERTa
│   ├── risk.py            ← screen_risk, handle_unsafe
│   ├── optimizer.py       ← optimize_prompt, verify_fidelity      REAL
│   ├── cache.py           ← cache_lookup, cache_store             semantic by default
│   ├── routing.py         ← route_model                           intent/risk-based selection + model fallback
│   ├── generate.py        ← generate_response                     live provider or explicit simulation
│   └── audit.py           ← finalize_audit                        REAL
└── tests/
    ├── test_contract.py   ← every node (and its crash fallback) only writes fields it owns
    ├── test_graph_paths.py← every branch in §5 runs end to end, including crash handling
    └── test_optimizer.py  ← technique and fidelity unit tests
```

When changing a node:

1. Keep the function name, the `@safe_node(...)` decorator and the returned field names.
2. Replace the body, and return exactly one `decision(...)` in `decision_log`.
3. Put any thresholds or model names in your section of `config.yaml`.
4. Load big models lazily (on first call, e.g. with `functools.lru_cache`), never at import time.
5. `pytest gateway/tests` must still pass. The contract tests will tell you if you wrote a field you don't own.

### Connecting to the UI

FastAPI serves the live dashboard and returns the final gateway state as JSON.

```
POST /gateway/run   {"text": "..."}
```

The live panel renders the audit log and stage outputs from that response. Semantic cache misses
include the best eligible similarity when one exists. The score is absent when there is no eligible
entry or the cache fails.

---

## 8. Team workflow

1. Approve this README. It's the contract.
2. Scaffold: `state.py`, `graph.py`, `routers.py`, `config.yaml`, all 10 stub nodes, and the contract tests.
3. Each owner works on a branch off `langraph_setup` named `node/<workstream>` (e.g. `node/optimizer`) and
   only edits their own `nodes/<file>.py`, their tests and their section of `config.yaml`.
4. A PR merges only when `pytest gateway/tests` passes, which includes the contract and path tests.
5. Run the full graph locally with `python -m gateway.graph "your prompt here"`, which prints the
   decision log, the prompt sent to the model and the response.
6. `python -m gateway.graph --diagram` regenerates the Mermaid diagram for slides and documentation.

---

## 9. Open questions (decide before scaffolding)

- [ ] **Owners:** fill in names for the _TBD_ rows in §3.
- [ ] **Cache position:** the cache currently runs *after* optimization (same order as the UI). The
      alternative is running it before, which skips optimization on a cache hit. Optimization is cheap,
      so keeping the UI order seems fine.
- [ ] **Browser-side optimizer:** right now `app.js` runs the optimizer live in the browser. Do we keep
      that as an instant preview and treat the backend as the source of truth, or move it entirely
      to the backend?
- [ ] **Starting thresholds** (in `config.yaml`, placeholders to tune on the datasets): `risk.block_threshold`
      0.80, `risk.redirect_threshold` 0.50, `optimizer.fidelity.min_similarity` 0.80 (lexical),
      `optimizer.fidelity.min_entity_recall` 1.0, `cache.min_similarity` 0.90 (Vanessa's value),
      `optimizer.max_attempts` 2, `routing.max_model_fallbacks` 2.
- [ ] **Python version:** `toxicity-detection-api` pins `scikit-learn==1.6.1`, which needs Python 3.12.
      The gateway itself runs on 3.12–3.14. Once the real risk node is wired in, everyone should use 3.12.
- [ ] **Known gap in the fidelity check:** it doesn't yet catch a dropped negation ("I did **not**
      authorize this"). The current techniques never remove "not"/"never" on their own, but a future
      technique could. A negation check is the next improvement for `verify_fidelity`.
