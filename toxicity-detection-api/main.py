"""FastAPI service for real risk screening and end-to-end governed gateway."""
from functools import lru_cache
from pathlib import Path
from typing import Literal
import sys

from fastapi import Depends, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

app = FastAPI(title="Governed Prompt Gateway")


class Query(BaseModel):
    text: str = Field(min_length=1, max_length=16000)

    @field_validator("text")
    @classmethod
    def reject_blank(cls, value):
        if not value.strip():
            raise ValueError("Enter a prompt to screen.")
        return value


class GatewayQuery(Query):
    # If the fidelity check fails, stop for the user's choice instead of using the original prompt.
    review_fidelity: bool = False
    # The user's answer to that review.
    fidelity_choice: Literal["optimized", "original"] | None = None
    # Optimizer techniques the user picked (ids from GET /gateway/techniques). None uses the config preset.
    techniques: list[str] | None = Field(default=None, max_length=16)
    # Model id the user picked (manual mode, ids from GET /gateway/models). None routes automatically.
    model: str | None = Field(default=None, max_length=200)


@lru_cache(maxsize=1)
def get_pipeline():
    from pipeline import run_pipeline
    return run_pipeline


def pipeline_dependency():
    try:
        return get_pipeline()
    except Exception as error:
        raise HTTPException(status_code=503, detail="Screening unavailable. No result was issued.") from error


@app.get("/health")
def health():
    return {"status": "ready", "model_loaded": "pipeline" in sys.modules}


@app.post("/check")
def check(q: Query, run=Depends(pipeline_dependency)):
    try:
        outcome = run(q.text)
        if not isinstance(outcome, dict) or outcome.get("label") not in {"safe", "unsafe"}:
            raise ValueError("Invalid model response")
        return outcome
    except Exception as error:
        raise HTTPException(status_code=503, detail="Screening unavailable. No result was issued.") from error


@app.post("/gateway/run")
def run_gateway(q: GatewayQuery):
    try:
        from gateway.graph import run
        result = run(q.text, review_fidelity=q.review_fidelity, fidelity_choice=q.fidelity_choice,
                     techniques=q.techniques, model=q.model)
        # This is an in-memory demo. Do not persist raw prompts or audit data.
        result.pop("started_at", None)
        if result.get("risk_label") not in ("safe", "unsafe", "redirect"):
            raise RuntimeError("Gateway returned no valid risk decision")
        return result
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=503, detail="Gateway unavailable. No result was issued.") from error


@app.get("/gateway/techniques")
def list_techniques():
    """The optimizer techniques the user can pick from, in the order they run, and the config presets."""
    from gateway import settings
    from gateway.nodes.optimizer import TECHNIQUES
    presets = settings.get("optimizer")["techniques"]
    return {"techniques": [{"id": t["id"], "name": t["name"], "risk": t["risk"]} for t in TECHNIQUES],
            "default": list(presets["full"]), "safe": list(presets["safe"])}


@app.get("/gateway/models")
def list_models():
    """Models the user can pick in manual mode, for the current generation mode (local, hosted or simulated)."""
    from gateway import settings
    from gateway.nodes.routing import model_options
    mode = "local" if settings.generation_local() else "simulated" if settings.generation_simulated() else "hosted"
    return {"mode": mode, "models": model_options()}


@app.get("/gateway/settings")
def gateway_settings():
    """The thresholds and models each node runs with, for the dashboard's all-in-one view. No secrets."""
    from gateway import settings
    risk, opt, cache, routing = (settings.get(k) for k in ("risk", "optimizer", "cache", "routing"))
    intent = settings.get("intent")
    return {
        "intent": {"model": intent.get("finetuned_model"), "min_confidence": intent.get("min_confidence"),
                   "max_length": intent.get("finetuned_max_length")},
        "risk": {"backend": risk.get("backend"), "block_threshold": risk["block_threshold"],
                 "redirect_threshold": risk["redirect_threshold"], "segment_scoring": risk.get("segment_scoring", False),
                 "min_segment_words": risk.get("min_segment_words"), "max_segments": risk.get("max_segments"),
                 "window_scoring": risk.get("window_scoring", False), "window_words": risk.get("window_words"),
                 "detector_model": "jueedeshmukh/01_toxic_detection_daniel",
                 "category_model": "jueedeshmukh/toxic_prompt_classification_riya"},
        "optimizer": {"token_counter": opt.get("token_counter"), "max_attempts": opt.get("max_attempts"),
                      "presets": opt.get("techniques"), "fidelity": opt.get("fidelity")},
        "cache": {"backend": cache.get("backend"), "min_similarity": cache.get("min_similarity"),
                  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"},
        "routing": {"tier_order": routing.get("tier_order"), "risk_tier_rules": routing.get("risk_tier_rules"),
                    "unknown_intent_tier": routing.get("unknown_intent_tier"),
                    "max_model_fallbacks": routing.get("max_model_fallbacks"),
                    "generation_mode": "local" if settings.generation_local()
                    else "simulated" if settings.generation_simulated() else "hosted"},
    }


# ---------- step-by-step runs: the dashboard runs one page of the pipeline per Next click ----------
class StepStart(Query):
    review_fidelity: bool = True
    run_all: bool = False          # run every remaining page (stops only for a fidelity review)
    techniques: list[str] | None = Field(default=None, max_length=16)   # None uses the config preset
    model: str | None = Field(default=None, max_length=200)             # None routes automatically


class StepNext(BaseModel):
    run_all: bool = False


class FidelityChoice(StepNext):
    choice: Literal["optimized", "original"]


def _step_reply(step: dict) -> dict:
    # In-memory demo: do not persist raw prompts or audit data.
    step["state"].pop("started_at", None)
    return step


def _step_call(action):
    try:
        return _step_reply(action())
    except LookupError as error:
        raise HTTPException(status_code=404, detail="This run has finished or expired. Run the gateway again.") from error
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=503, detail="Gateway unavailable. No result was issued.") from error


@app.post("/gateway/steps")
def start_steps(q: StepStart):
    from gateway.graph import start_steps as start
    return _step_call(lambda: start(q.text, review_fidelity=q.review_fidelity, to_end=q.run_all,
                                    techniques=q.techniques, model=q.model))


@app.post("/gateway/steps/{run_id}/next")
def next_step(run_id: str, body: StepNext | None = None):
    from gateway.graph import next_step as step
    return _step_call(lambda: step(run_id, to_end=bool(body and body.run_all)))


@app.delete("/gateway/steps/{run_id}", status_code=204)
def discard_steps(run_id: str):
    from gateway.graph import discard_steps as discard
    discard(run_id)          # an unknown or finished run is already gone: nothing to do


@app.post("/gateway/steps/{run_id}/fidelity")
def choose_fidelity(run_id: str, body: FidelityChoice):
    from gateway.graph import choose_fidelity as choose
    return _step_call(lambda: choose(run_id, body.choice, to_end=body.run_all))


site = ROOT / "website" / "site"
if site.is_dir():
    app.mount("/dashboard", StaticFiles(directory=site, html=True), name="dashboard")
