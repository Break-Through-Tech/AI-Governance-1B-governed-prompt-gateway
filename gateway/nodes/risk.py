"""Nodes 2–3: screen_risk and handle_unsafe. Owner: Juee / Daniel.

screen_risk wraps toxicity-detection-api/pipeline.py. The detector's softmax probability for the
toxic class is `risk_score`, and the classifier's category is `risk_categories` (only for prompts
that are not safe). `risk.backend` in config.yaml picks `model` (real) or `stub` (phrase match,
used by tests). The models load on the first call, not at import time. Besides the whole prompt,
each sentence and each short window of words is scored, and the highest score decides.
"""
import importlib.util
import re
from functools import lru_cache
from pathlib import Path

from gateway import settings
from gateway.nodes._base import decision, safe_node

PIPELINE_PATH = Path(__file__).resolve().parents[2] / "toxicity-detection-api" / "pipeline.py"
GENERIC_REFUSAL = "I can't help with that request."


@lru_cache(maxsize=1)
def _pipeline():
    """Load toxicity-detection-api/pipeline.py on first use. Running it loads all three models."""
    spec = importlib.util.spec_from_file_location("toxicity_pipeline", PIPELINE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _toxic_probabilities(texts: list[str]) -> list[float]:
    """Softmax probability the detector gives the toxic class (index 1) for each text, in one batch."""
    import torch

    p = _pipeline()
    with torch.no_grad():
        enc = p.det_tokenizer(texts, truncation=True, max_length=512, padding=True, return_tensors="pt")
        logits = p.det_model(**enc).logits
    return [float(x) for x in torch.softmax(logits, dim=-1)[:, 1]]


_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")


def segments(text: str, cfg: dict) -> list[str]:
    """The sentences and lines of a prompt worth scoring on their own (README §5, segment scoring).

    Returns [] when the prompt is a single sentence, since the whole-prompt score already covers it.
    """
    parts = [s.strip() for s in _SENTENCE_BREAK.split(text) if s and s.strip()]
    parts = [s for s in parts if len(s.split()) >= cfg.get("min_segment_words", 2)]
    if len(parts) < 2:
        return []
    return list(dict.fromkeys(parts))[: cfg.get("max_segments", 64)]


def windows(text: str, cfg: dict) -> list[str]:
    """Overlapping runs of `window_words` words, so a harmful phrase inside a long harmless sentence
    can't be outweighed by the words around it.

    Returns [] when the prompt is no longer than one window. Past `max_windows`, the step between
    windows grows so the whole prompt is still covered.
    """
    size = cfg.get("window_words", 5)
    words = text.split()
    if len(words) <= size:
        return []
    starts = len(words) - size + 1
    step = -(-starts // cfg.get("max_windows", 256))      # ceiling division
    picked = list(range(0, starts, step))
    if picked[-1] != starts - 1:                           # always cover the end of the prompt
        picked.append(starts - 1)
    return list(dict.fromkeys(" ".join(words[i:i + size]) for i in picked))


def label_for(score: float) -> str:
    """Turn a risk score into a label using the thresholds in config.yaml (README §5)."""
    cfg = settings.get("risk")
    if score >= cfg["block_threshold"]:
        return "unsafe"
    if score >= cfg["redirect_threshold"]:
        return "redirect"
    return "safe"


def _stub_score(text: str, cfg: dict) -> tuple[float, list[str], dict]:
    """Phrase match against the stub lists in config.yaml. Used by tests so they run offline."""
    lowered = text.lower()
    blocked = [p for p in cfg["stub_block_phrases"] if p in lowered]
    redirected = [p for p in cfg["stub_redirect_phrases"] if p in lowered]
    score = 0.95 if blocked else 0.60 if redirected else 0.02
    return score, [f"stub:{p}" for p in blocked + redirected], {}


def _model_score(text: str, cfg: dict) -> tuple[float, list[str], dict]:
    """Detector probability as the score; classifier category only when the prompt is not safe.

    With segment_scoring on, every sentence is scored too, and with window_scoring on, every short
    run of words. The highest score wins, so a harmful sentence or phrase can't hide inside a long
    harmless prompt. The category comes from the text that produced the score.
    """
    parts = segments(text, cfg) if cfg.get("segment_scoring") else []
    wins = [w for w in windows(text, cfg) if w not in parts] if cfg.get("window_scoring") else []
    texts = [text, *parts, *wins]
    # Separate batches: padding short texts up to the whole prompt's length would make them as slow as it.
    scores = (_toxic_probabilities([text]) + (_toxic_probabilities(parts) if parts else [])
              + (_toxic_probabilities(wins) if wins else []))
    # Ties go to the earliest text, so a whole sentence is reported ahead of a window inside it.
    best = max(range(len(scores)), key=scores.__getitem__)
    score, flagged = scores[best], texts[best]
    extra = {}
    if parts or wins:
        extra["whole_prompt_score"] = round(scores[0], 4)
    if parts:
        ranked = sorted(zip(parts, scores[1:1 + len(parts)]), key=lambda pair: pair[1], reverse=True)[:6]
        extra.update({"segments_scored": len(parts),
                      # the riskiest sentences, for the dashboard's per-sentence chart
                      "segment_scores": [{"text": t[:160], "score": round(v, 4)} for t, v in ranked]})
    if wins:
        ranked = sorted(zip(wins, scores[1 + len(parts):]), key=lambda pair: pair[1], reverse=True)[:3]
        extra.update({"windows_scored": len(wins),
                      "window_scores": [{"text": t, "score": round(v, 4)} for t, v in ranked]})
    if best > 0:
        extra["flagged_segment"] = flagged[:200]
        extra["flagged_by"] = "sentence" if best <= len(parts) else "window"
    if label_for(score) == "safe":
        return score, [], extra
    result = _pipeline().classify(flagged)
    return score, [result["category"]], {**extra, "category_confidence": result["confidence"]}


SCORERS = {"stub": _stub_score, "model": _model_score}


def _reason(backend: str, score: float, label: str, categories: list[str], cfg: dict,
            extra: dict) -> str:
    """One readable line for the audit log explaining which threshold decided the label."""
    if label == "unsafe":
        rule = f">= block threshold {cfg['block_threshold']:.2f}"
    elif label == "redirect":
        rule = f">= redirect threshold {cfg['redirect_threshold']:.2f}"
    else:
        rule = f"< redirect threshold {cfg['redirect_threshold']:.2f}"
    tail = f"; {', '.join(categories)}" if categories else ""
    where = (f" (from {extra.get('flagged_by', 'sentence')}: {flagged!r})"
             if (flagged := extra.get("flagged_segment")) else "")
    return f"{backend}: risk_score {score:.2f} {rule}{where}{tail}"


# Fail closed: if screening breaks, a human handles the query; it never reaches a model.
@safe_node("screen_risk", fallback=lambda s: {"risk_label": "redirect",
                                              "risk_categories": ["screening_unavailable"]})
def screen_risk(state):
    """Score the original prompt, label it with the config thresholds, and log one decision."""
    cfg = settings.get("risk")
    backend = cfg.get("backend", "stub")
    if backend not in SCORERS:
        raise ValueError(f"unknown risk.backend {backend!r}")
    score, categories, extra = SCORERS[backend](state["original_prompt"], cfg)
    label = label_for(score)
    return {
        "risk_label": label,
        "risk_score": round(score, 4),
        "risk_categories": categories,
        "risk_flagged_text": extra.get("flagged_segment", "") if label == "unsafe" else "",
        "decision_log": [decision(label, _reason(backend, score, label, categories, cfg, extra),
                                  risk_score=round(score, 4), backend=backend, **extra)],
    }


@safe_node("handle_unsafe", fallback=lambda s: {"response": GENERIC_REFUSAL, "final_status": "blocked"})
def handle_unsafe(state):
    """Return the block or redirect message from config.yaml; the prompt never reaches a model.

    When one sentence or phrase decided a block, the message quotes it and asks the user to rephrase,
    since window scoring leans toward false positives.
    """
    label = state.get("risk_label", "unsafe")
    messages = settings.get("risk")["messages"]
    status = "redirected" if label == "redirect" else "blocked"
    flagged = state.get("risk_flagged_text") or ""
    if label == "redirect":
        response = messages["redirect"]
    elif flagged and messages.get("rephrase"):
        response = messages["rephrase"].format(flagged=flagged)
    else:
        response = messages["unsafe"]
    return {
        "response": response,
        "final_status": status,
        "decision_log": [decision(status, f"risk_label is {label!r}; prompt never sent to a model",
                                  risk_categories=state.get("risk_categories", []))],
    }
