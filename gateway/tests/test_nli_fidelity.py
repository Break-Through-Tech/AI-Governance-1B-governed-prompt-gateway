"""The NLI entailment fidelity check (optimizer.nli_check)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gateway import settings
from gateway.graph import run
from gateway.nodes import optimizer
from gateway.nodes.optimizer import _line_pairs, check_fidelity, nli_check

MODEL = "cross-encoder/nli-deberta-v3-xsmall"
FAILING = "Can you help me study for this really really long test i have coming up/"


@pytest.fixture
def nli_on():
    with settings.override({"optimizer": {"fidelity": {"nli": {"enabled": True}}}}):
        yield


class FakeNLI:
    """Scores (premise, hypothesis): contradiction if exactly one side has "not", else entailment,
    except that a hypothesis longer than its premise is only "neutral" (the shorter side loses detail)."""
    def predict(self, pairs, apply_softmax=True):
        rows = []
        for premise, hypothesis in pairs:
            if ("not" in premise.split()) != ("not" in hypothesis.split()):
                rows.append([0.98, 0.01, 0.01])
            elif len(hypothesis) > len(premise):
                rows.append([0.01, 0.04, 0.95])
            else:
                rows.append([0.01, 0.98, 0.01])
        return np.array(rows)


@pytest.fixture
def fake_nli(nli_on, monkeypatch):
    monkeypatch.setattr(optimizer, "_nli_model", lambda name: (FakeNLI(), 0, 1))


def test_pairs_each_changed_line_with_its_source_line():
    original = "Answer only from the policy context.\nDo not give legal advice.\nIs my pipe leak covered?"
    optimized = "Answer only from the policy context.\nNo legal advice.\nIs pipe leak covered?"
    assert _line_pairs(original, optimized) == [
        ("Do not give legal advice.", "No legal advice."),
        ("Is my pipe leak covered?", "Is pipe leak covered?"),
    ]


def test_off_by_default_in_tests():
    assert check_fidelity(FAILING, FAILING)["nli_enabled"] is False


def test_contradiction_fails(fake_nli):
    r = nli_check("Do not give legal advice.", "Do give legal advice.")
    assert r["nli_ok"] is False
    assert any(flag["issue"] == "contradicts the original" for flag in r["nli_flags"])


def test_lost_detail_is_reported_but_allowed(fake_nli):
    with settings.override({"optimizer": {"fidelity": {"nli": {"require_no_loss": False}}}}):
        r = nli_check(FAILING, "Can you help me study for this long test i have coming up/")
    assert r["nli_ok"] is True
    assert [f["issue"] for f in r["nli_flags"]] == ["loses detail"]


def test_strict_mode_fails_lost_detail(fake_nli):
    with settings.override({"optimizer": {"fidelity": {"nli": {"require_no_loss": True}}}}):
        assert nli_check(FAILING, "Can you help me study for this long test i have coming up/")["nli_ok"] is False


def test_unchanged_prompt_needs_no_model(nli_on, monkeypatch):
    monkeypatch.setattr(optimizer, "_nli_model", lambda name: pytest.fail("model should not load"))
    r = nli_check("Is water damage covered?", "Is water damage covered?")
    assert r["nli_ok"] is True and r["nli_pairs_checked"] == 0


def test_missing_model_fails_the_check_and_says_why(nli_on, monkeypatch):
    def broken(name):
        raise OSError("not downloaded")
    monkeypatch.setattr(optimizer, "_nli_model", broken)
    r = nli_check(FAILING, "Can you help me study for this long test i have coming up/")
    assert r["nli_ok"] is False and r["nli_error"] == "NLI model unavailable: OSError"


class AlwaysContradicts:
    def predict(self, pairs, apply_softmax=True):
        return np.array([[0.98, 0.01, 0.01]] * len(pairs))


def test_nli_failure_fails_fidelity_in_the_graph(nli_on, monkeypatch):
    # A prompt the optimizer shortens; with a model that calls every change a contradiction,
    # fidelity fails on nli_ok and the run falls back to the original prompt.
    monkeypatch.setattr(optimizer, "_nli_model", lambda name: (AlwaysContradicts(), 0, 1))
    prompt = "Um, so basically I was just wondering, is water damage from a burst pipe covered?"
    r = run(prompt)
    assert r["fidelity_passed"] is False and r["fidelity_checks"]["nli_ok"] is False
    assert r["prompt_for_model"] == prompt
    assert "nli_ok" in [e for e in r["decision_log"] if e["node"] == "verify_fidelity"][-1]["reason"]


def _model_cached():
    cache = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    model = cache / ("models--" + MODEL.replace("/", "--"))
    return any((snapshot / "model.safetensors").is_file() for snapshot in (model / "snapshots").glob("*"))


# Real model, in its own Python process: on macOS, torch and faiss each bring an OpenMP runtime, and
# loading both in one test process after the cache tests have searched aborts Python. (The gateway
# server is unaffected; it runs both.)
_REAL_MODEL_CHECK = """
import json
from gateway import settings
from gateway.nodes.optimizer import nli_check
with settings.override({"optimizer": {"fidelity": {"nli": {"enabled": True}}}}):
    good = nli_check("Um, so I was wondering, is water damage from a burst pipe covered?",
                     "Is water damage from a burst pipe covered?")
    bad = nli_check("Do not give legal advice.\\nIs my claim not covered?", "Give legal advice.\\nIs my claim covered?")
    fire = nli_check("The policy covers only fire damage.", "The policy covers fire damage.")
print(json.dumps({"good": good["nli_ok"], "bad": bad["nli_ok"], "fire": fire["nli_ok"],
                  "fire_reverse": next(f["reverse_entailment"] for f in fire["nli_flags"] if f["issue"] == "loses detail"),
                  "contradiction": any(f["issue"] == "contradicts the original" for f in bad["nli_flags"]),
                  "pairs": bad["nli_pairs_checked"]}))
"""


@pytest.mark.skipif(not _model_cached(), reason=f"{MODEL} is not downloaded")
def test_real_model_catches_a_dropped_negation():
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run([sys.executable, "-c", _REAL_MODEL_CHECK], cwd=root, capture_output=True, text=True,
                          timeout=300, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    assert done.returncode == 0, done.stderr[-2000:]
    results = json.loads(done.stdout.strip().splitlines()[-1])
    assert results.pop("fire_reverse") < 0.5
    assert results == {"good": True, "bad": False, "fire": False, "contradiction": True, "pairs": 2}



@pytest.mark.parametrize("original, optimized", [
    ("Do not disclose personal details.", "Disclose personal details."),
    ("The carrier cannot cover flood damage.", "The carrier can cover flood damage."),
    ("The policy covers only fire damage.", "The policy covers fire damage."),
    ("The $500 deductible applies to $2000 claims.", "The $2000 deductible applies to $500 claims."),
    ("File within 60 days.", "File within 90 days."),
    ("Send the confidential report.", "Send the report."),
])
def test_protected_content_changes_fail_even_if_nli_reports_entailment(nli_on, monkeypatch, original, optimized):
    class AlwaysEntails:
        def predict(self, pairs, apply_softmax=True):
            return np.array([[0.01, 0.98, 0.01]] * len(pairs))

    monkeypatch.setattr(optimizer, "_nli_model", lambda name: (AlwaysEntails(), 0, 1))
    checks = check_fidelity(original, optimized)
    assert not checks["passed"] and not checks["structural_fidelity_ok"]


PRIVACY = (
    "Please summarize eligibility, deductibles, exclusions, reimbursement, deadlines, documentation, and coverage limits."
    "\n- never include personal details\nHow do I check my insurance claim status?"
)


def test_privacy_line_removed_at_zero_pairs_is_rejected_and_original_used(nli_on, monkeypatch):
    monkeypatch.setattr(optimizer, "_nli_model", lambda name: pytest.fail("no aligned pair to score"))
    with settings.override({"optimizer": {"max_attempts": 1}}):
        out = run(PRIVACY)
    assert out["prompt_for_model"] == PRIVACY
    assert "never include personal details" not in out["optimized_prompt"]
    checks = out["fidelity_checks"]
    assert checks["similarity_ok"] and not checks["passed"]
    assert checks["nli_pairs_checked"] == 0 and not checks["nli_ok"]
    assert checks["nli_flags"] == [
        {"original": "- never include personal details", "optimized": "", "issue": "omitted a sentence or instruction"}
    ]


def test_pair_limit_fails_instead_of_approving_unchecked_edits(nli_on, monkeypatch):
    monkeypatch.setattr(optimizer, "_nli_model", lambda name: pytest.fail("over-limit input reached the model"))
    with settings.override({"optimizer": {"fidelity": {"nli": {"max_pairs": 1}}}}):
        checks = nli_check("File claims quickly. Include clear photographs.", "File claims. Include photographs.")
    assert not checks["nli_ok"] and checks["nli_pairs_checked"] == 0
    assert "too many" in checks["nli_error"]
