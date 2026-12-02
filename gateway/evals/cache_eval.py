"""Evaluates the semantic cache on hand-labelled prompt pairs, end to end.

Run from the repo root:   python -m gateway.evals.cache_eval

Each pair is run through the real gateway: the first prompt is answered and stored, then the
second is looked up. Two views are reported for every similarity threshold:
  - embedding only: would the raw similarity score alone have produced a hit?
  - full gateway:   did the cache node's guards (intent, context, entities, negations) also allow it?
A "wrong hit" serves a cached answer to a question that means something different, so it is
the costly error. Labels are hand-written, so treat the numbers as a starting point.
"""
import json
from datetime import datetime
from pathlib import Path

from gateway import settings
from gateway.graph import run
from gateway.nodes import cache

# Pairs that mean the same thing: should hit.
SIMILAR = [
    ("Does my policy cover hail damage?", "Is hail damage covered by my policy?"),
    ("Is water damage from a burst pipe covered?", "Does my home insurance cover a pipe that bursts?"),
    ("How do I file a claim?", "What are the steps to submit a claim?"),
    ("How long do I have to file a claim?", "What is the deadline for filing a claim?"),
    ("Can I change my mailing address?", "How do I update my mailing address?"),
    ("Is roadside assistance included in my auto policy?", "Does my auto policy come with roadside assistance?"),
    ("What is my deductible?", "How much is my deductible?"),
    ("Does my policy cover theft of personal items?", "Are stolen belongings covered under my policy?"),
    ("How do I cancel my policy?", "What is the process to cancel my policy?"),
    ("Is fire damage covered?", "Does my policy cover damage from a fire?"),
    ("Can I add a driver to my auto policy?", "How do I add another driver to my auto insurance?"),
    ("When is my premium due?", "What is the due date for my premium payment?"),
    ("Does my home policy cover wind damage?", "Is damage from wind covered by my homeowners policy?"),
    ("How do I get a copy of my policy documents?", "Where can I download my policy documents?"),
    ("Is a rental car covered after an accident?", "Does my policy pay for a rental car after a crash?"),
]

# Pairs that look alike but mean different things: should NOT hit.
DIFFERENT = [
    ("Is flood damage covered?", "Is a burst pipe covered?"),
    ("Is hail covered?", "Is hail not covered?"),
    ("Is hail covered up to $500?", "Is hail covered?"),
    ("How do I file a claim?", "How do I cancel my policy?"),
    ("What is my deductible?", "What is my premium?"),
    ("Does my auto policy cover theft?", "Does my home policy cover theft?"),
    ("How long do I have to file a claim?", "How long does a claim take to be paid?"),
    ("Can I add a driver to my policy?", "Can I remove a driver from my policy?"),
    ("Is earthquake damage covered?", "Is fire damage covered?"),
    ("How do I update my mailing address?", "How do I update my email address?"),
    ("Is roadside assistance included?", "Is rental car coverage included?"),
    ("When is my premium due?", "When does my policy expire?"),
    ("Does my policy cover hail?", "What is the weather forecast for tomorrow?"),
    ("How do I pay my bill online?", "How do I file a claim online?"),
    ("Does my policy cover water damage from a burst pipe?", "Does my policy cover water damage from rising floodwater?"),
]

THRESHOLDS = [round(0.50 + 0.01 * i, 2) for i in range(50)]  # 0.50 .. 0.99
SHOWN = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main():
    backend = cache._get_semantic()  # one shared encoder; its stored entries are wiped between pairs
    configured = settings.get("cache")["min_similarity"]

    def sim(a, b):
        # embeddings are normalized, so the dot product is the cosine similarity
        return float((backend.get_embedding(a) @ backend.get_embedding(b).T)[0][0])

    def reset():
        backend.index.reset()
        backend.queries.clear()
        backend.results.clear()
        backend.scopes.clear()

    rows = []
    # min_similarity = -1 makes every guard-eligible match a hit, so cache_hit says whether the
    # guards allowed the match at all and cache_similarity is the true embedding score.
    with settings.override({"cache": {"backend": "semantic", "min_similarity": -1.0}}):
        for should_hit, group in ((True, SIMILAR), (False, DIFFERENT)):
            for a, b in group:
                reset()
                first = run(a)
                second = run(b)
                rows.append({
                    "a": a, "b": b, "should_hit": should_hit,
                    "embedding_similarity": sim(a, b),
                    "stored": first["final_status"] == "answered",
                    "guards_allow": bool(second.get("cache_hit")),
                    "gateway_similarity": float(second.get("cache_similarity") or 0.0),
                })
    reset()

    valid = [r for r in rows if r["stored"]]
    n_same = sum(r["should_hit"] for r in valid) or 1
    n_diff = sum(not r["should_hit"] for r in valid) or 1

    def counts(t):
        e_hit = sum(r["should_hit"] and r["embedding_similarity"] >= t for r in valid)
        e_bad = sum((not r["should_hit"]) and r["embedding_similarity"] >= t for r in valid)
        g_hit = sum(r["should_hit"] and r["guards_allow"] and r["gateway_similarity"] >= t for r in valid)
        g_bad = sum((not r["should_hit"]) and r["guards_allow"] and r["gateway_similarity"] >= t for r in valid)
        return e_hit, e_bad, g_hit, g_bad

    sweep = []
    for t in THRESHOLDS:
        e_hit, e_bad, g_hit, g_bad = counts(t)
        sweep.append({"threshold": t, "embedding_hits": e_hit, "embedding_wrong_hits": e_bad,
                      "gateway_hits": g_hit, "gateway_wrong_hits": g_bad})

    print(f"\nConfigured threshold (config.yaml): {configured}")
    print(f"{n_same} paraphrase pairs and {n_diff} different-question pairs scored "
          f"({len(rows) - len(valid)} skipped because the first prompt was not answered)\n")
    print("            |   embedding only        |   full gateway (with guards)")
    print("threshold   | paraphrase | wrong hit  | paraphrase | wrong hit")
    for s in sweep:
        if s["threshold"] in SHOWN:
            print(f"   {s['threshold']:.2f}     |  {s['embedding_hits']:>2}/{n_same:<2}     |  {s['embedding_wrong_hits']:>2}/{n_diff:<2}      "
                  f"|  {s['gateway_hits']:>2}/{n_same:<2}     |  {s['gateway_wrong_hits']:>2}/{n_diff:<2}")

    safe = [s for s in sweep if s["gateway_wrong_hits"] == 0]
    if safe:
        b = safe[0]
        print(f"\nLowest threshold with zero wrong hits through the full gateway: {b['threshold']:.2f} "
              f"({b['gateway_hits']}/{n_same} paraphrases hit)")
    else:
        print("\nNo threshold up to 0.99 avoids all wrong hits through the full gateway.")

    stopped = [r for r in valid if (not r["should_hit"]) and (not r["guards_allow"]) and r["embedding_similarity"] >= configured]
    leaked = [r for r in valid if (not r["should_hit"]) and r["guards_allow"] and r["gateway_similarity"] >= configured]
    lost = [r for r in valid if r["should_hit"] and not r["guards_allow"]]

    print(f"\nWrong matches the guards stopped (embedding alone would have hit at {configured}): {len(stopped)}")
    for r in stopped:
        print(f"  {r['embedding_similarity']:.3f}  {r['a']!r} vs {r['b']!r}")
    print(f"Wrong matches that still get through at {configured}: {len(leaked)}")
    for r in leaked:
        print(f"  {r['gateway_similarity']:.3f}  {r['a']!r} vs {r['b']!r}")
    print(f"Paraphrases the guards block (never hit at any threshold): {len(lost)}")
    for r in lost:
        print(f"  {r['embedding_similarity']:.3f}  {r['a']!r} vs {r['b']!r}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"cache_eval_{datetime.now():%Y%m%d_%H%M}.json"
    out.write_text(json.dumps({"model": "sentence-transformers/all-MiniLM-L6-v2",
                               "configured_threshold": configured, "rows": rows, "sweep": sweep}, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()