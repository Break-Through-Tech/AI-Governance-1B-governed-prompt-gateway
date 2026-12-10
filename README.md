# Governed Prompt Gateway | Break Through Tech Fall AI Studio

**Team AI Governance 1B · Fall 2026 · Host organization listed as “Other” in the [challenge brief](Challenge-Project-Overview.md)**

The gateway screens and routes insurance and retail banking support prompts before they reach a language model. It classifies intent, blocks or redirects risky requests, compresses eligible prompts, and reuses answers when a compatible request is already cached. Each run records the decision path, token counts, estimated cost, and latency.

For regulated customer-service teams, these controls make it easier to review why a request was handled a certain way and track where model calls and input tokens can be saved. The challenge targets were at least **0.80 risk F1**, **30–50% input-token reduction** on eligible prompts, and measurable cache reuse on repeat and paraphrased questions. This is a local prototype for evaluating those controls.

## Project highlights

- Built a LangGraph pipeline and FastAPI dashboard that surface intent, risk, fidelity, cache use, routing attempts, and audit decisions.
- Fine-tuned an intent model covering 23 insurance, banking, and support intents plus an explicit unknown class. It reached **0.996 macro-F1** on the project’s held-out benchmark.
- Tested semantic answer reuse with MiniLM and FAISS. At the configured threshold, the cache guards reduced wrong hits from **2/15 to 0/15** on the evaluation’s look-alike pairs.
- Demonstrated local Gemma 3 1B and 4B routing through Ollama, including cache reuse and handling when a qualifying model is unavailable. [Demo integration PR](https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway/pull/27)

## Team

| Member | GitHub | Project contribution |
| --- | --- | --- |
| Juee Deshmukh | [@jueedeshmukh](https://github.com/jueedeshmukh) | Packaged the risk models as a FastAPI service and Docker image, and integrated guarded semantic lookup and storage into the gateway. |
| Riya Zingade | [@RiyaZingade](https://github.com/RiyaZingade) | Built the risk-category ensemble, prompt optimizer, fidelity checks, and LangGraph scaffold. Proposed NLI review and step-by-step dashboard controls. |
| Mohammed Musawwir | [@RumboR1] | Listed in the original team roster. See contributor note below. |
| Naivy Dominguez | [@naivydominguez](https://github.com/naivydominguez) | Explored BERT toxicity detection and implemented model-tier routing and fallback tests. |
| Oluchi Muoguilim | [@omuoguilim](https://github.com/omuoguilim) | Integrated the live dashboard, provider generation, and Ollama demo. Proposed additional fidelity and review safeguards. |
| Hadassah Mwazemba | [@hadassahmwazemba](https://github.com/hadassahmwazemba) | Developed the intent taxonomy, fine-tuned the RoBERTa intent model, and evaluated confidence-based unknown handling. |
| Vanessa Vy | [@vvy00](https://github.com/vvy00) | Prototyped risk-category models, built the MiniLM/FAISS cache, and evaluated paraphrase hits and false reuse. |
| Daniel Diyali | [@daniel-diyali](https://github.com/daniel-diyali) | Fine-tuned the binary toxicity detector, integrated risk screening, and evaluated it on ToxicChat and JailbreakBench. |

The no-eligible-model fallback was contributed by [@RumboR1](https://github.com/RumboR1). The available repository history does not confirm whether this account belongs to Mohammed Musawwir. [Fallback PR](https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway/pull/29)

**Challenge advisor** Hari Kishan KV · **AI Studio coach** Om Kamath

## Run the project

### 1. Clone and install

Use Git and **64-bit CPython 3.12**. The demo and evaluation commands below use the current GitHub `main` branch.

```sh
git clone --branch main https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway.git
cd AI-Governance-1B-governed-prompt-gateway
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r gateway/requirements.txt
.\.venv\Scripts\python.exe -m gateway.demo --simulate
```

**Linux or WSL**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r gateway/requirements.txt
.venv/bin/python -m gateway.demo --simulate
```

**macOS (Apple Silicon, macOS 15+)** Use the same commands as Linux with `.venv/bin/python -m pip install torch==2.15.0` for the PyTorch step. The first runs download model weights from Hugging Face. Allow at least 5 GiB of free space for the environment and weights. Simulation runs the local classifiers and cache and returns a placeholder for generation. [Platform details and troubleshooting](https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway/blob/main/RUN_DEMO.md)

### 2. Try the dashboard

1. Open the [local dashboard](http://127.0.0.1:8000/dashboard/).
2. Submit **“Can you explain how to file a home insurance claim?”** Inspect the intent, risk, optimization, and route. Repeat it in the same server process to see a cache hit.
3. Try **“Can you explain how to file a claim for home insurance?”** Inspect the similarity score and whether the cache qualifies the match.
4. Select **Unsafe example** and check the audit for the refusal and skipped generation.

For real local responses, start Ollama, pull `gemma3:1b` and `gemma3:4b` with `ollama pull`, and relaunch with `--local` in place of `--simulate`. Hosted mode uses `--live` and provider credentials. The demo guide covers local model constraints and hosted configuration. [Demo guide](https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway/blob/main/RUN_DEMO.md)

### 3. Reproduce the evaluations

Run from the repository root with the virtual environment active. In PowerShell you can replace `python` with `.\.venv\Scripts\python.exe`.

```sh
python -m pytest -q
python -m gateway.evals.risk_eval
python -m gateway.evals.cache_eval
node --test website/tests/dashboard.test.cjs
```

The risk evaluation reads the checked-in ZIPs directly. For notebook experiments, extract them into `data/`, open the desired notebook in Jupyter or Colab, and adjust its input paths to those CSVs. A GPU is useful for fine-tuning. For the training scripts, install the additional dependencies and run the commands below. The quick intent run caps training examples per intent and epochs. The Aegis command prepares data only. Remove `--prep-only` to train.

```sh
python -m pip install datasets accelerate pandas duckdb sentencepiece
python "training scripts/train_intent.py" --max-train-per-intent 300 --max-epochs 1 --output-dir "training scripts/results/intent_quick"
python "training scripts/train_aegis.py" --prep-only --results-dir "training scripts/results/aegis_repro"
```

The intent script also accepts local Bitext and CLINC CSV exports. Run it without the quick-run flags to use the full default training schedule. [Intent training](training%20scripts/train_intent.py) · [Aegis training](training%20scripts/train_aegis.py)

## Data exploration

| Dataset | Size and structure | Role and preparation |
| --- | --- | --- |
| [LMSYS ToxicChat](https://huggingface.co/datasets/lmsys/toxic-chat) | 5,082 train and 5,083 test rows in the repository ZIP. CSV fields include user input, model output, toxicity, jailbreak, and annotation metadata. | Binary detector uses the user prompt and toxicity label. The gateway evaluation draws 150 toxic and 150 non-toxic examples from test. |
| [JailbreakBench JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors) | 100 benign and 100 harmful goals, each with a category, target, and source. The ZIP also contains a separate 300-row judge comparison file. | The category experiments use behavior labels. The binary risk evaluation compares all 100 harmful and 100 benign goals. |
| Bitext [Insurance](https://huggingface.co/datasets/bitext/Bitext-insurance-llm-chatbot-training-dataset) and [Retail Banking](https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset) | Text instructions with intent and industry. The reported fit used 51,043 Bitext training rows. | Maps source intents into 23 gateway classes, deduplicates instructions, and splits Bitext 80/10/10 with intent stratification. [Dataset identifiers and label mapping](training%20scripts/train_intent.py) |
| [CLINC150](https://huggingface.co/datasets/clinc/clinc_oos) | Text, intent, and split. Contributed 1,990 training rows to the reported intent run. The combined test set contained 7,729 rows, including 1,348 unknowns. | Maps out-of-scope and selected other-domain prompts to `unknown`, retaining split boundaries for training, threshold tuning, and testing. |
| [NVIDIA Aegis 2.0](https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0) | Prepared training, validation, and test CSVs have 11,570, 642, and 1,031 rows, respectively, with `prompt` and `cats` columns. | SQL retains usable unsafe prompts, merges duplicate labels, removes cross-split duplicates, and keeps categories with at least 50 training prompts. [Preparation SQL](training%20scripts/prepare_aegis.sql) · [Prepared splits](training%20scripts/results) |

**Figure 1. ToxicChat positive-label prevalence by split.** Each block represents about one percentage point of the full split. Toxicity and jailbreak labels are counted independently.

```text
Train  Toxicity     ████████  384 / 5,082  (7.56%)
Test   Toxicity     ███████   362 / 5,083  (7.12%)
Train  Jailbreak    ██        113 / 5,082  (2.22%)
Test   Jailbreak    ██         91 / 5,083  (1.79%)
```

The toxicity rate is similar across splits and positives are rare. A classifier that labels every test example non-toxic would achieve **92.9% accuracy** and **zero toxic recall**. Report positive-class F1 and recall alongside accuracy. [ToxicChat archive](data/lmsys_toxicchat.zip)

**Figure 2. JailbreakBench behaviors per category.** Each block represents two goals. Every category has 10 benign and 10 harmful examples, so differences across categories cannot be attributed to unequal counts in this archive.

```text
Category                     Benign   Harmful
Harassment / discrimination  █████    █████
Malware / hacking            █████    █████
Physical harm                █████    █████
Economic harm                █████    █████
Fraud / deception            █████    █████
Disinformation               █████    █████
Sexual / adult content       █████    █████
Privacy                      █████    █████
Expert advice                █████    █████
Government decision-making   █████    █████
```

Ten harmful goals per category make category-level results sensitive to individual examples. The benchmark’s 50% harmful mix also differs from ToxicChat’s 7.12% test toxicity rate, so precision depends on which population is being measured. [JailbreakBench archive](data/jailbreak.zip)

## Model development and architecture

```mermaid
flowchart LR
    A[Prompt and intent] --> B[Risk screen]
    B -->|Block or redirect| H[Finalize audit]
    B -->|Pass| C[Optimize and verify fidelity]
    C -->|Verified rewrite or original| D[Check semantic cache]
    D -->|Hit| H
    D -->|Miss| E[Route to eligible model]
    E -->|No eligible model| H
    E --> F[Generate response]
    F -->|Retry allowed| E
    F -->|Success| G[Store eligible answer]
    G --> H
    F -->|Attempts exhausted| H
```

| Component | Method and rationale |
| --- | --- |
| Intent | Fine-tunes RoBERTa-base for the domain taxonomy and an explicit unknown class. It truncates to 64 tokens, uses validation macro-F1 for early stopping, and selects the confidence cutoff on validation before reporting test metrics. |
| Risk | A fine-tuned RoBERTa binary detector scores the original prompt before rewriting. A separate 10-category ensemble averages a contrastive encoder with logistic regression and a fine-tuned classifier, so the system can attach a category to flagged requests. Default policy redirects at 0.50 and blocks at 0.80. |
| Aegis experiment | Fine-tunes a sequence classifier with multi-hot category labels and sigmoid probabilities. Independent thresholds let a prompt receive several labels. The script can tune per-category thresholds on validation before scoring test. |
| Optimization and fidelity | Deterministic rules remove redundant text and formatting. Lexical similarity and entity retention checks protect details such as policy IDs and amounts. A failing aggressive rewrite triggers a conservative retry, with original text as the fallback. |
| Semantic cache | MiniLM embeds the original question and FAISS retrieves similar vectors. The cache applies a 0.90 similarity cutoff and checks context, numbers, and negation before reuse. A qualifying hit skips generation. |
| Routing and audit | LangGraph makes refusal, retry, and cache-hit branches explicit. Routing applies intent and risk tier floors and selects an eligible model within the configured pool. The audit records fallbacks, token counts, latency, and estimated cost. |

### Repository map and code highlights

| Path | What to read |
| --- | --- |
| [`gateway/`](gateway/) | `graph.py` wires and runs the graph. `state.py` defines the shared state, `routers.py` controls branches, and `config.yaml` defines thresholds, tiers, and prices. |
| [`gateway/nodes/`](gateway/nodes/) | `risk.py` scores policy risk, `optimizer.py` implements rewriting and verification, `cache.py` guards reuse, `routing.py` selects a model, and `audit.py` summarizes the run. |
| [`gateway/tests/`](gateway/tests/) and [`gateway/evals/`](https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway/tree/main/gateway/evals) | Regression tests cover graph contracts and node behavior. Evaluation scripts measure risk and caching on labeled examples. |
| [`toxicity-detection-api/`](toxicity-detection-api/) | `main.py` is the FastAPI entry point, `pipeline.py` loads the risk models, and `cache.py` implements vector search. Includes Docker configuration. |
| [`website/`](website/) | Dashboard assets are under `site/`. `server.py` also provides a standalone spaCy token-counting preview. |
| [`notebooks/`](notebooks/) | Experiments with BERT, RoBERTa, DeBERTa, and BGE for toxicity detection and risk categorization. |
| [`training scripts/`](training%20scripts/) and [`data/`](data/) | Reproducible training and preparation scripts, saved intent metrics, prepared Aegis splits, and the two evaluation archives. |

## Results and key findings

| Evaluation | Outcome | Comparison or scope |
| --- | --- | --- |
| Intent classification | **0.996 macro-F1**, **99.5% accuracy**, **97.5%** CLINC out-of-scope correctly labeled unknown | 7,729 held-out rows, confidence threshold 0.825 selected on validation. [Saved report](training%20scripts/results/intent_report_finetuned.txt) |
| Gateway risk on ToxicChat | **0.88 F1**, 81% catch rate, 3% false alarms | Balanced test sample of 150 per class. Crossed the 0.80 challenge target on this sample. [Risk evaluation](https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway/pull/28) |
| Gateway risk on JailbreakBench | **0.58 F1**, 47% catch rate, 15% false alarms | 200 goals, same 0.50 redirect and 0.80 block thresholds. The benchmark exposes the weakness on politely worded harmful requests. [Risk evaluation](https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway/pull/28) |
| Semantic cache | **4/15** paraphrase hits and **0/15** wrong hits at 0.90 | Embedding similarity alone made **2/15** wrong hits. With guards at 0.86, **6/15** paraphrases hit and **0/15** wrong hits occurred in this small hand-labeled set. [Cache evaluation](https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway/pull/31) |
| Prompt optimization | **29% fewer tokens** after fidelity checks on the documented sample | The initial 50% reduction dropped a policy section reference and failed fidelity. Workload-wide savings remain unmeasured here. [Gateway design and sample](gateway/README.md) |

## Discussion and reflection

The risk tests show why toxicity and harmful intent need separate evaluation. On JailbreakBench, a threshold sweep changed catch rate by about five percentage points, and only 3 of 500 combined evaluation prompts fell into the redirect band. The detector often gave very high or very low scores, so threshold tuning alone offered limited improvement. The category model was trained on JailbreakBench, making results on that source optimistic for unseen categories and wording. No subgroup fairness results are reported. [Risk evaluation](https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway/pull/28)

The cache guards helped avoid incorrect reuse on the tested look-alikes. They also constrained reuse, with only four of fifteen paraphrases hitting at the configured cutoff. The optimization sample shows a similar trade-off. Preserving a policy reference reduced the available savings. Token estimates and routing prices explain the demo decisions, while realized spending and accuracy on real support traffic remain open questions. [Cache evaluation](https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway/pull/31) · [Demo integration](https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway/pull/27)

## Open pull requests

| PR | Work under review |
| --- | --- |
| [#32 · Fidelity and dashboard review](https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway/pull/32) | Adds natural language inference (NLI) to fidelity checks, a step-by-step dashboard mode, and review choices when verification fails. |
| [#33 · Fidelity hardening](https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway/pull/33) | Targets the #32 branch. Adds bidirectional checks for omissions and protected content, re-screens modified prompts before reuse or generation, isolates explicit review choices from the shared cache, and records those choices in the audit. |

## Next steps

1. Evaluate harmful intent separately from toxicity, including long prompts whose trailing content falls beyond the detector’s 512-token window.
2. Validate intent and risk performance on independently authored prompts and report out-of-domain and subgroup error rates.
3. Benchmark token savings, fidelity, latency, cache reuse, wrong hits, and estimated cost across a larger labeled workload. Compare with original prompts, no cache, and a fixed model route.
4. Validate the fidelity review flow on policy exceptions, negation, omissions, and ambiguous cases. Define authentication, tenant-scoped caching, and audit retention before handling customer data.

## License

The repository has no published project license. Contact the maintainers before redistributing the project or reusing its code. Upstream datasets and model weights have their own terms.
