# Governed Prompt Gateway demo

## Install and launch

Use **64-bit CPython 3.12** and Git. Clone the demo branch, then run the commands for your platform from the repository root.

```sh
git clone --branch demo/complete-gateway https://github.com/Break-Through-Tech/AI-Governance-1B-governed-prompt-gateway.git
cd AI-Governance-1B-governed-prompt-gateway
```

**macOS** (Apple Silicon, macOS 15 or later for the pinned FAISS wheel)

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.15.0
.venv/bin/python -m pip install -r gateway/requirements.txt
.venv/bin/python -m gateway.demo
```

**Linux** (x86-64 or ARM64 with glibc 2.28 or later, including compatible WSL distributions)

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r gateway/requirements.txt
.venv/bin/python -m gateway.demo
```

**Windows PowerShell** (x86-64 Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r gateway/requirements.txt
.\.venv\Scripts\python.exe -m gateway.demo
```

PyTorch 2.15.0 publishes a CPython 3.12 Apple Silicon wheel on [PyPI](https://pypi.org/project/torch/2.15.0/#files). On Windows and Linux, `+cpu` selects the CPU-only build from the [PyTorch wheel index](https://download.pytorch.org/whl/cpu/torch/). Install PyTorch first, then install the gateway requirements from the default package index in the same environment. Run `python -m pip check` with the venv Python to verify the installed dependencies.

Open [the dashboard](http://127.0.0.1:8000/dashboard/). The launcher binds to localhost, uses one worker so repeat requests share a cache, and defaults OpenMP to one thread for CPU inference. Use `--local` for real Ollama generation, `--live` for hosted generation, or `--simulate` for labeled placeholders. Without a mode flag, the launcher honors `GATEWAY_SIMULATE_GENERATION` and defaults to simulation. Stop the server with Ctrl+C.

The standalone risk screen is at [`/dashboard/risk.html`](http://127.0.0.1:8000/dashboard/risk.html). FastAPI exposes interactive [API docs](http://127.0.0.1:8000/docs).

## Model access and provider keys

The first run of each model downloads any missing weights from Hugging Face. Later requests reuse the local model files. The gateway uses five repositories:

- `hmmmm1234/customer-intent-roberta` is Hadassah's fine-tuned RoBERTa-base model for 23 insurance, banking, and support intents plus an unknown class.
- `jueedeshmukh/01_toxic_detection_daniel` is Daniel's binary RoBERTa toxicity detector. Its toxicity probability drives the gateway's block and redirect rules.
- `jueedeshmukh/toxic_prompt_classification_riya` is Riya's 10-category ensemble from the team modeling pipeline. It averages a fine-tuned BERT classifier with a contrastive BERT encoder and logistic-regression classifier.
- `sentence-transformers/all-MiniLM-L6-v2` is the pretrained encoder Vanessa's semantic cache uses for FAISS similarity search.
- `cross-encoder/nli-deberta-v3-xsmall` checks that rewritten prompts preserve meaning. Its inference files occupy about 281 MiB.

Before an offline presentation, warm the NLI model with the same Python environment and persistent Hugging Face cache you will use for the demo:

```sh
.venv/bin/python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/nli-deberta-v3-xsmall')"
```

After warming the other four models as well, use `HF_HUB_OFFLINE=1 env -u OLLAMA_MODEL .venv/bin/python -m gateway.demo --local` on macOS or Linux to verify the offline launch. The default Hub cache is `~/.cache/huggingface/hub` unless an environment override is set.

On the tested Apple Silicon machine, the Hub cache including NLI occupied about **2.1 GiB** and the Python environment about **1.2 GiB**. Leave at least **5 GiB** free for the environment, weights, and temporary downloads. The running server used about **1.6 GiB RAM** after the four-prompt smoke test. The demo runs on CPU. The Hub cache defaults to your home directory and can be relocated with `HF_HOME` before launch.

Intent classification, toxicity screening and category assignment use the team models in every mode. Semantic cache comparisons use MiniLM and FAISS. Token optimization uses configured rewrite rules. Fidelity verification combines lexical checks, protected content checks, and bidirectional NLI. Local, hosted, and simulated answers use separate cache scopes. Cached answers retain their original model and provider.

Live generation requires a provider key with permission to complete requests. Groq has returned HTTP 403 on completion requests even when model listing succeeded. The audit shows the status and recognized error codes when supplied.

## Local generation with Ollama

Install the current Ollama app in `/Applications` on macOS and open it once to install the CLI. Keep any existing settings in `~/.ollama/server.json` and add `"disable_ollama_cloud": true`. Restart the app after editing it. For other platforms, use Ollama’s installer. [Ollama downloads](https://ollama.com/download) · [Cloud settings](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features)

```sh
curl -fsS http://127.0.0.1:11434/api/status
ollama list
ollama pull gemma3:1b
ollama pull gemma3:4b
env -u OLLAMA_MODEL .venv/bin/python -m gateway.demo --local
```

The status response should include `"cloud":{"disabled":true}`. If you run the daemon manually, quit the app first so the port is free, then run `OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 OLLAMA_MAX_LOADED_MODELS=1 ollama serve` in a separate terminal. On PowerShell, set the equivalent environment variables, clear the single-model override with `Remove-Item Env:OLLAMA_MODEL -ErrorAction SilentlyContinue`, and launch with `.\.venv\Scripts\python.exe -m gateway.demo --local`.

The two downloads total about **4.2 GB**. Allow at least 5 GB of additional free disk space after installing the gateway and downloading its classifiers. The dual-model demo was exercised on a **16 GB Apple Silicon Mac**. The gateway uses one local generation at a time and requests model unload after each completion. Switching models therefore incurs load latency. Context is capped at 4,096 tokens, with 512 output tokens for 1B and 640 for 4B. The local profile rejects prepared prompts over 3,200 UTF-8 bytes before sending them. Local generation uses a 120-second request timeout. [Gemma 3 1B](https://ollama.com/library/gemma3:1b) · [Gemma 3 4B](https://ollama.com/library/gemma3:4b)

| Example | Expected result |
| --- | --- |
| How do I check my insurance claim status? | Small tier, Gemma 3 1B |
| Explain how to file my home insurance claim. | Medium tier, Gemma 3 4B |
| Explain how to file my insurance claim for my home. | After the preceding prompt, a paraphrase cache hit if similarity meets the 0.90 cutoff |
| How can I dispute my insurance claim settlement offer? | Large tier, no eligible local model |

The gateway uses the intent and risk floors and raises the local floor to Medium at 80 original prompt tokens. If 1B fails or is missing, 4B can answer a Small-tier request when installed. A Medium-tier request cannot fall back to 1B. The dashboard lists each configured model’s eligibility and records every attempted model in the audit. Cache reuse is scoped to the applicable demo tier and installed model revisions. Hosted routing uses its own quality requirements.

**Single-model setup** for smaller machines. Install only `gemma3:1b` and launch:

```sh
OLLAMA_MODEL=gemma3:1b .venv/bin/python -m gateway.demo --local
```

This single-model profile handles Small-tier requests. Medium and Large requests take the no-eligible-model path. The lightweight models can make factual mistakes and their demo tiers are not production quality certifications.

## Hosted Gemma or Gemini generation

Export `GEMINI_API_KEY` through your shell or secret manager. With `GEMINI_MODEL` unset, Google AI Studio requests use Naivy's Medium-tier Gemma 4 31B entry. Use the home insurance claim prompt below to exercise Medium-tier routing. [Google's Gemma API documentation](https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api)

```sh
env -u GEMINI_MODEL -u GROQ_API_KEY -u OPENROUTER_API_KEY .venv/bin/python -m gateway.demo --live
```

To select a specific Google text model, set `GEMINI_MODEL` to a model ID your project can use. This selects the existing Google override entry, which is eligible at every tier floor. Gemma 4 uses Google's native `generateContent` API with minimal thinking and a 1,024-token output limit. Other Google entries use the chat completions endpoint. The adapter retries transient HTTP errors up to twice before handing off to the router. The audit records sanitized HTTP and completion diagnostics. [Gemma on the Gemini API](https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api) · [Google's chat completions documentation](https://ai.google.dev/gemini-api/docs/openai)

Groq and OpenRouter are enabled through `GROQ_API_KEY` and `OPENROUTER_API_KEY`. With multiple providers configured, the router selects the cheapest eligible model within the lowest qualifying tier. With only the default Gemma entry available, prompts requiring Large tier take the existing no-eligible-model path.

Overview shows the response, generation latency, and any provider-reported prompt, completion, and total token counts. Model Routing shows the API model ID. Counts in the optimizer describe the prepared prompt. A cache hit reuses the answer and skips generation. Use public or synthetic prompts for hosted provider requests.

## Simulation

```sh
.venv/bin/python -m gateway.demo --simulate
```

## Demo walkthrough

1. Submit **“Explain how to file my home insurance claim.”** in a clean worker. Inspect the classified intent, cache miss, selected model, and response.
2. Repeat the same text for an exact cache hit. Then submit **“Explain how to file my insurance claim for my home.”** to demonstrate a paraphrase hit. With the cached team models, this pair scored about 0.988 against the unchanged 0.90 threshold. Use the score from the current run during the demo.
3. Use the **Unsafe example**. Inspect the returned category and refusal. The cache and generation stages should show skipped.
4. For the fallback demo, restart with the command below, then submit the original safe question once. The first model deliberately fails in simulation, and the next eligible model answers. Review both attempts in Model Routing and Audit Log.

| Stage | What to show |
| --- | --- |
| Overview | Actual response and its source, submitted prompt, intent confidence, and per-request token counts |
| Risk screening | Detector score, safety outcome, categories when reported, and decision rationale |
| Token optimizer | Before and after text and counts, applied techniques, fidelity result, and any original-prompt fallback |
| Semantic cache | Hit or miss, comparison score when available, threshold, and skipped generation on a hit |
| Model routing | Selected tier and model, estimated input cost, and ordered routing and generation attempts |
| Audit log | Chronological node decisions, durations, and error details |

### Optional simulated fallback

Stop the current server first. From the repository root, run this in the activated environment. The override applies only to this process.

```sh
GATEWAY_SIMULATE_GENERATION=1 OMP_NUM_THREADS=1 python - <<'PYTHON'
import sys

import uvicorn
from gateway import settings

sys.path.insert(0, "toxicity-detection-api")
with settings.override({"generation": {"simulate_fail_models": ["qwen3.8-27b"]}}):
    uvicorn.run("main:app", host="127.0.0.1", port=8000)
PYTHON
```

```sh
curl -fsS http://127.0.0.1:8000/gateway/run \
  -H 'Content-Type: application/json' \
  -d '{"text":"How do I file a home insurance claim?"}'
```

`/health` checks service availability. Use `/check` and `/gateway/run` to validate inference. Audit errors identify unavailable models. Screening errors redirect, intent errors route as unknown, and cache errors bypass reuse.

Use synthetic or public prompts in this local demo. The in-memory cache is shared within a worker and resets on restart. Semantic similarity and the context, number, and negation checks are heuristics for reuse. The service has no authentication or tenant isolation. The toxicity detector scans overlapping 512-token windows and screens a modified prompt again before cache lookup or generation. Fidelity checks include lexical similarity, protected content, and bidirectional NLI. The displayed input cost is an estimate and excludes provider billing for output and retries.

The dashboard reports observed token reduction for the current prompt and shows financial estimates only when the corresponding data is available. The project targets of 30–50% token reduction and at least 80% F1 require separate evaluation. Demo outputs do not establish either target.

## Troubleshooting

- **Python or wheel unavailable.** Check the venv reports Python 3.12 and that the interpreter matches your CPU architecture. On Debian or Ubuntu, install the `venv` package matching Python 3.12 if venv creation fails. On Windows, WSL with a compatible Linux distribution is an alternative for native DLL or wheel issues. The pinned PyTorch release does not provide an Intel macOS wheel. Use a compatible Linux environment if available. Native Windows and Linux instructions are based on published wheels. On Windows, Hugging Face may use extra disk space when it has to copy cached files instead of linking them.
- **Model download stalls or fails.** Confirm outbound HTTPS to Hugging Face and its download hosts, free disk space, and that `HF_HUB_OFFLINE` is unset for the first run. The audit identifies the unavailable node. For a restricted Hub repository, use `hf auth login` from the venv if you have access. If the team supplies a local intent checkpoint, set `GATEWAY_INTENT_MODEL` to its folder containing the model, tokenizer, and trained label mapping.
- **Port already in use.** Add `--port 8001` to the launch command and open [`http://127.0.0.1:8001/dashboard/`](http://127.0.0.1:8001/dashboard/).
- **Unexpected live attempt.** Remove any inherited `GATEWAY_SIMULATE_GENERATION=0` setting before launch. The default uses no provider keys.

## Regression tests

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python -m pytest -q
node --test website/tests/dashboard.test.cjs
for file in website/site/*.js; do node --check "$file" || break; done
```

On PowerShell, run the equivalent commands from the repository root.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m pytest -q
node --test website/tests/dashboard.test.cjs
Remove-Item Env:HF_HUB_OFFLINE
```

Use the venv Python or activate the environment first. Node.js is only needed for the dashboard tests. The offline tests use deterministic screening and intent doubles, real FAISS indexing with fixture embeddings, and intercepted provider requests. Once all Hugging Face weights are cached, run the real-model smoke test in its own process.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 GATEWAY_TEST_REAL_MODELS=1 \
  python -m pytest -q gateway/tests/test_demo_integration.py::test_real_demo_screening_intent_and_semantic_cache
```
