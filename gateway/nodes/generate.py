"""Node 8: generate_response. Owner: TBD."""
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
import json
import os
import re
from time import sleep
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener, urlopen

from gateway import settings
from gateway.nodes._base import decision, safe_node
from gateway.tokens import estimate_tokens


PROVIDERS = {
    "Groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1/chat/completions"),
    "OpenRouter": ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/chat/completions"),
    "Google AI Studio": (
        "GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    ),
}


_GOOGLE_NATIVE_URL = "https://generativelanguage.googleapis.com/v1beta/models/"
_OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
_OLLAMA_STATUS_URL = "http://127.0.0.1:11434/api/status"
_OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"
_OLLAMA_LOCK = Lock()
_OLLAMA_SYSTEM = (
    "You are a professional insurance customer-service assistant. Answer directly and concisely, "
    "using general insurance information unless the user provided relevant policy text. "
    "Never invent prices, limits, terms, policy references, coverage decisions, insurer names, or URLs. "
    "State what is uncertain and explain that coverage depends on the policy and jurisdiction. "
    "Refer policy-specific decisions to a licensed agent or the insurer when needed. "
    "Do not ask for sensitive identifiers or medical records. Use plain language and short lists when helpful."
)
_MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}")
_GOOGLE_FINISH_REASONS = {
    "STOP", "MAX_TOKENS", "SAFETY", "RECITATION", "LANGUAGE", "BLOCKLIST",
    "PROHIBITED_CONTENT", "SPII", "MALFORMED_FUNCTION_CALL", "OTHER",
}
_GOOGLE_BLOCK_REASONS = {"SAFETY", "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT", "IMAGE_SAFETY"}


class CompletionError(RuntimeError):
    def __init__(self, message, metrics):
        super().__init__(message)
        self.metrics = metrics


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_local_open = build_opener(ProxyHandler({}), _NoRedirect()).open


# Audit entries are returned to dashboard clients. Only publish known codes,
# since a provider or intermediary can include request data in the error body.
_GROQ_ERROR_CODES = {
    "model_permission_blocked_org",
    "model_permission_blocked_project",
    "model_terms_required",
    "model_not_found",
    "model_decommissioned",
}


_GOOGLE_ERROR_STATUSES = {
    "INVALID_ARGUMENT", "FAILED_PRECONDITION", "UNAUTHENTICATED", "PERMISSION_DENIED",
    "NOT_FOUND", "RESOURCE_EXHAUSTED", "INTERNAL", "UNAVAILABLE", "DEADLINE_EXCEEDED",
    "model_not_found", "quota_exceeded", "rate_limit_exceeded", "service_unavailable",
}
_GOOGLE_RETRYABLE = {429, 500, 502, 503, 504}
_GOOGLE_MAX_RETRY_WAIT = 5


def _provider_error_code(provider, error):
    if provider not in {"Groq", "Google AI Studio"}:
        return None
    try:
        data = json.loads(error.read(8192))
    except (OSError, HTTPException, ValueError, RecursionError):
        return None
    details = data.get("error") if isinstance(data, dict) else None
    if not isinstance(details, dict):
        return None
    if provider == "Groq":
        code, allowed = details.get("code"), _GROQ_ERROR_CODES
    else:
        code, allowed = details.get("status") or details.get("code"), _GOOGLE_ERROR_STATUSES
    return code if isinstance(code, str) and code in allowed else None


def _retry_delay(error, backoff):
    retry_after = error.headers.get("Retry-After", "") if error.headers else ""
    try:
        if retry_after.isascii() and retry_after.isdecimal():
            seconds = int(retry_after)
        elif retry_after:
            retry_at = parsedate_to_datetime(retry_after)
            seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
        else:
            return backoff
    except (ValueError, TypeError, OverflowError):
        return backoff
    # A longer server cooldown belongs outside this synchronous request.
    return max(backoff, seconds) if seconds <= _GOOGLE_MAX_RETRY_WAIT else None


def _request_completion(provider, request):
    backoffs = (1, 2, None) if provider == "Google AI Studio" else (None,)
    for attempt, backoff in enumerate(backoffs, start=1):
        try:
            open_request = _local_open if provider == "Ollama" else urlopen
            with open_request(request, timeout=120 if provider == "Ollama" else 30) as reply:
                status = getattr(reply, "status", None)
                try:
                    return json.load(reply), attempt, status
                except (ValueError, RecursionError):
                    raise CompletionError(f"{provider} returned malformed JSON", {
                        "http_status": status, "provider_attempts": attempt,
                    }) from None
        except HTTPError as error:
            with error:
                code = _provider_error_code(provider, error)
                delay = None
                if backoff is not None and error.code in _GOOGLE_RETRYABLE and code != "quota_exceeded":
                    delay = _retry_delay(error, backoff)
                if delay is None:
                    detail = f" ({code})" if code else ""
                    retries = f" after {attempt} attempts" if attempt > 1 else ""
                    message = f"{provider} returned HTTP {error.code}{detail}{retries}"
                    if provider == "Ollama" and error.code == 404:
                        message = "Ollama returned HTTP 404; check that the configured model is installed"
                    raise CompletionError(message, {
                        "http_status": error.code, "provider_attempts": attempt,
                    }) from None
            sleep(delay)


def provider_model_id(model):
    override = model.get("unless_env")
    if override and os.getenv(override, "").strip():
        return None
    env_name = model.get("api_env")
    return (os.getenv(env_name, "").strip() if env_name else None) or model.get("api")


def provider_available(model):
    if model.get("provider") == "Ollama":
        return settings.generation_local() and bool(provider_model_id(model))
    provider = PROVIDERS.get(model.get("provider"))
    return bool(provider and os.getenv(provider[0], "").strip() and provider_model_id(model))


def _fields(payload, key):
    value = payload.get(key)
    return value if isinstance(value, dict) else {}


def _usage(metrics, payload, mapping):
    for source, target in mapping.items():
        value = payload.get(source)
        if type(value) is int and value >= 0:
            metrics[target] = value


def _native_answer(payload, metrics):
    feedback = _fields(payload, "promptFeedback")
    block = feedback.get("blockReason")
    if block:
        reason = block if isinstance(block, str) and block in _GOOGLE_BLOCK_REASONS else "UNKNOWN"
        metrics["block_reason"] = reason
        raise CompletionError(f"Google AI Studio blocked the prompt ({reason})", metrics)
    candidates = payload.get("candidates")
    candidate = candidates[0] if isinstance(candidates, list) and candidates else {}
    candidate = candidate if isinstance(candidate, dict) else {}
    finish = candidate.get("finishReason")
    reason = finish if isinstance(finish, str) and finish in _GOOGLE_FINISH_REASONS else "UNKNOWN"
    metrics["finish_reason"] = reason
    parts = _fields(candidate, "content").get("parts")
    parts = [part for part in parts if isinstance(part, dict)] if isinstance(parts, list) else []
    metrics["candidate_count"] = len(candidates) if isinstance(candidates, list) else 0
    metrics["thought_parts"] = sum(part.get("thought") is True for part in parts)
    texts = [part["text"] for part in parts if not part.get("thought") and isinstance(part.get("text"), str)]
    metrics["answer_parts"] = len(texts)
    response = "".join(texts)
    if finish is not None and reason not in {"STOP", "MAX_TOKENS"}:
        raise CompletionError(f"Google AI Studio withheld the answer ({reason})", metrics)
    if not response.strip():
        raise CompletionError(f"Google AI Studio returned no final answer ({reason})", metrics)
    return response


def _verify_ollama_local(metrics):
    try:
        with _local_open(Request(_OLLAMA_STATUS_URL), timeout=3) as reply:
            status = json.load(reply)
    except HTTPError as error:
        with error:
            raise CompletionError("Ollama cloud status is unavailable; update Ollama and start it "
                                  "with OLLAMA_NO_CLOUD=1", metrics) from None
    except (ValueError, RecursionError):
        raise CompletionError("Ollama returned an invalid cloud status", metrics) from None
    if not isinstance(status, dict) or _fields(status, "cloud").get("disabled") is not True:
        raise CompletionError("Ollama cloud features are enabled or unverified; start Ollama "
                              "with OLLAMA_NO_CLOUD=1", metrics)
    metrics["cloud_disabled"] = True


def ollama_model_tag(model):
    return model if ":" in model.rsplit("/", 1)[-1] else model + ":latest"


def ollama_inventory():
    """Read the installed local inventory without loading models or sending prompt text."""
    try:
        _verify_ollama_local({})
        with _local_open(Request(_OLLAMA_TAGS_URL), timeout=3) as reply:
            payload = json.load(reply)
        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return {"error": "Ollama returned an invalid model inventory"}
        installed = {}
        for model in models:
            if not isinstance(model, dict) or model.get("remote_host") or model.get("remote_model"):
                continue
            name = model.get("model") or model.get("name")
            digest = model.get("digest")
            if isinstance(name, str) and _MODEL_NAME.fullmatch(name):
                installed[ollama_model_tag(name)] = digest if isinstance(digest, str) and re.fullmatch(
                    r"(?:sha256:)?[a-f0-9]{64}", digest
                ) else None
        return {"models": installed}
    except CompletionError as exc:
        return {"error": str(exc)}
    except HTTPError as exc:
        with exc:
            return {"error": f"Ollama inventory returned HTTP {exc.code}"}
    except (URLError, TimeoutError, HTTPException, OSError, ValueError, RecursionError):
        return {"error": "Ollama connection failed or timed out while checking installed models"}


def _complete(model, prompt):
    provider = model["provider"]
    api_model = provider_model_id(model)
    if not api_model:
        raise CompletionError(f"{provider} model is not configured", {"provider": provider})
    local = provider == "Ollama"
    native = provider == "Google AI Studio" and api_model.removeprefix("models/").startswith("gemma-4-")
    metrics = {"provider": provider, "provider_model": api_model}
    headers = {"Content-Type": "application/json"}
    messages = [{"role": "user", "content": prompt}]
    if local:
        metrics["output_token_limit"] = 512 if model["tier"] == "Small" else 640
        url = _OLLAMA_URL
        body = {"model": api_model, "messages": [{"role": "system", "content": _OLLAMA_SYSTEM}, *messages],
                "stream": False, "keep_alive": 0,
                "options": {"num_predict": metrics["output_token_limit"], "num_ctx": 4096, "temperature": 0.2}}
    else:
        key_name, url = PROVIDERS[provider]
        headers["Authorization"] = f"Bearer {os.environ[key_name].strip()}"
        body = {"model": api_model, "messages": messages}
        if native:
            metrics["output_token_limit"] = 1024
            metrics["thinking_level"] = "minimal"
            url = _GOOGLE_NATIVE_URL + quote(api_model.removeprefix("models/"), safe="") + ":generateContent"
            headers["X-Goog-Api-Key"] = os.environ[key_name].strip()
            del headers["Authorization"]
            body = {
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": metrics["output_token_limit"],
                                     "thinkingConfig": {"thinkingLevel": metrics["thinking_level"]}},
            }
    request = Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    try:
        if local:
            with _OLLAMA_LOCK:
                _verify_ollama_local(metrics)
                payload, attempts, status = _request_completion(provider, request)
        else:
            payload, attempts, status = _request_completion(provider, request)
    except CompletionError as exc:
        exc.metrics = {**metrics, **exc.metrics}
        raise
    except (URLError, TimeoutError, HTTPException, OSError):
        message = ("Ollama connection failed or timed out; check the local server at 127.0.0.1:11434"
                   if local else f"{provider} connection failed or timed out")
        raise CompletionError(message, metrics) from None
    metrics["provider_attempts"] = attempts
    if status is not None:
        metrics["http_status"] = status
    if not isinstance(payload, dict):
        raise CompletionError(f"{provider} returned an unexpected response structure", metrics)
    served_model = payload.get("modelVersion" if native else "model")
    if isinstance(served_model, str) and _MODEL_NAME.fullmatch(served_model) and served_model != api_model:
        metrics["requested_model"] = api_model
        metrics["provider_model"] = served_model
    if native:
        _usage(metrics, _fields(payload, "usageMetadata"), {
            "promptTokenCount": "prompt_tokens", "candidatesTokenCount": "completion_tokens",
            "totalTokenCount": "total_tokens", "thoughtsTokenCount": "thinking_tokens",
        })
        response = _native_answer(payload, metrics)
    elif local:
        if payload.get("remote_host") or payload.get("remote_model"):
            raise CompletionError("Ollama reported a remote completion in local mode", metrics)
        if not isinstance(served_model, str) or ollama_model_tag(served_model) != ollama_model_tag(api_model):
            raise CompletionError("Ollama response did not identify the selected model", metrics)
        _usage(metrics, payload, {
            "prompt_eval_count": "prompt_tokens", "eval_count": "completion_tokens",
        })
        if "prompt_tokens" in metrics and "completion_tokens" in metrics:
            metrics["total_tokens"] = metrics["prompt_tokens"] + metrics["completion_tokens"]
        finish = payload.get("done_reason")
        metrics["finish_reason"] = finish if finish in ("stop", "length", "load") else "unknown"
        response = _fields(payload, "message").get("content") if payload.get("done") is True else None
    else:
        choices = payload.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else {}
        choice = choice if isinstance(choice, dict) else {}
        finish = choice.get("finish_reason")
        if finish is not None:
            metrics["finish_reason"] = finish if finish in ("stop", "length", "content_filter", "tool_calls") else "unknown"
        response = _fields(choice, "message").get("content") if finish != "content_filter" else None
        _usage(metrics, _fields(payload, "usage"), {
            name: name for name in ("prompt_tokens", "completion_tokens", "total_tokens")
        })
    if not isinstance(response, str) or not response.strip():
        reason = metrics.get("finish_reason")
        detail = f" ({reason})" if reason else ""
        raise CompletionError(f"{provider} returned no final answer{detail}", metrics)
    return response, metrics


def _fallback(state):
    model_id = state.get("model_id", "")
    return {"generation_error": "generation failed", "failed_models": [model_id] if model_id else []}


@safe_node("generate_response", fallback=_fallback)
def generate_response(state):
    model_id = state["model_id"]
    if not model_id:
        return {"generation_error": "no eligible model", "decision_log": [
            decision("error", "no eligible model with an available provider")
        ]}
    simulated = settings.generation_simulated()
    metrics = {"simulated": simulated}
    if simulated:
        if model_id in settings.get("generation")["simulate_fail_models"]:
            return {"generation_error": f"simulated failure for {model_id}", "failed_models": [model_id],
                    "decision_log": [decision("error", f"simulated provider failure for {model_id}",
                                              simulated=True)]}
        response = f"[Simulated response from {model_id}]"
    else:
        model = next(m for m in settings.generation_models() if m["id"] == model_id)
        try:
            response, provider_metrics = _complete(model, state["prompt_for_model"])
        except CompletionError as exc:
            error = f"RuntimeError: {exc}"
            return {**_fallback(state), "generation_error": str(exc),
                    "errors": [{"node": "generate_response", "error": error}],
                    "decision_log": [decision("error_fallback", str(exc), **metrics, **exc.metrics)]}
        metrics.update(provider_metrics)
    output_tokens = metrics.get("completion_tokens")
    if output_tokens is None:
        output_tokens = estimate_tokens(response)
    return {
        "response": response,
        "response_source": {
            "mode": "simulated" if simulated else "local" if settings.generation_local() else "hosted",
            "model": metrics.get("provider_model", model_id),
            "provider": metrics.get("provider"),
        },
        "output_tokens": output_tokens,
        "generation_error": None,
        "decision_log": [decision("ok", f"{'Simulated response' if simulated else 'Provider response'} from {model_id}",
                                  **metrics)],
    }
