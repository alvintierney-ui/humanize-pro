"""Humanization engine for HumanizePro.

Works with (almost) every AI provider:

    OpenAI-compatible (one code path):
        openai, openrouter, groq, deepseek, mistral, together, xai,
        ollama (local), lmstudio (local), custom (any base URL)
    Native paths:
        anthropic, google (Gemini)

Pipeline (silently, per request):
    Subtle    -> 1 pass  (core rewrite)
    Balanced  -> 2 passes (core rewrite + line-edit)
    Aggressive-> 3 passes (core rewrite + line edit + voice pass)

Long texts are split on paragraph boundaries into ~6000-char chunks so the
model keeps quality on essays/stories of any size.

If no API key is configured the engine falls back to a local rule-based
cleanup pass and clearly labels the result.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import requests

from prompt import BANNED_PHRASES, PASS2_PROMPT, PASS3_PROMPT, core_prompt

APP_DIR = Path(__file__).resolve().parent
SETTINGS_FILE = APP_DIR / "settings.json"

CHUNK_SIZE = 6000
TIMEOUT = 180
MAX_OUTPUT_TOKENS = 8000
# How many candidates one call may burn through. Every attempt costs a request
# against the provider's allowance, so a dead moment must not spend 15 of them.
MAX_MODELS_PER_CALL = 4

# Counts real model requests so a run can report what it cost.
_STATS = {"requests": 0}

# --------------------------------------------------------------- registry
# kind: "openai" = OpenAI chat/completions schema, "anthropic", "google"
# base: default base URL (OpenAI-compatible ones get /chat/completions
# appended unless the user supplies a full endpoint in settings).

PROVIDERS = {
    "openai": {
        "kind": "openai",
        "base": "https://api.openai.com/v1",
        "env": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
        "needs_key": True,
        "label": "OpenAI",
    },
    "anthropic": {
        "kind": "anthropic",
        "base": "https://api.anthropic.com",
        "env": "ANTHROPIC_API_KEY",
        "default_model": "claude-3-5-haiku-latest",
        "needs_key": True,
        "label": "Anthropic",
    },
    "google": {
        "kind": "google",
        "base": "https://generativelanguage.googleapis.com/v1beta",
        "env": "GOOGLE_API_KEY",
        "default_model": "gemini-2.0-flash",
        "needs_key": True,
        "label": "Google Gemini",
    },
    "openrouter": {
        "kind": "openai",
        "base": "https://openrouter.ai/api/v1",
        "env": "OPENROUTER_API_KEY",
        "default_model": "openai/gpt-4o-mini",
        "needs_key": True,
        "label": "OpenRouter",
    },
    "groq": {
        "kind": "openai",
        "base": "https://api.groq.com/openai/v1",
        "env": "GROQ_API_KEY",
        "default_model": "llama-3.3-70b-versatile",
        "needs_key": True,
        "label": "Groq",
    },
    "deepseek": {
        "kind": "openai",
        "base": "https://api.deepseek.com/v1",
        "env": "DEEPSEEK_API_KEY",
        "default_model": "deepseek-chat",
        "needs_key": True,
        "label": "DeepSeek",
    },
    "mistral": {
        "kind": "openai",
        "base": "https://api.mistral.ai/v1",
        "env": "MISTRAL_API_KEY",
        "default_model": "mistral-small-latest",
        "needs_key": True,
        "label": "Mistral",
    },
    "together": {
        "kind": "openai",
        "base": "https://api.together.xyz/v1",
        "env": "TOGETHER_API_KEY",
        "default_model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "needs_key": True,
        "label": "Together AI",
    },
    "xai": {
        "kind": "openai",
        "base": "https://api.x.ai/v1",
        "env": "XAI_API_KEY",
        "default_model": "grok-3-mini",
        "needs_key": True,
        "label": "xAI (Grok)",
    },
    "perplexity": {
        "kind": "openai",
        "base": "https://api.perplexity.ai",
        "env": "PERPLEXITY_API_KEY",
        "default_model": "sonar",
        "needs_key": True,
        "label": "Perplexity",
    },
    "fireworks": {
        "kind": "openai",
        "base": "https://api.fireworks.ai/inference/v1",
        "env": "FIREWORKS_API_KEY",
        "default_model": "accounts/fireworks/models/llama-v3p3-70b-instruct",
        "needs_key": True,
        "label": "Fireworks AI",
    },
    "cerebras": {
        "kind": "openai",
        "base": "https://api.cerebras.ai/v1",
        "env": "CEREBRAS_API_KEY",
        "default_model": "llama-3.3-70b",
        "needs_key": True,
        "label": "Cerebras",
    },
    "huggingface": {
        "kind": "openai",
        "base": "https://router.huggingface.co/v1",
        "env": "HF_TOKEN",
        "default_model": "meta-llama/Llama-3.3-70B-Instruct",
        "needs_key": True,
        "label": "HuggingFace",
    },
    "azure": {
        "kind": "azure",
        "base": "",  # required: your resource endpoint
        "env": "AZURE_OPENAI_API_KEY",
        "default_model": "",  # required: your deployment name
        "needs_key": True,
        "label": "Azure OpenAI",
    },
    "ollama": {
        "kind": "openai",
        "base": "http://localhost:11434/v1",
        "env": "",
        "default_model": "llama3.1",
        "needs_key": False,
        "label": "Ollama (local)",
    },
    "lmstudio": {
        "kind": "openai",
        "base": "http://localhost:1234/v1",
        "env": "",
        "default_model": "local-model",
        "needs_key": False,
        "label": "LM Studio (local)",
    },
    "custom": {
        "kind": "openai",
        "base": "",
        "env": "",
        "default_model": "",
        "needs_key": False,
        "label": "Custom (OpenAI-compatible)",
    },
}


class EngineError(Exception):
    """Friendly, user-facing engine error.

    The two flags tell the retry layer what to do with the failure:

        retryable   -- transient (rate limit, provider overload, network).
                       Try the same model again after a short wait.
        model_fault -- this particular model cannot serve us (gone, empty
                       answer, truncated, leaked reasoning). Try another one.

    Neither flag set means the problem is on our side (bad key, no credit)
    and swapping models will not help, so the error is reported as-is.
    """

    def __init__(self, message: str, *, retryable: bool = False,
                 model_fault: bool = False, rate_limited: bool = False):
        super().__init__(message)
        self.retryable = retryable
        self.model_fault = model_fault
        # Rate limits last minutes, not milliseconds. Sleeping on one just
        # burns the clock (and the quota), so a limited model is skipped
        # immediately in favour of the next candidate.
        self.rate_limited = rate_limited


# OpenRouter: free writing models worth trying first, fastest/most reliable
# first. This is only a head start -- _free_pool() discovers the live pool and
# anything listed here that has since vanished is simply skipped.
PREFERRED_FREE_MODELS = [
    "apodex/apodex-1.1-mini:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    "inclusionai/ling-3.0-flash-sante:free",
    "dots-studio/dots-3-note-preview:free",
    "poolside/laguna-s-2.1:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "cohere/north-mini-code:free",
]

# Kept under the old name: the fallback list the free-model chain is built
# from. Free models on OpenRouter share an upstream quota pool, so any of
# them can start refusing requests at any moment.
FREE_MODEL_FALLBACKS = PREFERRED_FREE_MODELS


# ---------------------------------------------------------------- settings

def load_settings() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_settings(provider: str, model: str, api_key: str, base_url: str,
                  ui: dict | None = None) -> None:
    current = load_settings()
    keys = dict(current.get("keys", {}))
    # Model and base URL are remembered per provider: switching providers used
    # to leave the previous provider's values in place, so the app would ask
    # OpenAI for an OpenRouter model id and fail with a confusing 404.
    bases = dict(current.get("bases", {}))
    models = dict(current.get("models", {}))
    if api_key:  # empty = keep existing key for that provider
        keys[provider] = api_key
    models[provider] = model or ""
    if base_url.strip():
        bases[provider] = base_url.strip()
    else:
        bases.pop(provider, None)
    data = {
        "provider": provider,
        "model": model or "",
        "base_url": base_url or "",  # legacy: mirrors the current provider
        "keys": keys,
        "bases": bases,
        "models": models,
        # legacy field kept so older settings.json files still resolve
        "api_key": current.get("api_key", ""),
        # UI/engine defaults: keep existing unless explicitly replaced
        "ui": ui if ui is not None else current.get("ui", {}),
    }
    SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def resolve_provider() -> tuple[str, str, str | None, str]:
    """Return (provider, model, api_key, base_url)."""
    s = load_settings()
    provider = s.get("provider", "openrouter")
    if provider not in PROVIDERS:
        provider = "openai"
    meta = PROVIDERS[provider]

    model = s.get("model") or meta["default_model"]

    key = s.get("keys", {}).get(provider)
    if not key and meta["env"]:
        key = os.environ.get(meta["env"])
    if not key and provider == s.get("provider") and s.get("api_key"):
        key = s["api_key"]  # legacy single-key settings.json

    base = meta["base"]
    # A per-provider stored Base URL wins -- that covers azure, custom and the
    # local servers, and lets anyone deliberately override a default. The
    # legacy single base_url field is still honored for those same providers.
    stored = (s.get("bases", {}).get(provider) or "").strip()
    if not stored and provider in ("custom", "ollama", "lmstudio", "azure"):
        stored = (s.get("base_url") or "").strip()
    if stored:
        base = stored.rstrip("/")

    if provider == "custom" and not base:
        raise EngineError(
            "Custom provider selected but no Base URL is set. "
            "Open Settings and enter your endpoint "
            "(e.g. http://localhost:8080/v1)."
        )

    return provider, model, (key or None), base


# ---------------------------------------------------------------- LLM call

# OpenRouter's free tier allows 50 model requests per day, and every pass is a
# request. It is easy to spend all 50 in an afternoon of editing, so the engine
# keeps track of what is left instead of grinding through the model list
# re-discovering that the account is out of allowance.
_QUOTA: dict = {}


def _record_quota(resp) -> None:
    """Keep the provider's rate-limit headers so we can show them and act on
    them without another doomed request."""
    try:
        headers = resp.headers
        limit = headers.get("X-RateLimit-Limit")
        left = headers.get("X-RateLimit-Remaining")
        reset = headers.get("X-RateLimit-Reset")
        if left is not None:
            _QUOTA["remaining"] = int(left)
        if limit is not None:
            _QUOTA["limit"] = int(limit)
        if reset:
            _QUOTA["reset"] = int(reset) / 1000.0
    except (AttributeError, TypeError, ValueError):
        pass


def quota_state() -> dict:
    """Latest known quota: {limit, remaining, reset}. Empty if never seen."""
    return dict(_QUOTA)


def quota_blocked() -> bool:
    return _quota_blocked()


def quota_message() -> str:
    return _quota_message()


def _is_daily_free_limit(body: str) -> bool:
    """True for OpenRouter's account-wide free-tier daily limit, which no
    amount of model-hopping will get around."""
    low = (body or "").lower()
    return "free-models-per-day" in low or "free_tier_daily" in low


def _quota_blocked() -> bool:
    """We already know the daily allowance is spent and it has not reset."""
    if _QUOTA.get("remaining"):
        return False
    reset = _QUOTA.get("reset")
    return _QUOTA.get("remaining") == 0 and (not reset or time.time() < reset)


def _quota_message() -> str:
    limit = _QUOTA.get("limit") or 50
    reset = _QUOTA.get("reset")
    when = ""
    if reset and reset > time.time():
        hours = (reset - time.time()) / 3600
        when = (f" Resets at {time.strftime('%H:%M', time.localtime(reset))}"
                f" (in {hours:.1f} h).")
    return (f"OpenRouter's free-model daily limit is used up ({limit} "
            f"requests/day on a free key).{when} Add 10 credits for 1000 "
            "free requests per day, or pick another provider in Settings.")


def _classify_http(status: int, body: str) -> tuple[bool, bool]:
    """Decide how an HTTP failure should be handled: (retryable, model_fault)."""
    low = (body or "").lower()
    if status == 429:
        if _is_daily_free_limit(body):
            # account-wide: trying other free models is guaranteed to fail
            return False, False
        return True, True  # this model/provider is busy: try another
    if status in (500, 502, 503, 504, 522, 524, 529):
        return True, True  # provider flaked or is overloaded
    if status == 401:
        return False, False  # bad API key: another model will not help
    if status == 402:
        return False, False  # out of credit
    if status in (403, 404):
        return False, True  # model gone / not available to this account
    if status == 400:
        if "reasoning is mandatory" in low:
            return True, False  # retry without the reasoning flag
        return False, True  # usually an unusable model id
    return False, False


def _raise_http(label: str, status: int, body: str) -> None:
    """Raise a friendly EngineError carrying the retry classification."""
    retryable, model_fault = _classify_http(status, body)
    raise EngineError(_friendly_http_error(label, status, body),
                      retryable=retryable, model_fault=model_fault,
                      rate_limited=(status == 429))


def _post_json(url: str, headers: dict, payload: dict, label: str,
               hint: str = ""):
    """POST and turn transport failures into retryable EngineErrors."""
    try:
        resp = requests.post(url, headers=headers, json=payload,
                             timeout=TIMEOUT)
        _record_quota(resp)
        return resp
    except requests.RequestException as exc:
        raise EngineError(
            f"Could not reach {label} ({exc.__class__.__name__})\n{url}"
            + (f"\n{hint}" if hint else ""),
            retryable=True,
        ) from exc


# A model that starts thinking out loud in `content` is not usable as a
# rewriting engine -- the thinking would end up in the user's document.
_REASONING_LEAK_MARKERS = (
    "here's a thinking process", "here is a thinking process",
    "thinking process:", "**analyze", "analyze user input",
    "analyze the request:", "let me think step by step",
)


def _reasoning_tokens(usage: dict) -> int:
    details = usage.get("completion_tokens_details") or {}
    try:
        return int(details.get("reasoning_tokens") or 0)
    except (TypeError, ValueError):
        return 0


def _extract_completion(data: object, label: str, model: str) -> str:
    """Pull the rewritten text out of a chat completion, or explain why there
    is none. Both the OpenAI-compatible paths and Azure share this shape."""
    if not isinstance(data, dict) or not data.get("choices"):
        err = data.get("error") if isinstance(data, dict) else None
        if isinstance(err, dict):
            detail = err.get("message") or json.dumps(err)[:160]
        else:
            detail = str(err or json.dumps(data)[:160])
        raise EngineError(
            f"{label} could not answer with {model}: {detail}",
            retryable=True, model_fault=True)

    choice = data["choices"][0] or {}
    message = choice.get("message") or {}
    text = (message.get("content") or "").strip()
    finish = choice.get("finish_reason")
    usage = data.get("usage") or {}
    think = _reasoning_tokens(usage)

    if not text:
        # Reasoning tokens count against max_tokens. When a model spends the
        # whole budget thinking, the answer comes back empty with
        # finish_reason "length".
        raise EngineError(
            f"{model} returned no text"
            + (f" ({think} tokens went to hidden reasoning)" if think else "")
            + " -- trying another model.",
            retryable=True, model_fault=True)

    if finish == "length":
        raise EngineError(
            f"{model} ran out of room and the rewrite was cut off mid-way"
            + (f" after {think} reasoning tokens" if think else "")
            + " -- trying another model.",
            retryable=True, model_fault=True)

    low = text.lower()
    if any(marker in low for marker in _REASONING_LEAK_MARKERS):
        raise EngineError(
            f"{model} wrote out its internal reasoning instead of the "
            "rewrite -- trying another model.",
            retryable=True, model_fault=True)
    return text


def _friendly_http_error(provider: str, status: int, body: str) -> str:
    if status in (401, 403):
        return (f"{provider} rejected the API key ({status}). "
                "Check it in Settings.")
    if status == 404:
        return (f"{provider} says model not found (404). "
                "Check the model name in Settings "
                "(or leave it blank for the default).")
    if status == 429:
        if _is_daily_free_limit(body):
            return _quota_message()
        return (f"{provider} says this model is rate limited right now "
                "(429). Trying another one.")
    detail = ""
    try:
        data = json.loads(body)
        err = data.get("error")
        detail = err.get("message", "") if isinstance(err, dict) else str(err)
    except Exception:
        detail = body[:200]
    return f"{provider} error {status}: {detail or 'unknown error'}"


def _call_openai(base: str, model: str, key: str | None, system: str,
                 user: str, temperature: float,
                 label: str = "the provider", reasoning_off: bool = False,
                 hint: str = "") -> str:
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": MAX_OUTPUT_TOKENS,  # generous cap; prevents runaway billing
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if reasoning_off:
        # Rewriting is not a reasoning task. Left on, thinking tokens eat the
        # output budget (empty answers), leak into the text, and turn a two
        # second job into a two minute one. OpenRouter accepts this flag on
        # every model except the few where reasoning is mandatory.
        payload["reasoning"] = {"enabled": False}

    resp = _post_json(url, headers, payload, label, hint)
    if (reasoning_off and resp.status_code == 400
            and "reasoning is mandatory" in resp.text.lower()):
        payload.pop("reasoning", None)
        resp = _post_json(url, headers, payload, label, hint)
    if resp.status_code >= 400:
        _raise_http(label, resp.status_code, resp.text)
    try:
        data = resp.json()
    except ValueError as exc:
        raise EngineError(f"{label} sent something that was not JSON: "
                          f"{resp.text[:160]}",
                          retryable=True, model_fault=True) from exc
    return _extract_completion(data, label, model)


def _call_anthropic(base: str, model: str, key: str, system: str,
                    user: str, temperature: float) -> str:
    headers = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": model,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "temperature": temperature,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }
    resp = _post_json(f"{base}/v1/messages", headers, payload, "Anthropic")
    if resp.status_code >= 400:
        _raise_http("Anthropic", resp.status_code, resp.text)
    try:
        data = resp.json()
    except ValueError as exc:
        raise EngineError(f"Anthropic sent something that was not JSON: "
                          f"{resp.text[:160]}",
                          retryable=True, model_fault=True) from exc
    text = "".join(b.get("text", "") for b in data.get("content", []))
    if not text.strip():
        raise EngineError("Anthropic returned no text -- trying again.",
                          retryable=True, model_fault=True)
    return text


def _call_google(base: str, model: str, key: str, system: str,
                 user: str, temperature: float) -> str:
    url = f"{base}/models/{model}:generateContent?key={key}"
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": 8192,
        },
    }
    resp = _post_json(url, {}, payload, "Google")
    if resp.status_code >= 400:
        _raise_http("Google", resp.status_code, resp.text)
    data = resp.json()
    try:
        return "".join(p.get("text", "")
                       for p in data["candidates"][0]["content"]["parts"])
    except Exception as exc:
        # often a safety-block or empty candidate
        raise EngineError(f"Google returned no usable text: "
                          f"{json.dumps(data)[:200]}",
                          retryable=True, model_fault=True) from exc


def _call_azure(model: str, key: str, base: str, system: str,
                user: str, temperature: float) -> str:
    """Azure OpenAI: base = resource endpoint, model = deployment name."""
    if not base or not base.startswith("http"):
        raise EngineError(
            "Azure needs your resource endpoint as Base URL, e.g. "
            "https://YOUR-RESOURCE.openai.azure.com -- set it in Settings."
        )
    url = (f"{base.rstrip('/')}/openai/deployments/{model}/chat/completions"
           "?api-version=2024-06-01")
    headers = {"api-key": key, "Content-Type": "application/json"}
    payload = {
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    resp = _post_json(url, headers, payload, "Azure",
                      "Azure needs the resource endpoint as Base URL.")
    if resp.status_code >= 400:
        _raise_http("Azure", resp.status_code, resp.text)
    try:
        data = resp.json()
    except ValueError as exc:
        raise EngineError(f"Azure sent something that was not JSON: "
                          f"{resp.text[:160]}",
                          retryable=True, model_fault=True) from exc
    return _extract_completion(data, "Azure", model)


def _call_llm(provider: str, model: str, key: str | None, base: str,
              system: str, user: str, temperature: float) -> str:
    _STATS["requests"] += 1
    meta = PROVIDERS[provider]
    label = meta["label"]
    kind = meta["kind"]
    hint = "Is the local server running?" if provider in ("ollama",
                                                         "lmstudio") else ""
    if kind == "anthropic":
        text = _call_anthropic(base, model, key, system, user, temperature)
    elif kind == "google":
        text = _call_google(base, model, key, system, user, temperature)
    elif kind == "azure":
        text = _call_azure(model, key or "", base, system, user, temperature)
    else:
        text = _call_openai(base, model, key, system, user, temperature,
                            label=label,
                            # only OpenRouter exposes the unified reasoning
                            # switch; other providers would reject the field
                            reasoning_off=(provider == "openrouter"),
                            hint=hint)

    text = _sanitize(text)
    if not text:
        raise EngineError("The model returned an empty response.",
                          retryable=True, model_fault=True)
    return text


def _sanitize(text: str) -> str:
    """Strip wrapper noise a chatty model may have added around the rewrite."""
    text = (text or "").strip()
    # a leaked <think>...</think> preamble
    text = re.sub(r"^\s*<think(?:ing)?>.*?</think(?:ing)?>\s*", "", text,
                  flags=re.DOTALL | re.IGNORECASE)
    # a fence wrapped around the whole answer
    if text.startswith("```") and text.endswith("```"):
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline + 1:-3]
    return text.strip()


# ------------------------------------------------- retries + free failover

# Free-tier models on OpenRouter share a public upstream quota pool, so any
# of them can start refusing requests at any moment. We keep a small cache of
# the live free-model list so the failover chain repairs itself as models come
# and go, instead of pointing at ids that quietly stopped existing.
FREE_POOL_CACHE = APP_DIR / "free_models_cache.json"
FREE_POOL_TTL = 6 * 3600

# Never route a rewrite through one of these.
_FREE_POOL_SKIP = ("content-safety", "guard", "embed", "whisper",
                   "moderation", "rerank")


def _is_rate_limit(err: Exception) -> bool:
    """Retryable/failover-worthy: rate limits and empty free-model responses."""
    if getattr(err, "retryable", False) or getattr(err, "model_fault", False):
        return True
    s = str(err)
    return "429" in s or "empty response" in s.lower()


def _read_free_pool_cache() -> list[str] | None:
    try:
        data = json.loads(FREE_POOL_CACHE.read_text(encoding="utf-8"))
        if time.time() - float(data["ts"]) > FREE_POOL_TTL:
            return None
        models = [m for m in data.get("models", []) if isinstance(m, str)]
        return models or None
    except Exception:
        return None


def _free_pool(key: str | None) -> list[str]:
    """The provider's live free-model list, cached for a few hours.

    Falls back to the curated list whenever discovery fails, so a network
    blip can never leave us with nothing to try.
    """
    cached = _read_free_pool_cache()
    if cached:
        return cached
    try:
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        resp = requests.get("https://openrouter.ai/api/v1/models",
                            headers=headers, timeout=30)
        if resp.status_code >= 400:
            return list(PREFERRED_FREE_MODELS)
        ranked = []
        for m in resp.json().get("data", []):
            mid = (m or {}).get("id") or ""
            if not mid.endswith(":free"):
                continue
            if any(skip in mid.lower() for skip in _FREE_POOL_SKIP):
                continue
            # models that must think before answering burn the output budget,
            # so keep them as a last resort
            mandatory = 1 if ((m.get("reasoning") or {})
                              .get("mandatory")) else 0
            ranked.append((mandatory, mid))
        ranked.sort(key=lambda item: (item[0], item[1]))
        pool = [mid for _, mid in ranked]
        if pool:
            try:
                FREE_POOL_CACHE.write_text(
                    json.dumps({"ts": time.time(), "models": pool}),
                    encoding="utf-8")
            except OSError:
                pass
            return pool
    except Exception:
        pass
    return list(PREFERRED_FREE_MODELS)


def _model_chain(provider: str, model: str) -> list[str]:
    """Which models to try for this request, best first.

    Only free OpenRouter models (or an empty/"auto" model) get a fallback
    chain. If the user deliberately configured a paid model we use exactly
    that one -- silently downgrading them to a free model would be rude.
    """
    if provider != "openrouter":
        return [model]
    auto = (not model) or model.strip().lower() in ("auto", "free")
    if not auto and not model.endswith(":free"):
        return [model]
    chain: list[str] = []
    if not auto:
        chain.append(model)
    pool = _free_pool(load_settings().get("keys", {}).get("openrouter"))
    for mid in list(PREFERRED_FREE_MODELS) + list(pool):
        if mid not in chain:
            chain.append(mid)
    return chain


def _call_with_retries(provider: str, model: str, key: str | None, base: str,
                       system: str, user: str, temperature: float,
                       attempts: int = 3, delay: float = 2.0) -> str:
    last: EngineError | None = None
    for attempt in range(attempts):
        try:
            return _call_llm(provider, model, key, base, system, user,
                             temperature)
        except EngineError as exc:
            # never sleep on a rate limit: hand straight over to the next model
            if (exc.rate_limited or not exc.retryable
                    or attempt == attempts - 1):
                raise
            last = exc
            time.sleep(delay)
            delay *= 2
    raise last  # pragma: no cover


def _call_llm_resilient(provider: str, model: str, key: str | None,
                        base: str, system: str, user: str,
                        temperature: float, chain: list[str] | None = None,
                        state: dict | None = None) -> str:
    """Rewrite with a working model, failing over when one cannot serve us.

    A single-model chain keeps the old behaviour: errors surface unchanged.
    With a chain, a model that is rate-limited, gone, or answering with
    nothing usable is skipped and the next one is tried. Whatever answered
    last is remembered in `state` so later passes and chunks start there
    instead of re-discovering the same dead model. auth/credit errors are
    never swallowed -- another model cannot fix those.
    """
    if provider == "openrouter" and _quota_blocked():
        # fail in milliseconds instead of sweeping the whole free list again
        raise EngineError(_quota_message())

    chain = chain or [model]
    if len(chain) == 1:
        return _call_with_retries(provider, model, key, base, system, user,
                                  temperature)

    state = state if state is not None else {}
    known_good = state.get("model")
    order = ([known_good] + [m for m in chain if m != known_good]
             if known_good else chain)[:MAX_MODELS_PER_CALL]

    failures: list[tuple[str, EngineError]] = []
    for candidate in order:
        try:
            text = _call_with_retries(provider, candidate, key, base, system,
                                      user, temperature,
                                      attempts=2, delay=1.0)
            if candidate != chain[0]:
                state.setdefault("switched", chain[0])
                state["switched_to"] = candidate
            state["model"] = candidate
            return text
        except EngineError as exc:
            if not (exc.retryable or exc.model_fault):
                raise  # bad key, no credit, daily limit: hopping will not help
            failures.append((candidate, exc))

    if not failures:  # pragma: no cover - chain is never empty
        raise EngineError("No model was available to run the rewrite.")
    if all(getattr(exc, "rate_limited", False) for _, exc in failures):
        raise EngineError(
            f"Tried {len(failures)} free models and every one is rate limited "
            "right now. Wait a minute, or try Subtle mode -- fewer passes "
            "means fewer requests against your daily allowance.",
            retryable=True)
    first_model, first_err = failures[0]
    raise EngineError(
        f"Tried {len(failures)} free models and none could do the job. "
        f"First: {first_model} -- {first_err}",
        retryable=True)


# ------------------------------------------------------------ chunking

def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def _split_oversized(para: str) -> list[str]:
    """Break up a single paragraph that is longer than one chunk.

    Plenty of machine-drafted text arrives as one wall of text with no blank
    lines. Without this the whole thing went to the model in one call and came
    back cut off at the token limit, silently losing the end of the document.
    """
    if len(para) <= CHUNK_SIZE:
        return [para]
    out: list[str] = []
    current = ""
    for sentence in re.split(r"(?<=[.!?])\s+", para):
        while len(sentence) > CHUNK_SIZE:  # no punctuation to split on
            cut = sentence.rfind(" ", 0, CHUNK_SIZE)
            if cut <= 0:
                cut = CHUNK_SIZE
            head, sentence = sentence[:cut], sentence[cut:].lstrip()
            if current:
                out.append(current)
                current = ""
            out.append(head)
        candidate = f"{current} {sentence}" if current else sentence
        if len(candidate) > CHUNK_SIZE and current:
            out.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        out.append(current)
    return out


def _chunks(text: str) -> list[str]:
    if len(text) <= CHUNK_SIZE:
        return [text]
    parts, current = [], ""
    for para in text.split("\n\n"):
        for piece in _split_oversized(para):
            candidate = f"{current}\n\n{piece}" if current else piece
            if len(candidate) > CHUNK_SIZE and current:
                parts.append(current)
                current = piece
            else:
                current = candidate
    if current:
        parts.append(current)
    return parts


# ------------------------------------------------------- local fallback

# Phrase-level fixes for the no-key fallback: rewrite rather than delete
# wherever possible so sentences stay grammatical.
LOCAL_REPLACEMENTS = [
    (r"it('s| is) important to note that\s*", ""),
    (r"in today's fast-paced world,?\s*", "these days, "),
    (r"in the ever-evolving (landscape|realm|world) of", "in"),
    (r"\bdelves into\b", "digs into"),
    (r"\bdelved into\b", "dug into"),
    (r"\bdelve into\b", "dig into"),
    (r"\bthe realm of\b", ""),
    (r"navigate the complexities of", "handle"),
    (r"a testament to", "proof of"),
    (r"unlock(s)? the potential of", "opens doors for"),
    (r"(plays?|represents?) a pivotal role in", "is central to"),
    (r"the (tapestry|landscape) of", ""),
    (r"\bfurthermore\b,?\s*", "Also, "),
    (r"\bmoreover\b,?\s*", "And "),
    (r"\bin conclusion\b,?\s*", "So, in the end, "),
    (r"\badditionally\b,?\s*", "Also, "),
    (r"\bseamlessly\b\s*", ""),
    (r"\bleverage(s|d)?\b", "use"),
    (r"\butilize(s|d)?\b", "use"),
    (r"\bin order to\b", "to"),
    (r"\bdue to the fact that\b", "because"),
]


def _local_cleanup(text: str) -> str:
    out = text
    for pattern, replacement in LOCAL_REPLACEMENTS:
        out = re.sub(pattern, replacement, out, flags=re.IGNORECASE)
    for phrase in BANNED_PHRASES:  # catch-all for anything left over
        out = re.sub(rf"\b{re.escape(phrase)}\b[,;:]?\s*", "", out,
                     flags=re.IGNORECASE)
    out = re.sub(r"\b(Also|And)\s+,", r"\1", out)
    out = re.sub(r"\s+([,.;:!?])", r"\1", out)
    out = re.sub(r"^\s*,\s*", "", out)
    out = re.sub(r"\b(a|the)\s+(a|the)\b", r"\2", out, flags=re.I)
    out = re.sub(r"\bin\s+(in|to|into|for)\b", r"\1", out, flags=re.I)
    out = re.sub(r"\s{2,}", " ", out)
    # re-capitalise sentence starts after all the phrase surgery
    out = re.sub(r"([.!?]\s+)([a-z])",
                 lambda m: m.group(1) + m.group(2).upper(), out)
    if out and out[0].islower():
        out = out[0].upper() + out[1:]
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


# ------------------------------------------------------------- pipeline

PASSES_PER_MODE = {"subtle": 1, "balanced": 2, "aggressive": 3}
BASE_TEMPERATURE = {"subtle": 0.7, "balanced": 0.85, "aggressive": 1.0}


# ------------------------------------------------------------ model list

def list_models() -> dict:
    """Fetch the live model list from the configured provider.

    Returns {"ok": True, "models": [...]} or {"ok": False, "error": ...}.
    Local servers (Ollama/LM Studio) and custom endpoints expose /models
    too, so one code path covers almost everything.
    """
    provider, model, key, base = resolve_provider()
    kind = PROVIDERS[provider]["kind"]

    try:
        if kind == "google":
            if not key:
                return {"ok": False, "error": "No Google API key set."}
            resp = requests.get(f"{base}/models?key={key}", timeout=30)
            if resp.status_code >= 400:
                return {"ok": False,
                        "error": _friendly_http_error("Google",
                                                      resp.status_code,
                                                      resp.text)}
            names = [m["name"].split("models/")[-1]
                     for m in resp.json().get("models", [])
                     if "generateContent" in m.get("supportedGenerationMethods", [])]
            return {"ok": True, "models": sorted(names)}

        if kind == "azure":
            if not base:
                return {"ok": False,
                        "error": ("Azure: set your resource endpoint as "
                                  "Base URL first, then models = your "
                                  "deployment names (enter them manually).")}
            return {"ok": False,
                    "error": ("Azure lists deployments per resource -- "
                              "enter your deployment name as the Model.")}

        if kind == "anthropic":
            if not key:
                return {"ok": False, "error": "No Anthropic API key set."}
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
            resp = requests.get(f"{base}/v1/models", headers=headers,
                                timeout=30)
        else:
            if not base:
                return {"ok": False,
                        "error": "No Base URL set for this provider."}
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            url = (base if base.endswith("/models")
                   else f"{base.rstrip('/')}/models")
            resp = requests.get(url, headers=headers, timeout=30)

        if resp.status_code >= 400:
            return {"ok": False,
                    "error": _friendly_http_error("Provider",
                                                  resp.status_code,
                                                  resp.text)}
        data = resp.json()
        items = data.get("data", data.get("models", []))
        names = []
        for m in items:
            name = m.get("id") or m.get("name") if isinstance(m, dict) else str(m)
            if name:
                names.append(name)
        return {"ok": True, "models": sorted(set(names))}
    except requests.RequestException as exc:
        return {"ok": False,
                "error": (f"Could not reach {provider} "
                          f"({exc.__class__.__name__}) -- for local servers, "
                          "check that Ollama/LM Studio is running.")}


# Persistent UI/engine defaults stored under settings["ui"].
UI_DEFAULTS = {
    "default_mode": "balanced",
    "default_temperature": 0.85,
    "default_length": "same",
    "auto_copy": False,
    "font_size": 14,
    "history_limit": 50,
}

LENGTH_DIRECTIVES = {
    "shorter": ("Also: tighten the piece to roughly 70-80% of the original "
                "length. Keep every key point, cut padding and repetition."),
    "longer": ("Also: expand the piece to roughly 120-130% of the original "
               "length by deepening existing points with concrete texture -- "
               "never by padding or repeating."),
    "same": "",
}


def get_ui_settings() -> dict:
    return {**UI_DEFAULTS, **load_settings().get("ui", {})}


def _progress_stub(info):
    pass


def humanize(text: str, mode: str = "balanced", options: dict | None = None,
             progress=None) -> dict:
    """Rewrite `text` at intensity `mode`.

    options:
        temperature (float)      -- overrides the mode default (0.1 - 1.3)
        length (str)             -- "same" | "shorter" | "longer"
        extra_instructions (str) -- appended to the rewrite brief
    progress:
        optional callback receiving dicts like
        {"pass": 1, "total_passes": 2, "chunk": 1, "total_chunks": 3,
         "stage": "rewriting"}
    """
    progress = progress or _progress_stub
    options = options or {}
    text = (text or "").strip()
    if not text:
        raise EngineError("Nothing to humanize -- the input is empty.")
    mode = mode if mode in PASSES_PER_MODE else "balanced"

    provider, model, key, base = resolve_provider()

    if not key and PROVIDERS[provider]["needs_key"]:
        cleaned = _local_cleanup(text)
        return {
            "text": cleaned,
            "provider": "local",
            "model": "rule-based cleanup",
            "passes": 0,
            "note": (f"No {PROVIDERS[provider]['label']} API key configured "
                     "-- ran a local cliche/cadence cleanup only. Add a key "
                     "in Settings for full rewrites."),
        }
    # (unreachable for builtin: ensure_ready above raises with a clear
    #  message if the model/server isn't available)

    n_passes = PASSES_PER_MODE[mode]
    try:
        temperature = float(options.get("temperature") or BASE_TEMPERATURE[mode])
    except (TypeError, ValueError):
        temperature = BASE_TEMPERATURE[mode]
    temperature = max(0.1, min(temperature, 1.3))
    length = options.get("length")
    length_directive = LENGTH_DIRECTIVES.get(length, "")
    extra = (options.get("extra_instructions") or "").strip()
    if extra:
        extra = ("Additional client instructions (follow unless they conflict "
                 f"with the hard rules): {extra}")

    chunks = _chunks(text)
    requests_before = _STATS["requests"]
    chain = _model_chain(provider, model)
    # remembers the last model that actually answered, so pass 2 and 3 start
    # from a known-good model instead of re-hitting a rate-limited one
    state: dict = {}
    t0 = time.time()
    outputs = []

    def run(system: str, user: str, temp: float) -> str:
        return _call_llm_resilient(provider, model, key, base, system, user,
                                   temp, chain=chain, state=state)

    for i, chunk in enumerate(chunks):
        user_msg = "\n\n".join(x for x in (chunk, length_directive, extra) if x)

        progress({"pass": 1, "total_passes": n_passes, "chunk": i + 1,
                  "total_chunks": len(chunks), "stage": "rewriting"})
        current = run(core_prompt(mode), user_msg, temperature)
        if n_passes >= 2:
            progress({"pass": 2, "total_passes": n_passes, "chunk": i + 1,
                      "total_chunks": len(chunks), "stage": "line-editing"})
            current = run("You are a precise line editor.",
                          PASS2_PROMPT.format(text=current),
                          min(temperature + 0.05, 1.0))
        if n_passes >= 3:
            progress({"pass": 3, "total_passes": n_passes, "chunk": i + 1,
                      "total_chunks": len(chunks), "stage": "polishing"})
            current = run("You are a precise line editor.",
                          PASS3_PROMPT.format(text=current),
                          min(temperature + 0.1, 1.0))
        outputs.append(current)

    final = "\n\n".join(outputs)

    # NOTE: a corrective "restore the length" pass used to run here when the
    # result came back short. It was removed: free models ignored the word
    # target most of the time, and on a 50-requests-per-day plan a request
    # that usually does nothing is a bad trade. Length is reported instead.

    note = ""
    if state.get("switched_to"):
        note = (f"{state['switched'].split('/')[-1]} was unavailable, so "
                f"{state['switched_to'].split('/')[-1]} handled the rewrite.")

    return {
        "text": final,
        "provider": provider,
        "model": state.get("model", model),
        "passes": n_passes,
        "seconds": round(time.time() - t0, 1),
        "note": "",
        "model_note": note,
        "words_in": _word_count(text),
        "words_out": _word_count(final),
        # how many requests this run actually cost, and what is left today
        "requests": _STATS["requests"] - requests_before,
        "quota": quota_state(),
    }
