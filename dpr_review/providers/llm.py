"""Model provider layer: one interface for 'none', Gemini (cloud) and Ollama (local, install later).

The pipeline never *requires* a model: callers check `provider.available` and record the step as pending
when it is False. Every successful response is cached on disk by content hash, so re-runs and demos cost
no API quota.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import Any

from pydantic import BaseModel

from .. import config


class ProviderUnavailable(RuntimeError):
    pass


class QuotaExhausted(ProviderUnavailable):
    """Today's free quota is used up on every configured model: stop calling, leave the work pending."""


USAGE: Counter = Counter()  # "model outcome" -> count, for this process


def classify_error(msg: str) -> str:
    """gone | daily | rate | busy | fatal, from the SDK's error text."""
    if "404" in msg or "NOT_FOUND" in msg:
        return "gone"
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        # a per-day quota (or no free quota at all for this model) will not come back by waiting
        return "daily" if "PerDay" in msg or re.search(r"limit: 0\b", msg) else "rate"
    if any(c in msg for c in ("500", "503", "504", "UNAVAILABLE", "DEADLINE", "timed out", "Timeout")):
        return "busy"
    return "fatal"


def retry_after(msg: str) -> float | None:
    """The server's own hint: 'Please retry in 12.5s' or 'retryDelay': '12s'."""
    m = re.search(r"retry in ([\d.]+)s", msg) or re.search(r"retryDelay\W+([\d.]+)s", msg)
    return float(m[1]) if m else None


class LLMProvider:
    name = "base"
    model = ""

    @property
    def available(self) -> bool:
        return False

    def why_unavailable(self) -> str:
        return "no provider configured"

    def generate_json(self, prompt: str, schema: type[BaseModel], images: list[bytes] | None = None) -> dict:
        raise ProviderUnavailable(self.why_unavailable())

    embed_model = ""

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise ProviderUnavailable(self.why_unavailable())


class NullProvider(LLMProvider):
    name = "none"

    def why_unavailable(self) -> str:
        return "LLM_PROVIDER=none (deterministic-only mode)"


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self) -> None:
        self.model = config.GEMINI_MODEL
        self.last_model = None
        self._client = None
        self._last_call: dict[str, float] = {}  # the free tier limits each model separately
        self._fails: dict[str, int] = {}
        self._down_until: dict[str, float] = {}  # circuit breaker per model

    @property
    def available(self) -> bool:
        return bool(config.GEMINI_API_KEY) and config.ALLOW_CLOUD_LLM

    def why_unavailable(self) -> str:
        if not config.GEMINI_API_KEY:
            return "GEMINI_API_KEY is not set"
        if not config.ALLOW_CLOUD_LLM:
            return "ALLOW_CLOUD_LLM is false (cloud use is opt-in because of the sample-data terms)"
        return ""

    def _throttle(self, model: str) -> None:
        gap = 60.0 / max(config.GEMINI_RPM, 1)
        wait = self._last_call.get(model, -gap) + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_call[model] = time.monotonic()

    def generate_json(self, prompt, schema, images=None):
        if not self.available:
            raise ProviderUnavailable(self.why_unavailable())
        from google import genai
        from google.genai import types

        if self._client is None:
            # explicit request timeout: without it a stalled request blocks the whole pipeline
            self._client = genai.Client(api_key=config.GEMINI_API_KEY,
                                        http_options=types.HttpOptions(timeout=config.GEMINI_TIMEOUT_S * 1000))
        contents: list[Any] = [prompt] + [types.Part.from_bytes(data=img, mime_type="image/png") for img in images or []]
        cfg = types.GenerateContentConfig(response_mime_type="application/json", response_schema=schema, temperature=0)
        errors = []
        models = [config.GEMINI_MODEL, *config.GEMINI_FALLBACK_MODELS]
        if all(self._down_until.get(m, 0) == float("inf") for m in models):
            raise QuotaExhausted("no Gemini model left to call today (daily quota used up or model not offered)")
        if all(self._down_until.get(m, 0) > time.monotonic() for m in models):
            # every model is cooling down: wait for the first one to come back instead of failing at once
            first = min(t for t in (self._down_until[m] for m in models) if t != float("inf"))
            time.sleep(max(0.0, first - time.monotonic()))
        for model in models:
            if self._down_until.get(model, 0) > time.monotonic():  # circuit open: skip without waiting
                errors.append(f"{model}: skipped (cooling down or out of quota)")
                continue
            limited = 0
            while True:
                self._throttle(model)
                try:
                    resp = self._client.models.generate_content(model=model, contents=contents, config=cfg)
                    self.last_model = model
                    self._fails[model] = 0
                    USAGE[f"{model} ok"] += 1
                    return json.loads(resp.text)
                except Exception as e:  # SDK raises several error types; classify by message
                    msg = str(e)
                    kind = classify_error(msg)
                    if kind == "fatal":
                        raise
                    USAGE[f"{model} {kind}"] += 1
                    errors.append(f"{model}: {kind}: {msg[:80]}")
                    if kind in ("gone", "daily"):
                        self._down_until[model] = float("inf")
                        break
                    if kind == "rate":  # per-minute limit: wait as long as the server asks, then the same model
                        limited += 1
                        if limited <= 3:
                            time.sleep(min(retry_after(msg) or 20 * limited, 90) + 1)
                            continue
                    else:
                        self._fails[model] = self._fails.get(model, 0) + 1
                        if self._fails[model] < 2:
                            time.sleep(3)
                            continue
                    self._down_until[model] = time.monotonic() + config.GEMINI_COOLDOWN_S  # open the circuit
                    break
        if all(self._down_until.get(m, 0) == float("inf") for m in models):
            raise QuotaExhausted("Gemini daily quota used up on every model: " + " | ".join(errors[-3:]))
        raise RuntimeError("all Gemini models failed: " + " | ".join(errors[-3:]))


def _gemini_embed(self, texts: list[str]) -> list[list[float]]:
    if not self.available:
        raise ProviderUnavailable(self.why_unavailable())
    from google import genai
    from google.genai import types

    if self._client is None:
        self._client = genai.Client(api_key=config.GEMINI_API_KEY,
                                    http_options=types.HttpOptions(timeout=config.GEMINI_TIMEOUT_S * 1000))
    out: list[list[float]] = []
    # batches bounded by count (API limit 100) and by estimated tokens (free tier: 30k tokens / minute)
    batches, cur, cur_tok = [], [], 0
    for t in texts:
        est = len(t) // 3 + 1
        if cur and (len(cur) == 100 or cur_tok + est > config.GEMINI_EMBED_TOKENS_PER_BATCH):
            batches.append(cur)
            cur, cur_tok = [], 0
        cur.append(t)
        cur_tok += est
    if cur:
        batches.append(cur)
    window: list[tuple[float, int]] = []  # (time, est tokens) sent in the last minute
    for batch in batches:
        est = sum(len(t) // 3 + 1 for t in batch)  # conservative: digits/chainages tokenize densely
        while True:  # rolling per-minute token budget (free tier)
            now = time.monotonic()
            window = [(t0, n) for t0, n in window if now - t0 < 61]
            if not window or sum(n for _, n in window) + est <= config.GEMINI_EMBED_TOKENS_PER_BATCH:
                break
            time.sleep(61 - (now - window[0][0]))
        window.append((time.monotonic(), est))
        for attempt in range(5):
            self._throttle(self.embed_model)
            try:
                resp = self._client.models.embed_content(model=self.embed_model, contents=batch)
                out += [e.values for e in resp.embeddings]
                USAGE[f"{self.embed_model} ok"] += 1
                break
            except Exception as e:
                msg = str(e)
                kind = classify_error(msg)
                USAGE[f"{self.embed_model} {kind}"] += 1
                if kind == "daily":
                    raise QuotaExhausted(f"embedding daily quota used up: {msg[:120]}") from e
                if attempt < 4 and kind in ("rate", "busy"):
                    time.sleep(min((retry_after(msg) or 10 * (attempt + 1)) + 2, 90))
                    continue
                raise
    return out


GeminiProvider.embed = _gemini_embed
GeminiProvider.embed_model = config.GEMINI_EMBED_MODEL


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self) -> None:
        self.model = config.OLLAMA_MODEL
        self._ok: bool | None = None
        self._reason = ""

    @property
    def available(self) -> bool:
        if self._ok is None:
            try:
                with urllib.request.urlopen(f"{config.OLLAMA_HOST}/api/tags", timeout=3) as r:
                    models = [m["name"] for m in json.load(r).get("models", [])]
                self._ok = any(m.split(":")[0] == self.model.split(":")[0] for m in models)
                self._reason = "" if self._ok else f"model '{self.model}' not pulled (run: ollama pull {self.model})"
            except (urllib.error.URLError, OSError, ValueError):
                self._ok, self._reason = False, f"Ollama not reachable at {config.OLLAMA_HOST} (not installed or not running)"
        return self._ok

    def why_unavailable(self) -> str:
        self.available
        return self._reason

    def generate_json(self, prompt, schema, images=None):
        if not self.available:
            raise ProviderUnavailable(self.why_unavailable())
        import base64

        msg = {"role": "user", "content": prompt}
        if images:
            msg["images"] = [base64.b64encode(i).decode() for i in images]
        body = json.dumps({"model": self.model, "messages": [msg], "stream": False,
                           "format": schema.model_json_schema(), "options": {"temperature": 0}}).encode()
        req = urllib.request.Request(f"{config.OLLAMA_HOST}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(json.load(r)["message"]["content"])


class FallbackProvider(LLMProvider):
    """Try the primary; on any failure (or a task it cannot do) use the secondary."""

    def __init__(self, primary: LLMProvider, secondary: LLMProvider) -> None:
        self.primary, self.secondary = primary, secondary
        self.name, self.model = primary.name, primary.model
        self.last_model: str | None = None

    @property
    def available(self) -> bool:
        return self.primary.available or self.secondary.available

    def why_unavailable(self) -> str:
        if self.available:
            return ""
        return f"{self.primary.name}: {self.primary.why_unavailable()}; {self.secondary.name}: {self.secondary.why_unavailable()}"

    def generate_json(self, prompt, schema, images=None):
        failure: Exception | None = None
        for p in (self.primary, self.secondary):
            if not p.available:
                continue
            try:
                out = p.generate_json(prompt, schema, images)
                self.last_model = getattr(p, "last_model", None) or p.model
                return out
            except Exception as e:
                if p is self.primary:
                    USAGE[f"fell back from {p.name}"] += 1
                # QuotaExhausted means "stop asking": only true if no provider can still answer later
                if failure is None or isinstance(failure, QuotaExhausted):
                    failure = e
        raise failure or ProviderUnavailable(self.why_unavailable())

    @property
    def _embedder(self) -> LLMProvider:
        return next((p for p in (self.primary, self.secondary) if p.embed_model and p.available), self.primary)

    @property
    def embed_model(self) -> str:
        return self._embedder.embed_model

    @property
    def embed_name(self) -> str:
        return self._embedder.name

    def embed(self, texts):
        # one embedding model per index: vectors from different models cannot be mixed, so no per-call fallback
        return self._embedder.embed(texts)


class CachedProvider(LLMProvider):
    """Wraps a provider with a content-hash disk cache."""

    def __init__(self, inner: LLMProvider) -> None:
        self.inner, self.name, self.model = inner, inner.name, inner.model
        self.last_model: str | None = None

    @property
    def available(self) -> bool:
        return self.inner.available

    def why_unavailable(self) -> str:
        return self.inner.why_unavailable()

    def _key(self, prompt: str, schema: type[BaseModel], images) -> str:
        h = hashlib.sha256()
        for part in (self.name, self.model, prompt, json.dumps(schema.model_json_schema(), sort_keys=True)):
            h.update(part.encode())
        for img in images or []:
            h.update(hashlib.sha256(img).digest())
        return h.hexdigest()

    def generate_json(self, prompt, schema, images=None):
        path = config.CACHE_DIR / f"llm_{self._key(prompt, schema, images)}.json"
        if path.exists():
            env = json.loads(path.read_text(encoding="utf-8"))
            self.last_model = env["model"]
            return env["data"]
        out = self.inner.generate_json(prompt, schema, images)
        schema.model_validate(out)  # never cache or return output that breaks the schema
        self.last_model = getattr(self.inner, "last_model", None) or self.model
        path.write_text(json.dumps({"model": self.last_model, "data": out}, ensure_ascii=False), encoding="utf-8")
        return out


    def embed(self, texts: list[str]) -> list[list[float]]:
        """Per-text cache, so re-indexing unchanged documents costs nothing."""
        model = getattr(self.inner, "embed_model", "") or "none"
        name = getattr(self.inner, "embed_name", self.name)  # the provider that really embeds
        keys = [hashlib.sha256(f"{name}|{model}|{t}".encode()).hexdigest() for t in texts]
        out: dict[int, list[float]] = {}
        todo = []
        for i, k in enumerate(keys):
            p = config.CACHE_DIR / f"emb_{k}.json"
            if p.exists():
                out[i] = json.loads(p.read_text(encoding="utf-8"))
            else:
                todo.append(i)
        if todo:
            vecs = self.inner.embed([texts[i] for i in todo])
            for i, v in zip(todo, vecs):
                (config.CACHE_DIR / f"emb_{keys[i]}.json").write_text(json.dumps(v), encoding="utf-8")
                out[i] = v
        return [out[i] for i in range(len(texts))]


def _nebius() -> LLMProvider:
    from .nebius import NebiusProvider  # imports from this module, so load it late

    return NebiusProvider()


_PROVIDERS = {"none": NullProvider, "gemini": GeminiProvider, "ollama": OllamaProvider, "nebius": _nebius}


def _make(name: str) -> LLMProvider:
    if name not in _PROVIDERS:
        raise ValueError(f"unknown LLM_PROVIDER '{name}' (use one of {sorted(_PROVIDERS)})")
    return _PROVIDERS[name]()


def get_provider(name: str | None = None) -> LLMProvider:
    """With no name: the configured provider plus its fallback. With a name: that provider alone."""
    primary = (name or config.LLM_PROVIDER).lower()
    inner = _make(primary)
    fallback = "" if name else config.LLM_FALLBACK
    if fallback and fallback not in ("none", primary) and primary != "none":
        inner = FallbackProvider(inner, _make(fallback))
    return CachedProvider(inner)
