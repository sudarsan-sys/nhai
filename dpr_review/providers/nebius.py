"""Nebius Token Factory (OpenAI-compatible API) provider: text, JSON-schema output and image input.

It offers no embedding model on this account, so `embed_model` stays empty and the fallback chain sends
embeddings to the next provider.
"""
from __future__ import annotations

import base64
import json
import time

from pydantic import BaseModel

from .. import config
from .llm import USAGE, LLMProvider, ProviderUnavailable, QuotaExhausted, retry_after


def classify_status(status: int | None) -> str:
    """dead (this key/model will not work in this run) | rate | busy | fatal (this request is bad)."""
    if status in (401, 402, 403, 404):
        return "dead"
    if status == 429:
        return "rate"
    if status is None or status in (408, 409) or status >= 500:  # None: connection error / timeout
        return "busy"
    return "fatal"


class NebiusProvider(LLMProvider):
    name = "nebius"

    def __init__(self) -> None:
        self.model = config.NEBIUS_MODEL
        self.last_model: str | None = None
        self._client = None
        self._last_call = 0.0
        self._dead = ""          # why it stopped for the rest of this run
        self._down_until = 0.0   # circuit breaker after repeated overload
        self._fails = 0

    @property
    def available(self) -> bool:
        return bool(config.NEBIUS_API_KEY and config.NEBIUS_MODEL) and config.ALLOW_CLOUD_LLM

    def why_unavailable(self) -> str:
        if not config.NEBIUS_API_KEY:
            return "NEBIUS_API_KEY is not set"
        if not config.ALLOW_CLOUD_LLM:
            return "ALLOW_CLOUD_LLM is false (cloud use is opt-in because of the sample-data terms)"
        return ""

    def _throttle(self) -> None:
        gap = 60.0 / max(config.NEBIUS_RPM, 1)
        wait = self._last_call + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def _create(self, **request):
        if self._client is None:
            from openai import OpenAI

            # retries are handled here, so the SDK's own are off
            self._client = OpenAI(base_url=config.NEBIUS_BASE_URL, api_key=config.NEBIUS_API_KEY,
                                  timeout=config.NEBIUS_TIMEOUT_S, max_retries=0)
        return self._client.chat.completions.create(**request)

    def generate_json(self, prompt: str, schema: type[BaseModel], images: list[bytes] | None = None) -> dict:
        if not self.available:
            raise ProviderUnavailable(self.why_unavailable())
        if self._dead:
            raise QuotaExhausted(self._dead)
        if self._down_until > time.monotonic():
            raise ProviderUnavailable("Nebius is cooling down after repeated overload")
        spec = schema.model_json_schema()
        text = f"{prompt}\n\nAnswer with JSON only, matching this JSON schema:\n{json.dumps(spec)}"
        content = [{"type": "text", "text": text}] + [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(i).decode()}}
            for i in images or []]
        # these are transcription and rewording tasks: hidden reasoning only adds time and output tokens
        extra = {"reasoning_effort": config.NEBIUS_REASONING_EFFORT} if config.NEBIUS_REASONING_EFFORT else {}
        limited = 0
        while True:
            self._throttle()
            try:
                resp = self._create(model=self.model, messages=[{"role": "user", "content": content}], temperature=0,
                                    max_tokens=config.NEBIUS_MAX_TOKENS, **extra,
                                    response_format={"type": "json_schema",
                                                     "json_schema": {"name": schema.__name__, "schema": spec}})
            except Exception as e:  # classify by HTTP status (None for network errors)
                kind = classify_status(getattr(e, "status_code", None))
                USAGE[f"{self.model} {kind}"] += 1
                if kind == "dead":
                    self._dead = f"Nebius refused the key or model: {str(e)[:160]}"
                    raise QuotaExhausted(self._dead) from e
                if kind == "rate":
                    limited += 1
                    if limited <= 3:
                        header = getattr(getattr(e, "response", None), "headers", {}).get("retry-after")
                        wait = float(header) if header else retry_after(str(e)) or 5 * limited
                        time.sleep(min(wait, 90) + 1)
                        continue
                elif kind == "busy":
                    self._fails += 1
                    if self._fails < 2:
                        time.sleep(3)
                        continue
                else:
                    raise
                self._down_until = time.monotonic() + config.GEMINI_COOLDOWN_S
                raise ProviderUnavailable(f"Nebius {kind}: {str(e)[:160]}") from e
            choice = resp.choices[0]
            if choice.finish_reason == "length":
                raise RuntimeError("Nebius answer was cut off (raise NEBIUS_MAX_TOKENS)")
            out = json.loads(choice.message.content)
            schema.model_validate(out)  # an off-schema answer counts as a failure, so the fallback is tried
            self._fails = 0
            self.last_model = self.model
            USAGE[f"{self.model} ok"] += 1
            return out
