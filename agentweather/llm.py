"""LLM access for the Alert and Weather Report agents, with fallbacks and a call log.

Fallback chain per request: primary Groq model -> fallback Groq model -> ``None`` (the caller then uses its
rule-based template). Every attempt is appended to ``calls`` with prompt, response, latency and status;
failed attempts make up the failure log.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime, timezone

import requests

from . import config

log = logging.getLogger(__name__)
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class LLMClient:
    def __init__(self, run_id: str, api_key: str | None = None, models: list[str] | None = None,
                 session: requests.Session | None = None):
        self.run_id = run_id
        self.api_key = api_key if api_key is not None else config.GROQ_API_KEY
        self.models = models or config.LLM_MODELS
        self.http = session or requests.Session()
        self.calls: list[dict] = []

    def _record(self, agent, model, prompt, response, latency_ms, status, error=""):
        self.calls.append({
            "call_id": uuid.uuid4().hex, "run_id": self.run_id, "agent": agent,
            "called_at": datetime.now(timezone.utc), "provider": "groq" if model != "template" else "none",
            "model": model, "prompt": prompt, "response": response or "", "latency_ms": float(latency_ms),
            "status": status, "error": error[:1000],
        })

    def record_fallback(self, agent: str, prompt: str, response: str, reason: str) -> None:
        """Log that the agent used its rule-based template instead of an LLM answer."""
        self._record(agent, "template", prompt, response, 0.0, "fallback", reason)

    def chat(self, agent: str, system: str, user: str, json_mode: bool = False,
             validate=None, max_tokens: int = 1200) -> str | dict | None:
        """Return the model's text (or parsed JSON when ``json_mode``), or ``None`` if every model failed.

        ``validate``: optional callable that raises if the parsed answer is unusable; that counts as a failure.
        """
        prompt = f"[system]\n{system}\n\n[user]\n{user}"
        if not self.api_key:
            self._record(agent, self.models[0], prompt, "", 0.0, "error", "GROQ_API_KEY not set")
            return None
        for model in self.models:
            body = {"model": model, "temperature": 0.4, "max_tokens": max_tokens,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            if model.startswith("openai/gpt-oss"):
                body["reasoning_effort"] = "low"
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            t0 = time.perf_counter()
            text = ""
            try:
                r = self.http.post(GROQ_URL, json=body, timeout=config.LLM_TIMEOUT_S,
                                   headers={"Authorization": f"Bearer {self.api_key}"})
                latency = (time.perf_counter() - t0) * 1000
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                text = (r.json()["choices"][0]["message"].get("content") or "").strip()
                if not text:
                    raise ValueError("empty response")
                result = json.loads(text) if json_mode else text
                if validate:
                    validate(result)
                self._record(agent, model, prompt, text, latency, "ok")
                return result
            except Exception as e:  # noqa: BLE001 - any failure moves on to the next model
                latency = (time.perf_counter() - t0) * 1000
                log.warning("LLM call failed (%s, %s): %s", agent, model, e)
                self._record(agent, model, prompt, text, latency, "error", f"{type(e).__name__}: {e}")
        return None
