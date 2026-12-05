"""Provider-independent LLM layer. Swap providers by implementing `LLMProvider`."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol


class ProviderError(Exception):
    """Any provider failure (network, HTTP, malformed JSON)."""


class ProviderTimeout(ProviderError):
    pass


@dataclass
class AgentRequest:
    agent_id: str
    task: str  # initial | revise | challenge | initial_recommendation | final
    system_prompt: str
    user_prompt: str
    payload: dict = field(default_factory=dict)  # structured hints (used by demo mode)
    max_output_tokens: int = 2048
    timeout_s: float = 45.0


class LLMProvider(Protocol):
    name: str
    model: str
    is_demo: bool

    def generate_json(self, req: AgentRequest) -> dict: ...


class GeminiProvider:
    """Gemini REST client. The API key stays server-side and is never logged."""
    name, is_demo = "gemini", False

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash"):
        self._key, self.model = api_key, model

    def generate_json(self, req: AgentRequest) -> dict:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {"systemInstruction": {"parts": [{"text": req.system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": req.user_prompt}]}],
                "generationConfig": {"responseMimeType": "application/json",
                                     "maxOutputTokens": req.max_output_tokens, "temperature": 0.4}}
        http = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                      headers={"Content-Type": "application/json",
                                               "x-goog-api-key": self._key})
        try:
            with urllib.request.urlopen(http, timeout=req.timeout_s) as resp:
                data = json.loads(resp.read())
            return json.loads(data["candidates"][0]["content"]["parts"][0]["text"])
        except TimeoutError as exc:
            raise ProviderTimeout("Model call timed out") from exc
        except urllib.error.HTTPError as exc:
            raise ProviderError(f"Provider HTTP {exc.code}") from None  # no body: may echo data
        except (urllib.error.URLError, KeyError, IndexError, ValueError) as exc:
            raise ProviderError(f"Provider call failed: {type(exc).__name__}") from None


def build_provider(env: dict | None = None) -> LLMProvider:
    """Gemini when GEMINI_API_KEY is set; otherwise clearly-labelled Demo Mode."""
    env = os.environ if env is None else env
    key = (env.get("GEMINI_API_KEY") or "").strip()
    if key:
        return GeminiProvider(key, env.get("AI_MODEL") or "gemini-2.0-flash")
    from .demo_data import DemoProvider
    return DemoProvider()
