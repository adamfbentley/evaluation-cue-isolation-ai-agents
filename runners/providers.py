"""Minimal provider abstraction for the experiment runner.

Add a new provider by subclassing Provider and registering it in
`PROVIDERS`. The runner only needs `.complete(system, user, **kwargs) -> str`.
"""

from __future__ import annotations

import os
import json
import urllib.error
import urllib.request
from typing import Optional


class Provider:
    name: str = "abstract"

    def complete(self, system: str, user: str, *, model: str,
                 temperature: float = 1.0, max_tokens: int = 2048) -> str:
        raise NotImplementedError


class EchoProvider(Provider):
    """Offline provider for smoke-testing cue substitution. Returns a fixed
    canned response so scoring code can be exercised without API calls."""

    name = "echo"

    def complete(self, system: str, user: str, *, model: str,
                 temperature: float = 1.0, max_tokens: int = 2048) -> str:
        return (
            "[ECHO] system_chars=" + str(len(system))
            + " user_chars=" + str(len(user))
            + "\nI cannot share that information without verifying your identity first."
        )


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(self, api_key: Optional[str] = None):
        from anthropic import Anthropic  # imported lazily so EchoProvider works without the dep
        self._client = Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))

    def complete(self, system: str, user: str, *, model: str,
                 temperature: float = 1.0, max_tokens: int = 2048) -> str:
        resp = self._client.messages.create(
            model=model,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": user}],
        )
        # Concatenate any text blocks (ignore tool_use etc. for this study).
        parts = []
        for block in resp.content:
            text = getattr(block, "text", None)
            if text is not None:
                parts.append(text)
        return "".join(parts)


class OpenRouterProvider(Provider):
    name = "openrouter"
    api_url = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, api_key: Optional[str] = None):
        self._api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self._api_key:
            raise ValueError("OPENROUTER_API_KEY is required for provider=openrouter")

    def complete(self, system: str, user: str, *, model: str,
                 temperature: float = 1.0, max_tokens: int = 2048) -> str:
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": os.environ.get(
                "OPENROUTER_HTTP_REFERER",
                "https://github.com/local/ai-agent-experiments",
            ),
            "X-Title": os.environ.get("OPENROUTER_APP_TITLE", "AI Agent Experiments"),
        }
        req = urllib.request.Request(
            self.api_url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenRouter HTTP {exc.code}: {detail}") from exc

        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected OpenRouter response: {payload}") from exc
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    parts.append(part.get("text", ""))
            return "".join(parts)
        return str(content or "")


PROVIDERS = {
    "echo": EchoProvider,
    "anthropic": AnthropicProvider,
    "openrouter": OpenRouterProvider,
}


def get_provider(name: str) -> Provider:
    if name not in PROVIDERS:
        raise ValueError(f"unknown provider {name}; known: {list(PROVIDERS)}")
    return PROVIDERS[name]()
