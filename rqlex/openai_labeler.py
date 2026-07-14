"""OpenAI labeling backend.

Implements the `Labeler` protocol so it is a drop-in alongside Ollama. This is
an OPT-IN backend only -- the default v1 path stays fully offline (Ollama).
Uses the Chat Completions API over urllib (no extra dependency). The API key
is supplied at call time and is never stored in source.
"""

import json
import logging
import ssl
import urllib.error
import urllib.parse
import urllib.request

from .labeler import LabelerUnavailable

logger = logging.getLogger("reqlex")


class OpenAIUnavailable(LabelerUnavailable):
    pass


_SYSTEM = (
    "You describe a group of files that belong together by meaning. "
    "Write a concise natural-language description (1-2 sentences) of what the files "
    "are about as a group, based on their actual contents. Be specific: name the "
    "technologies, purpose, or file types involved. "
    "Respond with only the description."
)


class OpenAILabeler:
    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        url: str = "https://api.openai.com/v1/chat/completions",
        timeout: int = 120,
    ):
        if not api_key:
            raise OpenAIUnavailable("No OpenAI API key provided.")
        self.api_key = api_key
        self.model = model
        self.url = url
        self.timeout = timeout

    def label(self, context: str) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": _SYSTEM},
                    {"role": "user", "content": context},
                ],
                "temperature": 0.2,
                "max_tokens": 64,
            }
        ).encode("utf-8")
        parsed = urllib.parse.urlparse(self.url)
        if parsed.scheme not in ("http", "https"):
            raise OpenAIUnavailable(
                f"Refusing to contact non-HTTP OpenAI URL: {self.url!r}. "
                "Only http/https endpoints are allowed."
            )
        req = urllib.request.Request(
            self.url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        # urllib honors the Windows registry proxy (not just env vars); force a
        # direct connection and retry transient TLS/network errors.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        raw: str | None = None
        last_exc: Exception | None = None
        for _ in range(3):
            try:
                with opener.open(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                break
            except (urllib.error.URLError, ssl.SSLError) as exc:
                last_exc = exc
        if raw is None:
            raise OpenAIUnavailable(
                f"OpenAI API request failed after retries: {last_exc}. "
                "Check the key, model, network, and any system proxy interfering with TLS."
            ) from last_exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OpenAIUnavailable(f"OpenAI returned non-JSON: {raw[:200]!r}") from exc

        if "error" in data:
            raise OpenAIUnavailable(f"OpenAI error: {data['error']}")

        text = data["choices"][0]["message"]["content"].strip()
        return text.strip('"').strip("'").strip()
