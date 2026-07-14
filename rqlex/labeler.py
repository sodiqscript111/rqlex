"""Local LLM labeling backend (Ollama, on-device).

Implements the `Labeler` protocol. Talks to a local Ollama server over HTTP.
If Ollama is not reachable, fails loudly with instructions -- we never
silently skip labeling.
"""

import json
import logging
import ssl
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

from . import config

logger = logging.getLogger("reqlex")


class LabelerUnavailable(RuntimeError):
    """Raised by any Labeler backend when it cannot produce a label."""


class OllamaUnavailable(LabelerUnavailable):
    pass


def build_label_prompt(context: str) -> str:
    return (
        "You are describing a group of files that belong together by meaning.\n"
        "Below are the file names and the first part of each file's content.\n"
        "Write a concise natural-language description (1-2 sentences) of what these "
        "files are about as a group, based on their actual contents. Be specific: "
        "name the technologies, purpose, or file types involved. "
        "Example: 'Docker Compose and CI configuration files that build and deploy "
        "the service.'\n"
        "Respond with only the description.\n\n"
        f"{context}"
    )


class OllamaLabeler:
    def __init__(
        self,
        url: str = config.OLLAMA_URL,
        model: str = config.OLLAMA_MODEL,
        timeout: int = 180,
    ):
        self.url = url
        self.model = model
        self.timeout = timeout

    def label(self, context: str) -> str:
        parsed = urllib.parse.urlparse(self.url)
        if parsed.scheme not in ("http", "https"):
            raise OllamaUnavailable(
                f"Refusing to contact non-HTTP Ollama URL: {self.url!r}. "
                "Only http/https endpoints are allowed."
            )
        prompt = build_label_prompt(context)
        payload = json.dumps(
            {"model": self.model, "prompt": prompt, "stream": False}
        ).encode("utf-8")
        req = urllib.request.Request(
            self.url, data=payload, headers={"Content-Type": "application/json"}
        )
        # urllib honors the Windows registry proxy; force a direct connection
        # and retry transient TLS/network errors.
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
            raise OllamaUnavailable(
                f"Could not reach Ollama at {self.url} after retries: {last_exc}. "
                f"Start it with `ollama serve` and ensure model '{self.model}' "
                f"is pulled (`ollama pull {self.model}`)."
            ) from last_exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise OllamaUnavailable(
                f"Ollama returned non-JSON response: {raw[:200]!r}"
            ) from exc

        text = (data.get("response") or "").strip()
        # Some models wrap the label in quotes or add trailing punctuation.
        text = text.strip().strip('"').strip("'").strip()
        return text


class FakeLabeler:
    """Deterministic, offline stand-in for an LLM labeler.

    Lets the full labeling path (context building -> label -> stored -> tree)
    be exercised without Ollama or OpenAI. Not for production use.
    """

    def label(self, context: str) -> str:
        low = context.lower()
        keywords = [
            ("docker", "Deployment & Docker"),
            ("deploy", "Deployment"),
            ("test", "Tests"),
            ("migrat", "Database Migrations"),
            ("config", "Configuration"),
            ("readme", "Documentation"),
            ("license", "License"),
            ("model", "Models"),
            ("api", "API"),
            ("schema", "Schema"),
            ("log", "Logs"),
        ]
        for token, label in keywords:
            if token in low:
                return label
        # Fall back to the most common file extension in the context.
        import re

        exts = re.findall(r"\*?\.([a-z0-9]+)", context)
        if exts:
            from collections import Counter

            top = Counter(exts).most_common(1)[0][0]
            return f"{top.upper()} Files"
        return "Misc Group"
