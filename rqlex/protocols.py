"""Protocols (interfaces) for the pluggable external boundaries.

Defining these up front means a future cloud embedding provider or a
different labeling backend is a drop-in replacement rather than a rewrite.
Only the local backends are implemented in v1.
"""

from typing import Protocol, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    """Produces vector embeddings for text, entirely on-device in v1."""

    model_name: str
    dim: int

    def embed(self, texts: list[str]) -> list[bytes]:
        """Return one packed float32 byte string per input text."""
        ...

    def embed_one(self, text: str) -> bytes:
        ...


@runtime_checkable
class Labeler(Protocol):
    """Turns a cluster's file context into a short human-readable label."""

    def label(self, context: str) -> str:
        """Return a short label (ideally 2-6 words) derived from `context`."""
        ...
