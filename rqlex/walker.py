"""Filesystem walker.

Yields absolute file paths under a folder, skipping the index directory and
common build/dependency caches so we don't waste embedding budget on
generated artifacts.
"""

from pathlib import Path
from typing import Iterator

# Directories we never descend into.
SKIP_DIRS = {
    ".rqlex",
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".tox",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
    ".idea",
    ".vscode",
}


def walk(folder: str | Path) -> Iterator[Path]:
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Folder does not exist: {root}")
    if root.is_file():
        yield root.resolve()
        return
    for path in root.rglob("*"):
        # Skip ignored directory names anywhere in the tree.
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.is_file():
            yield path.resolve()
