"""Text extraction for v1.

v1 supports plain-text and source-code files only. Anything that isn't
clearly text (binaries, PDFs, docx, images, etc.) is explicitly skipped and
logged -- we do not guess at partial support for unsupported formats.
"""

import logging
from pathlib import Path

from . import config

logger = logging.getLogger("reqlex")

# Extensions we treat as directly extractable text/code.
TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".rst", ".adoc",
    ".py", ".pyw", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".go", ".java", ".kt", ".kts", ".swift", ".rs", ".c", ".h", ".cpp",
    ".hpp", ".cc", ".hh", ".cs", ".rb", ".php", ".pl", ".lua", ".r",
    ".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd",
    ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
    ".csv", ".tsv", ".log", ".sql", ".xml", ".html", ".htm", ".css", ".scss",
    ".svg", ".graphql", ".proto", ".dockerfile", ".env.example", ".gitignore",
    ".makefile", ".cmake", ".tex",
}

# Known text files with no (or unusual) extension. Detected by name.
TEXT_FILENAMES = {
    "readme", "readme.md", "license", "notice", "changelog", "authors",
    "makefile", "dockerfile", "gemfile", "rakefile", "vagrantfile",
    ".gitignore", ".gitattributes", ".dockerignore", ".editorconfig",
}


def _looks_like_text(path: Path, data: bytes) -> bool:
    if not data:
        return True
    if b"\x00" in data[:4096]:
        return False
    try:
        data[:4096].decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def extract(path: Path) -> str | None:
    """Return extracted text, or None if the file is unsupported/too large."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        logger.warning("Cannot stat %s: %s", path, exc)
        return None

    if size > config.MAX_EXTRACT_BYTES:
        logger.info("Skip (too large: %d bytes) %s", size, path)
        return None

    ext = path.suffix.lower()
    stem = path.name.lower()

    supported_by_name = stem in TEXT_FILENAMES or ext in TEXT_EXTENSIONS
    try:
        data = path.read_bytes()
    except OSError as exc:
        logger.warning("Cannot read %s: %s", path, exc)
        return None

    if not supported_by_name:
        if _looks_like_text(path, data):
            logger.debug("Treating unnamed/text-like file as text: %s", path)
        else:
            logger.info("Skip (unsupported binary) %s", path)
            return None

    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        logger.info("Skip (non-utf8 binary) %s", path)
        return None

    if len(text) > config.MAX_EMBED_CHARS:
        text = text[: config.MAX_EMBED_CHARS]
    return text


def file_type_of(path: Path) -> str:
    ext = path.suffix.lower()
    if ext:
        return ext.lstrip(".")
    return "text"
