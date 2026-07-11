"""reqlex configuration constants."""

from pathlib import Path

# Embedding model (local, CPU-friendly, no GPU required).
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# Ollama local LLM used for cluster labeling.
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"

# Clustering: hierarchical agglomerative with a distance threshold so the
# result is a nested tree rather than a fixed number of flat clusters.
DEFAULT_DISTANCE_THRESHOLD = 0.6

# Skip files larger than this many bytes before even trying to read them.
MAX_EXTRACT_BYTES = 4 * 1024 * 1024

# Truncate embedded text at this many characters (model context window safety).
MAX_EMBED_CHARS = 40000

# Where the SQLite index lives, relative to the indexed folder.
def db_path(folder: Path) -> Path:
    return folder / ".rqlex" / "index.db"
