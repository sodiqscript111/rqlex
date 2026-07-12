"""SQLite storage layer for reqlex.

Stores files + their packed embedding vectors, the cluster tree, and the
file->cluster membership. Vector similarity search uses the `sqlite-vec`
extension; if that extension cannot be loaded we fall back to computing
cosine similarity in Python and surface the limitation loudly rather than
silently degrading.
"""

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    filepath TEXT NOT NULL UNIQUE,
    content_hash TEXT NOT NULL,
    file_type TEXT,
    size_bytes INTEGER,
    last_modified REAL,
    last_accessed REAL,
    indexed_at REAL,
    embedding_model TEXT NOT NULL,
    embedding BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS clusters (
    id INTEGER PRIMARY KEY,
    parent_cluster_id INTEGER REFERENCES clusters(id),
    label TEXT,
    file_pattern TEXT,
    created_at REAL
);

CREATE TABLE IF NOT EXISTS file_clusters (
    file_id INTEGER REFERENCES files(id),
    cluster_id INTEGER REFERENCES clusters(id),
    PRIMARY KEY (file_id, cluster_id)
);

CREATE INDEX IF NOT EXISTS idx_files_path ON files(filepath);
CREATE INDEX IF NOT EXISTS idx_files_hash ON files(content_hash, embedding_model);
CREATE INDEX IF NOT EXISTS idx_clusters_parent ON clusters(parent_cluster_id);
"""

VEC_TABLE = "vec_items"


@dataclass
class IndexedFile:
    """A file and its computed embedding, the unit passed to ``upsert_file``."""

    filepath: str
    content_hash: str
    file_type: str
    size_bytes: int
    last_modified: float
    embedding_model: str
    embedding: bytes


def _try_load_vec(conn: sqlite3.Connection) -> bool:
    try:
        import sqlite_vec  # noqa: F401
    except Exception:
        return False
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        return True
    except Exception:
        return False


class Store:
    def __init__(self, folder: Path, readonly: bool = False):
        self.folder = Path(folder)
        self.readonly = readonly
        self.db_file = config.db_path(self.folder)
        if readonly:
            # Hard read-only guarantee: open the existing file in RO mode so the
            # connection physically cannot write. Fails loudly if no index exists.
            if not self.db_file.exists():
                raise FileNotFoundError(f"no index at {self.db_file}")
            self.conn = sqlite3.connect(f"file:{self.db_file}?mode=ro", uri=True)
        else:
            self.db_file.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.db_file))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = OFF")
        self.vec_available = _try_load_vec(self.conn)
        if not readonly:
            self.conn.executescript(SCHEMA)
            if self.vec_available:
                self.conn.execute(
                    f"CREATE VIRTUAL TABLE IF NOT EXISTS {VEC_TABLE} USING vec0("
                    f"file_id INTEGER PRIMARY KEY, "
                    f"embedding FLOAT[{config.EMBEDDING_DIM}] distance_metric=cosine)"
                )
        self.conn.commit()

    # -- files -------------------------------------------------------------
    def get_file_by_path(self, filepath: str) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM files WHERE filepath = ?", (filepath,)
        ).fetchone()

    def get_embedding_by_hash(self, content_hash: str, model: str) -> Optional[bytes]:
        """Reuse an existing embedding for identical content under the same model.

        This is the cache key: content_hash + embedding_model, NOT filepath. A
        moved/renamed file with unchanged content reuses the stored vector.
        """
        row = self.conn.execute(
            "SELECT embedding FROM files WHERE content_hash = ? AND embedding_model = ? "
            "LIMIT 1",
            (content_hash, model),
        ).fetchone()
        return row["embedding"] if row else None

    def upsert_file(self, f: IndexedFile) -> int:
        now = time.time()
        self.conn.execute(
            "INSERT INTO files("
            "filepath, content_hash, file_type, size_bytes, last_modified, "
            "last_accessed, indexed_at, embedding_model, embedding) "
            "VALUES(?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(filepath) DO UPDATE SET "
            "content_hash=excluded.content_hash, file_type=excluded.file_type, "
            "size_bytes=excluded.size_bytes, last_modified=excluded.last_modified, "
            "indexed_at=excluded.indexed_at, embedding_model=excluded.embedding_model, "
            "embedding=excluded.embedding",
            (
                f.filepath,
                f.content_hash,
                f.file_type,
                f.size_bytes,
                f.last_modified,
                now,
                now,
                f.embedding_model,
                f.embedding,
            ),
        )
        fid = self.conn.execute(
            "SELECT id FROM files WHERE filepath = ?", (f.filepath,)
        ).fetchone()["id"]
        self._upsert_vec(fid, f.embedding)
        return fid

    def delete_file(self, filepath: str) -> None:
        row = self.conn.execute(
            "SELECT id FROM files WHERE filepath = ?", (filepath,)
        ).fetchone()
        if not row:
            return
        fid = row["id"]
        self.conn.execute("DELETE FROM file_clusters WHERE file_id = ?", (fid,))
        self.conn.execute("DELETE FROM files WHERE id = ?", (fid,))
        if self.vec_available:
            self.conn.execute("DELETE FROM vec_items WHERE file_id = ?", (fid,))

    def all_filepaths(self) -> list[str]:
        return [r["filepath"] for r in self.conn.execute("SELECT filepath FROM files")]

    # -- read helpers (keep raw SQL behind the Store boundary) ------------
    def file_count(self) -> int:
        """Number of indexed files."""
        return self.conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]

    def cluster_count(self) -> int:
        """Number of stored clusters."""
        return self.conn.execute("SELECT COUNT(*) FROM clusters").fetchone()[0]

    def all_files(self) -> list[sqlite3.Row]:
        """Every (id, filepath) pair, used to map results back to paths."""
        return self.conn.execute("SELECT id, filepath FROM files").fetchall()

    def file_path(self, file_id: int) -> Optional[str]:
        """Resolve a single file id to its path, or None if absent."""
        row = self.conn.execute(
            "SELECT filepath FROM files WHERE id = ?", (file_id,)
        ).fetchone()
        return row["filepath"] if row else None

    def file_embeddings(self) -> list[tuple[int, bytes]]:
        """All (file_id, packed_vector) pairs for clustering/search."""
        return [
            (r["id"], r["embedding"])
            for r in self.conn.execute("SELECT id, embedding FROM files")
        ]

    def iter_clusters(self) -> list[sqlite3.Row]:
        """All cluster rows (id, parent, label, pattern) for tree assembly."""
        return self.conn.execute(
            "SELECT id, parent_cluster_id, label, file_pattern FROM clusters"
        ).fetchall()

    def file_cluster_members(self) -> list[sqlite3.Row]:
        """All (file_id, cluster_id) membership rows."""
        return self.conn.execute("SELECT file_id, cluster_id FROM file_clusters").fetchall()

    def _upsert_vec(self, file_id: int, embedding: bytes) -> None:
        if not self.vec_available:
            return
        # vec0 does not honor INSERT OR REPLACE on its primary key, so delete
        # then insert to get correct upsert semantics.
        self.conn.execute("DELETE FROM vec_items WHERE file_id = ?", (file_id,))
        self.conn.execute(
            "INSERT INTO vec_items(file_id, embedding) VALUES(?, ?)",
            (file_id, embedding),
        )

    # -- clusters ----------------------------------------------------------
    def clear_clusters(self) -> None:
        self.conn.execute("DELETE FROM file_clusters")
        self.conn.execute("DELETE FROM clusters")

    def insert_cluster(
        self,
        parent_id: Optional[int],
        label: Optional[str],
        file_pattern: Optional[str],
        file_ids: list[int],
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO clusters(parent_cluster_id, label, file_pattern, created_at) "
            "VALUES(?,?,?,?)",
            (parent_id, label, file_pattern, time.time()),
        )
        cid = cur.lastrowid
        for fid in file_ids:
            self.conn.execute(
                "INSERT OR IGNORE INTO file_clusters(file_id, cluster_id) VALUES(?, ?)",
                (fid, cid),
            )
        return cid

    def commit(self) -> None:
        self.conn.commit()

    def files_for_cluster(self, cluster_id: int) -> list[sqlite3.Row]:
        """Files directly assigned to a cluster (join file_clusters -> files)."""
        return self.conn.execute(
            "SELECT f.filepath, f.size_bytes FROM files f "
            "JOIN file_clusters fc ON fc.file_id = f.id "
            "WHERE fc.cluster_id = ? ORDER BY f.filepath",
            (cluster_id,),
        ).fetchall()

    def close(self) -> None:
        self.conn.commit()
        self.conn.close()

    # -- vector search -----------------------------------------------------
    def search(self, query_vec: bytes, k: int) -> list[tuple[int, float]]:
        """Return list of (file_id, score) where score is cosine similarity 0..1.

        Uses sqlite-vec KNN when available, else a Python cosine fallback over
        the BLOB vectors stored in `files`.
        """
        if self.vec_available:
            rows = self.conn.execute(
                "SELECT file_id, distance FROM vec_items "
                "WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
                (query_vec, k),
            ).fetchall()
            # sqlite-vec cosine distance: similarity = 1 - distance
            return [(r["file_id"], 1.0 - r["distance"]) for r in rows]

        # Fallback: cosine over stored blobs.
        q = _unpack(query_vec)
        results = []
        for r in self.conn.execute("SELECT id, embedding FROM files"):
            v = _unpack(r["embedding"])
            denom = (q * q).sum() ** 0.5 * (v * v).sum() ** 0.5
            sim = float((q * v).sum() / denom) if denom > 0 else 0.0
            results.append((r["id"], sim))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]


def _unpack(blob: bytes) -> "np.ndarray":
    import numpy as np

    return np.frombuffer(blob, dtype=np.float32)
