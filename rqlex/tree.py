"""Tree construction + terminal rendering for the cluster hierarchy."""

import logging
from collections import defaultdict
from pathlib import Path
from typing import Optional

from .db import Store

logger = logging.getLogger("reqlex")

MAX_PATH_LEN = 90


def _rel(path: str, root: Optional[Path]) -> str:
    if root is None:
        return path
    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return path


def _clip(s: str, max_len: int = MAX_PATH_LEN) -> str:
    if len(s) <= max_len:
        return s
    keep = max_len // 2 - 1
    return s[:keep] + "\u2026" + s[-keep:]


def load_tree(store: Store, root: Optional[Path] = None) -> list[dict]:
    """Return the list of root cluster nodes as nested dicts.

    Each node: {id, label, file_pattern, children: [node...], files: [path...]}.
    Files are attached only at leaf clusters; internal nodes group children.
    When `root` is given, file paths are shown relative to it.
    """
    clusters = {
        r["id"]: {
            "id": r["id"],
            "label": r["label"],
            "file_pattern": r["file_pattern"],
            "children": [],
            "files": [],
        }
        for r in store.conn.execute(
            "SELECT id, parent_cluster_id, label, file_pattern FROM clusters"
        )
    }
    children_map = defaultdict(list)
    for cid, c in clusters.items():
        p = store.conn.execute(
            "SELECT parent_cluster_id FROM clusters WHERE id = ?", (cid,)
        ).fetchone()["parent_cluster_id"]
        if p is not None:
            children_map[p].append(cid)

    fc = defaultdict(list)
    for r in store.conn.execute("SELECT file_id, cluster_id FROM file_clusters"):
        fc[r["cluster_id"]].append(r["file_id"])
    fp = {r["id"]: r["filepath"] for r in store.conn.execute("SELECT id, filepath FROM files")}

    for cid, c in clusters.items():
        for child_id in children_map.get(cid, []):
            c["children"].append(clusters[child_id])
        c["files"] = [_rel(fp.get(fid, "?"), root) for fid in fc.get(cid, [])]

    roots = [c for cid, c in clusters.items() if not _has_parent(store, cid)]
    return roots


def _has_parent(store: Store, cid: int) -> bool:
    return (
        store.conn.execute(
            "SELECT parent_cluster_id FROM clusters WHERE id = ?", (cid,)
        ).fetchone()["parent_cluster_id"]
        is not None
    )


def _label_of(node: dict) -> str:
    if node.get("label"):
        return node["label"]
    if node.get("file_pattern"):
        return node["file_pattern"]
    if node["files"]:
        from pathlib import Path

        return Path(node["files"][0]).name
    return "(unlabeled)"


def _descendant_file_count(node: dict) -> int:
    n = len(node.get("files", []))
    for c in node.get("children", []):
        n += _descendant_file_count(c)
    return n


def _count_tag(node: dict) -> str:
    n = _descendant_file_count(node)
    if not n:
        return ""
    return f"  ({n} file{'s' if n != 1 else ''})"


def render_text(roots: list[dict]) -> str:
    lines: list[str] = []

    def walk(node: dict, prefix: str, is_last: bool) -> None:
        connector = "└── " if is_last else "├── "
        tag = _count_tag(node)
        lines.append(f"{prefix}{connector}{_label_of(node)}{tag}")
        child_prefix = prefix + ("    " if is_last else "│   ")
        children = node["children"]
        files = node["files"]
        for i, child in enumerate(children):
            walk(child, child_prefix, i == len(children) - 1 and not files)
        for i, f in enumerate(files):
            connector = "└── " if (i == len(files) - 1) else "├── "
            lines.append(f"{child_prefix}{connector}{_clip(f)}")

    for i, root in enumerate(roots):
        tag = _count_tag(root)
        lines.append(f"{_label_of(root)}{tag}")
        child_prefix = ""
        children = root["children"]
        files = root["files"]
        for j, child in enumerate(children):
            walk(child, "", j == len(children) - 1 and not files)
        for j, f in enumerate(files):
            connector = "└── " if (j == len(files) - 1) else "├── "
            lines.append(f"{connector}{_clip(f)}")
    return "\n".join(lines)
