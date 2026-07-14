"""Tree construction + terminal rendering for the cluster hierarchy."""

import click
import logging
from collections import defaultdict
from pathlib import Path
from typing import Optional, TypedDict

from .db import Store

logger = logging.getLogger("reqlex")

try:
    from rich.console import Console
    from rich.text import Text
    from rich.tree import Tree

    _RICH_AVAILABLE = True
except Exception:  # pragma: no cover - rich is an optional display dependency
    _RICH_AVAILABLE = False

MAX_PATH_LEN = 90


class ClusterNode(TypedDict):
    """A node in the cluster hierarchy returned by ``load_tree``."""

    id: int
    label: Optional[str]
    file_pattern: Optional[str]
    parent: Optional[int]
    children: list["ClusterNode"]
    files: list[str]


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
    return s[:keep] + "..." + s[-keep:]


def _truncate_words(text: str, width: int) -> str:
    """Truncate to `width` chars, breaking on the nearest word boundary, `…`."""
    if len(text) <= width:
        return text
    if width <= 1:
        return "\u2026"
    cut = text[: width - 1].rsplit(" ", 1)[0].rstrip()
    if not cut:  # single long token with no space to break on
        cut = text[: width - 1]
    return cut + "\u2026"


def load_tree(store: Store, root: Optional[Path] = None) -> list[ClusterNode]:
    """Return the list of root cluster nodes as nested dicts.

    Each node: {id, label, file_pattern, parent, children: [node...], files: [path...]}.
    Files are attached only at leaf clusters; internal nodes group children.
    When `root` is given, file paths are shown relative to it.
    """
    clusters: dict[int, ClusterNode] = {}
    for r in store.iter_clusters():
        clusters[r["id"]] = {
            "id": r["id"],
            "label": r["label"],
            "file_pattern": r["file_pattern"],
            "parent": r["parent_cluster_id"],
            "children": [],
            "files": [],
        }
    children_map = defaultdict(list)
    for cid, c in clusters.items():
        p = c["parent"]
        if p is not None and p in clusters:
            children_map[p].append(cid)

    fc = defaultdict(list)
    for r in store.file_cluster_members():
        fc[r["cluster_id"]].append(r["file_id"])
    fp = {r["id"]: r["filepath"] for r in store.all_files()}

    for cid, c in clusters.items():
        for child_id in children_map.get(cid, []):
            c["children"].append(clusters[child_id])
        c["files"] = [_rel(fp.get(fid, "?"), root) for fid in fc.get(cid, [])]

    roots = [c for c in clusters.values() if c["parent"] is None]
    return roots


def _label_of(node: dict) -> str:
    if node.get("label"):
        return node["label"]
    pattern = node.get("file_pattern")
    if pattern:
        return f"[unlabeled] ({pattern})"
    if node["files"]:
        from pathlib import Path

        return f"[unlabeled] {Path(node['files'][0]).name}"
    return "[unlabeled]"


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


def render_top_level(roots: list[dict]) -> str:
    """One line per top-level cluster -- readable in a terminal."""
    lines = []
    for i, r in enumerate(roots, 1):
        count = _descendant_file_count(r)
        lines.append(f"{i:>3}. {_label_of(r)}  ({count} files)")
    return "\n".join(lines)


def render_text(roots: list[dict]) -> str:
    lines: list[str] = []

    def walk(node: dict, prefix: str, is_last: bool) -> None:
        connector = "`-- " if is_last else "|-- "
        tag = _count_tag(node)
        lines.append(f"{prefix}{connector}{_label_of(node)}{tag}")
        child_prefix = prefix + ("    " if is_last else "|   ")
        children = node["children"]
        files = node["files"]
        for i, child in enumerate(children):
            walk(child, child_prefix, i == len(children) - 1 and not files)
        for i, f in enumerate(files):
            connector = "`-- " if (i == len(files) - 1) else "|-- "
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
            connector = "`-- " if (j == len(files) - 1) else "|-- "
            lines.append(f"{connector}{_clip(f)}")
    return "\n".join(lines)


def rich_label(node: ClusterNode, width: int) -> "Text":
    """Build a rich Text: label (bold if labeled, red if unlabeled) + dim count."""
    t = Text()
    labeled = bool(node.get("label"))
    t.append(_truncate_words(_label_of(node), width), style="bold" if labeled else "red")
    n = _descendant_file_count(node)
    if n:
        t.append(f"  ({n} file{'s' if n != 1 else ''})", style="dim")
    return t


def _add_rich_node(parent: "Tree", node: ClusterNode, width: int, top_level: bool) -> None:
    branch = parent.add(rich_label(node, width))
    if top_level:
        return
    for child in node["children"]:
        _add_rich_node(branch, child, width, top_level)
    for f in node["files"]:
        branch.add(Text(_clip(f), style="cyan"))


def print_rich(roots: list[dict], width: int = 80, top_level: bool = False) -> None:
    """Render the cluster tree with rich (Unicode box-drawing + color)."""
    if not _RICH_AVAILABLE:
        # Hard fallback if rich is somehow missing: ASCII renderer.
        click.echo(render_top_level(roots) if top_level else render_text(roots))
        return
    console = Console()
    tree = Tree("[bold]reqlex clusters[/bold]")
    for root in roots:
        _add_rich_node(tree, root, width, top_level)
    console.print(tree)
