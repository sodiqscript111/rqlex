"""Export the cluster tree to JSON or Markdown."""

import json
from pathlib import Path

from .tree import load_tree


def _node_to_dict(node: dict) -> dict:
    return {
        "label": node.get("label") or node.get("file_pattern") or "(unlabeled)",
        "file_pattern": node.get("file_pattern"),
        "files": node.get("files", []),
        "children": [_node_to_dict(c) for c in node.get("children", [])],
    }


def to_json(roots: list[dict]) -> str:
    return json.dumps([_node_to_dict(r) for r in roots], indent=2, ensure_ascii=False)


def _md_node(node: dict, depth: int, out: list[str]) -> None:
    indent = "  " * depth
    title = node.get("label") or node.get("file_pattern") or "(unlabeled)"
    out.append(f"{indent}- **{title}**")
    for child in node.get("children", []):
        _md_node(child, depth + 1, out)
    for f in node.get("files", []):
        out.append(f"{indent}  - `{f}`")


def to_markdown(roots: list[dict]) -> str:
    out: list[str] = ["# reqlex cluster tree", ""]
    for r in roots:
        _md_node(r, 0, out)
    return "\n".join(out)


def export(folder, fmt: str, output: str) -> str:
    from .db import Store

    store = Store(Path(folder))
    try:
        roots = load_tree(store, Path(folder))
    finally:
        store.close()

    if fmt == "json":
        content = to_json(roots)
    elif fmt == "markdown":
        content = to_markdown(roots)
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    Path(output).write_text(content, encoding="utf-8")
    return content
