"""Export the cluster tree to JSON or Markdown."""

import json
import os
import tempfile
from pathlib import Path

import click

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


def export(folder: str | Path, fmt: str, output: str) -> str:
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

    out_path = Path(output)
    try:
        # Write to a temp file in the same directory, then atomically replace,
        # so a failure (disk full, permission denied) never truncates output.
        fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, out_path)
    except OSError as exc:
        raise click.ClickException(f"Cannot write export to {output}: {exc}") from exc
    return content
