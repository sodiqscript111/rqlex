"""Hierarchical clustering + LLM labeling.

Uses scikit-learn AgglomerativeClustering with a distance threshold (not a
fixed cluster count) and cosine metric / average linkage. AgglomerativeClustering
always builds the *full* linkage tree; `distance_threshold` defines where to
*cut* it. We cut the tree so that only merges with distance < threshold nest,
producing a genuinely nested forest (multiple top-level clusters, each possibly
containing sub-clusters).

LLM labeling is applied to the top-level clusters (the cut roots) to keep the
number of model calls proportional to the number of top-level groups rather
than to every internal node -- important on large folders. Sub-clusters are
shown with their shared filename pattern.
"""

import logging
from pathlib import Path
from typing import Optional, Protocol

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from . import extractor
from .db import Store

logger = logging.getLogger("reqlex")


class Labeler(Protocol):
    def label(self, context: str) -> str:
        """Return a short label derived from ``context``.

        Implementations may raise ``LabelerUnavailable`` (or another
        ``RuntimeError`` subclass) when the backend is unreachable.
        """
        ...


def _build_context_for_paths(paths: list[str], max_files: int = 15) -> str:
    parts = []
    for p in paths[:max_files]:
        try:
            data = Path(p).read_text(encoding="utf-8", errors="ignore")[:200].replace(
                "\n", " "
            )
        except OSError:
            data = ""
        parts.append(f"- {Path(p).name}\n  {data}")
    more = len(paths) - max_files
    if more > 0:
        parts.append(f"... and {more} more files")
    return "\n".join(parts)


def _shared_pattern(file_ids: list[int], store: Store) -> Optional[str]:
    names = []
    for fid in file_ids:
        filepath = store.file_path(fid)
        if filepath:
            names.append(Path(filepath).name)
    if not names:
        return None
    exts = {Path(n).suffix for n in names}
    if len(exts) == 1 and next(iter(exts)):
        return "*" + next(iter(exts))
    return None


def run_clustering(folder: str | Path, labeler: Optional[Labeler], threshold: float) -> dict:
    store = Store(Path(folder))
    try:
        rows = store.file_embeddings()
        if not rows:
            logger.warning("No indexed files to cluster. Run `reqlex index` first.")
            return {"clusters": 0, "labeled": 0, "nested": False, "top_level": 0}

        file_ids = [r[0] for r in rows]
        X = np.stack(
            [np.frombuffer(r[1], dtype=np.float32) for r in rows]
        )
        n = len(file_ids)
        store.clear_clusters()

        if n == 1:
            store.insert_cluster(None, None, None, [file_ids[0]])
            store.commit()
            return {"clusters": 1, "labeled": 0, "nested": False, "top_level": 1}

        ac = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=threshold,
            metric="cosine",
            linkage="average",
        )
        ac.fit(X)
        children = ac.children_
        distances = ac.distances_
        n_leaves = ac.n_leaves_

        class Node:
            __slots__ = ("children", "is_leaf", "distance")

            def __init__(self, is_leaf, children=None, distance=None):
                self.is_leaf = is_leaf
                self.children = children or []
                self.distance = distance

        nodes = {i: Node(is_leaf=True) for i in range(n_leaves)}
        for idx, (left, right) in enumerate(children):
            nodes[n_leaves + idx] = Node(
                is_leaf=False, children=[left, right], distance=distances[idx]
            )
        leaf_files = {i: file_ids[i] for i in range(n_leaves)}

        def descendant_files(nid: int) -> list[int]:
            node = nodes[nid]
            if node.is_leaf:
                return [leaf_files[nid]]
            out: list[int] = []
            for c in node.children:
                out.extend(descendant_files(c))
            return out

        # Cut the tree at the threshold. A merge with distance >= threshold is
        # CUT: that node's children become separate top-level clusters (the node
        # itself does not aggregate them). A merge with distance < threshold is
        # KEPT: the node aggregates its children into one cluster.
        def build(nid: int) -> list[dict]:
            node = nodes[nid]
            if node.is_leaf:
                return [{"nid": nid, "leaf": True}]
            children_clusters: list[dict] = []
            for c in node.children:
                children_clusters.extend(build(c))
            if node.distance is not None and node.distance >= threshold:
                return children_clusters
            return [{"nid": nid, "leaf": False, "children": children_clusters}]

        root = n_leaves + len(children) - 1
        roots = build(root)

        # Pre-fetch file paths once so concurrent labeling doesn't share the
        # SQLite connection across threads.
        fid_to_path = {r["id"]: r["filepath"] for r in store.all_files()}

        def context_for(nid: int) -> str:
            paths = [fid_to_path.get(f, "?") for f in descendant_files(nid)]
            return _build_context_for_paths(paths)

        # Label only top-level clusters, in parallel, to keep LLM calls
        # proportional to the number of top-level groups. Sub-clusters are shown
        # via their shared filename pattern.
        labels: dict[int, str] = {}
        top_nodes = [r for r in roots if not r["leaf"]]
        if labeler is not None and top_nodes:
            import concurrent.futures

            def _label_node(node: dict):
                lab = labeler.label(context_for(node["nid"])) or ""
                return node["nid"], lab

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                for nid, lab in ex.map(_label_node, top_nodes):
                    if lab:
                        labels[nid] = lab

        labeled = len(labels)

        def store_node(d: dict, parent_db_id: Optional[int], is_top: bool) -> int:
            nid = d["nid"]
            files = descendant_files(nid)
            if d["leaf"]:
                return store.insert_cluster(parent_db_id, None, None, [leaf_files[nid]])
            label = labels.get(nid) if is_top else None
            cid = store.insert_cluster(
                parent_db_id,
                label,
                _shared_pattern(files, store),
                [],
            )
            for c in d.get("children", []):
                store_node(c, cid, False)
            return cid

        for r in roots:
            store_node(r, None, True)

        total = store.cluster_count()
        nested = len(roots) > 1 or (roots and not roots[0]["leaf"])
        store.commit()
        return {
            "clusters": total,
            "labeled": labeled,
            "nested": nested,
            "top_level": len(roots),
        }
    except Exception:
        # clear_clusters() already ran a DELETE at the start; if clustering or
        # labeling fails, roll back so any previously-stored clusters survive
        # instead of being committed to an empty state.
        store.conn.rollback()
        raise
    finally:
        store.close()
