"""Interactive TUI browser for the cluster index (textual).

Read-only by construction: it opens the index with Store(readonly=True), which
physically cannot write. Tree data comes from tree.load_tree (reused, not
reimplemented); file lists come from Store.files_for_cluster; search reuses
search_mod.search with the same read-only connection.
"""

import logging
from pathlib import Path
from typing import Optional

from rich.text import Text

logger = logging.getLogger("reqlex")

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.widgets import Tree, DataTable, Header, Footer, Input

from . import config
from .db import Store
from .embedder import LocalEmbedder
from .tree import load_tree, rich_label, ClusterNode, _label_of
from .semantic_search import semantic_search
from .clusterer import Labeler


def _fmt_size(n: Optional[int]) -> str:
    if n is None:
        return "-"
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024:
            return f"{size:.0f} {unit}"
        size /= 1024
    return f"{size:.0f} PB"


class BrowseApp(App):
    CSS = """
    #tree { width: 38%; height: 1fr; }
    #files { width: 62%; height: 1fr; }
    #search { dock: bottom; }
    .hidden { display: none; }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("escape", "quit", "Quit"),
        Binding("/", "search", "Search"),
        Binding("tab", "switch_focus", "Switch pane"),
    ]

    def __init__(self, folder: Path, store: Store):
        super().__init__()
        self.folder = folder
        self.store = store
        self.roots = load_tree(store, folder)
        self._embedder = None  # lazy: only loaded on first search (avoids slow start)
        self._current_paths: list[str] = []

    def ensure_embedder(self) -> LocalEmbedder:
        """Lazily construct and cache the embedding model on first use.

        Kept as an explicit method (not a property) so the model download/load
        side effect is visible at the call site rather than hidden behind a
        plain attribute access.
        """
        if self._embedder is None:
            self._embedder = LocalEmbedder(config.EMBEDDING_MODEL)
        return self._embedder

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            yield Tree("clusters", id="tree")
            yield DataTable(id="files", cursor_type="row")
        yield Input(placeholder="search query, then Enter (Esc to cancel)", id="search")
        yield Footer()

    def on_mount(self) -> None:
        tree = self.query_one("#tree", Tree)
        tree.show_root = False
        self._populate_tree(tree.root, self.roots)
        self.query_one("#search", Input).display = False
        if self.roots:
            self._show_cluster_files(self.roots[0])

    # -- tree building -----------------------------------------------------
    def _node_label(self, node: ClusterNode) -> Text:
        return rich_label(node, 60)

    def _populate_tree(self, parent: "Tree", nodes: list[ClusterNode]) -> None:
        for n in nodes:
            child = parent.add(self._node_label(n), data={"kind": "cluster", "node": n})
            self._populate_tree(child, n["children"])

    # -- right pane --------------------------------------------------------
    def _show_cluster_files(self, node: dict) -> None:
        dt = self.query_one("#files", DataTable)
        dt.clear(columns=True)
        dt.add_column("size", width=10)
        dt.add_column("filepath")
        self._current_paths = []
        rows = self.store.files_for_cluster(node["id"])
        if not rows:
            dt.add_row("-", "(no direct files; contains sub-clusters)")
        for r in rows:
            dt.add_row(_fmt_size(r["size_bytes"]), r["filepath"])
            self._current_paths.append(r["filepath"])
        self.sub_title = f"Files in cluster: {_label_of(node)[:70]}"
        self._mode = "cluster"

    def _show_search_results(self, query: str, results: list) -> None:
        dt = self.query_one("#files", DataTable)
        dt.clear(columns=True)
        dt.add_column("score", width=8)
        dt.add_column("filepath")
        self._current_paths = []
        if not results:
            dt.add_row("-", "(no matches)")
        for path, score in results:
            dt.add_row(f"{score:.3f}", path)
            self._current_paths.append(path)
        self.sub_title = f"Search results: {query}"
        self._mode = "search"

    # -- events ------------------------------------------------------------
    def on_tree_node_highlighted(self, event: Tree.NodeHighlighted) -> None:
        data = event.node.data
        if isinstance(data, dict) and data.get("kind") == "cluster":
            self._show_cluster_files(data["node"])

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        idx = event.cursor_row
        if 0 <= idx < len(self._current_paths):
            self._select_file(self._current_paths[idx])

    def on_input_submitted(self, event: Input.Submitted) -> None:
        query = event.value.strip()
        self.query_one("#search", Input).display = False
        self.set_focus(self.query_one("#tree", Tree))
        if not query:
            return
        results = semantic_search(
            self.folder, self.ensure_embedder(), query, top_k=50, store=self.store
        )
        self._show_search_results(query, results)

    # -- actions / key handling -------------------------------------------
    def action_search(self) -> None:
        inp = self.query_one("#search", Input)
        inp.display = True
        inp.value = ""
        self.set_focus(inp)

    def action_switch_focus(self) -> None:
        tree = self.query_one("#tree", Tree)
        files = self.query_one("#files", DataTable)
        if self.focused is tree:
            self.set_focus(files)
        else:
            self.set_focus(tree)

    def action_quit(self) -> None:
        # Esc first cancels an open search input instead of quitting.
        search_box = self.query_one("#search", Input)
        if search_box.display:
            search_box.display = False
            self.set_focus(self.query_one("#tree", Tree))
            return
        self.exit()

    def _select_file(self, path: str) -> None:
        copied = False
        try:
            import pyperclip

            pyperclip.copy(path)
            copied = True
        except Exception:
            logger.warning("Clipboard copy skipped: pyperclip is not installed.")
            copied = False
        self.sub_title = f"Selected: {path}"
        self.notify(
            ("Copied to clipboard: " if copied else "Path (copy manually): ") + path,
            timeout=5,
        )

    def on_unmount(self) -> None:
        try:
            self.store.close()
        except Exception:
            logger.warning("Failed to close the Store on unmount.")
