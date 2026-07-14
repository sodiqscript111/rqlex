"""reqlex command-line interface."""

import click
import sys
from pathlib import Path
from typing import Optional

from . import config, exporter, semantic_search as search_mod, tree as tree_mod
from .clusterer import Labeler, run_clustering
from .embedder import LocalEmbedder
from .indexer import index_folder
from .labeler import LabelerUnavailable, OllamaLabeler, OllamaUnavailable
from .openai_labeler import OpenAIUnavailable
from .logutil import get_logger, setup_logging


def _embedder() -> LocalEmbedder:
    return LocalEmbedder(config.EMBEDDING_MODEL)


def _build_labeler(
    labeler: str, model: str | None, openai_key: str | None
) -> Optional[Labeler]:
    """Construct a Labeler from CLI choices, or None for 'none'/'--no-label'.

    Raises click.ClickException on misconfiguration (e.g. missing OpenAI key),
    so callers stay thin and consistent.
    """
    if labeler == "none":
        return None
    if labeler == "ollama":
        m = model or config.OLLAMA_MODEL
        return OllamaLabeler(model=m)
    if labeler == "openai":
        from .openai_labeler import OpenAILabeler, OpenAIUnavailable

        m = model or "gpt-4o-mini"
        if not openai_key:
            raise click.ClickException(
                "OpenAI labeler requires --openai-key or the OPENAI_API_KEY env var."
            )
        try:
            return OpenAILabeler(api_key=openai_key, model=m)
        except OpenAIUnavailable as exc:
            raise click.ClickException(str(exc)) from exc
    if labeler == "fake":
        from .labeler import FakeLabeler

        return FakeLabeler()
    raise click.ClickException(f"Unknown labeler: {labeler}")


@click.group()
@click.option("--verbose", is_flag=True, help="Enable debug logging.")
def cli(verbose: bool):
    # Windows consoles default to a non-UTF8 codec; force UTF-8 so file
    # paths / labels with non-ASCII characters never crash rendering.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        get_logger().warning("Could not reconfigure stdout/stderr to UTF-8.")
    setup_logging(verbose)


@cli.command()
@click.argument("folder", type=click.Path(exists=True, file_okay=True, dir_okay=True))
def index(folder: str):
    """Walk, extract, embed (cached), and store files in FOLDER."""
    log = get_logger()
    embedder = _embedder()
    stats = index_folder(Path(folder), embedder)
    log.info(
        "Index complete: %d newly embedded, %d reused from cache, "
        "%d skipped (unchanged mtime/size), %d skipped (unsupported).",
        stats["indexed"], stats["reused"],
        stats["skipped_unchanged"], stats["skipped_unsupported"],
    )
    click.echo(
        f"Indexed {Path(folder)}: "
        f"{stats['indexed']} embedded, {stats['reused']} reused, "
        f"{stats['skipped_unchanged']} unchanged, "
        f"{stats['skipped_unsupported']} unsupported."
    )


@cli.command()
@click.option("--folder", type=click.Path(exists=True), default=".", show_default=True)
@click.option("--threshold", type=float, default=config.DEFAULT_DISTANCE_THRESHOLD,
              show_default=True, help="Cosine distance threshold for merging.")
@click.option("--labeler", type=click.Choice(["ollama", "openai", "fake", "none"]),
              default="ollama", show_default=True,
              help="Which backend produces cluster labels.")
@click.option("--model", default=None,
              help="Model name (Ollama or OpenAI). Defaults per backend.")
@click.option("--openai-key", default=None, envvar="OPENAI_API_KEY",
              help="OpenAI API key (or set OPENAI_API_KEY). Never stored in source.")
@click.option("--no-label", is_flag=True, help="Cluster only; skip LLM labeling.")
def cluster(folder: str, threshold: float, labeler: str, model: str | None,
            openai_key: str | None, no_label: bool):
    """Run hierarchical clustering (+ labeling) over indexed files."""
    log = get_logger()
    lab = _build_labeler("none" if no_label else labeler, model, openai_key)
    try:
        stats = run_clustering(Path(folder), lab, threshold)
    except LabelerUnavailable as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(
        f"Clustering done: {stats['clusters']} clusters "
        f"({stats['labeled']} labeled, {stats['top_level']} top-level), "
        f"nested={stats['nested']}."
    )
    if not stats["nested"]:
        log.warning(
            "Result is flat (no sub-clusters). Lower --threshold to merge more, "
            "or raise it for fewer merges."
        )


@cli.command()
@click.option("--folder", type=click.Path(exists=True), default=".", show_default=True)
@click.option("--threshold", type=float, default=config.DEFAULT_DISTANCE_THRESHOLD,
              show_default=True, help="Cosine distance threshold for merging.")
@click.option("--labeler", type=click.Choice(["ollama", "openai", "fake", "none"]),
              default="ollama", show_default=True,
              help="Which backend produces cluster labels.")
@click.option("--model", default=None,
              help="Model name (Ollama or OpenAI). Defaults per backend.")
@click.option("--openai-key", default=None, envvar="OPENAI_API_KEY",
              help="OpenAI API key (or set OPENAI_API_KEY). Never stored in source.")
@click.option("--no-label", is_flag=True, help="Cluster only; skip LLM labeling.")
def organize(folder: str, threshold: float, labeler: str, model: str | None,
             openai_key: str | None, no_label: bool):
    """Index, cluster, and label FOLDER in one step (point at a folder and go)."""
    # 1) Index (incremental; reuses cached embeddings on re-runs).
    embedder = _embedder()
    idx = index_folder(Path(folder), embedder)
    click.echo(
        f"Indexed {Path(folder)}: {idx['indexed']} embedded, {idx['reused']} reused, "
        f"{idx['skipped_unchanged']} unchanged, {idx['skipped_unsupported']} unsupported."
    )
    if (
        idx["indexed"] == 0
        and idx["reused"] == 0
        and idx["skipped_unchanged"] == 0
    ):
        click.echo("No embeddable files found in this folder.")
        return

    # 2) Cluster + label (same pipeline as `reqlex cluster`).
    lab = _build_labeler("none" if no_label else labeler, model, openai_key)
    try:
        stats = run_clustering(Path(folder), lab, threshold)
    except LabelerUnavailable as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(
        f"Organized: {stats['clusters']} clusters "
        f"({stats['labeled']} labeled, {stats['top_level']} top-level), "
        f"nested={stats['nested']}. Try `reqlex browse --folder '{folder}'`."
    )
    if not stats["nested"]:
        get_logger().warning(
            "Result is flat (no sub-clusters). Lower --threshold to merge more, "
            "or raise it for fewer merges."
        )


@cli.command()
@click.option("--folder", type=click.Path(exists=True), default=".", show_default=True)
@click.option("--top-level", is_flag=True, help="Show only top-level clusters.")
@click.option("--width", type=int, default=80, show_default=True,
              help="Max cluster-label width (word-boundary truncated, ellipsis appended).")
@click.option("--ascii", "use_ascii", is_flag=True,
              help="Use the plain-ASCII renderer instead of rich (Unicode tree).")
def tree(folder: str, top_level: bool, width: int, use_ascii: bool):
    """Render the labeled cluster tree to the terminal."""
    from .db import Store

    store = Store(Path(folder))
    try:
        roots = tree_mod.load_tree(store, Path(folder))
    finally:
        store.close()
    if not roots:
        click.echo("No clusters yet. Run `reqlex cluster` first.")
        return
    if use_ascii:
        if top_level:
            click.echo(tree_mod.render_top_level(roots))
        else:
            click.echo(tree_mod.render_text(roots))
    else:
        tree_mod.print_rich(roots, width=width, top_level=top_level)


@cli.command()
@click.argument("query")
@click.option("--folder", type=click.Path(exists=True), default=".", show_default=True)
@click.option("--top-k", type=int, default=10, show_default=True)
def search(query: str, folder: str, top_k: int):
    """Embed QUERY and return the top-ranked file paths."""
    embedder = _embedder()
    results = search_mod.semantic_search(Path(folder), embedder, query, top_k)
    if not results:
        click.echo("No matches (or nothing indexed).")
        return
    for path, score in results:
        click.echo(f"{score:.3f}  {path}")


@cli.command()
@click.option("--folder", type=click.Path(exists=True), default=".", show_default=True)
@click.option("--format", "fmt", type=click.Choice(["json", "markdown"]),
              default="markdown", show_default=True)
@click.option("--output", required=True, help="Path to write the export file.")
def export(folder: str, fmt: str, output: str):
    """Dump the cluster tree to a JSON or Markdown file."""
    content = exporter.export(Path(folder), fmt, output)
    click.echo(f"Exported {fmt} tree ({len(content)} bytes) to {output}")


@cli.command()
@click.option("--folder", type=click.Path(exists=True), default=".", show_default=True)
def browse(folder: str):
    """Open an interactive TUI to browse clusters and their files (read-only)."""
    from .browse import BrowseApp
    from .db import Store

    db_file = config.db_path(Path(folder))
    if not db_file.exists():
        raise click.ClickException(
            f"No index found for {folder}. Run `reqlex index` first."
        )
    store = Store(Path(folder), readonly=True)
    BrowseApp(Path(folder), store).run()


if __name__ == "__main__":
    cli()
