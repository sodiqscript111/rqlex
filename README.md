# reqlex

**reqlex** is a local-first, offline semantic file organizer and natural-language
search tool. Point it at any folder and it:

1. Reads every text/code file and embeds its *meaning* locally (no cloud, no API key required).
2. Groups related files into a **hierarchical cluster tree**.
3. Labels the top-level groups with short natural-language descriptions (via a local LLM, or OpenAI if you opt in).
4. Lets you **browse the tree** interactively and **search in plain English**.

Everything runs on your machine. The default path needs no internet and no API keys.
Index data lives in a single SQLite file next to your folder.

---

## Features

- **Offline embeddings** — `sentence-transformers` (`all-MiniLM-L6-v2`) runs locally on CPU.
- **Incremental indexing** — files are cached by `sha256(content)` + model, so re-runs skip unchanged files.
- **Hierarchical clustering** — agglomerative clustering with cosine distance produces a nested tree, not a fixed flat list.
- **LLM labeling** — the top-level clusters get 1–2 sentence descriptions (local Ollama by default; OpenAI optional).
- **Rich terminal display** — `reqlex tree` renders with `rich` (Unicode tree, truncated labels, dim file counts, unlabeled clusters flagged in red).
- **Interactive TUI** — `reqlex browse` is a full-screen `textual` app: collapsible cluster tree, file list, and in-app semantic search. It opens the index **read-only**.
- **Natural-language search** — embed a query and rank files by cosine similarity (sqlite-vec KNN, with a Python fallback).
- **Export** — dump the tree to JSON or Markdown.

---

## Requirements

- Python **3.11+** (developed on 3.13)
- Windows / macOS / Linux
- ~500 MB for the embedding model on first use (downloaded once by `sentence-transformers`)
- For local labeling (default): [Ollama](https://ollama.com) running with a model pulled (default `llama3.2`)
- For OpenAI labeling (optional): an OpenAI API key

---

## Installation

```bash
git clone https://github.com/sodiqscript111/rqlex.git
cd rqlex
pip install -e .
```

This installs the `reqlex` command plus its dependencies, including `rich==15.0.0`
and `textual==8.2.8`.

To use local labeling, also install and start Ollama and pull a model:

```bash
ollama pull llama3.2
```

---

## Quick start

```bash
# 1. Index a folder (walk, extract, embed, cache)
reqlex index --folder "C:\path\to\my-project"

# 2. Cluster + label (default: local Ollama)
reqlex cluster --folder "C:\path\to\my-project"

# 3. View the cluster tree
reqlex tree --folder "C:\path\to\my-project" --top-level

# 4. Search in plain English
reqlex search --folder "C:\path\to\my-project" "docker deployment config"

# 5. (Optional) Interactive browser
reqlex browse --folder "C:\path\to\my-project"
```

### One-shot: `reqlex organize`

If you just want to point at a folder and have it indexed + clustered + labeled
in a single command, use `organize` (it runs the `index` and `cluster` steps
above back-to-back):

```bash
reqlex organize --folder "C:\path\to\my-project"
```

---

## Commands

### `reqlex index`

Walk `FOLDER`, read supported text/code files, embed them locally, and store the
vectors + metadata. Re-running is incremental: unchanged files (same `sha256`
content + model) are reused from cache; only new or modified files are embedded.

```bash
reqlex index --folder FOLDER
```

### `reqlex organize`

Index, cluster, and label `FOLDER` in one step — a convenience wrapper around
`reqlex index` followed by `reqlex cluster`. Accepts the same options as
`cluster` (`--threshold`, `--labeler`, `--model`, `--openai-key`, `--no-label`).

```bash
reqlex organize --folder FOLDER [--threshold 0.6] [--labeler ollama] [--no-label]
```

`index` is incremental, so re-running `organize` on the same folder only embeds
new or changed files.

### `reqlex cluster`

Run hierarchical clustering over the indexed files and (optionally) label the
top-level clusters with an LLM.

```bash
reqlex cluster --folder FOLDER [--threshold 0.6] [--labeler ollama] [--no-label]
```

| Option | Default | Description |
| --- | --- | --- |
| `--folder` | `.` | Folder to cluster (must be indexed first). |
| `--threshold` | `0.6` | Cosine distance threshold for merging. **Lower** = more, smaller clusters; **higher** = fewer, larger clusters. |
| `--labeler` | `ollama` | One of `ollama`, `openai`, `fake`, `none`. |
| `--model` | backend default | Model name (Ollama or OpenAI). |
| `--openai-key` | — | OpenAI API key (or set `OPENAI_API_KEY`). Never stored in source. |
| `--no-label` | — | Cluster only; skip LLM labeling. |

Labeling notes:
- Only **top-level** clusters are labeled (to keep LLM calls bounded), concurrently (8 workers).
- Descriptions are 1–2 sentence natural-language summaries.
- `ollama` (default) calls `http://localhost:11434/api/generate` with model `llama3.2`.
- `openai` uses model `gpt-4o-mini` by default; requires `--openai-key` or `OPENAI_API_KEY`.
- `fake` is an offline stub (no network, no model) for testing the pipeline.

### `reqlex tree`

Render the labeled cluster tree to the terminal.

```bash
reqlex tree --folder FOLDER [--top-level] [--width 80] [--ascii]
```

| Option | Default | Description |
| --- | --- | --- |
| `--top-level` | off | Show only the top-level (depth-1) clusters, one branch each. |
| `--width` | `80` | Max cluster-label width. Labels are truncated on the **nearest word boundary** with a `…` suffix. |
| `--ascii` | off | Use the plain-ASCII renderer instead of `rich` (see *Display notes*). |

Output:
- Each cluster label is truncated to `--width` characters.
- The file count is shown as a dim/gray `(N files)` suffix, separate from the label color.
- **Unlabeled** clusters are rendered visibly in red as `[unlabeled] …` so the labeling gap is obvious instead of hidden.

### `reqlex search`

Embed `QUERY` and return the top-ranked file paths by cosine similarity.

```bash
reqlex search "docker deployment config" --folder FOLDER [--top-k 10]
```

### `reqlex export`

Dump the cluster tree to a file.

```bash
reqlex export --folder FOLDER --format markdown --output tree.md
reqlex export --folder FOLDER --format json    --output tree.json
```

### `reqlex browse`

Open an interactive, full-screen terminal browser. **Read-only** — it opens the
index with SQLite `mode=ro` and never writes to it.

```bash
reqlex browse --folder FOLDER
```

**Layout**
- **Left pane:** collapsible cluster tree (built from the same data loader as `reqlex tree`).
- **Right pane:** files in the currently highlighted cluster (`filepath` + `size_bytes`).
- **Bottom:** a search input (`/`) and a status/help bar.

**Key bindings**

| Key | Action |
| --- | --- |
| `↑` / `↓` (or `j` / `k`) | Move through the tree |
| `Enter` / `→` | Expand a cluster node |
| `←` | Collapse |
| `Tab` | Switch focus between the tree and the file list |
| `/` | Open the search input; submit to run semantic search (right pane becomes "Search results") |
| `Enter` (on a file) | Copy the absolute path to the clipboard (falls back to a prominent on-screen display if no clipboard library is available) |
| `q` / `Esc` | Quit (`Esc` first cancels an open search box) |

If no index exists for the folder, `browse` prints
`Error: No index found for … Run \`reqlex index\` first.` and exits — it never
crashes with a raw traceback.

---

## How it works

```
walker ──▶ extractor ──▶ embedder ──▶ db (SQLite + sqlite-vec)
                                        │
indexer (incremental, content-hash cache)
                                        │
clusterer (hierarchical agglomerative, cosine)
                                        │
labeler (top-level clusters only) ──▶ tree / browse / export / search
```

- **Embeddings** are computed with `all-MiniLM-L6-v2` (384 dimensions) and stored
  as packed floats. The cache key is `sha256(content)` + embedding model, so
  moved/renamed files with unchanged content reuse the stored vector.
- **Clustering** uses `scikit-learn` `AgglomerativeClustering` with average linkage
  and cosine distance, then recursively cuts the dendrogram at `--threshold` into a
  nested tree.
- **Vector search** uses the `sqlite-vec` extension for fast KNN; if the extension
  cannot load, reqlex falls back to computing cosine similarity in Python.

---

## Storage

All index data lives in a single SQLite file inside the indexed folder:

```
<folder>/.rqlex/index.db
```

It contains the `files`, `clusters`, and `file_clusters` tables plus a `sqlite-vec`
virtual table for embeddings. `browse` opens this file read-only.

---

## Display notes (important for Windows terminals)

`reqlex tree` renders with **rich**, which emits correct UTF-8 box-drawing
characters. For those to display, the terminal must be UTF-8:

- **Windows Terminal** (the modern default): UTF-8 by default — renders correctly.
- **Legacy conhost**: run `chcp 65001` first, or use the `--ascii` flag:

```bash
reqlex tree --folder FOLDER --top-level --ascii
```

The `--ascii` renderer is kept as a guaranteed, mojibake-free fallback.

---

## Configuration

Defaults live in `rqlex/config.py` and can be edited directly:

| Constant | Default | Meaning |
| --- | --- | --- |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local embedding model |
| `EMBEDDING_DIM` | `384` | Embedding vector size |
| `OLLAMA_URL` | `http://localhost:11434/api/generate` | Local LLM endpoint |
| `OLLAMA_MODEL` | `llama3.2` | Default local labeling model |
| `DEFAULT_DISTANCE_THRESHOLD` | `0.6` | Cluster merge distance |
| `MAX_EXTRACT_BYTES` | `4 * 1024 * 1024` | Skip files larger than 4 MB |
| `MAX_EMBED_CHARS` | `40000` | Truncate text sent to the embedder |

---

## Project layout

```
rqlex/
├── cli.py            # Click command surface (index/cluster/tree/search/export/browse)
├── walker.py         # Folder traversal
├── extractor.py      # Text/code extraction
├── embedder.py       # Local embedding (sentence-transformers)
├── db.py             # SQLite + sqlite-vec storage (read-only mode supported)
├── indexer.py        # Incremental indexing
├── clusterer.py      # Hierarchical clustering + labeling
├── labeler.py        # Ollama / Fake labelers (Labeler protocol)
├── openai_labeler.py # Optional OpenAI labeler
├── tree.py           # Tree loading + rich/ASCII rendering
├── search_mod.py     # Natural-language search
├── browse.py         # textual interactive TUI
├── exporter.py       # JSON / Markdown export
├── config.py         # Constants
├── protocols.py      # Typing protocols
└── logutil.py        # Logging setup
```

---

## Notes & caveats

- **OpenAI labeling needs a clear network path.** If a proxy is configured, OpenAI
  calls can fail with an SSL error; clear it first:
  ```powershell
  $env:HTTPS_PROXY=""; $env:HTTP_PROXY=""
  ```
- **Local labeling requires Ollama running** with the model pulled; otherwise
  `reqlex cluster` reports the labeler as unavailable.
- **`browse` is read-only by design** — it physically cannot modify `index.db`
  (opened with SQLite `mode=ro`).
