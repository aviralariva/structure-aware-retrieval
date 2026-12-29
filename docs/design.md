# Structure-Aware Retrieval: Design (Milestone 1)

Status: accepted (all recommendations adopted unless noted) · Milestone 1 = working end-to-end demo on ~30 papers.

## 1. Goal

Answer questions over tens of thousands of research papers without context
overflow, by exploiting the *ordinal structure* of each paper (sections,
subsections, figures) instead of treating it as a bag of fixed-size chunks.

Milestone 1 proves the whole loop on a small corpus:

```
PDF ──MinerU──▶ middle.json + images ──▶ section tree / KG ──▶ chunks + crops
                                                              │
                                         embeddings (text, breadcrumb) ▼
                                                           Qdrant + doc store
                                                              │
Open WebUI ◀── tool call ◀── LangGraph agent ◀── retrieval tools + rolling summary
```

## 2. Decisions

Each decision has a recommendation (used by default in code) and alternatives.
Everything that talks to a model goes through an OpenAI-compatible HTTP
endpoint, so swapping models is a config change.

### 2.1 Target hardware

| Environment | Purpose | Model serving |
|---|---|---|
| Linux + 1× NVIDIA 24 GB (e.g. RTX 4090 / L4 / A10) | reference deployment | vLLM (Docker) |
| MacBook, Apple Silicon, 64 GB | development | MLX / Ollama / LM Studio (OpenAI-compatible) |

vLLM does not run on macOS GPUs, so the Mac uses a different server behind
the same API. Nothing in the Python code knows which one it is talking to.

### 2.2 Generator model (LLM / VLM)

The project brief asked for *Inkling mini* via vLLM. Findings:

* **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`) **is a vision-language
  model** (text + image in, text out), MoE with ~26B total / ~3.5B active
  parameters, up to 1M context, served by vLLM with
  `--reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice`
  (vLLM nightly / ≥ 0.35 at time of writing).
* Its official checkpoints are NVFP4 / MXFP8 and its verified hardware is
  H100 / Blackwell. BF16 weights are ~52 GB. **It does not fit a 24 GB card
  under vLLM.** Third-party GGUF quants (Q4_K_M ≈ 21 GB, IQ3 ≈ 16 GB) exist for
  llama.cpp but are unverified and leave little room for KV cache.
* There is an `mlx_nvfp4` variant, so it is a realistic option **on the 64 GB
  Mac** via MLX.

**Decided (2026-12-08): Qwen3-VL-8B-Instruct on both machines.** Inkling 2
Mini stays a one-line config switch (`.env.example`) for larger GPUs.

| Where | Generator | Alternative |
|---|---|---|
| 24 GB GPU | `Qwen/Qwen3-VL-8B-Instruct-FP8`, vLLM, 32k context | Inkling 2 Mini on ≥48 GB / Blackwell |
| Mac 64 GB | Qwen3-VL-8B-Instruct via MLX / LM Studio / Ollama | Inkling 2 Mini (MLX) |

Requirements for any generator: image input (for figure crops), tool calling,
≥ 32k context.

### 2.3 Embedding model

Recommendation: **`Qwen/Qwen3-Embedding-0.6B`** served by vLLM (pooling runner)
on the GPU box and via sentence-transformers / Ollama on the Mac.

* Qwen3-Embedding is currently among the most widely used open embedding
  families and ranks near the top of MTEB (multilingual and English); it is
  instruction-aware (query prompts), supports 32k input and Matryoshka
  dimensions (we store 1024-d).
* 0.6B leaves room on the 24 GB card next to the generator. 4B is a drop-in
  upgrade if GPU memory allows.
* Alternatives: `BAAI/bge-m3` (dense + sparse in one model, very popular in
  RAG stacks), `nomic-embed-text-v2`, `jina-embeddings-v3`.

The *same* model embeds chunk text and breadcrumbs, so the two vector spaces
are comparable.

### 2.4 Vector database

Recommendation: **Qdrant**.

| Need | Qdrant |
|---|---|
| Several vectors per chunk (text, breadcrumb, later sparse) | named vectors per point |
| Metadata filtering (paper, year, section depth, has_image…) | payload indexes, filter during HNSW search |
| Scale from 30 to 10⁴–10⁵ papers (≈10⁶–10⁷ chunks) | single node handles it; scalar/binary quantization; sharding later |
| Hybrid search | built-in sparse vectors + fusion |
| Ops | one Docker container, Python client, local embedded mode for tests |

Alternatives considered:

* **Milvus**: strongest at very large scale (10⁸+), heavier to operate.
* **pgvector (Postgres)**: one database for vectors, tree and metadata; good
  if you already run Postgres; filtering + ANN is less mature.
* **LanceDB**: embedded, zero-ops, great for the Mac; fewer server features.
* **Weaviate**: comparable to Qdrant, more opinionated schema.

> **Superseded:** §2.5–2.9 are replaced by [data-model.md](data-model.md) (v2, derived from real MinerU output). Kept below for history.

### 2.5 Knowledge graph / section tree

For milestone 1 the "knowledge graph" is the **document tree** (paper →
sections → subsections → blocks, plus `next/prev` sibling order and
`references_figure` edges). It is stored:

* denormalised into every Qdrant payload (ids of parent / ancestors, ordinal
  path), so filters like "everything under §3" are one query, and
* as one JSON tree per paper in a small **SQLite doc store**
  (`data/store/docs.sqlite`), used by summarisation to walk the tree in order.

Neo4j (or Postgres + recursive CTEs) is the upgrade path once we add
cross-paper edges (citations, shared methods/datasets).

### 2.6 Chunking and chunk size

Chunks follow headings: all content under one heading (until the next heading
of the same or higher level) forms a **section unit**.

* Target **≈ 512 tokens**, hard max **1,024 tokens** (embedding-model tokens).
* Section unit ≤ max → one chunk.
* Longer → split on paragraph boundaries (never mid-paragraph, never
  mid-equation / table), greedily packing to the target. Each piece keeps the
  same breadcrumb plus `part i/n`.
* Section units < 64 tokens (e.g. a heading followed only by a subsection)
  are not embedded alone; their text is prepended to the first child chunk.
* Tables and equations stay whole inside their section; very large tables
  become their own chunk (with the caption).
* Figures: caption + footnote become text of the containing chunk, and a
  pointer to the crop goes in metadata (see 2.8).

Why 512/1024: studies of retrieval chunk size on technical text find the
best range around 256–1024 tokens; 512 keeps one subsection's argument
together while staying precise, and the rolling summariser (not the chunker)
handles longer context. This is a tunable we will sweep in the evaluation.

### 2.7 Breadcrumbs

For a block under `3 Method > 3.2 Retrieval > 3.2.1 Indexing`:

```json
"breadcrumb": ["3 Method", "3.2 Retrieval", "3.2.1 Indexing"],
"breadcrumb_text": "Example Paper > 3 Method > 3.2 Retrieval > 3.2.1 Indexing",
"ordinal_path": [3, 2, 1]
```

`breadcrumb_text` (title-prefixed) gets its own embedding (`breadcrumb`
vector). Searching that vector finds *where in a paper* something is
discussed, e.g. "ablation study", "limitations", even when the chunk text
itself is generic. Breadcrumb lists also reconstruct the hierarchy tree
without the doc store.

Heading levels come from MinerU's `text_level` when present; otherwise from
section numbering (`3.2.1` → depth 3); otherwise from font-size heuristics.

### 2.8 Images and bounding boxes

MinerU already crops figures/tables to `images/`. We additionally keep the
geometry so we can re-crop at higher DPI or include surrounding context:

```json
"images": [
  {
    "image_id": "1706.03762:p3:fig1",
    "kind": "figure",              // figure | table | equation | chart
    "page_idx": 2,
    "bbox": [x0, y0, x1, y1],      // PDF points, top-left origin
    "page_size": [612, 792],
    "path": "data/store/images/1706.03762/p3_fig1.png",
    "caption": "Figure 1: The Transformer - model architecture.",
    "footnote": null
  }
]
```

* A chunk carries every image inside its section unit, plus figures it
  references in text ("see Figure 3") resolved by label.
* Image captions are part of the embedded chunk text; optionally a VLM
  generates a short description at ingest time (off by default in M1).
* At retrieval time a tool `get_figure(image_id)` returns the crop, and the
  agent attaches it as an `image_url` content part when the question is
  visual (or the answer cites a figure).

The exact MinerU 4.x field names for bbox/page size will be confirmed on real
output in step 2 (MinerU 4.x changed `middle.json` to the `docvortex.middle`
2.0 schema; page sizes live in `extensions.docvortex_layout`).

### 2.9 Chunk schema (Qdrant point)

```json
{
  "id": "uuid",
  "vectors": {"text": [...1024], "breadcrumb": [...1024]},
  "payload": {
    "chunk_id": "1706.03762#s3.2.1#0",
    "doc_id": "1706.03762",
    "title": "Example Paper",
    "authors": ["..."], "year": 2017, "venue": "NeurIPS",
    "section_id": "s3.2.1",
    "parent_section_id": "s3.2",
    "ancestor_section_ids": ["s3", "s3.2"],
    "breadcrumb": ["3 Method", "3.2 Retrieval", "3.2.1 Indexing"],
    "breadcrumb_text": "...",
    "ordinal_path": [3, 2, 1],
    "depth": 3,
    "order": 17,                  // global reading order in the paper
    "part": 0, "n_parts": 1,
    "section_kind": "method",     // abstract|intro|related|method|experiments|results|discussion|conclusion|appendix|references|other
    "page_start": 3, "page_end": 4,
    "text": "...",
    "n_tokens": 431,
    "has_table": false, "has_equation": true, "has_image": true,
    "images": [ ... see 2.8 ... ]
  }
}
```

Payload indexes: `doc_id`, `year`, `section_kind`, `depth`,
`ancestor_section_ids`, `has_image`.

## 3. Retrieval side

### 3.1 Tool family (LangGraph tools)

Full signatures, return shapes and multi-pass examples: [retrieval-tools.md](retrieval-tools.md).

| Tool | What it does |
|---|---|
| `search_chunks(query, filters, k)` | dense (+ optional sparse) search over `text` vectors |
| `search_sections(query, filters, k)` | search over `breadcrumb` vectors; returns sections, not chunks |
| `get_section(doc_id, section_id, include_children)` | ordered text of a subtree |
| `get_outline(doc_id)` | heading tree of a paper |
| `get_neighbors(chunk_id, before, after)` | reading-order context |
| `list_papers(filters)` | metadata browse (title, year, venue…) |
| `get_figure(image_id)` | returns the crop as an image for the VLM |
| `summarize(doc_id, section_id?, direction, focus)` | rolling hierarchical summary (3.2) |

Filters: `doc_id`, `year` range, `section_kind`, `depth`, `under_section`,
`has_image`.

### 3.2 Rolling hierarchical summary

Input: a subtree (whole paper or a section), a budget `B` = max context
before summarising (e.g. 12k tokens), a **summary prompt** (what to produce)
and a **points-of-reference prompt** (what must be kept: the user's question,
named entities, numbers, claims to verify).

* **Top-down (reading order):** walk chunks in `order`. Append to a buffer;
  when the buffer would exceed `B`, replace it with
  `summarize(buffer, summary_prompt, points_of_reference)` and keep
  appending. Good for "explain the paper", narrative questions.
* **Bottom-up (tree order):** summarise each leaf section, then each parent
  from its own text + children summaries, up to the root. Uses the same
  rolling buffer at each node if children overflow `B`. Good for "what are
  the contributions", comparisons across sections, and caching (node
  summaries are reusable across queries and can be precomputed).

Each summary keeps source pointers (`chunk_id`s) so answers stay citable.

### 3.3 Orchestration

LangGraph agent: `route → retrieve (tools) → [summarise if over budget] →
answer with citations`. Context is measured in tokens before each model call;
the graph never sends more than the configured budget.

### 3.4 Front end

Open WebUI **Tool** (Python class with typed methods) that calls our
FastAPI service (`/query`, `/papers`, `/figure/{id}`). The tool returns the
answer plus citations and inline figure images. A Pipe/Function variant is
possible later if we want the whole LangGraph run to stream as a "model".

## 4. Evaluation (step 4, cases drafted now)

`eval/cases.yaml` holds 20–30 cases across types: factual lookup,
section-targeted, cross-section synthesis, whole-paper summary (overflow
test), cross-paper comparison, metadata-filtered, figure/table questions,
and negative (answer not in corpus). Metrics:

* Retrieval: hit@k / recall@k on gold `doc_id` + `section`, MRR.
* Answer: correctness vs. reference points (LLM-judge with rubric),
  faithfulness to cited chunks, citation precision.
* Structure: summary covers required points; context never exceeds budget.
* Images: correct figure retrieved and passed when needed.
* Ops: latency p50/p95, tokens per query, ingest time per paper.
* Baseline: the same questions against naive 512-token fixed chunks without
  breadcrumbs, to show the structure-aware gain.

## 5. Open questions

1. ~~Generator choice~~ decided: Qwen3-VL-8B on both machines.
2. Whether to generate VLM descriptions of figures at ingest (cost vs. recall).
3. Whether to add sparse (BM25/SPLADE) vectors in M1 or later.
