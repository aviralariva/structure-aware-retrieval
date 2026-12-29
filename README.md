# Structure-Aware Retrieval

RAG over research papers that uses each paper's **section structure** to avoid
context overflow and scale to tens of thousands of documents.

* **Ingestion:** MinerU → section tree (document knowledge graph) → heading-based
  chunks with breadcrumbs → text + breadcrumb embeddings → Qdrant; figure/table
  crops kept with their bounding boxes.
* **Retrieval:** LangGraph agent with a family of retrieval tools, metadata
  filters and rolling hierarchical summaries (top-down and bottom-up).
* **Front end:** Open WebUI tool.
* **Evaluation:** 25 cases in `eval/cases.yaml` plus a fixed-chunk baseline.

Read **[docs/design.md](docs/design.md)** first.

## Status

| Step | | |
|---|---|---|
| 1 | Design + setup | this PR |
| 2 | Ingestion pipeline | next |
| 3 | Retrieval tools, LangGraph, Open WebUI | |
| 4 | Evaluation pipeline | |

## Layout

```
docs/design.md          decisions, schema, algorithms
docker-compose.yml      Linux + NVIDIA 24 GB reference stack
deploy/mineru/          MinerU 4.x service image
.env.example            GPU box settings  ·  mac.env.example  Mac dev settings
src/sar/                Python package (config, schema; more in step 2+)
data/papers.yaml        30-paper demo corpus
scripts/download_papers.py
eval/cases.yaml         evaluation cases
```

## Linux + NVIDIA (24 GB)

```bash
cp .env.example .env
python scripts/download_papers.py                 # 30 PDFs -> data/pdfs
docker compose up -d qdrant
docker compose --profile ingest up -d             # MinerU + embedder (ingestion, step 2)
docker compose --profile ingest down
docker compose --profile serve up -d              # generator + embedder + Open WebUI
```

MinerU and the generator both want the GPU, so ingest first, then serve.
Open WebUI is at http://localhost:3000.

## MacBook (Apple Silicon) development

vLLM does not use the Mac GPU, so run an OpenAI-compatible server instead
(LM Studio, Ollama or `mlx_lm.server`) with a vision model and an embedding
model, and copy `mac.env.example` to `.env`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ingest,dev]"
docker run -d -p 6333:6333 -v $PWD/data/qdrant:/qdrant/storage qdrant/qdrant
python scripts/download_papers.py
pytest
```

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request and on pushes to `main`:

- **lint:** ruff (config in `pyproject.toml`), yamllint (`.yamllint`), hadolint for Dockerfiles
- **security:** a check that no `.env` file, paper, parsed data, saved run or backup is tracked; gitleaks over the
  whole history; Trivy filesystem scan (reported, not blocking)
- **test:** locked install with uv, pytest on Python 3.11 and 3.12. The paper library (`data/store/records`) is not
  in the repository, so tests marked `needs_library` are skipped with their reason; the rest run on synthetic
  records and the Markdown sample library in `tests/data/md_sample`. No model server is reachable and no paid
  evaluation runs in CI.
- **build:** sdist and wheel, import of the wheel, compile check of the Open WebUI function
- **container:** build-only check of `deploy/mineru` on `main` (nothing is pushed)

There is no deployment stage yet, as there is no production server.

Locally: `uv sync --extra dev && uv run pytest -q tests`.
