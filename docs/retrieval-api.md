# Retrieval API: few parameters in, a full workflow out

> **Superseded as the main entry point** by the LLM-orchestrated graph in [agent.md](agent.md). The operators below are its tools; `retrieve()` remains the no-LLM baseline.

Code: `src/sar/retrieval/` · Demo: `python scripts/demo_retrieval.py` → `reports/retrieval_demo.md`

```python
from sar.retrieval import Corpus, retrieve, ask, Scope, Budget

corpus = Corpus.load("data/store/records")          # + try_embedder=True to add dense vectors

ev = retrieve(corpus, "Compare how DPR, ColBERT and Contriever represent queries and documents.")
print(ev.explain())      # plan and trace: intent, scope, every step, tokens
print(ev.render())       # numbered context for the generator, grouped per paper
ev.assets                # figure/table crops to attach as images

ev = ask(corpus, question, llm=OpenAI(base_url=..., api_key="none"), model="generator")
ev.answer
```

## 1. The parameters

Everything has a default. The planner fills whatever the caller leaves open from the question itself.

| Parameter | Type | What it controls | Default |
|---|---|---|---|
| `question` | str | what to answer | required |
| `scope` | `Scope` | papers, year range, regions (body/appendix…), section kinds, subtree, asset kinds, chunks to skip | from the question: paper names → papers, "from 2024" → years, "in the method sections" → section kinds |
| `intent` | `Intent` | which strategy runs | detected: lookup, locate, explain, summarize, compare, visual, survey |
| `budget` | `Budget` | `context_tokens` the generator sees, `summary_window` per summariser call, `passes`, `k` | 6000 / 12000 / 3 / 8 |
| `expand_mode` | `Expand` | how hits grow along the structure: none, neighbors, section, auto_merge, tree | per intent (table below) |
| `mix` | `Mix` | fusion weights: lexical, dense, breadcrumb, structure prior | 1.0 / 1.0 / 0.6 / 0.3 |
| `diversity` | float | MMR λ against near-duplicate chunks | 0.3 |
| `max_per_paper` | int | cap hits per paper | none |

## 2. What the planner compiles them into

| Intent | Triggered by | Plan |
|---|---|---|
| **lookup** | "how many", "what is", default | hybrid search → MMR → expand *neighbors* (only when a hit starts or ends mid-thought) → pack → coverage check → follow-up search for missing terms |
| **locate** | "limitations", "ablation", "related work", "hyperparameters" | sections of the named kind in scope (falls back to breadcrumb search) → whole *section* → pack |
| **explain** | "how/why", "explain", "connect/relate" | hybrid search → *auto-merge* (siblings hit → parent section, small-to-big) → pack → coverage passes |
| **summarize** | "summarise", "overview", "main contributions", "section-by-section" | target = whole paper, or the named part ("ablation studies") → fits budget? hand over : **rolling summary**, top-down for "section-by-section", else bottom-up |
| **compare** | "compare", "differ", "vs", ≥ 2 papers | one scoped sub-retrieval per paper (or per concept) with budget split evenly, method-section prior, *section* expansion, results grouped per target |
| **visual** | figure/table words + show/describe/read | asset search (caption + mentioning sentences) → crop path + the chunk that places it + chunks that mention it; warns when table HTML is truncated |
| **survey** | "which papers", year without paper, "in the method sections" | metadata filter (exact) → abstract + best chunk per paper; with a section filter: best chunk per paper inside those sections, papers kept above half the top score |

## 3. Operators (each usable on its own)

| Operator | State-of-the-art idea it implements |
|---|---|
| `search_chunks` | hybrid retrieval: BM25 + dense on text **and** on breadcrumbs, fused by weighted reciprocal rank (RRF), section-kind prior |
| `search_sections` | section-level ranking from chunk evidence (max + bonus for several hits) |
| `search_assets` | multimodal routing: figures/tables found through caption + the sentences that cite them |
| `diversify` | maximal marginal relevance with a per-paper cap |
| `expand` | structure-aware context: neighbor stitching, whole section, **auto-merging** (small-to-big) and subtree |
| `pack` | budget-constrained selection by score with chunk-level dedup, then re-ordered into reading order (mitigates "lost in the middle" by grouping per paper/section) |
| `rolling_summary` | hierarchical summarisation over the section tree, top-down or bottom-up, with a points-of-reference prompt; never sends more than `summary_window` tokens per call |
| coverage passes | iterative retrieval: question terms missing from the evidence trigger a follow-up search that excludes chunks already seen |

The `Evidence` object carries `items` (chunk, section, summary or asset), `assets` (image crops),
`trace` (every step with counts and tokens), `notes`, `answerable`, and `render()` / `explain()`.

## 4. Demo results (25 papers, no GPU)

See `reports/retrieval_demo.md` for every trace. Run without an embedding server or LLM, so the
dense signal is off and summaries use the extractive fallback. On the 25 eval cases:

* paper routing is correct for 24 of 24 cases that have gold papers in the corpus
  (mostly thanks to alias scoping, so this mainly checks the planner, not ranking quality);
* the largest context any case hands the generator is ≈ 6,100 tokens; the largest summariser prompt is
  under the 12,000-token window (Llama 2, 34k tokens in, 5 calls);
* the Mamba question is flagged unanswerable; the Mistral/ImageNet question is not (the paper is in
  the corpus; deciding that the number is absent is left to the generator).

What this does **not** show yet: section-level precision (the eval cases' `gold_sections` still need
filling from the real outlines), dense retrieval, and answer quality with Qwen3-VL. Those come with
the evaluation pipeline (step 4) on the GPU machine.

## 5. Backends

`Corpus` is in-memory (BM25 + optional numpy vectors) so it runs anywhere for development and
evaluation. For the 10k+ paper library the same operators map onto Qdrant: named vectors `text` and
`breadcrumb`, a sparse `bm25` vector, payload filters for `Scope`, and Qdrant's server-side RRF fusion.
