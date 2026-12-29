# LLM-orchestrated research workflow (LangGraph)

Replaces the rule-based planner in `sar.retrieval.workflow` as the main entry point. The operators
(hybrid search, structure-aware expansion, rolling summary, figure crops) stay; the **decisions** about
which to use, in what order, and when to stop are now made by the LLM, guided by commandments.

Code: `src/sar/agent/graph.py`, `src/sar/agent/tools.py` · Rules: `config/commandments.yaml` ·
Run: `python scripts/ask.py "question" --trace` · Test: `tests/test_agent.py`

## Graph

```mermaid
flowchart LR
  S([question]) --> P[planner<br/>LLM: plan]
  P --> SC[scope<br/>code: resolve papers,<br/>outlines, abstract]
  SC --> R[researcher<br/>LLM + tools]
  R -- tool calls --> T[tools]
  T --> L[ledger<br/>code: E-ids, stubs, budget]
  L --> R
  R -- done / limit --> V[verify<br/>code, once: specifics,<br/>figure/table]
  V --> C[critic<br/>LLM: coverage]
  C -- missing --> R
  C -- sufficient / limit --> W[composer<br/>VLM: answer + citations]
  W --> E([answer])
```

| Node | Who decides | What it does |
|---|---|---|
| planner | LLM (structured `Plan`) | strategy (lookup, locate, explain, summarize, compare, visual, survey), 1–4 sub-questions, target papers, whether an image is needed, notes (years, section kinds, summary direction) |
| scope | code | resolves the papers the question names (alias table + planner's `target_papers`), puts their outlines (section_id, heading, kind, n_tokens) in the conversation so the researcher skips `list_papers`/`get_outline`, preloads the abstract as evidence for one- or two-paper questions, and records named papers that are not in the collection |
| researcher | LLM with tools | chooses searches, reads, summaries and figures; may call several tools in parallel; stops by replying without tool calls |
| tools | code | runs the calls (LangGraph `ToolNode`) |
| ledger | code | stores fetched text as evidence `E1, E2, …`, replaces bulky tool output in the conversation with a one-line stub, tracks tokens used vs. budget |
| verify | code, once before the first critique | searches the target papers with the question (paper names removed) and adds the top 2 passages not yet in the ledger, so specific numbers and names are not missed; when the question asks about a figure/table (or the plan says `needs_image`/`visual`) and no asset is in the ledger, fetches the best-matching one with its image (C5) |
| critic | LLM (structured `Critique`) | maps each sub-question to evidence ids, lists what is missing, drops irrelevant evidence (frees budget), decides sufficient / continue with a concrete next step |
| composer | LLM (vision) | answers from the ledger only, `[E#]` citations, figure crops attached as images |

## Tools the researcher can call

| Tool | Returns | Notes |
|---|---|---|
| `list_papers(query, year_min, year_max)` | doc_id, title, year, size | empty = not in the collection (C8) |
| `get_outline(doc_id, max_depth)` | heading tree with kind, region, n_tokens | the map (C3) |
| `search_chunks(query, doc_ids, section_kinds, years, regions, exclude_chunk_ids, k)` | chunk ids, breadcrumbs, snippets | hybrid BM25 + dense on text and breadcrumbs (RRF) |
| `search_sections(query, doc_ids, section_kinds, k)` | sections with kind and n_tokens | "limitations", "ablation" |
| `search_assets(query, doc_ids, kinds, k)` | figures/tables with captions and quality flags | |
| `get_chunks(chunk_ids)` | **evidence** | |
| `get_section(doc_id, section_id, include_children)` | **evidence** | refused over the remaining budget (C3, in code) |
| `get_neighbors(chunk_id, before, after)` | **evidence** | |
| `summarize(doc_id, section_id, direction, focus, points_of_reference)` | **evidence** | rolling summary, top-down or bottom-up; every summariser prompt ≤ `summary_window`; result ≤ `SUMMARY_OUT_CAP` (600) tokens, sent as `max_tokens` |
| `get_figure(asset_id)` | **evidence** + image | crop goes to the composer; warns on truncated tables (C5) |

## Commandments

`config/commandments.yaml` holds nine rules (ground everything, scope before you search, map before you
read, use the structure, look at figures, be fair in comparisons, stop when sufficient, say what is
missing, respect the budget). All are in every node's system prompt. Four are also enforced in code:

| Rule | Enforcement |
|---|---|
| C1 citations | composer output is checked; citations to ids not in the ledger are removed and logged |
| C3 map before read | `get_section` refuses text larger than the remaining budget and tells the model to summarise |
| C7 stop | `max_rounds` critic rounds and `max_tool_calls` per run |
| C8 say what is missing | named papers not in the collection (scope node) are passed to critic and composer; the critic cannot send the researcher back for them |
| C9 budget | ledger tokens tracked; evidence tools only return what fits; parallel calls in one turn are capped by the ledger node; summaries capped at 600 output tokens (`max_tokens`) |

Also in code: section ids are resolved in the forms models send (`5.1`, `Section 4`, `4.2 Applying LoRA` →
`s5.1`, `s4`, `s4.2`); a failing tool returns an error message instead of stopping the graph; bare
citation lines at the end of an answer are stripped; the critic's prompt counts a sub-question that asks for
numbers or names as covered only when the evidence states them.

Edit the YAML to change behaviour without touching code.

## Parameters

```python
from sar.agent.graph import build_graph, openai_llm, research
from sar.retrieval import Corpus
from sar.retrieval.ops import Summarizer

llm = openai_llm()                                   # vLLM / LM Studio, from .env
graph = build_graph(Corpus.load("data/store/records", try_embedder=True), llm,
                    summarizer=Summarizer(llm), max_rounds=3, max_tool_calls=16,
                    preload=True, verify=True)          # scope and verify nodes (code, no LLM)
out = research(graph, "Compare how DPR, ColBERT and Contriever represent documents",
               context_tokens=6000, summary_window=12000)
out["answer"], out["citations"], out["ledger"], out["plan"], out["trace"]
```

## Status

* Scripted-model tests (`tests/test_agent.py`): routing, parallel calls, ledger ids and stubs, C3 refusal,
  parallel C9 cap, critic loop, figure crop to the composer, invented-citation removal, scope preload, verify
  pass, figure auto-fetch, missing paper as an answer, summary cap, trailing-citation stripping.
* Real runs on the Mac (LM Studio/Bionic, `qwen3-vl-8b-instruct`, Qwen3-Embedding-0.6B), all 25 eval cases:
  `reports/eval/20261209-2101/` (before the scope/verify/summary-cap changes) and `reports/eval/20261209-2138/`
  (after), compared in `reports/eval/20261209-2138/compare.md`.
* Evaluation: `python scripts/run_eval.py --out reports/eval/<ts>` records every step (recorder in
  `src/sar/eval/recorder.py`), scores deterministically (`src/sar/eval/score.py`), and
  `python scripts/eval_report.py reports/eval/<ts>` writes `summary.md` and a step-by-step `viewer.html`.
* The rule-based `retrieve()` stays as a no-LLM baseline.

## Search-first agent (2026-12-18)

`src/sar/agent/searchfirst.py` (graph) and `searchfirst_tools.py` (tools) sit next to the agent described above, which is
kept as the baseline. Rules: `config/commandments_searchfirst.yaml`.

    plan -> search -> analyse -> explore -> (search / analyse again) -> composer

- **search**: hybrid search over all queries. Paper, heading, year and section-kind hints add a ranking inside the hinted
  set, so they lift results without excluding others. `strict` filters, and only if the question demands it.
- **keyphrases**: the model gives every search (first and follow-up) as a subject plus 1-4 keywords or keyphrases, e.g.
  `ViT patch size`, never a question. Code strips question wording and hit ids, and keeps at most one phrase per first
  search that shares no word with the question. The user's own question is still searched once, in the first round.
- **analyse**: one structured LLM step per round: keep / expand / drop per hit, what is missing, next searches or done.
- **explore**: reads kept hits into the evidence list and follows `neighbors, parent, section, outline, similar, figure,
  cited`; runs `summarize` (600 tokens at most) for overview questions.

Filters now apply before the top-k cut, an unknown year never excludes a paper (unless strict), and the year comes from
the arXiv id, else the first page, else the catalog (`Document.year_source`). Paper cards (title, authors, first-page
text, abstract) are an index built at load time, not extra chunk records.

Run: `python scripts/run_eval.py --agent searchfirst [--strip]`; compare: `python scripts/eval_compare_runs.py`.
Results on 100 papers: `reports/eval/20261218-100papers/compare.md`.

Changes after the 100-paper comparison (2026-12-18, evening; not yet in `compare.md`):

- **Confirming search**: `analyse` lists each thing asked for with the value found. If a value is missing, or fewer than two
  evidence items state it, one more targeted search runs. At most once per question; skipped for overviews. The model often
  paraphrases values, so this triggers on most questions and roughly doubles the time of short factual ones.
- **Studied names**: in "tests whether X can ...", "papers that use X" or "evaluations of X", X is a search term, not a
  paper hint, and X's own paper keeps at most two search results per round.
- **Citations**: an answer that cites none of its evidence is rewritten once, then returned marked as uncited.

Originals: `backups/20261218-before-3fixes/`. Spot check: `reports/eval/20261218-spotcheck-3fixes/summary.md`.
