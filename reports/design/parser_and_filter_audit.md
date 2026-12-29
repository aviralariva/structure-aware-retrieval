# Parser independence and metadata filtering: audit and proposal (28 Dec 2026)

This is a read-only audit. Nothing was refactored. It follows Avi's concern: *"we should not build a wrapper for MinerU,
but rather the metadata filtering mechanisms should be generalizable"*. It keeps the present data model and the breadcrumbs.

## 0. The two new snippet switches (v3, both off)

**`table_snippets`** (with `table_snippet_chars`)
- A table hit shows its caption, its header rows (up to 2) and the 2–3 body rows that best match the query, within 420 characters.
- It works on **plain rows**: lists of cell texts.
  - `table_rows_of()` uses a neutral `rows` field when a record has one.
  - Otherwise it parses the HTML. That HTML step is the only parser-specific part, and it sits in one small adapter function.
- Measured on the 38 table/figure hits that were gold for a point:
  - **10 of 38** show every key value. With the caption alone it was 0 of 38; the full table has 36.
  - Cost: about 63 tokens more per table hit on average, at most 147.
- Why the other 26 fail:
  1. **The answer row is chosen by its value, not by its name.** Questions like "which baseline is best" or "which backbone gains most" don't name the row (Z03, Z05, Z06, Z09 tab1, L04). Word matching can't find a row the query doesn't name; only a read can.
  2. **Wide tables.** With 10–19 columns (MIRACL languages, BEIR datasets, the Mistral benchmark table), the needed column is far right and gets cut at 200 characters per row (L02, L04).
  3. **Several rows needed.** Z01 needs context length, heads and kv-heads (3 rows). Z08 needs the 1B and 10B rows. Z09 needs 3 timings.
  4. **Flattened or merged cells from parsing.** Z09 tab2: header "Har CPU | dware GPU", and four timings packed into one cell.
  5. **Image-only or misparsed.** PMC6883579:fig1 is a figure with no rows (Kraken defaults). PMC5496738:tab1 (Z12) doesn't contain the variant in its parsed text.
- Verdict: a cheap, small gain. It doesn't replace reading tables.

**`top_full`** (N)
- The best N new passage hits of each search are read in full right away. They get E ids, can be cited, and are removed from the hit list, so nothing is shown twice. The notebook logs "top hits read in full".
- It uses only the neutral chunk record: id, text and breadcrumb.
- Expected effect, from the snippet experiment: visibility 0.49 → 0.60 at about 940 tokens per search. Agent effect not measured yet (needs paid runs).

Tests: 3 new tests in `tests/test_searchfirst_v3.py`. The whole suite passes (154). With both switches off, v3 behaves as before.

## 1. Where code after ingest depends on MinerU or on research papers

There are three groups:
- **Parser adapter (fine):** the parser-specific code is in `src/sar/ingest/` (`build.py` reads MinerU `middle_json`; `headings.py`). It writes records defined in `src/sar/schema.py`.
- **MinerU leaked into the core:** a handful of spots, listed below.
- **Paper-specific but not MinerU-specific:** more spread out, but mostly behind data rather than hard logic.

### Parser adapter (fine)
- `ingest/build.py:1,132,436`: reads `middle_json`, `extensions.mineru`, and the MinerU version.
- `config.py:29-31`: `mineru_url` and `mineru_tier`.

### MinerU leaked into the core

| Where | What | Fix |
|---|---|---|
| `schema.py:31,91,99` | `Source.mineru_version`, `Block.type` ("raw MinerU type"), `Block.raw` | rename to `parser`, `parser_version`, `raw_type` |
| `schema.py` Asset `content_html` (also `table_shape`, `latex`) | Tables are stored only as MinerU's HTML. Every consumer re-parses it: `graph_tools.py:182-183`, `tools.py:70-71`, `nodestore.py:295`, `searchfirst_v2.py:475`, `retrieval/tables.py:34-56`, `retrieval/workflow.py:370-380` | add a neutral `rows` (plus `header_rows`) field at ingest; keep the HTML as `raw` |
| `retrieval/tables.py` `table_parse_flags`, `quality_flags: truncated_html` | Bad-table rules tuned to MinerU's HTML failures (garbled glyphs, truncated HTML). Used at `index.py:110-114`, `graph_tools.py:179`, `searchfirst_v2.py:398` | rules belong in the adapter, writing generic flags (`table_suspect`) that the core reads |
| `graph.py:161`, `searchfirst.py:276`, `searchfirst_v2.py:375`, `workflow.py:452`, `serve/app.py:401-402` | image root hard-coded to `data/mineru/<doc>/images/...` | a config setting `asset_root`, or store image paths relative to a neutral asset store |
| `searchfirst_v2.py:672` | comment and workaround: "MinerU sometimes files the body under the abstract" | keep the guard, but make it generic: "a front section larger than N tokens" |
| `nodestore.py:277` | asset ordering by `page_idx` | fine for any paged source; needs a fallback for documents without pages |

Things that are **not** MinerU-specific, even though they look it:
- The id patterns `doc/s4.2`, `#n` and `:tab1` are produced by our own ingest code.
- `bbox` and `page_idx` are generic PDF concepts.

### Paper-specific, not MinerU-specific

| Where | Assumption |
|---|---|
| `schema.py:37-60` | `Author`, `ArxivStamp`, `year`, `venue`, `title_source="arxiv_api"` |
| `searchfirst_v2.py:515` | the paper-id regex `\d{4}\.\d{4,5}\|PMC\d+` (v3's "paper ids in queries become the scope") |
| `s_abstract` | `graph.py:225-228`, `searchfirst_tools.py:254`, `searchfirst_v2.py:679-684` (`read_abstracts`), `index.py:152` (paper cards), `workflow.py:350` |
| `references`, `cited_ref_ids`, `matched_doc_id` | `index.py`, `searchfirst_v2.py` (v3 citation leads), `spec.py` |
| `SectionKind` / `Region` (`schema.py:14-19`) | a fixed list: method, results, limitations, …, plus front/body/appendix/references/back |
| prompts in `config/searchfirst_v2.yaml` / `v3.yaml` | "papers", "paper or model names", year hints |
| `eval/score.py:147` | four-digit numbers treated as years |

Most of these already degrade gracefully when the field is missing (no abstract → first passage; no year → unknown passes unless `strict`). `worstcase.py` already simulates a document without headings.

## 2. How filtering works today

There are two layers.

**Hard scope (`retrieval/spec.py:38-85`, class `Scope`)**
- Fields: `doc_ids`, `year_min/max`, `regions`, `section_kinds`, `under_section`, `asset_kinds`, `exclude_chunk_ids`, `strict`.
- Applied as a boolean mask over all chunks (`ops.py:54-55`), assets (`ops.py:154`) and documents (`ops.py:178-181`).
- Unknown values pass unless `strict`.

**Soft hints (`spec.py:87-97`, class `Hints`)**
- Fields: the same, plus `heading` (matched by similarity to breadcrumbs) and `venue`. They only raise rank (`ops.py:87-93`).

**Where the filters are hard-coded**

| Layer | Where | What is fixed |
|---|---|---|
| Model | `searchfirst.py:60-70` (`SearchPlan`) | plan JSON fields `papers`, `heading`, `kinds` (list in the description), `year_min`, `year_max`, `strict` |
| Model | analyse actions | `scope` (paper/section ids) |
| Agent | `searchfirst_tools.Toolbox.search(…)`, line 170 | named parameters `heading`, `papers`, `year_min`, `year_max`, `kinds`, `strict`, `asset_kinds`, `studied` |
| Agent | `graph_tools.search` | scope: node ids, resolved to papers and descendants |
| Store | `Scope.accepts_chunk` / `accepts_asset` | one method per field |
| Data | chunk record | `section_kind` and `region` are copied onto every chunk; `year` comes from the document |
| Prompt text | `config/*.yaml` roles | explain papers, years and kinds in prose |

**Adding a new field** (department, document type, language, version, access group) touches about 7 places today:
1. the record schema
2. the ingest adapter
3. `Scope` / `Hints` plus an `accepts_*` method
4. the `ops.py` masks and hint groups
5. the `Toolbox.search` / `GraphTools.search` signatures
6. the `SearchPlan` fields and prompt text
7. the eval/trace output

Access groups also need to be enforced, not merely hinted.

## 3. Smallest generic design (evolving the present model; breadcrumbs untouched)

| Step | What | Exists today | Missing | Effort | Risk |
|---|---|---|---|---|---|
| 1 | **Parser-neutral records + one adapter per parser.** Keep `Document/Section/Chunk/Asset`. Rename the MinerU fields (`parser`, `raw_type`), add `rows`/`header_rows` to tables, a configurable `asset_root`, and generic quality flags written by the adapter | records are already neutral apart from the fields in §1; ingest is already a separate package | the field renames, `rows` at ingest, moving the table rules into the adapter | 1–2 days | low; needs one re-ingest, or a one-off script that adds `rows` |
| 2 | **`metadata: dict` on document, section, chunk and asset**, plus a **schema in config**: `name, type (str/int/float/date/bool/list), level (document/section/chunk), description, allowed values or range, filterable, enforced (hard) or hint (soft)`. Current fields (`year`, `venue`, `section_kind`, `region`, asset `kind`) become schema entries | `year`, `section_kind` and `region` are already inherited onto chunks | the dict, the schema file, inheritance done once at load (document → section → chunk, the closest value wins) | 1 day | low |
| 3 | **One filter expression**, used by the store and by the search tools: `{"and": [...]}`, `{"or": [...]}`, `{"not": …}`, `{"field": f, "eq": v}`, `in`, `range: [lo, hi]`, `exists`. `Scope` builds it; `Hints` keeps rank boosts | `Scope` already does equals/in/range/strict as code | the expression type, an evaluator (mask over records), `Scope` → expression | 1–2 days | medium: must give identical masks for today's filters (test) |
| 4 | **Prompts generated from the schema.** The plan/analyse prompt lists the filterable fields with their descriptions and allowed values; the plan JSON gets one `filter` object, validated against the schema | the `kinds` list is already generated into the plan description (`searchfirst.py:63`) | the generator, a generic `filter` field (keeping `papers`, `heading` and `year` as aliases at first) | 1 day | medium: small models may write worse filters, so validation is needed |
| 5 | **Validation and fallback.** Unknown field or value: drop it and log. A filter that returns nothing: relax it step by step (drop the soft parts, then widen ranges) and say so in the notebook and the answer. Access-group filters are never relaxed | `strict=False` already lets unknown values pass | relaxation order and messages; a never-relax flag | 0.5 day | low |
| 6 | **Qdrant mapping for production.** The expression maps one-to-one onto Qdrant payload filters (`must`/`should`/`must_not`, `match`, `range`, `is_empty`). Inherited values are written into each chunk's payload at index time | the settings `qdrant_url` and `qdrant_collection` and the `qdrant-client` dependency; `index.py:10` says the interface can be backed by Qdrant | the backend and payload indexes on the filterable fields | 2–3 days | medium (ops) |

**How we prove it**
1. **A second adapter.** Plain Markdown, or DOCX via its heading styles, producing the same records. The same unit tests and the v3 scripted tests pass on a few such documents. No core file mentions MinerU any more (a grep test in CI).
2. **Unchanged retrieval.** Before and after steps 1–3, the eval searches return identical hit lists. Replay the saved queries of X/Y/Z/L (offline, free); a diff of 0 is required.
3. **The new-field test.** Add `language` (or `document_type`) only in the schema config and the adapter. Filter on it through the plan without touching `ops.py`, the tools or the prompts.
4. **Fallback test.** A filter with no matches relaxes and says so. An access-group filter never relaxes.

Steps 1–3 can be done and proved offline. Steps 4–5 change what the model sees, so they need one paid eval pass each to show no regression.
