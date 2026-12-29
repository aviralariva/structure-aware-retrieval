# Data model v2 (derived from real MinerU 4.4.0 output)

Replaces design.md §2.5–2.9. Based on `middle_json.json` from the 25 demo
papers (682 pages, 7,619 top-level blocks; see `data/mineru/REPORT.md`).

## 0. What the real output taught us

| Observation (all 25 papers) | Consequence for the model |
|---|---|
| Every section heading is `paragraph_title` with `level: 2`; no parent links | Depth must be **derived** from heading numbers (89% numbered), with rules for the rest |
| `index` restarts per page; containers share their index with their body | Stable source key = `doc_id:p{page_idx}:b{index}`, nested parts get a suffix |
| `continues_prev: true` (313 blocks) has no pointer and can skip over floats | Join to the previous block **of the same type**, not the previous block |
| bbox = 0–1 fractions, top-left origin; page size in `extensions.docvortex_layout` | Store normalised bbox + page size; points are derived |
| Container bbox = body only; captions have their own bbox | Asset crop = union(body, captions, footnotes) |
| Figures/charts have **no text description**; tables are HTML; equations LaTeX | Figures are findable only via caption + surrounding text (VLM description optional) |
| Large tables can be silently truncated (GPT-3, CLIP) | `quality_flags` on assets; the crop is the source of truth |
| Authors/affiliations are plain `text` blocks; names carry `styles: ["bold"]` | Front-matter parser; prefer arXiv metadata when available |
| `aside_text` on page 0 = arXiv stamp (`arXiv:1706.03762v7 [cs.CL] 2 Aug 2023`) | Free arXiv id, version, category and date |
| Appendix may come **before** References (GPT-3) | `region` is derived from heading numbering, not from position |
| A caption can be typed `table_footnote`; headings can be mislabelled | Normalisation rules + `quality_flags` |
| `ref_text` blocks = one per reference (1,749) | References become first-class records → citation edges |
| `hyperlink` spans with `url` (535) | `urls` / `code_url` metadata |
| `index` blocks = tables of contents (3 papers) | Ground truth to validate the derived section tree |
| `parse_mode` is `txt` or `ocr` per paper | Document-level quality signal |

## 1. Five record types

```
Document 1───* Section 1───* Block            (Blocks are the provenance layer)
    │              │  ▲
    │              │  └── Chunk *───* Block     (Chunks are the embedding layer)
    │              │
    │              └──* Asset (figure | table | chart | equation | algorithm | code)
    └──* Reference ──(matches)──▶ Document      (cross-paper citation edges)
```

| Record | Stored in | Embedded? | Purpose |
|---|---|---|---|
| Document | doc store (SQLite/Postgres) + payload copy | no (title/abstract optional) | metadata, filters, paper-level stats |
| Section | doc store | breadcrumb vector (via chunks) | the tree / knowledge graph, summary cache |
| Block | doc store | no | exact provenance, re-chunking without re-parsing, highlighting |
| Chunk | **Qdrant `chunks`** | `text`, `breadcrumb` (+ sparse later) | retrieval unit |
| Asset | **Qdrant `assets`** + doc store | `caption_ctx` (+ `vlm_desc` later) | figure/table search and image passing |
| Reference | doc store | no | citation edges, "papers that cite X" |

Keeping Blocks means chunk size, chunking rules and embedding model can change
later without re-running MinerU (the expensive step, ~1.8 s/page).

## 2. Document

```python
class Document:
    doc_id: str                  # "1706.03762" (arXiv id without version)
    source: Source               # pdf_path, pdf_sha256, mineru_version, tier, parse_mode, schema_version
    # identity, best source first: arXiv API > aside_text stamp > doc_title / first page
    title: str
    title_source: Literal["arxiv_api", "doc_title"]
    authors: list[Author]        # name, affiliation?, email?, equal_contribution?
    arxiv: ArxivStamp | None     # id, version, primary_category, date
    year: int | None             # arXiv stamp date, else PDF created_at
    venue: str | None            # regex on footer / page-0 footnote ("NIPS 2017", "ICLR 2022"…)
    # structure
    page_count: int
    page_sizes_pt: list[tuple[float, float]]
    has_abstract: bool
    has_appendix: bool
    has_toc: bool
    n_sections: int; n_chunks: int; n_assets: dict[str, int]; n_references: int
    total_tokens: int
    # links
    urls: list[str]              # from hyperlink spans
    code_url: str | None         # first github/gitlab/huggingface url in abstract/intro/footnotes
    # quality
    quality_flags: list[str]     # "ocr_parsed", "abstract_heading_missing", "truncated_table", ...
```

**Derivations**

| Field | Rule |
|---|---|
| `arxiv` | regex `arXiv:(\d{4}\.\d{4,5})v(\d+)\s+\[([\w.-]+)\]\s+(\d{1,2} \w{3} \d{4})` on page-0 `aside_text` (present in 25/25) |
| `title` | arXiv API if reachable; else `doc_title` on page 0 with line-break hyphens repaired (`LAN-GUAGE` → `LANGUAGE`) and case normalised |
| `authors` | arXiv API; fallback: page-0 `text` blocks between `doc_title` and the Abstract heading; **bold spans = names**, `*`/`†`/`‡` superscripts = equal-contribution / affiliation markers resolved against `page_footnote`s; emails by regex |
| `venue` | regex over page-0 `footer` + `page_footnote` (`(\d+(st|nd|rd|th) )?Conference on … \(([A-Z]+) (\d{4})\)`, `Published as a conference paper at ICLR 2022`, …) |
| `code_url` | first `hyperlink.url` matching github/gitlab/huggingface in front matter, abstract, intro or footnotes |
| `quality_flags` | `parse_mode == "ocr"` → `ocr_parsed`; no Abstract heading → `abstract_heading_missing`; any asset flagged → `truncated_table`; > 5% unnumbered non-special headings → `heading_numbering_weak` |

## 3. Block (provenance layer)

```python
class Block:
    block_key: str               # "1706.03762:p2:b4"; nested: "…:b0.caption1"
    doc_id: str
    page_idx: int
    index: int                   # MinerU index (per page)
    order: int                   # global reading order across the paper
    type: str                    # raw MinerU type: text, paragraph_title, ref_text, table, equation, …
    role: BlockRole              # normalised: heading | body | caption | footnote | reference | float | furniture | front_matter | toc
    bbox: tuple[float, float, float, float]   # 0..1, top-left (as MinerU)
    text: str                    # rendered: inline equations as $…$, links as text
    spans: SpanStats             # n_inline_eq, n_links, bold_prefix ("Encoder:"), styles used
    continues_from: str | None   # block_key this block continues (resolved continues_prev)
    section_id: str | None
    image_path: str | None
    raw: dict                    # the original MinerU JSON, for audit / re-derivation
```

**Roles** (furniture never reaches a chunk):

| MinerU type | role |
|---|---|
| `header`, `footer`, `page_number` | furniture |
| `aside_text` | furniture (parsed for the arXiv stamp first) |
| `doc_title`, author `text` before Abstract | front_matter |
| `paragraph_title` | heading (after the validation in §4) |
| `text` | body |
| `ref_text` | reference |
| `page_footnote` | footnote (attached to the chunk whose text has the matching superscript, else to the page's chunks) |
| `image`, `table`, `chart`, `equation`, `code` | float → Asset (an `equation` also stays inline in the chunk text as `$$…$$`) |
| `*_caption`, `*_footnote` | caption (a `table_footnote` starting with `Table \d+:` is promoted to caption) |
| `index`, and the body under a "Contents" heading | toc (used to validate the tree, not chunked) |

**`continues_prev` resolution:** walk back in global `order` to the nearest
block with the same `type` (`text`→`text`, `ref_text`→`ref_text`,
`table`→`table`), skipping floats, footnotes and furniture. Text is joined
(de-hyphenating a trailing `-`); a continued table has its rows appended, and a
first row identical to the original header row is dropped.

## 4. Section (the tree)

```python
class Section:
    section_id: str              # "s3.2.1", "sA.1", "s_abstract", "s_refs", "s_u7" (unnumbered)
    doc_id: str
    heading_raw: str             # "3.2.1 Scaled Dot-Product Attention"
    number: str | None           # "3.2.1", "A.1"
    title: str                   # "Scaled Dot-Product Attention"
    depth: int                   # 1 = top level
    depth_source: Literal["numbering", "toc", "special", "inherited", "llm"]
    parent_id: str | None
    ancestor_ids: list[str]
    ordinal_path: list[int]      # [3, 2, 1]; appendix letters map to 100+ (A→101)
    order: int                   # position among all sections
    region: Literal["front", "body", "appendix", "references", "back"]
    kind: SectionKind            # abstract | intro | related | background | method | experiments | results |
                                 # analysis | discussion | limitations | conclusion | ethics | acknowledgments |
                                 # appendix | references | other
    page_start: int; page_end: int
    n_tokens: int                # whole subtree
    n_own_tokens: int            # text directly under this heading
    n_assets: int
    summary: str | None          # bottom-up summary cache (filled lazily)
    summary_model: str | None
```

**Heading parsing** (`sar.ingest.headings.parse_heading`):

```
^(?P<num>(\d+|[A-Z])(\.\d+)*)\.?\s+(?P<title>.+)$
```

| Case | Rule |
|---|---|
| `3.2.1 Title`, `1. Introduction` | depth = number of segments (trailing dot ignored) |
| `A Title`, `B.1 Title` | treated as appendix numbering **only** after the first `References`/`Appendix` heading or when the same letter recurs with sub-numbers; otherwise "A Simple Approach" is a title, not section A |
| `Abstract`, `References`, `Acknowledg(e)ments`, `Appendix`, `Contents`, `Limitations`, `Ethics Statement`, `Broader Impact` | special: depth 1, `depth_source="special"` |
| other unnumbered heading in a numbered paper | child of the current section (`depth = current + 1`, `inherited`), unless it looks mislabelled → demoted to a body block with `bold_prefix` (starts with a bullet, ends with `:`, ≤ 3 words, lowercase start, or contains a code-like token) |
| paper with < 50% numbered headings | ask MinerU's `title_leveling` (LLM) through our local vLLM; `depth_source="llm"` |
| TOC present | compare derived tree with TOC entries; mismatches logged |
| second `doc_title` (appendix title, figure text) | demoted to heading or body by the same rules |

**region:** `front` until the Abstract ends; `references` for the References
section; `appendix` for letter-numbered sections or anything under an
`Appendix` heading (wherever it sits); `back` for acknowledgments/ethics after
the conclusion; else `body`.

**kind:** keyword classifier on the normalised title (and the parent's kind
for subsections), e.g. `introduction`→intro, `related work|background`→related,
`method|approach|model|architecture|framework`→method,
`experiment|setup|implementation|training`→experiments,
`result|evaluation|benchmark`→results, `ablation|analysis`→analysis,
`limitation`→limitations. Unmatched subsections inherit the parent's kind.

## 5. Asset (figures, tables, charts, equations, algorithms, code)

```python
class Asset:
    asset_id: str                # "1706.03762:fig1", "…:tab3", "…:eq12" (or ":p4:b6" when unlabelled)
    doc_id: str
    kind: Literal["figure", "chart", "table", "equation", "algorithm", "code"]
    label: str | None            # "Figure 1", "Table 3", "Algorithm 1", "Eq. (5)"
    label_num: str | None        # "1", "3", "A.2"
    caption: str | None          # all caption blocks joined
    footnotes: list[str]
    page_idx: int
    bbox_body: BBox              # 0..1
    bbox_full: BBox              # union of body + captions + footnotes (crop this)
    image_path: str              # MinerU crop (body only)
    content_html: str | None     # tables
    table_shape: tuple[int, int] | None   # rows, cols
    latex: str | None            # equations
    code: str | None; code_lang: str | None   # code / algorithm (algorithm keeps $…$ spans)
    section_id: str              # section in which it is placed
    mentioned_in: list[str]      # chunk_ids whose text mentions the label ("Figure 1", "Fig. 1", "Table 3")
    context: str                 # caption + the sentences that mention it (embedded as caption_ctx)
    vlm_description: str | None  # optional, filled by Qwen3-VL at ingest
    quality_flags: list[str]     # "truncated_html", "no_caption", "many_captions", "caption_from_footnote"
```

**Derivations**

* `label`/`label_num`: regex `^(Figure|Fig\.|Table|Algorithm)\s+([A-Z]?\d+(\.\d+)?)` on the caption;
  equations: trailing `\tag{}` or `(\d+)` in the LaTeX or on the line.
* `mentioned_in`: regex over chunk text for `Fig(ure)?\.?\s*N`, `Table N`,
  `Eq(uation)?\.?\s*\(?N\)?`, `Algorithm N`; written both ways (asset →
  chunks, chunk → `asset_refs`). This is the missing "which section talks
  about this figure" link.
* `truncated_html`: the last `<tr>` contains empty `<td>`s while earlier rows
  do not, or MinerU's log reports truncation → the agent must look at the crop.
* `no_caption` (14 images, 85 charts, 35 tables in the corpus): such assets
  get `context` from the surrounding paragraph only.
* `many_captions`: > 2 caption blocks (seen in a Chinchilla chart) → caption
  stored but flagged.

Why a separate `assets` collection: "show me the figure of X" searches over
captions + mentioning sentences, which a chunk-level search dilutes.

## 6. Reference and citation edges

```python
class Reference:
    ref_id: str                  # "2310.11511:ref37"
    doc_id: str
    order: int
    marker: str | None           # "[37]" for numeric styles; "Lewis et al., 2020" for author-year
    raw: str                     # joined ref_text blocks (continues_prev resolved)
    year: int | None             # regex (19|20)\d{2}
    arxiv_id: str | None         # regex
    doi: str | None
    title_guess: str | None      # heuristic: segment after authors, before venue
    matched_doc_id: str | None   # fuzzy title / arXiv match against the corpus
```

Chunks get `cited_ref_ids` (resolve `[12]`, `[3, 7–9]` or "Author et al.,
2020" in their text) and `cited_doc_ids` (refs that match a corpus paper).
These are the first **cross-paper** edges of the knowledge graph: "which
papers in the collection build on DPR?" becomes a filter on `cited_doc_ids`.

## 7. Chunk (the retrieval unit)

Built from body blocks of one section (after joining continuations, dropping
furniture). Same size rules as before: target 512, max 1,024 tokens, split on
block boundaries, tiny sections merged into the first child.

```python
class Chunk:
    chunk_id: str                # "1706.03762#s3.2.1#0"
    doc_id: str
    # structure
    section_id: str; parent_section_id: str | None; ancestor_section_ids: list[str]
    breadcrumb: list[str]        # ["3 Model Architecture", "3.2 Attention", "3.2.1 Scaled Dot-Product Attention"]
    breadcrumb_text: str         # "Attention Is All You Need > 3 Model Architecture > 3.2 Attention > 3.2.1 …"
    ordinal_path: list[int]
    depth: int
    section_kind: SectionKind
    region: Region
    order: int                   # chunk position in the paper
    part: int; n_parts: int
    position: float              # order / n_chunks (0 = start of paper, 1 = end)
    # content
    text: str                    # markdown-ish: $inline$, $$display$$, captions as "[Figure 1: …]"
    n_tokens: int
    run_in_labels: list[str]     # bold paragraph openers: ["Encoder:", "Decoder:"]
    footnotes: list[str]
    # provenance (exact)
    block_keys: list[str]
    page_start: int; page_end: int
    regions: list[PageRegion]    # [{page_idx, bbox}] union per page → highlight in the PDF
    # derived signals (payload-indexed for filtering)
    asset_ids: list[str]         # assets placed in this chunk
    asset_refs: list[str]        # assets mentioned in the text ("see Table 3")
    has_equation: bool; n_inline_equations: int
    has_table: bool; has_figure: bool; has_code: bool
    has_numbers: bool            # numeric density above threshold (results-like text)
    cited_ref_ids: list[str]; cited_doc_ids: list[str]
    urls: list[str]
    # copied from Document for filtering without a join
    title: str; year: int | None; venue: str | None; arxiv_category: str | None
    quality_flags: list[str]
    text_sha1: str               # dedupe, cache keys for embeddings
```

**Qdrant**

| Collection | Named vectors | Payload indexes |
|---|---|---|
| `chunks` | `text`, `breadcrumb` (sparse `bm25` later) | `doc_id`, `year`, `venue`, `arxiv_category`, `section_kind`, `region`, `depth`, `ancestor_section_ids`, `has_figure`, `has_table`, `has_equation`, `has_numbers`, `asset_refs`, `cited_doc_ids` |
| `assets` | `caption_ctx` (later `vlm_desc`) | `doc_id`, `kind`, `year`, `section_id`, `quality_flags` |

## 8. Example (real values, 1706.03762)

```json
{
  "chunk_id": "1706.03762#s3.1#0",
  "doc_id": "1706.03762",
  "section_id": "s3.1", "parent_section_id": "s3", "ancestor_section_ids": ["s3"],
  "breadcrumb": ["3 Model Architecture", "3.1 Encoder and Decoder Stacks"],
  "breadcrumb_text": "Attention Is All You Need > 3 Model Architecture > 3.1 Encoder and Decoder Stacks",
  "ordinal_path": [3, 1], "depth": 2, "section_kind": "method", "region": "body",
  "text": "Encoder: The encoder is composed of a stack of N = 6 identical layers. … $d_{\\mathrm{model}} = 512$ …\n\nDecoder: The decoder is also composed of a stack of N = 6 identical layers. …",
  "run_in_labels": ["Encoder:", "Decoder:"],
  "block_keys": ["1706.03762:p2:b4", "1706.03762:p2:b5"],
  "page_start": 2, "page_end": 2,
  "regions": [{"page_idx": 2, "bbox": [0.171, 0.633, 0.828, 0.845]}],
  "asset_ids": [], "asset_refs": ["1706.03762:fig1"],
  "has_equation": true, "n_inline_equations": 1,
  "year": 2017, "venue": "NIPS 2017", "arxiv_category": "cs.CL"
}
```

```json
{
  "asset_id": "1706.03762:fig1", "kind": "figure", "label": "Figure 1", "label_num": "1",
  "caption": "Figure 1: The Transformer - model architecture.",
  "page_idx": 2,
  "bbox_body": [0.322, 0.09, 0.678, 0.498],
  "bbox_full": [0.322, 0.09, 0.678, 0.525],
  "image_path": "images/page_2_image_0.jpg",
  "section_id": "s3",
  "mentioned_in": ["1706.03762#s3#0", "1706.03762#s3.1#0"],
  "context": "Figure 1: The Transformer - model architecture. | … shown in the left and right halves of Figure 1, respectively.",
  "quality_flags": []
}
```

## 9. Open points for review

1. Should `assets` be a separate collection (recommended) or extra points in `chunks` with `point_type`?
2. arXiv API for title/authors needs network at ingest time; fallback is page-0 parsing.
3. VLM figure descriptions at ingest (113 images + 256 charts here ≈ minutes on the GPU box): off in M1, switch on if figure questions underperform in eval.
4. MinerU `title_leveling` (LLM) only as a fallback, since numbering covers 89%.
