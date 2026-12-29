# Retrieval tools: signatures and multi-pass use

Companion to [design.md §3](design.md#3-retrieval-side). This defines the tools
the LangGraph agent (Qwen3-VL-8B) calls, what each returns, and how the agent
chains several calls to collect enough evidence before it answers.

## 0. Design rules shared by every tool

1. **Budgeted.** Every tool that returns text takes `max_tokens` and never
   returns more. The response says how many tokens it used and whether it was
   cut (`truncated: true`), so the agent can decide to page or summarise
   instead of overflowing its context.
2. **Addressable.** Everything returned carries stable ids (`doc_id`,
   `section_id`, `chunk_id`, `image_id`), so the next call can zoom in, step
   sideways or cite. The model never has to copy text to refer to it.
3. **Structure first.** Each hit includes its `breadcrumb_text`, so the model
   always knows *where in which paper* a passage sits, even from a snippet.
4. **Cheap by default.** Search tools return snippets (≈ 120 tokens per hit);
   full text is fetched explicitly with `get_section` / `get_neighbors`.
   This is what makes the multi-pass pattern cheaper than "retrieve top-20
   full chunks once".
5. **Same filter object everywhere.**

### 0.1 Shared types

```python
class Filters(BaseModel):
    doc_ids: list[str] | None = None          # restrict to these papers ("1706.03762")
    year_min: int | None = None
    year_max: int | None = None
    section_kinds: list[SectionKind] | None = None   # "method", "results", "conclusion", ...
    under_section: SectionRef | None = None   # only content inside this subtree
    min_depth: int | None = None              # 1 = top-level sections
    max_depth: int | None = None
    has_image: bool | None = None             # chunk contains a figure/table crop
    has_table: bool | None = None
    exclude_chunk_ids: list[str] | None = None  # skip what the agent already has

class SectionRef(BaseModel):
    doc_id: str
    section_id: str                           # "s3.2"; "root" = whole paper

class ImageStub(BaseModel):                   # what search results say about images
    image_id: str                             # "1706.03762:p3:fig1"
    kind: Literal["figure", "table", "equation", "chart"]
    label: str | None                         # "Figure 1"
    caption: str | None

class ChunkHit(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    year: int | None
    section_id: str
    breadcrumb_text: str                      # "Attention Is All You Need > 3 Model Architecture > 3.2 Attention"
    score: float                              # cosine similarity, 0..1
    snippet: str                              # best-matching ~120 tokens of the chunk
    n_tokens: int                             # size of the full chunk (cost of fetching it)
    page_start: int
    images: list[ImageStub]
```

Every response object also has:

```python
tokens_used: int          # tokens of the text returned in this response
truncated: bool           # true if max_tokens cut the result
next_cursor: str | None   # pass back to get the next page, if any
```

---

## 1. `search_chunks`

```python
def search_chunks(
    query: str,
    filters: Filters | None = None,
    k: int = 8,
    mode: Literal["dense", "hybrid"] = "dense",
    max_tokens: int = 1500,
) -> ChunkSearchResult:  # {hits: list[ChunkHit], tokens_used, truncated, next_cursor}
```

**What:** semantic search over chunk **text** vectors (Qdrant `text`
vector), with filters applied inside the ANN search (not after), so `k`
results are always returned when they exist.

**Parameters**

| Param | Meaning | Guidance for the agent |
|---|---|---|
| `query` | natural-language query; embedded with the Qwen3-Embedding *query* instruction | rewrite the user question into what the *passage* would say ("d_model 512 heads 8"), not the question form |
| `filters` | see `Filters` | add `doc_ids` once the paper is known; `exclude_chunk_ids` on follow-up searches |
| `k` | number of hits | 5–10; more hits ≠ more context, since snippets are short |
| `mode` | `hybrid` adds sparse/BM25 and fuses (RRF) | use for exact terms: model names, dataset names, numbers |
| `max_tokens` | cap on total snippet tokens | default fits 8 hits |

**Returns** ranked `ChunkHit`s. Scores below ~0.35 usually mean "not in the
collection" (calibrated during evaluation).

**Use when:** you need specific facts, numbers, definitions; or to find which
papers discuss something.

---

## 2. `search_sections`

```python
def search_sections(
    query: str,
    filters: Filters | None = None,
    k: int = 8,
    max_tokens: int = 1200,
) -> SectionSearchResult

class SectionHit(BaseModel):
    doc_id: str
    title: str
    section_id: str
    breadcrumb_text: str
    depth: int
    score: float
    n_chunks: int             # chunks in this subtree
    n_tokens: int             # total tokens in this subtree (cost of get_section)
    child_headings: list[str] # one level down, so the agent can narrow
```

**What:** searches the **breadcrumb** vectors and returns *sections*, not
passages (hits from chunks of the same section are merged). Matches the
*role* of a part of a paper: "limitations", "ablation", "training details",
"related work on dense retrieval", even when the body text never uses those
words.

**Parameters:** same meaning as `search_chunks`. `filters.min_depth/max_depth`
is useful here: `max_depth=1` finds top-level sections only.

**Returns** sections with their size (`n_tokens`). The agent uses `n_tokens`
to decide between `get_section` (small) and `summarize` (large).

**Use when:** the question names a part of a paper ("what do they say in the
limitations"), or to locate where a topic is handled before reading it.

---

## 3. `get_outline`

```python
def get_outline(
    doc_id: str,
    max_depth: int = 3,
    include_stats: bool = True,
) -> Outline

class OutlineNode(BaseModel):
    section_id: str
    heading: str              # "3.2 Retrieval"
    depth: int
    kind: SectionKind
    n_tokens: int             # if include_stats
    n_images: int
    children: list["OutlineNode"]

class Outline(BaseModel):
    doc_id: str
    title: str
    authors: list[str]
    year: int | None
    venue: str | None
    total_tokens: int
    root: list[OutlineNode]   # top-level sections in reading order
```

**What:** the heading tree of one paper (the document knowledge graph), built
from the breadcrumb ordinal lists. Small: about 150–400 tokens for a typical
paper.

**Use when:** the question is about a whole paper ("summarise", "what are
the contributions"), or before deciding which sections to read. It is the
map; the other tools are the zoom.

---

## 4. `get_section`

```python
def get_section(
    doc_id: str,
    section_id: str,
    include_children: bool = True,
    max_tokens: int = 3000,
    cursor: str | None = None,
) -> SectionText

class SectionText(BaseModel):
    doc_id: str
    section_id: str
    breadcrumb_text: str
    text: str                 # chunks in reading order; child headings kept as markdown "### 3.2.1 ..."
    chunk_ids: list[str]      # what was included (for citation)
    images: list[ImageStub]
    tokens_used: int
    truncated: bool
    next_cursor: str | None   # continue from the next chunk
```

**What:** ordered full text of one section, optionally with its whole
subtree. Pages with `cursor` if the subtree is larger than `max_tokens`.

**Use when:** a search found the right section and its `n_tokens` fits the
budget. If `n_tokens` is much larger than `max_tokens`, prefer `summarize`.

---

## 5. `get_neighbors`

```python
def get_neighbors(
    chunk_id: str,
    before: int = 1,
    after: int = 1,
    same_section_only: bool = False,
    max_tokens: int = 2000,
) -> NeighborText   # {chunks: list[{chunk_id, breadcrumb_text, text}], tokens_used, truncated}
```

**What:** chunks immediately before/after a chunk in reading order (the
`order` field). Crosses section borders unless `same_section_only`.

**Use when:** a snippet starts mid-argument ("As shown above…", "these
results…"), a table is discussed in the next paragraph, or a definition is
one chunk earlier.

---

## 6. `list_papers`

```python
def list_papers(
    filters: Filters | None = None,
    title_query: str | None = None,   # fuzzy match on title / authors
    sort: Literal["year", "title", "relevance"] = "relevance",
    limit: int = 20,
    cursor: str | None = None,
) -> PaperList   # {papers: list[{doc_id, title, authors, year, venue, n_sections, n_images}], total, next_cursor}
```

**What:** metadata browse, no vectors. Exact and cheap.

**Use when:** the question is about the collection ("which 2024 papers…"),
to resolve a paper name to a `doc_id` ("the LoRA paper" → `2106.09685`), or to
check that a paper is *not* in the collection before answering "I don't
have that".

---

## 7. `get_figure`

```python
def get_figure(
    image_id: str,
    padding_pt: float = 6.0,          # extra margin around the bbox
    include_caption_region: bool = True,
    max_side_px: int = 1280,          # keep VLM image tokens bounded
) -> FigureResult

class FigureResult(BaseModel):
    image_id: str
    doc_id: str
    label: str | None                 # "Figure 1"
    caption: str | None
    page_idx: int
    bbox: tuple[float, float, float, float]
    image: str                        # data:image/png;base64,... (passed to the VLM as image_url)
    approx_image_tokens: int          # so the agent can budget
    referencing_chunk_ids: list[str]  # chunks whose text mentions this figure
```

**What:** returns the crop as an image for the vision model. Re-crops from
the PDF page at the stored bbox (with padding) instead of reusing MinerU's
crop when a sharper image is needed. The LangGraph node puts `image` into the
next model message as an `image_url` content part; Open WebUI also displays it.

**Use when:** the question is about a figure/table's content, or the answer
should show it. `image_id`s come from the `images` of any hit.

---

## 8. `summarize`

```python
def summarize(
    target: SectionRef,                      # section_id="root" for the whole paper
    direction: Literal["top_down", "bottom_up"] = "bottom_up",
    focus: str | None = None,                # points-of-reference prompt
    summary_prompt: str | None = None,       # overrides the default summary instruction
    budget_tokens: int | None = None,        # max context per summariser call (default SUMMARY_BUDGET_TOKENS)
    target_length_tokens: int = 600,         # length of the final summary
    use_cache: bool = True,                  # reuse stored node summaries (bottom_up, no focus)
) -> SummaryResult

class SummaryResult(BaseModel):
    target: SectionRef
    direction: str
    summary: str
    section_summaries: list[{section_id, heading, summary}]   # bottom_up: one per child of target
    cited_chunk_ids: list[str]
    passes: int                   # how many summariser calls were made
    max_context_seen: int         # largest prompt sent; must be <= budget_tokens
    cache_hits: int
```

**What:** the rolling hierarchical summary from design.md §3.2, as a tool.

* `top_down`: read chunks in order, buffer until `budget_tokens`, replace the
  buffer with a summary written under `summary_prompt` + `focus`, continue.
  Preserves narrative and cause-effect order.
* `bottom_up`: summarise leaves, then each parent from its own text and its
  children's summaries, up to `target`. Produces per-section summaries the
  agent can quote, and caches them.

`focus` is the **points-of-reference prompt**: what the summary must keep
(the user's question, entities, numbers, claims). With a `focus`, summaries
are query-specific and not cached.

**Use when:** the subtree is larger than you can read (`n_tokens` >
budget), or the question asks for an overview.

---

## 9. The agent loop (LangGraph)

```
            ┌──────────────┐
 question → │  plan        │  split into sub-questions, pick first tools
            └──────┬───────┘
                   ▼
            ┌──────────────┐
            │  act         │  1..n tool calls (parallel when independent)
            └──────┬───────┘
                   ▼
            ┌──────────────┐  add new evidence to the evidence ledger:
            │  observe     │  {sub_question → [chunk_id, quote, source]}
            └──────┬───────┘
                   ▼
            ┌──────────────┐  every sub-question answered with evidence?
            │  sufficient? │── no, and passes < 6 and budget left ──▶ act
            └──────┬───────┘
                   │ yes (or limits hit → answer with what is known + gaps)
                   ▼
            ┌──────────────┐
            │  answer      │  cite chunk_ids / figures; attach images
            └──────────────┘
```

State kept between passes (LangGraph state):

```python
class AgentState(TypedDict):
    question: str
    sub_questions: list[str]
    evidence: dict[str, list[Evidence]]      # per sub-question
    seen_chunk_ids: set[str]                 # fed to filters.exclude_chunk_ids
    images: list[FigureResult]
    passes: int
    context_tokens: int                      # running count; hard cap from config
```

Only the **evidence ledger** (short quotes + ids) is carried forward, not the
raw tool outputs. That keeps each model call small no matter how many passes
were needed.

Stop rules: every sub-question has at least one supporting quote, *or* six
passes, *or* the context cap. If stopped by a limit, the answer says what is
missing.

---

## 10. Multi-pass walkthroughs

These use real cases from `eval/cases.yaml`. Section ids and scores are
illustrative until step 2 ingests the papers.

### 10.1 Cross-paper comparison (C01)

> "Compare how DPR, ColBERT and Contriever represent queries and documents."

**Plan:** 3 sub-questions, one per model.

**Pass 1: resolve papers** (one call)
```json
list_papers(title_query="Dense Passage Retrieval ColBERT Contriever unsupervised dense")
→ 2004.04906 (DPR), 2004.12832 (ColBERT), 2112.09118 (Contriever)
```

**Pass 2: locate the method sections**, three calls in parallel
```json
search_sections(query="model architecture encoder representation",
                filters={"doc_ids":["2004.04906"], "section_kinds":["method"]}, k=3)
→ s2 "Dense Passage Retriever (DPR)" n_tokens=640 ; s2.1 "Overview" ; s2.2 "Training"
search_sections(query="late interaction architecture query document encoder",
                filters={"doc_ids":["2004.12832"]}, k=3)
→ s3 "ColBERT" n_tokens=2900, children ["3.1 Architecture","3.2 Query & Document Encoders","3.3 Late Interaction", ...]
search_sections(query="contrastive learning training method",
                filters={"doc_ids":["2112.09118"]}, k=3)
→ s3 "Method" n_tokens=1800
```

**Pass 3: read**, sized by `n_tokens`
```json
get_section("2004.04906", "s2", max_tokens=1000)       # small → read it all
get_section("2004.12832", "s3.2", max_tokens=1000)     # ColBERT is big → only the encoder subsections
get_section("2004.12832", "s3.3", max_tokens=800)
get_section("2112.09118", "s3", max_tokens=1200, include_children=false)
```

**Sufficiency check:** all three have quotes on representation. Contriever's
quote covers the training objective but not *how* a passage is pooled into a
vector, so one sub-question is still open.

**Pass 4: targeted fill**
```json
search_chunks(query="average pooling of hidden representations query and document",
              filters={"doc_ids":["2112.09118"], "exclude_chunk_ids":[...seen]}, k=3)
→ hit in s3.1 "Contrastive learning", score 0.71
```

**Answer:** table of DPR (two BERT encoders, [CLS] vector, dot product,
supervised with in-batch negatives) vs ColBERT (per-token vectors, MaxSim
late interaction) vs Contriever (single vector, mean pooling, unsupervised
contrastive pre-training), each row cited. About 4.5k tokens of evidence were
read in total, out of ~30k tokens across the three method sections.

### 10.2 Figure question (I01)

> "Describe the Transformer architecture figure: what's on the encoder side and the decoder side?"

**Pass 1**
```json
search_chunks(query="Transformer model architecture figure encoder decoder stack",
              filters={"has_image": true}, k=5)
→ 1706.03762#s3#0  "… > 3 Model Architecture"  images=[{image_id:"1706.03762:p3:fig1", label:"Figure 1",
   caption:"Figure 1: The Transformer - model architecture."}]
```

**Pass 2: look and read in parallel**
```json
get_figure("1706.03762:p3:fig1")                       # image goes to the VLM
get_section("1706.03762", "s3.1", max_tokens=800)      # "3.1 Encoder and Decoder Stacks"
```

**Answer:** describes both sides from the image (N× stacks, masked
multi-head attention, encoder-decoder attention, Add & Norm, positional
encoding) and checks them against the §3.1 text (N = 6, residual + layer
norm, d_model = 512). The figure is attached to the reply in Open WebUI.

### 10.3 Whole paper beyond the context budget (W01, top-down)

> "Give me a section-by-section summary of the Llama 2 paper." (budget 12k)

**Pass 1**
```json
list_papers(title_query="Llama 2")              → 2307.09288
get_outline("2307.09288", max_depth=2)
→ total_tokens ≈ 55,000; 1 Introduction, 2 Pretraining, 3 Fine-tuning (3.1 SFT, 3.2 RLHF, 3.3 System Message for Multi-Turn Consistency, 3.4 RLHF Results), 4 Safety, 5 Discussion, 6 Related Work, 7 Conclusion, Appendix ...
```

55k tokens is far over the budget, so reading is ruled out.

**Pass 2**
```json
summarize(target={"doc_id":"2307.09288","section_id":"root"},
          direction="top_down",
          summary_prompt="Write a section-by-section summary for an ML engineer. Keep the paper's order.",
          focus="One paragraph per top-level section. Keep model sizes, token counts, the RLHF pipeline and GAtt.",
          budget_tokens=12000)
→ passes=6, max_context_seen=11,840, summary with one paragraph per section
```

**Sufficiency check:** the user asked "section-by-section", and the appendix
was merged into one line. That's acceptable. GAtt is mentioned but thin.

**Pass 3 (optional zoom)**
```json
get_section("2307.09288", "s3.3", max_tokens=900)   # GAtt subsection, small
```

**Answer:** the summary, with GAtt expanded from §3.3. No model call ever saw
more than 12k tokens.

### 10.4 Section-targeted with a cut-off chunk (S01)

> "What limitations do the Self-RAG authors acknowledge?"

```json
// pass 1
search_sections(query="limitations", filters={"doc_ids":["2310.11511"]}, k=3)
→ s6 "Conclusion" n_tokens=310 ; sA "Limitations" (appendix) n_tokens=240   // hypothetical
// pass 2
get_section("2310.11511", "sA"); get_section("2310.11511", "s6")
// sufficiency: sA's last chunk ends with "…as discussed in the next paragraph" → open
// pass 3
get_neighbors("2310.11511#sA#0", before=0, after=1)
```

**Answer:** a list of the stated limitations with page citations.

### 10.5 Negative case (N01)

> "What learning-rate schedule does the Mamba paper use?"

```json
// pass 1, in parallel
list_papers(title_query="Mamba")  → total=0
search_chunks(query="Mamba selective state space model learning rate schedule", k=5, mode="hybrid")
→ best score 0.29; hits are about Transformer/LLaMA schedules
```

**Sufficiency check:** the paper isn't in the collection and no hit mentions
Mamba. Stop.

**Answer:** "The Mamba paper isn't in this collection." It may offer related
schedules it did find (e.g. Llama 2's cosine schedule) and label them as
*not* Mamba's.

### 10.6 Metadata-filtered collection question (M01)

> "Which papers from 2024 propose retrieval methods, and what's each one's core idea?"

```json
// pass 1
list_papers(filters={"year_min":2024,"year_max":2024})
→ 2401.18059 RAPTOR, 2404.16130 GraphRAG, 2406.15319 LongRAG, 2402.03216 BGE M3
// pass 2: the abstract is the cheapest reliable source of "core idea"; 4 calls in parallel
get_section(<each>, "s_abstract", max_tokens=350)
```

**Answer:** four bullet points, each citing its abstract. Two passes, about
1.5k tokens of evidence.

---

## 11. Open WebUI exposure

The Open WebUI Tool exposes **one** high-level method, `ask_papers(question,
paper_filter?)`, which runs the LangGraph agent above and streams status
("searching sections… reading §3.2… summarising 6/9"). The low-level tools
stay inside the agent, which keeps Open WebUI's own model out of the
retrieval loop and the behaviour identical to the evaluation runs.
