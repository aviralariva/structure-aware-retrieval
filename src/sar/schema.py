"""Data model v2, derived from real MinerU 4.4.0 middle_json output.

See docs/data-model.md for the meaning and derivation of every field.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

BBox = tuple[float, float, float, float]      # 0..1 page fractions, top-left origin (as MinerU)

SectionKind = Literal[
    "abstract", "intro", "related", "background", "method", "experiments", "results",
    "analysis", "discussion", "limitations", "conclusion", "ethics", "acknowledgments",
    "appendix", "references", "other",
]
Region = Literal["front", "body", "appendix", "references", "back"]
BlockRole = Literal[
    "heading", "body", "caption", "footnote", "reference", "float",
    "furniture", "front_matter", "toc",
]
AssetKind = Literal["figure", "chart", "table", "equation", "algorithm", "code"]


# ---------------------------------------------------------------- Document
class Source(BaseModel):
    pdf_path: str
    pdf_sha256: str
    mineru_version: str
    tier: str
    parse_mode: Literal["txt", "ocr"] | str
    schema_version: str


class Author(BaseModel):
    name: str
    affiliation: str | None = None
    email: str | None = None
    equal_contribution: bool = False


class ArxivStamp(BaseModel):
    arxiv_id: str
    version: int
    primary_category: str
    date: str                                  # ISO date


class Document(BaseModel):
    doc_id: str
    source: Source
    title: str
    title_source: Literal["arxiv_api", "catalog", "doc_title"] = "doc_title"
    authors: list[Author] = Field(default_factory=list)
    arxiv: ArxivStamp | None = None
    year: int | None = None
    year_source: str | None = None            # arxiv_id | first_page:<rule> | arxiv_stamp | catalog | None (unknown)
    venue: str | None = None
    front_matter: str = ""                    # first-page text before the abstract (journal line, authors, dates)
    page_count: int
    page_sizes_pt: list[tuple[float, float]]
    has_abstract: bool = False
    has_appendix: bool = False
    has_toc: bool = False
    n_sections: int = 0
    n_chunks: int = 0
    n_assets: dict[str, int] = Field(default_factory=dict)
    n_references: int = 0
    total_tokens: int = 0
    urls: list[str] = Field(default_factory=list)
    code_url: str | None = None
    quality_flags: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- Block
class SpanStats(BaseModel):
    n_inline_eq: int = 0
    n_links: int = 0
    bold_prefix: str | None = None             # run-in label such as "Encoder:"
    styles: list[str] = Field(default_factory=list)


class Block(BaseModel):
    block_key: str                             # "<doc_id>:p<page>:b<index>[.<part><n>]"
    doc_id: str
    page_idx: int
    index: int
    order: int                                 # global reading order
    type: str                                  # raw MinerU type
    role: BlockRole
    bbox: BBox
    text: str = ""
    spans: SpanStats = Field(default_factory=SpanStats)
    continues_from: str | None = None
    section_id: str | None = None
    image_path: str | None = None
    raw: dict = Field(default_factory=dict)


# ---------------------------------------------------------------- Section
class Section(BaseModel):
    section_id: str
    doc_id: str
    heading_raw: str
    number: str | None = None
    title: str
    depth: int
    depth_source: Literal["numbering", "toc", "special", "inherited", "llm"]
    parent_id: str | None = None
    ancestor_ids: list[str] = Field(default_factory=list)
    ordinal_path: list[int] = Field(default_factory=list)
    order: int
    region: Region = "body"
    kind: SectionKind = "other"
    page_start: int
    page_end: int
    n_tokens: int = 0
    n_own_tokens: int = 0
    n_assets: int = 0
    summary: str | None = None
    summary_model: str | None = None


# ---------------------------------------------------------------- Asset
class Asset(BaseModel):
    asset_id: str
    doc_id: str
    kind: AssetKind
    label: str | None = None
    label_num: str | None = None
    caption: str | None = None
    footnotes: list[str] = Field(default_factory=list)
    page_idx: int
    bbox_body: BBox
    bbox_full: BBox                            # body + captions + footnotes
    image_path: str | None = None
    content_html: str | None = None
    table_shape: tuple[int, int] | None = None
    latex: str | None = None
    code: str | None = None
    code_lang: str | None = None
    section_id: str
    mentioned_in: list[str] = Field(default_factory=list)
    context: str = ""
    vlm_description: str | None = None
    quality_flags: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- Reference
class Reference(BaseModel):
    ref_id: str
    doc_id: str
    order: int
    marker: str | None = None
    raw: str
    year: int | None = None
    arxiv_id: str | None = None
    doi: str | None = None
    title_guess: str | None = None
    matched_doc_id: str | None = None


# ---------------------------------------------------------------- Chunk
class PageRegion(BaseModel):
    page_idx: int
    bbox: BBox


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    # structure
    section_id: str
    parent_section_id: str | None
    ancestor_section_ids: list[str]
    breadcrumb: list[str]
    breadcrumb_text: str
    ordinal_path: list[int]
    depth: int
    section_kind: SectionKind = "other"
    region: Region = "body"
    order: int
    part: int = 0
    n_parts: int = 1
    position: float = 0.0
    # content
    text: str
    n_tokens: int
    run_in_labels: list[str] = Field(default_factory=list)
    footnotes: list[str] = Field(default_factory=list)
    # provenance
    block_keys: list[str]
    page_start: int
    page_end: int
    regions: list[PageRegion] = Field(default_factory=list)
    # derived signals
    asset_ids: list[str] = Field(default_factory=list)
    asset_refs: list[str] = Field(default_factory=list)
    has_equation: bool = False
    n_inline_equations: int = 0
    has_table: bool = False
    has_figure: bool = False
    has_code: bool = False
    has_numbers: bool = False
    cited_ref_ids: list[str] = Field(default_factory=list)
    cited_doc_ids: list[str] = Field(default_factory=list)
    urls: list[str] = Field(default_factory=list)
    # denormalised document fields
    title: str
    year: int | None = None
    venue: str | None = None
    arxiv_category: str | None = None
    quality_flags: list[str] = Field(default_factory=list)
    text_sha1: str = ""

    def payload(self) -> dict:
        return self.model_dump()
