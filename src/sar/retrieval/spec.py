"""The few parameters a caller sets. Everything else is derived by the planner.

QuerySpec
  question   the user's question
  scope      which part of the library: papers, years, regions, section kinds, assets only
  intent     what kind of answer is needed (auto-detected when left as AUTO)
  budget     how much context the generator may see, and how many retrieval passes
  expand     how far to grow from a hit along the document structure
  mix        relative weight of the signals fused into one ranking
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Intent(str, Enum):
    AUTO = "auto"
    LOOKUP = "lookup"          # a fact, number or definition: precise chunks
    LOCATE = "locate"          # a named part of a paper ("limitations of X"): sections
    EXPLAIN = "explain"        # how/why something works: hits plus their section context
    SUMMARIZE = "summarize"    # a whole paper or section beyond the budget: rolling summary
    COMPARE = "compare"        # several papers/methods side by side: one sub-query per target
    VISUAL = "visual"          # a figure or table: assets plus the image crop
    SURVEY = "survey"          # across the library ("which papers ..."): metadata + one hit per paper


class Expand(str, Enum):
    NONE = "none"              # hits only
    NEIGHBORS = "neighbors"    # +-1 chunk in reading order
    SECTION = "section"        # the whole section a hit sits in (if it fits)
    AUTO_MERGE = "auto_merge"  # replace hits by their parent section when enough siblings hit
    TREE = "tree"              # whole subtree; summarised when over budget


@dataclass
class Scope:
    """Which records a search may return. The metadata fields are shorthands for one filter expression
    (sar.retrieval.filters): doc_ids, years, regions, section kinds, asset kinds; `filter` adds any expression over
    the schema's fields. under_section and exclude_chunk_ids are structure, not metadata."""
    doc_ids: list[str] | None = None
    year_min: int | None = None
    year_max: int | None = None
    regions: list[str] | None = None          # front, body, appendix, back
    section_kinds: list[str] | None = None    # method, results, limitations, ...
    under_section: tuple[str, str] | None = None   # (doc_id, section_id)
    asset_kinds: list[str] | None = None      # figure, chart, table, equation, algorithm, code
    exclude_chunk_ids: set[str] = field(default_factory=set)
    strict: bool = False      # False: an unknown year/region/section kind passes; True: it is excluded
    filter: dict | None = None                # any further expression over the metadata schema

    def expr(self, target: str = "chunk") -> dict | None:
        """The filter expression for a target: chunk, asset or document."""
        from sar.retrieval.filters import conj
        miss = "fail" if self.strict else "pass"
        parts: list[dict] = []
        if self.doc_ids:
            parts.append({"field": "doc_id", "in": list(self.doc_ids)})
        if self.year_min or self.year_max:
            parts.append({"field": "year", "range": [self.year_min or None, self.year_max or None], "missing": miss})
        if target == "chunk":
            if self.regions:
                parts.append({"field": "region", "in": list(self.regions), "missing": miss})
            if self.section_kinds:
                parts.append({"field": "section_kind", "in": list(self.section_kinds), "missing": miss})
        if target == "asset" and self.asset_kinds:
            parts.append({"field": "asset_kind", "in": list(self.asset_kinds)})
        return conj(*parts, self.filter)

    @staticmethod
    def _meta(rec: dict) -> dict:
        return rec.get("meta") or rec

    def accepts_chunk(self, c: dict, schema=None) -> bool:
        from sar.retrieval.filters import evaluate
        if not evaluate(self.expr("chunk"), self._meta(c), "chunk", schema or _schema()):
            return False
        if self.under_section:
            d, s = self.under_section
            if c["doc_id"] != d or (c["section_id"] != s and s not in c.get("ancestor_section_ids", [])):
                return False
        if c.get("chunk_id") in self.exclude_chunk_ids:
            return False
        return True

    def accepts_asset(self, a: dict, year: int | None = None, schema=None) -> bool:
        from sar.retrieval.filters import evaluate
        meta = a.get("meta") or {"doc_id": a["doc_id"], "year": year, "asset_kind": a.get("kind")}
        return evaluate(self.expr("asset"), meta, "asset", schema or _schema())

    def accepts_document(self, d: dict, schema=None) -> bool:
        """A whole document: only document-level conditions apply (a section kind cannot rule out a document).
        With regions or section kinds set, only the document ids count (as before)."""
        from sar.retrieval.filters import evaluate
        if self.under_section:                    # a search inside one section returns no whole documents
            return False
        if self.regions or self.section_kinds:
            return not self.doc_ids or d["doc_id"] in self.doc_ids
        meta = d.get("meta") or {"doc_id": d["doc_id"], "year": d.get("year")}
        return evaluate(self.expr("document"), meta, "document", schema or _schema())


_SCHEMA = None


def _schema():
    """The metadata schema (config/metadata.yaml, or SAR_METADATA_SCHEMA), loaded once."""
    global _SCHEMA
    if _SCHEMA is None:
        from sar.retrieval.filters import Schema
        _SCHEMA = Schema.load()
    return _SCHEMA


@dataclass
class Hints:
    """Soft preferences. Each one adds a ranking *inside* the hinted set to the fusion, so matching results rise
    and nothing is excluded. Unknown metadata simply earns no boost. Use Scope(strict=True) to exclude."""
    doc_ids: list[str] | None = None
    year_min: int | None = None
    year_max: int | None = None
    section_kinds: list[str] | None = None
    regions: list[str] | None = None
    heading: str | None = None      # matched by similarity against breadcrumbs, not by substring
    venue: str | None = None
    filter: dict | None = None      # any expression over the metadata schema, as a soft preference


@dataclass
class Budget:
    context_tokens: int = 6000      # max evidence tokens handed to the generator
    summary_window: int = 12000     # max tokens per summariser call (rolling summary)
    passes: int = 3                 # max retrieval passes (follow-up searches)
    k: int = 8                      # hits per search before expansion


@dataclass
class Mix:
    """Weights for reciprocal-rank fusion of the signals."""
    lexical: float = 1.0            # BM25 over chunk text
    dense: float = 1.0              # embedding similarity over chunk text
    breadcrumb: float = 0.6         # BM25 + embedding over "Title > 3 Method > 3.2 ..."
    structure_prior: float = 0.3    # boost for sections whose kind matches the intent


@dataclass
class QuerySpec:
    question: str
    scope: Scope = field(default_factory=Scope)
    intent: Intent = Intent.AUTO
    budget: Budget = field(default_factory=Budget)
    expand: Expand | None = None    # None = the planner picks per intent
    mix: Mix = field(default_factory=Mix)
    diversity: float = 0.3          # MMR lambda (0 = pure relevance); caps near-duplicate chunks
    max_per_paper: int | None = None
