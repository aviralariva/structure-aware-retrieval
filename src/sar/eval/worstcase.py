"""Worst case for the parser: the same text with no structure and no dates.

strip_structure(corpus_records) simulates MinerU missing every heading: each paper becomes one untitled section, all
breadcrumbs are empty, section kinds and regions are unknown, years and venues are unknown. Figures keep their
captions, the catalog still knows paper titles. Chunk boundaries stay as built (a real failure would also blur
those), so this is optimistic about chunking and pessimistic about everything else.
"""

from __future__ import annotations

import copy
from pathlib import Path

from sar.retrieval.index import Corpus, _load

ROOT_SID = "s_all"


def strip_structure(documents, sections, chunks, assets):
    documents, chunks, assets = copy.deepcopy(documents), copy.deepcopy(chunks), copy.deepcopy(assets)
    for d in documents:
        d.update(year=None, year_source=None, venue=None, arxiv=None, front_matter="", n_sections=1,
                 has_abstract=False, has_appendix=False)
    for c in chunks:
        c.update(section_id=ROOT_SID, parent_section_id=None, ancestor_section_ids=[], breadcrumb=[], breadcrumb_text="",
                 ordinal_path=[], depth=0, section_kind=None, region=None, year=None, venue=None)
    for a in assets:
        a.update(section_id=ROOT_SID)
    tok: dict[str, int] = {}
    for c in chunks:
        tok[c["doc_id"]] = tok.get(c["doc_id"], 0) + c["n_tokens"]
    secs = [{"doc_id": d["doc_id"], "section_id": ROOT_SID, "parent_id": None, "ancestor_ids": [], "heading_raw": "(no heading)",
             "title": "", "number": None, "depth": 1, "order": 0, "kind": "other", "region": "body",
             "n_tokens": tok.get(d["doc_id"], 0)} for d in documents]
    return documents, secs, chunks, assets


def load_stripped(records_dir: str | Path, embedder=None) -> Corpus:
    d = Path(records_dir)
    docs, secs, chunks, assets = strip_structure(_load(d / "documents.jsonl"), _load(d / "sections.jsonl"),
                                                 _load(d / "chunks.jsonl"), _load(d / "assets.jsonl"))
    return Corpus(docs, secs, chunks, assets, _load(d / "references.jsonl"), embedder, d / "cache_stripped")
