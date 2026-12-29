"""Retrieval operators exposed as LLM tools.

Two kinds of tools:
  leads     search_chunks, search_sections, search_assets, list_papers, get_outline
            -> short JSON (ids, breadcrumbs, snippets, sizes); cheap, not evidence
  evidence  get_chunks, get_section, get_neighbors, summarize, get_figure
            -> full text returned as the ToolMessage *artifact*; the graph's ledger node stores it
               under an id (E1, E2, ...) and replaces the message content with a short stub,
               so the researcher's context stays small no matter how much it reads.

Every tool takes the remaining budget from graph state (InjectedState) where it matters (commandment C3).
"""

from __future__ import annotations

import json
from typing import Annotated, Literal

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from sar.retrieval.index import Corpus
from sar.retrieval.ops import Summarizer, ntok, rolling_summary, search_assets, search_chunks, search_sections
from sar.retrieval.spec import Mix, Scope
from sar.retrieval.workflow import _load_aliases


def _scope(doc_ids=None, year_min=None, year_max=None, section_kinds=None, regions=None, exclude=None) -> Scope:
    return Scope(doc_ids=doc_ids or None, year_min=year_min, year_max=year_max, section_kinds=section_kinds or None,
                 regions=regions or None, exclude_chunk_ids=set(exclude or []))


def _snip(text: str, n: int = 320) -> str:
    t = " ".join(text.split())
    return t if len(t) <= n else t[:n] + "…"


def _remaining(state: dict) -> int:
    return int(state.get("budget", {}).get("context_tokens", 6000)) - int(state.get("ledger_tokens", 0))


SUMMARY_OUT_CAP = 600      # tokens per summarize() result: long summaries cost ~100 s each on an 8B model


def doc_alias_map(corpus: Corpus) -> dict[str, list[str]]:
    """doc_id -> short names ("contriever", "dpr") so the critic can match evidence to named papers."""
    out: dict[str, list[str]] = {}
    for a, d in _load_aliases(corpus).items():
        if a != corpus.documents[d]["title"].lower() and len(a) <= 40:
            out.setdefault(d, []).append(a)
    return out


def evidence_builder(corpus: Corpus):
    """Returns ev(kind, ref, doc_id, breadcrumb, text, cites, image_path=None, extra=None) -> ledger item."""
    doc_aliases = doc_alias_map(corpus)

    def ev(kind, ref, doc_id, breadcrumb, text, cites, image_path=None, extra=None):
        return {"kind": kind, "ref": ref, "doc_id": doc_id, "aliases": doc_aliases.get(doc_id, []),
                "breadcrumb": breadcrumb, "text": text,
                "tokens": ntok(text), "cites": cites, "image_path": image_path, **(extra or {})}
    return ev


def asset_evidence(corpus: Corpus, ev, asset_id: str) -> tuple[str, dict]:
    """Ledger item for a figure/table: caption, table HTML (first 3000 chars) and the image crop."""
    a = corpus.asset_by_id[asset_id]
    title = corpus.documents[a["doc_id"]]["title"]
    text = a.get("caption") or ""
    if a.get("table_text"):
        text += "\n" + a["table_text"][:3000]
    flags = a.get("quality_flags") or []
    note = " WARNING: table HTML is truncated, read the image." if "truncated" in (a.get("table_flags") or []) else ""
    return (f"fetched {a.get('label') or a['kind']} with image{note}",
            ev("asset", asset_id, a["doc_id"], f"{title} > {a.get('label') or a['kind']}", text.strip(),
               a.get("mentioned_in", [])[:2], image_path=a.get("image_path"), extra={"quality_flags": flags}))


def make_tools(corpus: Corpus, summarizer: Summarizer | None = None, summary_out_cap: int = SUMMARY_OUT_CAP):
    summarizer = summarizer or Summarizer()
    mix = Mix()
    aliases = _load_aliases(corpus)
    doc_aliases = doc_alias_map(corpus)
    ev = evidence_builder(corpus)

    def _sid(doc_id: str, section_id: str) -> str | None:
        """Resolve the section ids models actually send: 's5.1', '5.1', 'Section 5.1', '5.1 Method', 'root'."""
        sid = str(section_id or "").strip()
        if sid in ("root", ""):
            return "root"
        if corpus.section(doc_id, sid):
            return sid
        import re as _re
        num = _re.match(r"(?:section\s+|sec\.?\s*|s)?([A-Za-z]?\d+(?:\.\d+)*)\.?(?:\s|$)", sid, _re.I)
        if num and corpus.section(doc_id, "s" + num.group(1)):
            return "s" + num.group(1)
        low = sid.lower()
        for (d, k), sec in corpus.sections.items():      # heading text match
            if d == doc_id and sec["heading_raw"].lower().lstrip("0123456789. ") == low.lstrip("0123456789. "):
                return k
        return None

    def _bad_sid(doc_id: str, section_id: str) -> str:
        if doc_id not in corpus.documents:
            return f"unknown doc_id {doc_id!r}: use list_papers to get doc_ids"
        return (f"unknown section_id {section_id!r} for {doc_id}: section ids look like 's3.2' or 's_abstract'; "
                f"call get_outline({doc_id!r}) to see them")

    # ------------------------------------------------------------ leads
    @tool
    def list_papers(query: str = "", year_min: int | None = None, year_max: int | None = None) -> str:
        """Find papers in the collection by name, alias, acronym or title words, and/or by year.
        Returns doc_id, title, year, sections and size. An empty result means the paper is NOT in the collection."""
        import re as _re
        q = query.lower().strip()
        by_alias = {dd for a, dd in aliases.items()
                    if q and _re.search(r"(?<![\w-])" + _re.escape(a) + r"(?![\w-])", q)}
        qt = [t for t in _re.findall(r"\w+", q) if t not in {"the", "paper", "a", "of", "on"}]
        out = []
        for d, doc in corpus.documents.items():
            y = doc.get("year")
            if y is not None and ((year_min and y < year_min) or (year_max and y > year_max)):   # unknown year stays
                continue
            title = doc["title"].lower()
            hit = not q or d in by_alias or q in title or (qt and all(t in title for t in qt))
            if hit:
                out.append({"doc_id": d, "title": doc["title"], "aliases": doc_aliases.get(d, []), "year": y, "n_sections": doc["n_sections"],
                            "total_tokens": doc["total_tokens"], "has_appendix": doc["has_appendix"]})
        return json.dumps(out[:25])

    @tool
    def get_outline(doc_id: str, max_depth: int = 2) -> str:
        """Heading tree of one paper with section_id, kind (method, results, ...), region and n_tokens per section.
        Use it before reading a paper you do not know (commandment C3)."""
        secs = sorted([s for (d, _), s in corpus.sections.items() if d == doc_id and s["depth"] <= max_depth
                       and s["section_id"] != "s_front"], key=lambda s: s["order"])
        return json.dumps([{"section_id": s["section_id"], "heading": s["heading_raw"], "depth": s["depth"],
                            "kind": s["kind"], "region": s["region"], "n_tokens": s["n_tokens"]} for s in secs])

    @tool
    def search_chunks_tool(query: str, doc_ids: list[str] | None = None, section_kinds: list[str] | None = None,
                           year_min: int | None = None, year_max: int | None = None,
                           regions: list[str] | None = None, exclude_chunk_ids: list[str] | None = None,
                           k: int = 6) -> str:
        """Hybrid search (keywords + embeddings over text and breadcrumbs) for passages. Phrase the query the way
        the passage would state it. Returns chunk_id, breadcrumb, score and a snippet; fetch full text with get_chunks."""
        hits = search_chunks(corpus, query, _scope(doc_ids, year_min, year_max, section_kinds, regions, exclude_chunk_ids),
                             mix, k=k)
        return json.dumps([{"chunk_id": h.chunk_id, "breadcrumb": corpus.chunk_by_id[h.chunk_id]["breadcrumb_text"],
                            "score": round(h.score, 4), "n_tokens": corpus.chunk_by_id[h.chunk_id]["n_tokens"],
                            "snippet": _snip(corpus.chunk_by_id[h.chunk_id]["text"])} for h in hits])
    search_chunks_tool.name = "search_chunks"

    @tool
    def search_sections_tool(query: str, doc_ids: list[str] | None = None, section_kinds: list[str] | None = None,
                             k: int = 5) -> str:
        """Find sections (not passages) by what they are about or what role they play: 'limitations',
        'ablation', 'training details'. Returns section_id, breadcrumb, kind and n_tokens (cost of get_section)."""
        secs = search_sections(corpus, query, _scope(doc_ids, section_kinds=section_kinds), mix, k=k)
        out = []
        for d, sid, sc in secs:
            s = corpus.section(d, sid)
            out.append({"doc_id": d, "section_id": sid, "heading": s["heading_raw"], "kind": s["kind"],
                        "n_tokens": s["n_tokens"], "score": round(sc, 4),
                        "children": corpus.children.get((d, sid), [])})
        return json.dumps(out)
    search_sections_tool.name = "search_sections"

    @tool
    def search_assets_tool(query: str, doc_ids: list[str] | None = None, kinds: list[str] | None = None,
                           k: int = 4) -> str:
        """Find figures, charts, tables, equations or algorithms by caption and by the sentences that cite them.
        Returns asset_id, label, caption and quality flags; fetch the image with get_figure."""
        found = search_assets(corpus, query, Scope(doc_ids=doc_ids or None, asset_kinds=kinds or None), mix, k=k)
        return json.dumps([{"asset_id": a, "label": corpus.asset_by_id[a].get("label"),
                            "kind": corpus.asset_by_id[a]["kind"], "caption": _snip(corpus.asset_by_id[a].get("caption") or "", 200),
                            "quality_flags": corpus.asset_by_id[a].get("quality_flags")} for a, _ in found])
    search_assets_tool.name = "search_assets"

    # ------------------------------------------------------------ evidence
    @tool(response_format="content_and_artifact")
    def get_chunks(chunk_ids: list[str], state: Annotated[dict, InjectedState]) -> tuple[str, list]:
        """Fetch the full text of specific chunks (from search results) as evidence."""
        items, left = [], _remaining(state)
        for cid in chunk_ids[:6]:
            c = corpus.chunk_by_id.get(cid)
            if not c:
                continue
            if c["n_tokens"] > left:
                break
            items.append(ev("chunk", cid, c["doc_id"], c["breadcrumb_text"], c["text"], [cid]))
            left -= c["n_tokens"]
        return f"fetched {len(items)} chunk(s)", items

    @tool(response_format="content_and_artifact")
    def get_section(doc_id: str, section_id: str, state: Annotated[dict, InjectedState],
                    include_children: bool = True) -> tuple[str, list]:
        """Fetch the full text of a section (and its subsections) in reading order as evidence.
        section_id comes from get_outline / search_sections (e.g. 's3.2').
        Refused when larger than the remaining budget: use summarize instead (commandment C3)."""
        sid = _sid(doc_id, section_id)
        if sid is None or sid == "root":
            return _bad_sid(doc_id, section_id) + (" (use summarize for a whole paper)" if sid == "root" else ""), []
        section_id = sid
        cs = corpus.subtree_chunks(doc_id, section_id) if include_children else \
            corpus.section_chunks.get((doc_id, section_id), [])
        s = corpus.section(doc_id, section_id)
        if not cs or not s:
            return f"no text for {doc_id}/{section_id}", []
        n = sum(c["n_tokens"] for c in cs)
        if n > _remaining(state):
            return (f"REFUSED (C3): {doc_id}/{section_id} has {n} tokens but only {_remaining(state)} remain. "
                    f"Call summarize on it, or get_chunks for specific parts."), []
        crumb = cs[0]["breadcrumb_text"].split(" > ")[0] + " > " + " > ".join(
            [corpus.section(doc_id, a)["heading_raw"] for a in s["ancestor_ids"]] + [s["heading_raw"]])
        text = "\n\n".join(c["text"] for c in cs)
        return f"fetched section {s['heading_raw']} ({n} tokens)", [
            ev("section", f"{doc_id}/{section_id}", doc_id, crumb, text, [c["chunk_id"] for c in cs])]

    @tool(response_format="content_and_artifact")
    def get_neighbors(chunk_id: str, state: Annotated[dict, InjectedState], before: int = 1,
                      after: int = 1) -> tuple[str, list]:
        """Fetch the chunks just before/after a chunk in reading order (for passages that start or end mid-argument)."""
        c = corpus.chunk_by_id.get(chunk_id)
        if not c:
            return "unknown chunk_id", []
        seq = corpus.doc_chunks[c["doc_id"]]
        items, left = [], _remaining(state)
        for x in seq[max(0, c["order"] - before): c["order"]] + seq[c["order"] + 1: c["order"] + 1 + after]:
            if x["n_tokens"] <= left:
                items.append(ev("chunk", x["chunk_id"], x["doc_id"], x["breadcrumb_text"], x["text"], [x["chunk_id"]]))
                left -= x["n_tokens"]
        return f"fetched {len(items)} neighbor chunk(s)", items

    @tool(response_format="content_and_artifact")
    def summarize(doc_id: str, state: Annotated[dict, InjectedState], section_id: str = "root",
                  direction: Literal["top_down", "bottom_up"] = "bottom_up", focus: str = "",
                  points_of_reference: str = "") -> tuple[str, list]:
        """Rolling hierarchical summary of a whole paper (section_id='root') or a section that is too large to read.
        top_down keeps the narrative order; bottom_up summarises subsections first (overviews, contributions).
        focus = what the summary is for; points_of_reference = facts, names and numbers it must keep."""
        if doc_id not in corpus.documents:
            return _bad_sid(doc_id, section_id), []
        sid = _sid(doc_id, section_id)
        if sid is None:
            return _bad_sid(doc_id, section_id), []
        section_id = sid
        budget = state.get("budget", {})
        if _remaining(state) < 350:
            return "REFUSED (C9): no budget left for a summary", []
        # C9: one summary never takes more than summary_out_cap tokens (hard cap, also sent as max_tokens)
        out_tokens = max(150, min(summary_out_cap, _remaining(state) - 200))
        text, st = rolling_summary(corpus, doc_id, section_id, direction, focus or state.get("question", ""),
                                   int(budget.get("summary_window", 12000)), out_tokens, summarizer,
                                   points_of_reference)
        title = corpus.documents[doc_id]["title"]
        crumb = title if section_id == "root" else f"{title} > {corpus.section(doc_id, section_id)['heading_raw']}"
        cites = [c["chunk_id"] for c in (corpus.doc_chunks[doc_id] if section_id == "root"
                                         else corpus.subtree_chunks(doc_id, section_id))]
        return (f"summary of {crumb}: {st['calls']} summariser call(s), largest prompt {st['max_prompt_tokens']} tokens",
                [ev("summary", f"{doc_id}/{section_id}", doc_id, crumb, text, cites, extra={"summary_stats": st})])

    @tool(response_format="content_and_artifact")
    def get_figure(asset_id: str, state: Annotated[dict, InjectedState]) -> tuple[str, list]:
        """Fetch a figure/table: its caption, table HTML if any, the passage that cites it, and the image crop,
        which is passed to the vision model when the answer is written (commandment C5)."""
        if asset_id not in corpus.asset_by_id:
            return "unknown asset_id", []
        msg, item = asset_evidence(corpus, ev, asset_id)
        return msg, [item]

    return [list_papers, get_outline, search_chunks_tool, search_sections_tool, search_assets_tool,
            get_chunks, get_section, get_neighbors, summarize, get_figure]
