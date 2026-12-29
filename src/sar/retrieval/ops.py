"""Retrieval operators. Each takes and returns plain data, so the planner can
chain them in any order and the trace can show what every step did.

    search_chunks     hybrid ranking: BM25(text) + BM25(breadcrumb) + dense(text) + dense(breadcrumb)
                      fused by weighted reciprocal rank, plus a section-kind prior
    search_sections   chunk hits aggregated per section (where in a paper a topic lives)
    search_assets     figures/tables/equations by caption + mentioning sentences
    diversify         MMR with a per-paper cap
    expand            grow hits along the structure: neighbors, section, auto-merge, subtree
    pack              fill the context budget by priority, then lay out in reading order
    rolling_summary   top-down or bottom-up summarisation when a subtree exceeds the window
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from sar.retrieval.index import Corpus, tokenize
from sar.retrieval.spec import Expand, Hints, Mix, Scope

RRF_K = 60


@dataclass
class Hit:
    chunk_id: str
    score: float
    signals: dict[str, int] = field(default_factory=dict)   # signal -> rank (1-based)


@dataclass
class Item:
    """One piece of evidence in the packed context."""
    kind: str                 # chunk | section | asset | summary
    ref: str                  # chunk_id, "doc_id/section_id", asset_id
    doc_id: str
    breadcrumb: str
    text: str
    tokens: int
    score: float
    order: tuple = ()         # reading-order key
    cites: list[str] = field(default_factory=list)   # chunk_ids this item is built from
    image_path: str | None = None
    group: str | None = None  # compare target / sub-question label


def ntok(text: str) -> int:
    return int(len(re.findall(r"\w+|[^\w\s]", text)) * 1.1)


def _mask(corpus: Corpus, scope: Scope) -> np.ndarray:
    sch = getattr(corpus, "schema", None)
    return np.array([scope.accepts_chunk(c, sch) for c in corpus.chunks], dtype=bool)


def _rrf(rankings: dict[str, tuple[float, list[int]]]) -> dict[int, tuple[float, dict[str, int]]]:
    fused: dict[int, list] = {}
    for name, (w, ranked) in rankings.items():
        if w <= 0:
            continue
        for r, i in enumerate(ranked, 1):
            e = fused.setdefault(i, [0.0, {}])
            e[0] += w / (RRF_K + r)
            e[1][name] = r
    return {i: (s, sig) for i, (s, sig) in fused.items()}


def _best_of(corpus: Corpus, query: str, allowed: np.ndarray, depth: int) -> list[int]:
    """One ranking (text BM25 + text vectors) inside a subset of chunks."""
    r = {n: (1.0, sorted(sc, key=lambda i: -sc[i])[:depth]) for n, sc in
         [("l", corpus.bm25_text.scores(query, allowed)), ("d", corpus.dense_scores("text", query, allowed))] if sc}
    f = _rrf(r)
    return sorted(f, key=lambda i: -f[i][0])


def _hint_rankings(corpus: Corpus, query: str, allowed: np.ndarray, h: Hints, depth: int) -> dict:
    """Soft hints as extra rankings for the fusion; a chunk outside the hinted set just does not get the bonus."""
    out: dict[str, tuple[float, list[int]]] = {}
    ch = corpus.chunks
    for d in h.doc_ids or []:                      # one ranking per paper: each named paper gets a top spot
        m = allowed & np.array([c["doc_id"] == d for c in ch], dtype=bool)
        if m.any():
            out[f"hint_paper:{d}"] = (1.5, _best_of(corpus, query, m, 20))
    groups = []
    # values come from the record's metadata (inherited from its section and document), so a document-level
    # field such as the year or the venue reaches every passage
    mv = lambda c, f: (c.get("meta") or c).get(f)
    if h.year_min or h.year_max:
        groups.append(("hint_year", lambda c: mv(c, "year") is not None and (not h.year_min or mv(c, "year") >= h.year_min)
                       and (not h.year_max or mv(c, "year") <= h.year_max)))
    if h.section_kinds:
        groups.append(("hint_kind", lambda c: mv(c, "section_kind") in h.section_kinds))
    if h.regions:
        groups.append(("hint_region", lambda c: mv(c, "region") in h.regions))
    if h.venue:
        groups.append(("hint_venue", lambda c: h.venue.lower() in (mv(c, "venue") or "").lower()))
    if getattr(h, "filter", None):
        from sar.retrieval.filters import evaluate
        from sar.retrieval.spec import _schema
        sch = getattr(corpus, "schema", None) or _schema()
        groups.append(("hint_filter", lambda c: evaluate(h.filter, c.get("meta") or c, "chunk", sch)))
    for name, keep in groups:
        m = allowed & np.array([bool(keep(c)) for c in ch], dtype=bool)
        if m.any():
            out[name] = (0.6, _best_of(corpus, query, m, depth))
    if h.heading:
        m = allowed
        if h.doc_ids:
            in_docs = allowed & np.array([c["doc_id"] in h.doc_ids for c in ch], dtype=bool)
            m = in_docs if in_docs.any() else allowed
        for name, sc in [("hint_heading", corpus.bm25_crumb.scores(h.heading, m)),
                         ("hint_heading_dense", corpus.dense_scores("breadcrumb", h.heading, m))]:
            if sc:
                out[name] = (0.6, sorted(sc, key=lambda i: -sc[i])[:depth])
    return out


def search_chunks(corpus: Corpus, query: str, scope: Scope, mix: Mix, k: int = 8,
                  prefer_kinds: list[str] | None = None, depth: int = 100, hints: Hints | None = None) -> list[Hit]:
    """scope excludes (known values only, unless scope.strict); hints only raise rank."""
    allowed = _mask(corpus, scope)
    rankings = _hint_rankings(corpus, query, allowed, hints, depth) if hints else {}
    for name, w, fn in [
        ("lexical", mix.lexical, lambda: corpus.bm25_text.scores(query, allowed)),
        ("breadcrumb", mix.breadcrumb, lambda: corpus.bm25_crumb.scores(query, allowed)),
        ("dense", mix.dense, lambda: corpus.dense_scores("text", query, allowed)),
        ("dense_breadcrumb", mix.breadcrumb, lambda: corpus.dense_scores("breadcrumb", query, allowed)),
    ]:
        if w <= 0:
            continue
        sc = fn()
        if sc:
            rankings[name] = (w, sorted(sc, key=lambda i: -sc[i])[:depth])
    fused = _rrf(rankings)
    if prefer_kinds and mix.structure_prior > 0:
        for i, (s, sig) in fused.items():
            if corpus.chunks[i]["section_kind"] in prefer_kinds:
                fused[i] = (s * (1 + mix.structure_prior), sig)
    best = sorted(fused, key=lambda i: -fused[i][0])[:k]
    return [Hit(corpus.chunks[i]["chunk_id"], fused[i][0], fused[i][1]) for i in best]


def search_sections(corpus: Corpus, query: str, scope: Scope, mix: Mix, k: int = 5,
                    prefer_kinds: list[str] | None = None) -> list[tuple[str, str, float]]:
    """Rank sections by their best chunk plus a small bonus for several hitting chunks."""
    crumb_heavy = Mix(lexical=mix.lexical * 0.7, dense=mix.dense * 0.7, breadcrumb=max(mix.breadcrumb, 1.2),
                      structure_prior=mix.structure_prior)
    hits = search_chunks(corpus, query, scope, crumb_heavy, k=60, prefer_kinds=prefer_kinds)
    agg: dict[tuple[str, str], list[float]] = {}
    for h in hits:
        c = corpus.chunk_by_id[h.chunk_id]
        agg.setdefault((c["doc_id"], c["section_id"]), []).append(h.score)
    ranked = sorted(agg.items(), key=lambda kv: -(max(kv[1]) + 0.25 * sum(sorted(kv[1])[:-1])))
    return [(d, s, max(v)) for (d, s), v in ranked[:k]]


def search_assets(corpus: Corpus, query: str, scope: Scope, mix: Mix, k: int = 4,
                  hints: Hints | None = None) -> list[tuple[str, float]]:
    years = {d: v.get("year") for d, v in corpus.documents.items()}
    allowed = np.array([scope.accepts_asset(a, years.get(a["doc_id"]), getattr(corpus, "schema", None))
                        for a in corpus.assets], dtype=bool)
    rankings = {}
    sc = corpus.bm25_asset.scores(query, allowed)
    if sc:
        rankings["lexical"] = (mix.lexical, sorted(sc, key=lambda i: -sc[i])[:100])
    dn = corpus.dense_scores("asset", query, allowed)
    if dn:
        rankings["dense"] = (mix.dense, sorted(dn, key=lambda i: -dn[i])[:100])
    for d in (hints.doc_ids if hints else None) or []:
        m = allowed & np.array([a["doc_id"] == d for a in corpus.assets], dtype=bool)
        for name, sc in [("l", corpus.bm25_asset.scores(query, m)), ("d", corpus.dense_scores("asset", query, m))]:
            if sc:
                rankings[f"hint_{d}_{name}"] = (1.0, sorted(sc, key=lambda i: -sc[i])[:20])
    fused = _rrf(rankings)
    # prefer labelled, captioned, image-bearing assets
    for i in fused:
        a = corpus.assets[i]
        bonus = (1.15 if a.get("caption") else 1.0) * (1.1 if a.get("image_path") else 0.8)
        fused[i] = (fused[i][0] * bonus, fused[i][1])
    best = sorted(fused, key=lambda i: -fused[i][0])[:k]
    return [(corpus.assets[i]["asset_id"], fused[i][0]) for i in best]


def search_documents(corpus: Corpus, query: str, scope: Scope, k: int = 10) -> list[tuple[str, float]]:
    allowed = np.array([scope.accepts_document(corpus.documents[d], getattr(corpus, "schema", None))
                        for d in corpus.doc_order], dtype=bool)
    rankings = {n: (1.0, sorted(sc, key=lambda i: -sc[i])) for n, sc in
                [("lexical", corpus.bm25_docs.scores(query, allowed)), ("dense", corpus.dense_scores("card", query, allowed))]
                if sc}
    fused = _rrf(rankings)
    return [(corpus.doc_order[i], fused[i][0]) for i in sorted(fused, key=lambda i: -fused[i][0])[:k]]


def diversify(corpus: Corpus, hits: list[Hit], lam: float, k: int, max_per_paper: int | None = None) -> list[Hit]:
    """Maximal marginal relevance on token sets; lam=0 keeps the relevance order."""
    if not hits:
        return []
    toks = {h.chunk_id: set(tokenize(corpus.chunk_by_id[h.chunk_id]["text"])) for h in hits}
    top = hits[0].score or 1.0
    chosen: list[Hit] = []
    per_paper: dict[str, int] = {}
    pool = list(hits)
    while pool and len(chosen) < k:
        def value(h: Hit) -> float:
            sim = max((len(toks[h.chunk_id] & toks[c.chunk_id]) / max(len(toks[h.chunk_id] | toks[c.chunk_id]), 1)
                       for c in chosen), default=0.0)
            return (1 - lam) * h.score / top - lam * sim
        best = max(pool, key=value)
        pool.remove(best)
        d = corpus.chunk_by_id[best.chunk_id]["doc_id"]
        if max_per_paper and per_paper.get(d, 0) >= max_per_paper:
            continue
        per_paper[d] = per_paper.get(d, 0) + 1
        chosen.append(best)
    return chosen


def _chunk_item(c: dict, score: float, group: str | None = None) -> Item:
    return Item("chunk", c["chunk_id"], c["doc_id"], c["breadcrumb_text"], c["text"], c["n_tokens"], score,
                (c["doc_id"], c["order"]), [c["chunk_id"]], group=group)


def _section_item(corpus: Corpus, doc_id: str, section_id: str, score: float, group: str | None = None) -> Item:
    cs = corpus.subtree_chunks(doc_id, section_id)
    s = corpus.section(doc_id, section_id)
    crumb = cs[0]["breadcrumb_text"].rsplit(" > ", max(len(cs[0]["breadcrumb"]) - len(s["ancestor_ids"]) - 1, 0))[0] \
        if cs else f"{corpus.documents[doc_id]['title']} > {s['heading_raw']}"
    text = "\n\n".join(f"### {c['breadcrumb'][-1]}\n{c['text']}" if c["part"] == 0 and c["section_id"] != section_id
                       else c["text"] for c in cs)
    return Item("section", f"{doc_id}/{section_id}", doc_id, crumb, text, sum(c["n_tokens"] for c in cs), score,
                (doc_id, cs[0]["order"] if cs else 0), [c["chunk_id"] for c in cs], group=group)


def expand(corpus: Corpus, hits: list[Hit], mode: Expand, section_cap: int, group: str | None = None) -> list[Item]:
    """Grow hits along the document structure.

    neighbors   add the chunk before/after when the hit opens or ends mid-thought
    section     replace a hit by its whole section if the section fits section_cap tokens
    auto_merge  replace sibling hits by their parent section when >= 2 of its chunks hit,
                or >= half of its chunks (small-to-big retrieval)
    tree        same as section but for the top-level ancestor (used before summarising)
    """
    items: list[Item] = []
    seen: set[str] = set()
    if mode in (Expand.NONE, Expand.NEIGHBORS):
        for h in hits:
            c = corpus.chunk_by_id[h.chunk_id]
            if c["chunk_id"] in seen:
                continue
            seen.add(c["chunk_id"])
            items.append(_chunk_item(c, h.score, group))
            if mode == Expand.NEIGHBORS:
                seq = corpus.doc_chunks[c["doc_id"]]
                pos = c["order"]
                txt = c["text"].lstrip()
                if pos > 0 and (txt[:1].islower() or re.match(r"^(this|these|such|it|they|thus|however)\b", txt, re.I)):
                    p = seq[pos - 1]
                    if p["chunk_id"] not in seen:
                        seen.add(p["chunk_id"])
                        items.append(_chunk_item(p, h.score * 0.5, group))
                if c["part"] < c["n_parts"] - 1 and pos + 1 < len(seq):
                    n = seq[pos + 1]
                    if n["chunk_id"] not in seen and not c["text"].rstrip().endswith((".", ")", "]")):
                        seen.add(n["chunk_id"])
                        items.append(_chunk_item(n, h.score * 0.5, group))
        return items

    by_section: dict[tuple[str, str], list[Hit]] = {}
    for h in hits:
        c = corpus.chunk_by_id[h.chunk_id]
        by_section.setdefault((c["doc_id"], c["section_id"]), []).append(h)

    if mode == Expand.AUTO_MERGE:
        # bubble up: if >= 2 hits share a parent, or a section is mostly hit, take the parent/section
        parents: dict[tuple[str, str], list[Hit]] = {}
        for (d, s), hs in by_section.items():
            sec = corpus.section(d, s)
            if sec and sec.get("parent_id"):
                parents.setdefault((d, sec["parent_id"]), []).extend(hs)
        merged_sections = {}
        for (d, p), hs in parents.items():
            if len({corpus.chunk_by_id[h.chunk_id]["section_id"] for h in hs}) >= 2:
                sec_tokens = sum(c["n_tokens"] for c in corpus.subtree_chunks(d, p))
                if sec_tokens <= section_cap:
                    merged_sections[(d, p)] = max(h.score for h in hs)
        covered = set()
        for (d, p), score in merged_sections.items():
            it = _section_item(corpus, d, p, score, group)
            items.append(it)
            covered.update(it.cites)
        for h in hits:
            if h.chunk_id in covered:
                continue
            c = corpus.chunk_by_id[h.chunk_id]
            sec_chunks = corpus.section_chunks[(c["doc_id"], c["section_id"])]
            hs = by_section[(c["doc_id"], c["section_id"])]
            if len(hs) >= max(2, (len(sec_chunks) + 1) // 2) and sum(x["n_tokens"] for x in sec_chunks) <= section_cap:
                it = _section_item(corpus, c["doc_id"], c["section_id"], max(x.score for x in hs), group)
                items.append(it)
                covered.update(it.cites)
            else:
                items.append(_chunk_item(c, h.score, group))
                covered.add(h.chunk_id)
        return items

    # section / tree
    done: set[tuple[str, str]] = set()
    for h in hits:
        c = corpus.chunk_by_id[h.chunk_id]
        sid = c["section_id"]
        if mode == Expand.TREE and c.get("ancestor_section_ids"):
            sid = c["ancestor_section_ids"][0]
        key = (c["doc_id"], sid)
        if key in done:
            continue
        done.add(key)
        tokens = sum(x["n_tokens"] for x in corpus.subtree_chunks(*key))
        if mode == Expand.TREE or tokens <= section_cap:
            items.append(_section_item(corpus, c["doc_id"], sid, h.score, group))
        else:
            items.append(_chunk_item(c, h.score, group))
    return items


def pack(items: list[Item], budget_tokens: int, reading_order: bool = True) -> tuple[list[Item], list[Item]]:
    """Greedy by score (deduplicating chunks already covered), then sort into reading order.
    Returns (packed, overflow)."""
    used = 0
    covered: set[str] = set()
    packed, overflow = [], []
    for it in sorted(items, key=lambda x: -x.score):
        if it.cites and set(it.cites) <= covered:
            continue
        if used + it.tokens > budget_tokens:
            overflow.append(it)
            continue
        packed.append(it)
        used += it.tokens
        covered.update(it.cites)
    if reading_order:
        doc_rank: dict[str, float] = {}
        for it in packed:
            doc_rank[it.doc_id] = max(doc_rank.get(it.doc_id, 0), it.score)
        packed.sort(key=lambda x: (x.group or "", -doc_rank[x.doc_id], x.order))
    return packed, overflow


# ---------------------------------------------------------------- summarisation
SUMMARY_PROMPT = ("Summarise the following excerpt of a research paper. Keep claims, numbers, model and dataset "
                  "names, and keep the order of the argument.")


def _extractive(text: str, focus: str, max_tokens: int) -> str:
    """Fallback when no LLM is reachable: keep the sentences that best match the focus, in order."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 20]
    if not sents:
        return text[: max_tokens * 4]
    q = set(tokenize(focus))
    scored = []
    for i, s in enumerate(sents):
        t = set(tokenize(s))
        score = len(t & q) / (1 + len(q)) + (0.3 if i == 0 else 0) + (0.15 if re.search(r"\d", s) else 0)
        scored.append((score, i, s))
    keep, used = [], 0
    for score, i, s in sorted(scored, reverse=True):
        n = ntok(s)
        if used + n > max_tokens:
            continue
        keep.append((i, s))
        used += n
    return " ".join(s for _, s in sorted(keep))


class Summarizer:
    def __init__(self, llm=None, model: str | None = None):
        self.llm, self.model = llm, model
        self.extra_tokens = 0          # thinking room for reasoning models, on top of the summary's own cap
        self.extra_body: dict = {}     # e.g. {"reasoning_effort": "low"}

    def __call__(self, text: str, focus: str, points_of_reference: str, max_tokens: int) -> str:
        if self.llm is None:
            return _extractive(text, focus + " " + points_of_reference, max_tokens)
        if hasattr(self.llm, "invoke") and not hasattr(self.llm, "chat"):     # LangChain chat model
            from langchain_core.messages import HumanMessage, SystemMessage
            msgs = [SystemMessage(SUMMARY_PROMPT),
                    HumanMessage(f"Points of reference (must be kept): {points_of_reference}\n"
                                 f"Focus: {focus}\nWrite at most {max_tokens} tokens.\n\nExcerpt:\n{text}")]
            from sar.agent import openrouter as orr
            if orr.active() and hasattr(self.llm, "model_copy"):
                # OpenRouter: the same streamed call as the agent's (pinned provider, cost record, spending limit)
                from sar.agent.streaming import stream_call
                llm = self.llm.model_copy(update={"max_tokens": int(max_tokens * 1.5) + 50})
                r = stream_call(llm, msgs, step="summary", think_tokens=int(self.extra_tokens or 0),
                                extra=dict(self.extra_body or {}) or None)
            else:
                kw = {"max_tokens": int(max_tokens * 1.5) + 50 + int(self.extra_tokens or 0), **(self.extra_body or {})}
                llm = self.llm.bind(**kw) if hasattr(self.llm, "bind") else self.llm
                r = llm.invoke(msgs)
            out = str(r.content).strip()
            # a reasoning model can spend the whole cap thinking and return nothing: keep the best sentences instead
            return out or _extractive(text, focus + " " + points_of_reference, max_tokens)
        r = self.llm.chat.completions.create(
            model=self.model, temperature=0.1, max_tokens=max_tokens,
            messages=[{"role": "system", "content": SUMMARY_PROMPT},
                      {"role": "user", "content": f"Points of reference (must be kept): {points_of_reference}\n"
                                                  f"Focus: {focus}\n\nExcerpt:\n{text}"}])
        return r.choices[0].message.content.strip()


def rolling_summary(corpus: Corpus, doc_id: str, section_id: str, direction: str, focus: str, window: int,
                    out_tokens: int, summarize: Summarizer, points_of_reference: str = "") -> tuple[str, dict]:
    """Summarise a subtree that does not fit the window.

    top_down   read chunks in order; when buffer + next chunk > window, replace the buffer by its summary
    bottom_up  summarise leaves, then each parent from its own text + children's summaries, to the root
    Returns (summary, stats) where stats records calls and the largest prompt sent.
    """
    stats = {"calls": 0, "max_prompt_tokens": 0, "direction": direction}

    def call(text: str, n: int) -> str:
        stats["calls"] += 1
        stats["max_prompt_tokens"] = max(stats["max_prompt_tokens"], ntok(text))
        return summarize(text, focus, points_of_reference, n)

    if direction == "top_down":
        chunks = corpus.subtree_chunks(doc_id, section_id) if section_id != "root" else corpus.doc_chunks[doc_id]
        buf = ""
        per_call = max(out_tokens, min(window // 6, 2 * out_tokens))   # intermediate summaries stay short too
        last_heading = None
        for c in chunks:
            heading = c["breadcrumb"][0] if c["breadcrumb"] else ""
            piece = (f"## {heading}\n" if heading != last_heading else "") + c["text"]
            last_heading = heading
            if buf and ntok(buf) + ntok(piece) > window:
                buf = call(buf, per_call)
            buf = (buf + "\n\n" + piece).strip()
        return (call(buf, out_tokens) if ntok(buf) > out_tokens else buf), stats

    # bottom_up
    def node(sid: str) -> str:
        own = "\n\n".join(c["text"] for c in corpus.section_chunks.get((doc_id, sid), []))
        kids = [k for k in corpus.children.get((doc_id, sid), [])]
        parts = [own] if own else []
        for k in kids:
            s = corpus.section(doc_id, k)
            ks = node(k)
            if ks:
                parts.append(f"[{s['heading_raw']}] {ks}")
        text = "\n\n".join(parts)
        if not text:
            return ""
        target = max(80, out_tokens // max(len(kids), 1)) if kids else max(80, out_tokens // 2)
        if ntok(text) <= target:
            return text
        if ntok(text) > window:      # roll within the node
            pieces, buf = [], ""
            for p in parts:
                if buf and ntok(buf) + ntok(p) > window:
                    pieces.append(call(buf, target))
                    buf = ""
                buf = (buf + "\n\n" + p).strip()
            pieces.append(buf)
            text = "\n\n".join(pieces)
        return call(text, target)

    if section_id == "root":
        tops = [s["section_id"] for (d, _), s in corpus.sections.items()
                if d == doc_id and not s.get("parent_id") and s["region"] in ("front", "body", "back")
                and s["section_id"] != "s_front"]
        tops.sort(key=lambda sid: corpus.section(doc_id, sid)["order"])
        parts = []
        for sid in tops:
            t = node(sid)
            if t:
                parts.append(f"[{corpus.section(doc_id, sid)['heading_raw']}] {t}")
        joined = "\n\n".join(parts)
        return (call(joined, out_tokens) if ntok(joined) > out_tokens else joined), stats
    return node(section_id), stats
