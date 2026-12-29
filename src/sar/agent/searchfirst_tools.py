"""The three tools of the search-first agent, as plain functions over a Corpus.

    search(queries, hints..., strict)   ranked hits (leads): passages, figures and papers, grouped by paper
    expand(hit, how)                    explore from a hit: neighbors, parent, section, outline, similar, figure, cited
    summarize(doc_id, section_id)       rolling summary, at most SUMMARY_OUT_CAP tokens

A *hit* is a lead: {"kind": chunk|asset|paper, "ref", "doc_id", "title", "breadcrumb", "year", "score", "tokens",
"snippet"}. An *evidence item* is the full text (same shape as in sar.agent.tools). The graph gives both their ids
(H1.., E1..) and enforces the budget. Nothing here needs a year, heading or section kind to be present.
"""

from __future__ import annotations

import re

import numpy as np

from sar.agent.tools import SUMMARY_OUT_CAP, asset_evidence, evidence_builder
from sar.retrieval.index import Corpus, tokenize
from sar.retrieval.ops import Summarizer, ntok, rolling_summary, search_assets, search_chunks, search_documents
from sar.retrieval.spec import Hints, Mix, Scope

EXPANSIONS = ("neighbors", "parent", "section", "outline", "similar", "figure", "cited")
RRF_K = 60


def best_snippet(text: str, query: str, n: int = 420) -> str:
    """The window of ~n characters that shares most words with the query (not just the opening)."""
    t = " ".join(text.split())
    if len(t) <= n:
        return t
    q = set(tokenize(query))
    starts = [0] + [m.end() for m in re.finditer(r"(?<=[.!?])\s+", t) if m.end() < len(t) - 40]
    best = max(starts, key=lambda s: (len(q & set(tokenize(t[s:s + n]))), -s))
    return ("…" if best else "") + t[best:best + n] + ("…" if best + n < len(t) else "")


def focused_snippet(text: str, query: str, n: int = 420, idf: dict | None = None) -> str:
    """About n characters made of the sentences that share most words with the query (all searches of the round),
    kept in reading order; skipped text is marked [...]. Without any shared word: the opening, as before."""
    t = " ".join(text.split())
    if len(t) <= n:
        return t
    q = set(tokenize(query))
    sents = [x for x in re.split(r"(?<=[.!?])\s+", t) if x]
    # shared words weighted by rarity (idf), so a sentence with the specific terms beats one with common ones
    score = [sum((idf or {}).get(w, 1.0) for w in q & set(tokenize(x))) for x in sents]
    if not q or max(score) == 0:
        return t[:n] + " [...]"
    order = sorted(range(len(sents)), key=lambda i: (-score[i], i))
    keep, size = [], 0
    for i in order:
        if score[i] == 0 or (keep and size + len(sents[i]) > n):
            continue
        keep.append(i)
        size += len(sents[i]) + 1
        if size >= n:
            break
    keep.sort()
    out, prev = [], -1
    for i in keep:
        if i != prev + 1:
            out.append("[...]")
        out.append(sents[i] if len(sents[i]) <= n else sents[i][:n] + " [...]")
        prev = i
    if prev != len(sents) - 1 and not out[-1].endswith("[...]"):
        out.append("[...]")
    return " ".join(out)


def html_rows(html: str) -> list[list[str]]:
    """A table's HTML as rows of plain cell texts."""
    import html as _h
    out = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S):
        cells = [" ".join(_h.unescape(re.sub(r"<[^>]+>", " ", x)).split())
                 for x in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, re.S)]
        if any(cells):
            out.append(cells)
    return out


_NUMERIC = re.compile(r"^[\s\-+−±~<>≤≥*†‡]*[\d.,]+\s*(%|[a-zA-Z]{0,3})?[\s*†‡]*$")


def table_rows_of(asset: dict) -> list[list[str]]:
    """A table record's rows (the neutral 'rows' field; the parser's adapter fills it)."""
    return [[str(c) for c in r] for r in asset.get("rows") or [] if any(r)]


def table_snippet(caption: str, rows: list[list[str]], query: str, n: int = 420, idf: dict | None = None,
                  rows_max: int = 3) -> str:
    """About n characters of a table given as rows of cell texts: the caption (shortened), the header rows (leading
    rows that are not mostly numbers, at most 2) and the body rows sharing most (rare) words with the query (a match
    in the row's first cell, its label, counts double), in table order; skipped rows are marked [...].
    '' when there are no rows."""
    if isinstance(rows, str):                       # HTML given: parse it (adapter)
        rows = html_rows(rows)
    if not rows:
        return ""
    line = lambda r: " | ".join(r)
    cap = " ".join(caption.split())
    cap = cap if len(cap) <= 110 else cap[:110] + "…"
    numeric = lambda r: sum(bool(_NUMERIC.match(c)) for c in r if c) >= max(1, len([c for c in r if c])) / 2
    nh = 0
    while nh < min(2, len(rows) - 1) and not numeric(rows[nh]):
        nh += 1
    nh = max(nh, 1)
    head, body = rows[:nh], rows[nh:]
    q = set(tokenize(query))
    w = lambda t: sum((idf or {}).get(x, 1.0) for x in q & set(tokenize(t)))
    score = [w(line(r)) + (w(r[0]) if r else 0) for r in body]
    cut = lambda t, m: t if len(t) <= m else t[:m] + "…"
    size = len(cap) + 1 + sum(min(len(line(h)), 160) + 1 for h in head)
    keep = []
    for i in sorted(range(len(body)), key=lambda i: (-score[i], i)):
        if len(keep) >= rows_max or (score[i] == 0 and keep):
            break
        ln = min(len(line(body[i])), 200)
        if keep and size + ln + 1 > n:
            continue
        keep.append(i)
        size += ln + 1
    keep.sort()
    out, prev = [cap] + [cut(line(h), 160) for h in head], -1
    for i in keep:
        if i != prev + 1:
            out.append("[...]")
        out.append(cut(line(body[i]), 200))
        prev = i
    if prev != len(body) - 1:
        out.append(f"[... {len(rows)} rows]")
    return "\n".join(out)


class Toolbox:
    def __init__(self, corpus: Corpus, summarizer: Summarizer | None = None, mix: Mix | None = None):
        self.corpus, self.summarizer, self.mix = corpus, summarizer or Summarizer(), mix or Mix()
        self.ev = evidence_builder(corpus)
        self.round_query = ""          # all searches of the current round, for the snippets (set by search)
        self.pinned = ""               # set by an agent to the whole round's searches when it splits them over calls
        self.table_snippets = False    # v3 switch: a table hit shows its header and best-matching rows, not only the caption
        self.table_snippet_chars = 420

    # ------------------------------------------------------------ leads
    def _lead(self, kind: str, ref: str, doc_id: str, score: float, query: str) -> dict:
        d = self.corpus.documents[doc_id]
        base = {"kind": kind, "ref": ref, "doc_id": doc_id, "title": d["title"], "year": d.get("year"),
                "score": round(score, 4)}
        if kind == "chunk":
            c = self.corpus.chunk_by_id[ref]
            return {**base, "breadcrumb": " > ".join(c["breadcrumb"]) if c.get("breadcrumb") else "",
                    "tokens": c["n_tokens"], "snippet": focused_snippet(c["text"], self.round_query or query, idf=self.corpus.bm25_text.idf)}
        if kind == "asset":
            a = self.corpus.asset_by_id[ref]
            snip = best_snippet(a.get("caption") or a.get("context") or a["kind"], query, 260)
            if self.table_snippets and a["kind"] == "table":
                snip = table_snippet(a.get("caption") or a.get("label") or "table", table_rows_of(a),
                                     self.round_query or query, self.table_snippet_chars, self.corpus.bm25_text.idf) or snip
            return {**base, "breadcrumb": a.get("label") or a["kind"], "tokens": ntok(a.get("caption") or "") + 50,
                    "snippet": snip}
        i = self.corpus.doc_order.index(doc_id)
        return {**base, "breadcrumb": "paper card", "tokens": ntok(self.corpus.cards[i]),
                "snippet": best_snippet(self.corpus.cards[i], query, 300)}

    def search(self, queries: list[str], heading: str | None = None, papers: list[str] | None = None,
               year_min: int | None = None, year_max: int | None = None, kinds: list[str] | None = None,
               strict: bool = False, k: int = 10, n_assets: int = 2, n_papers: int = 3,
               exclude: set[str] | None = None, asset_kinds: list[str] | None = None,
               studied: list[str] | None = None, filter: dict | None = None) -> list[dict]:
        """`filter`: an expression over the metadata schema (sar.retrieval.filters) that every result must pass; the
        other arguments are shorthands kept for the agents. Validated: an unknown field raises FilterError.
        `studied`: papers whose subject is being tested or used by others; they keep at most two passages.
        Hybrid search (BM25 + text vectors + breadcrumb vectors, fused by reciprocal rank) over all queries.
        Hints lift matching results; strict=True turns years, kinds and papers into real filters."""
        exclude = exclude or set()
        if filter:
            from sar.retrieval.filters import validate
            filter = validate(filter, self.corpus.schema)
        scope = Scope(exclude_chunk_ids={x for x in exclude if "#" in x}, filter=filter)
        if strict:
            scope = Scope(doc_ids=papers or None, year_min=year_min, year_max=year_max, section_kinds=kinds or None,
                          exclude_chunk_ids=scope.exclude_chunk_ids, filter=filter)
        a_scope = Scope(doc_ids=scope.doc_ids, year_min=scope.year_min, year_max=scope.year_max, asset_kinds=asset_kinds or None,
                        filter=filter)
        hints = Hints(doc_ids=papers or None, year_min=year_min, year_max=year_max, section_kinds=kinds or None,
                      heading=heading or None)
        fused: dict[tuple[str, str, str], list] = {}
        n_q = max(len(queries), 1)
        self.round_query = self.pinned or " ".join(queries)
        for q in queries:
            found = [("chunk", h.chunk_id, self.corpus.chunk_by_id[h.chunk_id]["doc_id"])
                     for h in search_chunks(self.corpus, q, scope, self.mix, k=150, hints=hints)]
            assets = [("asset", a, self.corpus.asset_by_id[a]["doc_id"])
                      for a, _ in search_assets(self.corpus, q, a_scope, self.mix, k=10, hints=hints)] if n_assets else []
            docs = [("paper", d, d) for d, _ in search_documents(
                self.corpus, q, Scope(doc_ids=scope.doc_ids, year_min=scope.year_min, year_max=scope.year_max,
                                      filter=filter), k=10)]
            for ranked in (found, assets, docs):
                for r, key in enumerate(ranked, 1):
                    e = fused.setdefault(key, [0.0, q, 10**6])
                    e[0] += 1 / (RRF_K + r) / n_q
                    if r < e[2]:
                        e[1], e[2] = q, r
        out = []
        for kind, cap in (("chunk", k), ("asset", n_assets), ("paper", n_papers)):
            keys = sorted((x for x in fused if x[0] == kind and x[1] not in exclude), key=lambda x: -fused[x][0])
            picked = self._spread(keys, fused, cap, n_q, papers or [], studied or []) if kind == "chunk" else keys[:cap]
            out += [self._lead(kind, ref, d, fused[(kind, ref, d)][0], fused[(kind, ref, d)][1]) for _, ref, d in picked]
        return self.group(out)

    @staticmethod
    def _spread(keys: list, fused: dict, cap: int, n_q: int, papers: list[str], studied: list[str] = ()) -> list:
        """Fill the slots fairly: two per named paper, the best result of each query, then by fused score. Without named
        papers no paper takes more than three slots, so one strong paper cannot hide the others."""
        for d in studied:
            own = [k for k in keys if k[2] == d]
            keys = [k for k in keys if k[2] != d or k in own[:2]]
        first: list = []
        for r in (0, 1):
            for d in papers:
                own = [k for k in keys if k[2] == d]
                first += own[r:r + 1]
        if not papers:
            per: dict[str, int] = {}
            kept = []
            for k in keys:
                per[k[2]] = per.get(k[2], 0) + 1
                if per[k[2]] <= 3:
                    kept.append(k)
            keys = kept
        if n_q > 1:
            for q in dict.fromkeys(fused[k][1] for k in keys):
                first.append(min((k for k in keys if fused[k][1] == q), key=lambda k: fused[k][2]))
        first = list(dict.fromkeys(first))[:cap]
        return first + [k for k in keys if k not in first][:cap - len(first)]

    @staticmethod
    def group(hits: list[dict]) -> list[dict]:
        """Order by paper (best paper first), then passages before figures, best first."""
        best: dict[str, float] = {}
        for h in hits:
            best[h["doc_id"]] = max(best.get(h["doc_id"], 0), h["score"])
        return sorted(hits, key=lambda h: (-best[h["doc_id"]], h["doc_id"], {"paper": 0, "chunk": 1, "asset": 2}[h["kind"]],
                                           -h["score"]))

    # ------------------------------------------------------------ evidence
    def read(self, hit: dict) -> dict:
        """The full text of a hit as an evidence item."""
        c = self.corpus
        if hit["kind"] == "chunk":
            x = c.chunk_by_id[hit["ref"]]
            return self._chunk_ev(x)
        if hit["kind"] == "asset":
            return asset_evidence(c, self.ev, hit["ref"])[1]
        card = c.cards[c.doc_order.index(hit["doc_id"])]
        cites = [x["chunk_id"] for x in c.section_chunks.get((hit["doc_id"], "s_abstract"), [])]
        return self.ev("paper", f"{hit['doc_id']}/card", hit["doc_id"], hit["title"], card, cites)

    def _chunk_ev(self, x: dict) -> dict:
        title = self.corpus.documents[x["doc_id"]]["title"]
        return self.ev("chunk", x["chunk_id"], x["doc_id"], x["breadcrumb_text"] or title, x["text"], [x["chunk_id"]])

    def _section_ev(self, doc_id: str, sid: str, room: int) -> tuple[str, dict] | None:
        c = self.corpus
        cs, s = c.subtree_chunks(doc_id, sid), c.section(doc_id, sid)
        if not cs or not s or sum(x["n_tokens"] for x in cs) > room:
            return None
        crumb = " > ".join([c.documents[doc_id]["title"]] + [c.section(doc_id, a)["heading_raw"] for a in s["ancestor_ids"]
                                                             if c.section(doc_id, a)] + [s["heading_raw"]])
        item = self.ev("section", f"{doc_id}/{sid}", doc_id, crumb, "\n\n".join(x["text"] for x in cs),
                       [x["chunk_id"] for x in cs])
        return f"read section {s['heading_raw']}", item

    def expand(self, hit: dict, how: str, room: int, query: str = "", exclude: set[str] | None = None
               ) -> tuple[str, list[dict], list[dict]]:
        """Explore from a hit -> (note, evidence items, new leads). `room` = evidence tokens still free.

        neighbors  passages just before/after      section  the whole section (falls back to neighbors if too large)
        parent     the parent section              outline  the paper's headings (note only)
        similar    passages closest in meaning     figure   figures/tables this passage shows or mentions
        cited      papers in the library that this passage cites
        """
        c, exclude = self.corpus, exclude or set()
        doc_id = hit["doc_id"]
        chunk = c.chunk_by_id.get(hit["ref"]) if hit["kind"] == "chunk" else None
        if hit["kind"] == "asset":
            by = [x for x in c.asset_by_id[hit["ref"]].get("mentioned_in", []) if x in c.chunk_by_id]
            chunk = c.chunk_by_id[by[0]] if by else None
        if how == "outline" or (how in ("section", "parent") and chunk is None and hit["kind"] == "paper"):
            secs = sorted((s for (d, _), s in c.sections.items() if d == doc_id and s["depth"] <= 2
                           and s["section_id"] != "s_front"), key=lambda s: s["order"])[:40]
            return "outline: " + "; ".join(f"{s['heading_raw']} ({s['n_tokens']} tok)" for s in secs), [], []
        if how == "figure" and hit["kind"] == "asset":
            return "read figure", [asset_evidence(c, self.ev, hit["ref"])[1]], []
        if chunk is None:
            if how in ("similar", "section", "parent", "neighbors", "figure", "cited"):   # from a paper card: look inside it
                leads = self.search([query or hit["title"]], papers=[doc_id], strict=True, k=4, n_assets=1, n_papers=0,
                                    exclude=exclude)
                return f"searched inside {doc_id}", [], leads
            return f"cannot {how} here", [], []
        if how == "neighbors":
            seq, pos = c.doc_chunks[doc_id], chunk["order"]
            items = [self._chunk_ev(x) for x in seq[max(0, pos - 1):pos] + seq[pos + 1:pos + 2]]
            return f"{len(items)} neighbouring passage(s)", items, []
        if how in ("section", "parent"):
            s = c.section(doc_id, chunk["section_id"]) or {}
            sid = (s.get("parent_id") or chunk["section_id"]) if how == "parent" else chunk["section_id"]
            got = self._section_ev(doc_id, sid, room) or (self._section_ev(doc_id, chunk["section_id"], room)
                                                          if sid != chunk["section_id"] else None)
            if got:
                return got[0], [got[1]], []
            note, items, _ = self.expand(hit, "neighbors", room)
            return f"section too large for the {room} tokens left; {note}", items, []
        if how == "figure":
            ids = list(dict.fromkeys((chunk.get("asset_ids") or []) + (chunk.get("asset_refs") or [])))
            ids = [a for a in ids if a in c.asset_by_id and c.asset_by_id[a]["kind"] != "equation"][:2]
            return f"{len(ids)} linked figure(s)/table(s)", [asset_evidence(c, self.ev, a)[1] for a in ids], []
        if how == "cited":
            docs = [d for d in chunk.get("cited_doc_ids") or [] if d in c.documents and d != doc_id][:4]
            if not docs:
                return "cites no paper in the library", [], []
            leads = self.search([query or chunk["text"][:300]], papers=docs, strict=True, k=len(docs) + 1, n_assets=0,
                                n_papers=0, exclude=exclude)
            return f"cites {len(docs)} paper(s) in the library", [], leads
        if how == "similar":
            return "similar passages", [], self._similar(chunk, query, exclude | {chunk["chunk_id"]})
        return f"unknown expansion {how!r}", [], []

    def _similar(self, chunk: dict, query: str, exclude: set[str], k: int = 4) -> list[dict]:
        c = self.corpus
        if c.vec_text is None:
            return self.search([chunk["text"][:400]], k=k, n_assets=0, n_papers=0, exclude=exclude)
        if not hasattr(c, "_chunk_pos"):
            c._chunk_pos = {x["chunk_id"]: i for i, x in enumerate(c.chunks)}
        sims = c.vec_text @ c.vec_text[c._chunk_pos[chunk["chunk_id"]]]
        out = []
        for i in np.argsort(-sims):
            x = c.chunks[int(i)]
            if x["chunk_id"] not in exclude:
                out.append(self._lead("chunk", x["chunk_id"], x["doc_id"], float(sims[i]), query or chunk["text"][:200]))
            if len(out) == k:
                break
        return out

    def summarize(self, doc_id: str, section_id: str = "root", direction: str = "bottom_up", focus: str = "",
                  points_of_reference: str = "", window: int = 12000, room: int = 6000) -> dict | None:
        """Rolling summary of a paper or section as one evidence item of at most SUMMARY_OUT_CAP tokens."""
        c = self.corpus
        if doc_id not in c.documents or room < 350 or not c.doc_chunks.get(doc_id):
            return None
        out = max(150, min(SUMMARY_OUT_CAP, room - 200))
        text, st = rolling_summary(c, doc_id, section_id, direction, focus, window, out, self.summarizer, points_of_reference)
        s = c.section(doc_id, section_id)
        title = c.documents[doc_id]["title"]
        cs = c.doc_chunks[doc_id] if section_id == "root" else c.subtree_chunks(doc_id, section_id)
        return self.ev("summary", f"{doc_id}/{section_id}", doc_id, f"{title} > {s['heading_raw']}" if s else title, text,
                       [x["chunk_id"] for x in cs], extra={"summary_stats": st})
