"""Graph tools for the search-first agent v2. Every tool takes node ids and typed edges from a NodeStore and never
assumes the store is a tree, so a knowledge graph can replace the heading tree later.

    search(queries, k, scope=node ids)   hybrid search; scope makes it a real filter to those nodes and what they contain
    hit_map(ids)                         the hits plus only the nodes linking them to their roots (siblings counted)
    outline(id, depth)                   everything a node contains down to `depth`, with ids, sizes and read marks
    read(ids, room, cap)                 full text of several nodes at once; a node too large comes back as a summary,
                                         labelled as one, with its true size
    neighbors(id, edges)                 nodes one typed edge away (next, refers_to, cites, similar) as new leads

dynamic_k() sizes a search from the model's context instead of a fixed top 10.
"""

from __future__ import annotations

import re

from dataclasses import dataclass

from sar.agent.nodestore import GraphStore, TreeStore
from sar.agent.searchfirst_tools import Toolbox, best_snippet
from sar.agent.tools import asset_evidence
from sar.retrieval.ops import ntok
from sar.retrieval.tables import table_rows as _rows


def table_rows(html: str) -> str:
    """A table's HTML as plain rows, cells joined by ' | ' (HTML costs about twice the tokens)."""
    import html as _h
    import re as _re
    out = []
    for tr in _re.findall(r"<tr[^>]*>(.*?)</tr>", html, _re.S):
        cells = [_h.unescape(_re.sub(r"<[^>]+>", " ", x)).strip() for x in _re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, _re.S)]
        cells = [" ".join(x.split()) for x in cells]
        if any(cells):
            out.append(" | ".join(cells))
    return "\n".join(out)

PASSAGE_KINDS = ("passage",)
NEIGHBOR_EDGES = ("next", "refers_to", "cites", "similar")


@dataclass
class KConfig:
    context_limit: int = 131072      # the served model's context, from config
    share: float = 0.5               # share of it the analyse prompt may fill
    output_reserve: int = 4096       # tokens kept free for the structured answer
    hit_tokens: float = 112.0        # mean tokens of one hit as shown (measured on the store: 420-char snippet)
    k_min: int = 10
    k_cap: int = 256


def dynamic_k(cfg: KConfig, system_tokens: int, log_tokens: int, evidence_tokens: int, other_tokens: int = 0) -> tuple[int, dict]:
    """k = (context x share - output reserve - system prompt - run log - evidence shown - other) / tokens per hit,
    clamped to [k_min, k_cap]. Returns k and the arithmetic, for the trace."""
    room = cfg.context_limit * cfg.share - cfg.output_reserve - system_tokens - log_tokens - evidence_tokens - other_tokens
    k = int(max(cfg.k_min, min(cfg.k_cap, room // max(cfg.hit_tokens, 1))))
    return k, {"room": int(room), "hit_tokens": cfg.hit_tokens, "k": k, "system": system_tokens, "log": log_tokens,
               "evidence": evidence_tokens}


class GraphTools:
    def __init__(self, store: GraphStore, toolbox: Toolbox | None = None):
        self.store, self.box = store, toolbox
        self.corpus = toolbox.corpus if toolbox else None
        self.inline_tables = False       # read text shows its tables' ids, and their rows when they fit (tables_in_reads)
        self.table_max = 0               # rows of one table only up to this many tokens (0: no limit)
        self.tables_item_max = 0         # rows of all tables of one read item up to this many tokens (0: no limit)
        self.flag_images = False         # a badly parsed table in read text brings its image along (flag_table_images)
        self.long_extract = False        # a too-long section: its best passages with their neighbours, not a summary

    # ------------------------------------------------------------ search
    def search(self, queries: list[str], k: int, scope: list[str] | None = None, papers: list[str] | None = None,
               exclude: set[str] | None = None, **kw) -> list[dict]:
        """Hybrid search (Toolbox) with k from dynamic_k. scope: node ids; results must lie in or under them."""
        if not self.box:
            raise RuntimeError("search needs a Toolbox over a Corpus")
        scope = [r for r in (self.store.resolve(n) for n in (scope or [])) if self.store.get(r)]
        if not scope:
            return self.box.search(queries, papers=papers, k=k, exclude=exclude, **kw)
        docs = list(dict.fromkeys(self.store.get(n)["doc_id"] for n in scope))
        allowed = set(scope) | {d for n in scope for d in self.store.descendants(n)}
        whole = {n for n in scope if (self.store.get(n) or {}).get("kind") == "paper"}
        kw = {**kw, "strict": True}
        leads = self.box.search(queries, papers=docs, k=k * 3 if len(whole) < len(scope) else k, exclude=exclude, **kw)
        return [h for h in leads if h["doc_id"] in whole or h["ref"] in allowed][:k + kw.get("n_assets", 2)]

    # ------------------------------------------------------------ maps
    def hit_map(self, ids: list[str], snippets: dict[str, str] | None = None, read: set[str] | None = None,
                labels: dict[str, str] | None = None) -> str:
        """The hits plus only the nodes linking them to their roots. Children outside are counted, not shown."""
        nodes = self.store.connect(ids)
        counts = self.store.hit_counts(nodes, ids)
        marks = {n: "read" for n in nodes if read and n in read}
        for n, lab in (labels or {}).items():
            marks[n] = (marks.get(n, "") + " " + lab).strip()
        return self.store.view(nodes, marks=marks, leaf_text=snippets or {}, counts=counts)

    def outline(self, nid: str, depth: int = 2, read: set[str] | None = None, passages: bool = False) -> str:
        """Everything nid contains down to `depth` levels (passages only if asked), ids, sizes, 'read' marks."""
        nid = self.store.resolve(nid)
        if not self.store.get(nid):
            return f"unknown node {nid}"
        read = read or set()
        keep, frontier = [nid], [nid]
        for _ in range(max(1, min(depth, 6))):
            nxt = []
            for n in frontier:
                for k in self.store.children(n):
                    if (self.store.get(k) or {}).get("kind") in PASSAGE_KINDS and not passages:
                        continue
                    keep.append(k)
                    nxt.append(k)
            frontier = nxt
        marks = {}
        for n in keep:
            ps = [p for p in self.store.descendants(n, PASSAGE_KINDS)] or [n]
            done = sum(p in read for p in ps)
            if n in read or (ps and done == len(ps)):
                marks[n] = "read"
            elif done:
                marks[n] = f"{done}/{len(ps)} passages read"
        return self.store.view(keep, marks=marks)

    # ------------------------------------------------------------ read
    def read(self, ids: list[str], room: int, cap: int, focus: str = "", window: int = 12000
             ) -> tuple[list[str], list[dict]]:
        """Read several nodes at once. Each node is read whole if it fits min(cap, room left); otherwise a section or
        paper is summarised (marked SUMMARY, with its true size) and a passage that does not fit is skipped."""
        notes, items = [], []
        for nid in ids:
            nid = self.store.resolve(nid)
            node = self.store.get(nid)
            if not node:
                near = self.store.nearby(nid) if hasattr(self.store, "nearby") else []
                notes.append(f"{nid}: unknown id" + (f"; valid ids nearby: {', '.join(near)}" if near else ""))
                continue
            lim = min(cap, room)
            item = self._whole(nid, node)
            if item and self.inline_tables and item.get("text") and item.get("kind") in ("section", "chunk"):
                item = self._with_assets(item, lim)
            if item and item["tokens"] <= lim:
                items.append(item)
                room -= item["tokens"]
                notes.append(f"read {nid} ({item['tokens']} tok)")
                continue
            size = item["tokens"] if item else node.get("tokens", 0)
            if node["kind"] in PASSAGE_KINDS or lim < 350:
                notes.append(f"{nid}: {size} tok does not fit the {lim} left, not read")
                continue
            s = self._extract(nid, node, focus, lim, size) if self.long_extract else None
            if s:
                items.append(s)
                room -= s["tokens"]
                notes.append(f"{nid}: {size} tok is more than {lim}; read an EXTRACT of it ({s['tokens']} tok: the passages "
                             f"that best match the question, with their neighbours; the other passages can be read by id)")
                continue
            s = self._summary(nid, node, focus, lim, window, size)
            if s:
                items.append(s)
                room -= s["tokens"]
                notes.append(f"{nid}: {size} tok is more than {lim}; read a SUMMARY of it ({s['tokens']} tok)")
            else:
                notes.append(f"{nid}: {size} tok does not fit and could not be summarised")
        return notes, items

    def _with_assets(self, item: dict, lim: int) -> dict:
        """The tables and figures inside read text appear there only as '[caption]'. Name each by its id, so it can be
        read; add a table's rows (as plain rows) while the item still fits lim, else give its size."""
        c = self.corpus
        if c is None or not getattr(c, "assets", None):
            return item
        text, used, inl, rows_used, imgs = item["text"], item["tokens"], [], 0, []
        for a in (x for x in c.assets if x["doc_id"] == item.get("doc_id")):
            cap = (a.get("caption") or "").strip()
            mark = f"[{cap}]" if cap else ""
            if not mark or mark not in text:
                continue
            label = a.get("label") or a["kind"]
            bad = (a.get("parse_flags") or []) if self.flag_images else []
            if bad and a.get("image_path"):
                imgs.append(a["image_path"])
            if a["kind"] == "table" and _rows(a):
                rows = "\n".join(" | ".join(r) for r in _rows(a))
                t = ntok(rows)
                fits_one = not self.table_max or t <= self.table_max
                fits_all = not self.tables_item_max or rows_used + t <= self.tables_item_max
                warn = (f" (parsed badly: {', '.join(bad)}; its image is attached - read the values from the image)"
                        if bad and a.get("image_path") else "")
                if used + t + 30 <= lim and fits_one and fits_all:
                    new = f"[{label} = {a['asset_id']}{warn}, rows below: {cap}]\n{rows}"
                    used += t + 30
                    rows_used += t
                    inl.append(a["asset_id"])
                else:
                    new = f"[{label} = {a['asset_id']} ({rows.count(chr(10)) + 1} rows, {t} tok; read it by its id){warn}: {cap}]"
            else:
                new = f"[{label} = {a['asset_id']}: {cap}]"
            text = text.replace(mark, new, 1)
        if text == item["text"]:
            return item
        return {**item, "text": text, "tokens": ntok(text), "inline_assets": inl,
                **({"flag_images": list(dict.fromkeys(imgs))} if imgs else {})}

    def _whole(self, nid: str, node: dict) -> dict | None:
        st, box = self.store, self.box
        if isinstance(st, TreeStore) and box:
            c = st.c
            if node["kind"] == "passage":
                return box._chunk_ev(c.chunk_by_id[nid])
            if node["kind"] == "paper":
                cs = c.doc_chunks.get(nid, [])
                if sum(x["n_tokens"] for x in cs) > 30000:          # never assemble a huge paper only to drop it
                    return {"tokens": sum(x["n_tokens"] for x in cs)}
                return box.ev("section", f"{nid}/root", nid, c.documents[nid]["title"],
                              "\n\n".join(x["text"] for x in cs), [x["chunk_id"] for x in cs])
            if node["kind"] == "section":
                d, sid = nid.split("/", 1)
                cs = c.subtree_chunks(d, sid)
                if sum(x["n_tokens"] for x in cs) > 30000:
                    return {"tokens": sum(x["n_tokens"] for x in cs)}
                return box.ev("section", nid, d, f"{c.documents[d]['title']} > {st.label_path(nid).split(' > ', 1)[-1]}",
                              "\n\n".join(x["text"] for x in cs), [x["chunk_id"] for x in cs]) if cs else None
            return asset_evidence(c, box.ev, nid)[1]
        # any other store: a node's text is its own text, else the text of the passages it contains
        leaves = [nid] if st.text(nid) else st.descendants(nid, PASSAGE_KINDS)
        text = "\n\n".join(st.text(x) for x in leaves if st.text(x))
        if not text:
            return None
        return {"kind": "section" if len(leaves) > 1 or leaves != [nid] else "chunk", "ref": nid,
                "doc_id": node.get("doc_id"), "breadcrumb": st.label_path(nid), "text": text, "tokens": ntok(text),
                "cites": leaves, "image_path": None}

    def _extract(self, nid: str, node: dict, focus: str, lim: int, size: int) -> dict | None:
        """A section or paper too large to read whole: the passages that best match focus, each with the passage before
        and after it, in reading order, within lim; no model call. The breadcrumb says it is an extract."""
        st = self.store
        leaves = st.descendants(nid, PASSAGE_KINDS)
        if not leaves:
            return None
        fw = {w for w in re.findall(r"[a-z0-9][a-z0-9.\-]*", (focus or "").lower()) if len(w) > 2}
        texts = {x: st.text(x) for x in leaves}

        def score(x):
            ws = re.findall(r"[a-z0-9][a-z0-9.\-]*", texts[x].lower())
            return sum(1 for w in set(ws) if w in fw) + (0.5 if re.search(r"\d", texts[x]) else 0)
        order = {x: i for i, x in enumerate(leaves)}
        picked: list[str] = []
        used = 80 + 12 * min(12, len(leaves))            # breadcrumb and the list of passages not shown
        for best in sorted(leaves, key=lambda x: -score(x)):
            group = [leaves[j] for j in (order[best] - 1, order[best], order[best] + 1) if 0 <= j < len(leaves)]
            add = [x for x in group if x not in picked]
            cost = sum(ntok(texts[x]) + 12 for x in add)
            if used + cost > lim:                      # without its neighbours, if the passage alone fits
                add = [best] if best not in picked else []
                cost = sum(ntok(texts[x]) + 12 for x in add)
                if not add or used + cost > lim:
                    if picked:
                        break
                    continue
            picked += add
            used += cost
        if not picked:
            return None
        picked.sort(key=lambda x: order[x])
        rest = [x for x in leaves if x not in picked]
        text = "\n\n".join(f"[passage {x}]\n{texts[x]}" for x in picked)
        if rest:
            text += (f"\n\n[not shown: {len(rest)} other passages of this part, readable by id: "
                     + ", ".join(rest[:12]) + (" ..." if len(rest) > 12 else "") + "]")
        return {"kind": "section", "ref": nid, "doc_id": node.get("doc_id"),
                "breadcrumb": f"EXTRACT of {st.label_path(nid)} ({len(picked)} of {len(leaves)} passages; full text {size} tok)",
                "text": text, "tokens": ntok(text), "cites": picked, "image_path": None}

    def _summary(self, nid: str, node: dict, focus: str, lim: int, window: int, size: int) -> dict | None:
        st, box = self.store, self.box
        if isinstance(st, TreeStore) and box:
            d = node["doc_id"]
            sid = "root" if node["kind"] == "paper" else nid.split("/", 1)[1]
            s = box.summarize(d, sid, direction="bottom_up", focus=focus, window=window, room=lim)
            if not s:
                return None
            s["breadcrumb"] = f"SUMMARY of {s['breadcrumb']} (full text {size} tok)"
            return s
        leaves = st.descendants(nid, PASSAGE_KINDS) or [nid]
        text = "\n\n".join(st.text(x) for x in leaves)
        words = text.split()[: max(20, int(lim / 1.4))]
        return {"kind": "summary", "ref": nid, "doc_id": node.get("doc_id"),
                "breadcrumb": f"SUMMARY of {st.label_path(nid)} (full text {size} tok; no summariser: first part)",
                "text": " ".join(words), "tokens": ntok(" ".join(words)), "cites": leaves, "image_path": None}

    # ------------------------------------------------------------ neighbors
    def neighbors(self, nid: str, edges: list[str] | None = None, exclude: set[str] | None = None, query: str = "",
                  per_edge: int = 4) -> tuple[str, list[dict]]:
        """Nodes one typed edge away from nid, as leads for the next analysis (not read)."""
        nid = self.store.resolve(nid)
        if not self.store.get(nid):
            return f"unknown node {nid}", []
        edges = [e for e in (edges or ["next"]) if e in NEIGHBOR_EDGES] or ["next"]
        exclude = exclude or set()
        found: list[tuple[str, str]] = []
        for e in edges:
            outs = [(e, n) for t, n in self.store.neighbors(nid, (e,), "out")]
            if e == "next":
                outs += [(e, n) for t, n in self.store.neighbors(nid, (e,), "in")]
            got = {n for _, n in found}
            found += [x for x in dict((n, (e, n)) for e, n in outs).values() if x[1] not in exclude and x[1] not in got][:per_edge]
        leads = [self.lead(n, query, via=e) for e, n in found]
        leads = [x for x in leads if x]
        return f"{len(leads)} node(s) via {', '.join(edges)}", leads

    def lead(self, nid: str, query: str = "", via: str = "") -> dict | None:
        node = self.store.get(nid)
        if not node:
            return None
        if isinstance(self.store, TreeStore) and self.box:
            kind = {"passage": "chunk", "paper": "paper"}.get(node["kind"], "asset")
            if node["kind"] == "section":
                return None
            h = self.box._lead(kind, nid, node["doc_id"], 0.0, query)
        else:
            h = {"kind": node["kind"], "ref": nid, "doc_id": node.get("doc_id"), "title": node.get("doc_id"),
                 "breadcrumb": self.store.label_path(nid), "tokens": node.get("tokens", 0), "score": 0.0,
                 "snippet": best_snippet(self.store.text(nid), query, 260)}
        return {**h, "via": via}
