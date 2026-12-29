"""Node store: the library as nodes and typed edges, so the agent's tools never assume a tree.

Interface (all a tool may use):
    get(id)                      node dict {id, kind, doc_id, label, tokens, order} or None
    text(id)                     the node's own text ("" for containers)
    neighbors(id, types, dir)    [(edge_type, other_id)], dir "out" (default) or "in"
    connect(ids)                 the smallest set of nodes linking the ids to their roots over `contains` edges
    view(ids, ...)               that set drawn as an indented map (siblings pruned but counted)

Edge types: contains (container -> part), next (passage -> following passage), refers_to (passage -> figure/table),
cites (passage -> paper), similar (passage -> passages close in meaning; computed, out only).

`TreeStore` exposes the current records (paper > sections > passages, figures) without changing them. `MemoryGraph`
is a plain graph for tests and for a future knowledge graph: a node may have several parents and there may be cycles
over non-structural edges. Only get/text/neighbors differ between stores; connect/view/descendants are shared.
"""

from __future__ import annotations

import re

from collections import deque

import numpy as np

from sar.retrieval.index import Corpus
from sar.retrieval.ops import ntok

STRUCT = "contains"
EDGE_TYPES = ("contains", "next", "refers_to", "cites", "similar")


class GraphStore:
    """Shared algorithms over get/text/neighbors."""

    def resolve(self, nid: str) -> str:
        """The store's id for what a model wrote: brackets and spaces stripped; stores add their own aliases."""
        return str(nid).strip().strip("[]").strip()

    def get(self, nid: str) -> dict | None:                      # pragma: no cover - interface
        raise NotImplementedError

    def text(self, nid: str) -> str:                             # pragma: no cover - interface
        raise NotImplementedError

    def neighbors(self, nid: str, types: tuple[str, ...] | list[str] | None = None, direction: str = "out"
                  ) -> list[tuple[str, str]]:                    # pragma: no cover - interface
        raise NotImplementedError

    # ------------------------------------------------------------ structure
    def parents(self, nid: str) -> list[str]:
        return [n for _, n in self.neighbors(nid, (STRUCT,), "in")]

    def children(self, nid: str) -> list[str]:
        kids = [n for _, n in self.neighbors(nid, (STRUCT,), "out")]
        return sorted(kids, key=lambda n: (self.get(n) or {}).get("order", 0))

    def descendants(self, nid: str, kinds: tuple[str, ...] | None = None) -> list[str]:
        """Every node below nid (each once, document order where the store gives one)."""
        out, seen, stack = [], {nid}, list(reversed(self.children(nid)))
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            if kinds is None or (self.get(n) or {}).get("kind") in kinds:
                out.append(n)
            stack += list(reversed(self.children(n)))
        return out

    def path_up(self, nid: str, stop: set[str] | None = None) -> list[str]:
        """Shortest path from nid upwards over `contains` to a node in `stop`, else to a root (breadth first)."""
        stop = stop or set()
        prev: dict[str, str | None] = {nid: None}
        q, end = deque([nid]), None
        while q:
            n = q.popleft()
            ps = self.parents(n)
            if (n in stop and n != nid) or not ps:
                end = n
                break
            for p in ps:
                if p not in prev:
                    prev[p] = n
                    q.append(p)
        path, n = [], end
        while n is not None:
            path.append(n)
            n = prev[n]
        return list(reversed(path))          # from nid ... up to end

    def connect(self, ids: list[str]) -> list[str]:
        """Nodes linking ids to their roots: each id joins the set by its shortest upward path to a node already in
        it (or to a root). On a tree that is exactly the ids plus their ancestors; on a graph it is a small Steiner
        tree. Returned in first-seen order."""
        keep: list[str] = []
        have: set[str] = set()
        for i in ids:
            if self.get(i) is None or i in have:
                continue
            for n in self.path_up(i, have):
                if n not in have:
                    have.add(n)
                    keep.append(n)
        return keep

    def roots(self, ids: list[str]) -> list[str]:
        s = set(ids)
        return [n for n in ids if not any(p in s for p in self.parents(n))]

    def label_path(self, nid: str) -> str:
        return " > ".join((self.get(n) or {}).get("label", n) for n in reversed(self.path_up(nid)))

    def view(self, ids: list[str], marks: dict[str, str] | None = None, leaf_text: dict[str, str] | None = None,
             counts: dict[str, int] | None = None) -> str:
        """Draw the given node set as a map: each node once (a second parent is noted, not redrawn), its id, label and
        size; children outside the set are counted, not listed. marks: short tags per id (e.g. 'read');
        leaf_text: a line shown under a node (a hit snippet); counts: hits per node."""
        s, marks, leaf_text, counts = set(ids), marks or {}, leaf_text or {}, counts or {}
        drawn: set[str] = set()
        lines: list[str] = []

        def draw(n: str, depth: int, via: str | None):
            node = self.get(n) or {"label": n, "kind": "?", "tokens": 0}
            pad = "  " * depth
            if n in drawn:
                lines.append(f"{pad}[{n}] (shown above)")
                return
            drawn.add(n)
            kids = self.children(n)
            inside = [k for k in kids if k in s]
            hidden = len(kids) - len(inside)
            extra = [f"{node['kind']}", f"{node.get('tokens', 0)} tok"]
            if counts.get(n):
                extra.append(f"{counts[n]} hit{'s' if counts[n] > 1 else ''}")
            if marks.get(n):
                extra.append(marks[n])
            if hidden:
                extra.append(f"+{hidden} other part{'s' if hidden > 1 else ''} not shown")
            lines.append(f"{pad}[{n}] {node.get('label', '')} ({', '.join(extra)})")
            if leaf_text.get(n):
                lines.append(f"{pad}    {leaf_text[n]}")
            for k in inside:
                draw(k, depth + 1, n)

        for r in self.roots(list(ids)):
            draw(r, 0, None)
        return "\n".join(lines)

    def hit_counts(self, kept: list[str], hits: list[str]) -> dict[str, int]:
        """Hits under each kept node (a hit counts once per node even if reachable twice)."""
        out: dict[str, int] = {}
        ks = set(kept)
        for h in hits:
            seen = set()
            q = deque([h])
            while q:
                n = q.popleft()
                if n in seen:
                    continue
                seen.add(n)
                if n in ks:
                    out[n] = out.get(n, 0) + 1
                q.extend(self.parents(n))
        return out


class MemoryGraph(GraphStore):
    """A plain in-memory graph: nodes {id: {kind, doc_id, label, tokens, order, text}}, edges (src, type, dst)."""

    def __init__(self, nodes: dict[str, dict], edges: list[tuple[str, str, str]]):
        self.nodes = {k: {"id": k, "tokens": ntok(v.get("text", "")), "order": 0, **v} for k, v in nodes.items()}
        self.out: dict[str, list[tuple[str, str]]] = {}
        self.inn: dict[str, list[tuple[str, str]]] = {}
        for a, t, b in edges:
            self.out.setdefault(a, []).append((t, b))
            self.inn.setdefault(b, []).append((t, a))

    def get(self, nid):
        return self.nodes.get(nid)

    def text(self, nid):
        return (self.nodes.get(nid) or {}).get("text", "")

    def neighbors(self, nid, types=None, direction="out"):
        es = (self.out if direction == "out" else self.inn).get(nid, [])
        return [(t, n) for t, n in es if types is None or t in types]


class TreeStore(GraphStore):
    """The current records as a node store. Ids: paper = doc_id, section = 'doc/sid', passage = chunk id
    ('doc#sid#n'), figure/table = asset id ('doc:tab2'). Nothing in the records changes."""

    def __init__(self, corpus: Corpus):
        c = self.c = corpus
        self.kids: dict[str, list[str]] = {}
        self.up: dict[str, str] = {}
        for (d, sid), s in c.sections.items():
            if sid == "s_front":
                continue
            p = f"{d}/{s['parent_id']}" if s.get("parent_id") else d
            self._link(p, f"{d}/{sid}")
        for x in c.chunks:
            p = f"{x['doc_id']}/{x['section_id']}"
            self._link(p if (x["doc_id"], x["section_id"]) in c.sections else x["doc_id"], x["chunk_id"])
        for a in c.assets:
            if a["kind"] == "equation":
                continue
            p = f"{a['doc_id']}/{a.get('section_id')}"
            self._link(p if (a["doc_id"], a.get("section_id")) in c.sections else a["doc_id"], a["asset_id"])

    def _link(self, parent: str, child: str):
        self.kids.setdefault(parent, []).append(child)
        self.up[child] = parent

    def _split(self, nid: str) -> tuple[str, str]:
        if nid in self.c.chunk_by_id:
            return "chunk", nid
        if nid in self.c.asset_by_id:
            return "asset", nid
        if nid in self.c.documents:
            return "paper", nid
        if "/" in nid:
            d, sid = nid.split("/", 1)
            if (d, sid) in self.c.sections:
                return "section", nid
        return "", nid

    def resolve(self, nid):
        """Models copy ids from what they see and mix the formats: a section written chunk-style ('doc#s3.2', from
        'doc#s3.2#0'), a passage written section-style ('doc/s3.2#0') or doubled ('doc/s3.2#s3.2#0'). Any mix of
        separators (# / : space) that names exactly one node resolves to it; anything else stays as written."""
        nid = super().resolve(nid)
        if self._split(nid)[0]:
            return nid
        parts = [x for x in re.split(r"[#/\s]+", nid) if x]
        if len(parts) < 2 or parts[0] not in self.c.documents:
            return nid
        d, rest = parts[0], parts[1:]
        secs = list(dict.fromkeys(x for x in rest if re.fullmatch(r"s[^#/\s]+", x) and (d, x) in self.c.sections))
        nums = [x for x in rest if x.isdigit()]
        odd = [x for x in rest if x not in secs and not x.isdigit()]
        if len(secs) != 1 or len(nums) > 1 or odd:
            return nid                                             # not exactly one node: leave it, the caller says so
        sid = secs[0]
        if nums:
            cid = f"{d}#{sid}#{nums[0]}"
            return cid if cid in self.c.chunk_by_id else nid
        return f"{d}/{sid}"

    def nearby(self, nid: str, n: int = 4) -> list[str]:
        """Valid ids close to an id that does not resolve: sections of the same paper whose id shares its start."""
        parts = [x for x in re.split(r"[#/\s:]+", super().resolve(nid)) if x]
        if not parts or parts[0] not in self.c.documents:
            return []
        d = parts[0]
        stems = [x for x in parts[1:] if x.startswith("s")]
        sids = [sid for (dd, sid) in self.c.sections if dd == d]
        for st in stems:
            while st:
                hit = [x for x in sids if x == st or x.startswith(st + ".")]
                if hit:
                    return [f"{d}/{x}" for x in sorted(hit, key=len)[:n]]
                st = st.rsplit(".", 1)[0] if "." in st else ""
        return [d]

    def get(self, nid):
        kind, _ = self._split(nid)
        c = self.c
        if kind == "chunk":
            x = c.chunk_by_id[nid]
            return {"id": nid, "kind": "passage", "doc_id": x["doc_id"], "label": f"passage {x.get('part', 0) + 1}"
                    if x.get("n_parts", 1) > 1 else "passage", "tokens": x["n_tokens"], "order": x["order"]}
        if kind == "asset":
            a = c.asset_by_id[nid]
            return {"id": nid, "kind": a["kind"], "doc_id": a["doc_id"], "label": a.get("label") or a["kind"],
                    "tokens": ntok(a.get("caption") or "") + 50, "order": 10**6 + int(a.get("page_idx") or 0)}
        if kind == "section":
            d, sid = nid.split("/", 1)
            s = c.sections[(d, sid)]
            return {"id": nid, "kind": "section", "doc_id": d, "label": s["heading_raw"], "tokens": s["n_tokens"],
                    "order": 10**5 + s["order"]}     # a section's own passages come before its subsections
        if kind == "paper":
            doc = c.documents[nid]
            return {"id": nid, "kind": "paper", "doc_id": nid, "label": doc["title"], "year": doc.get("year"),
                    "tokens": sum(x["n_tokens"] for x in c.doc_chunks.get(nid, [])), "order": 0}
        return None

    def text(self, nid):
        kind, _ = self._split(nid)
        if kind == "chunk":
            return self.c.chunk_by_id[nid]["text"]
        if kind == "asset":
            a = self.c.asset_by_id[nid]
            return ((a.get("caption") or "") + ("\n" + a["table_text"][:3000] if a.get("table_text") else "")).strip()
        return ""

    def neighbors(self, nid, types=None, direction="out"):
        kind, _ = self._split(nid)
        want = lambda t: types is None or t in types          # noqa: E731
        out: list[tuple[str, str]] = []
        c = self.c
        if want("contains"):
            if direction == "out":
                out += [("contains", k) for k in self.kids.get(nid, [])]
            elif nid in self.up:
                out.append(("contains", self.up[nid]))
        if kind == "chunk":
            x = c.chunk_by_id[nid]
            seq = c.doc_chunks[x["doc_id"]]
            if want("next"):
                j = x["order"] + (1 if direction == "out" else -1)
                if 0 <= j < len(seq):
                    out.append(("next", seq[j]["chunk_id"]))
            if want("refers_to") and direction == "out":
                ids = list(dict.fromkeys((x.get("asset_ids") or []) + (x.get("asset_refs") or [])))
                out += [("refers_to", a) for a in ids if a in c.asset_by_id and c.asset_by_id[a]["kind"] != "equation"]
            if want("cites") and direction == "out":
                out += [("cites", d) for d in (x.get("cited_doc_ids") or []) if d in c.documents and d != x["doc_id"]]
            if want("similar") and direction == "out" and c.vec_text is not None:
                if not hasattr(c, "_chunk_pos"):
                    c._chunk_pos = {y["chunk_id"]: i for i, y in enumerate(c.chunks)}
                sims = c.vec_text @ c.vec_text[c._chunk_pos[nid]]
                out += [("similar", c.chunks[int(i)]["chunk_id"]) for i in np.argsort(-sims)[1:6]]
        if kind == "asset" and want("refers_to") and direction == "in":
            out += [("refers_to", m) for m in c.asset_by_id[nid].get("mentioned_in", []) if m in c.chunk_by_id]
        return out
