"""In-memory indexes over the built records (data/store/records/*.jsonl).

Signals per chunk
  lexical     BM25 over chunk text
  breadcrumb  BM25 over "Title > 1 Introduction > 1.2 ..." (where in the paper)
  dense       cosine over embeddings of text and breadcrumb (when an embedder is reachable)
Assets get their own BM25 (+ dense) over caption + mentioning sentences; tables also over their header row and row
names (SAR_TABLE_INDEX=headers, the default; =caption is the old index, whose cached vectors are kept apart).

The same interface can be backed by Qdrant (named vectors `text`, `breadcrumb`,
sparse `bm25`); this in-memory version is for development and evaluation on
the 100-paper corpus and needs no services.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Protocol

import numpy as np

_STOP = set("""a an and are as at be by for from has have how in is it its of on or that the their this to
was were what when where which who why with does do did can could should would we our you your i me
than then there these those into about over under between also such any all each more most other some
paper papers model models use used using""".split())
_TOK = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    out = []
    for t in _TOK.findall(text.lower()):
        if t in _STOP or len(t) < 2:
            continue
        if len(t) > 4 and t.endswith("ies"):
            t = t[:-3] + "y"
        elif len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], dtype=float)
        self.avg = float(self.lens.mean()) if len(self.lens) else 1.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, tf in enumerate(self.tfs):
            for t in tf:
                self.postings[t].append(i)

    def scores(self, query: str, allowed: np.ndarray | None = None) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for t in sorted(set(tokenize(query))):          # fixed order: same sums and ties on every run
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.postings[t]:
                if allowed is not None and not allowed[i]:
                    continue
                f = self.tfs[i][t]
                out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
        return out


class Embedder(Protocol):
    def embed(self, texts: list[str], query: bool = False) -> np.ndarray: ...


class OpenAIEmbedder:
    """Any OpenAI-compatible /v1/embeddings endpoint (vLLM pooling runner, LM Studio, Ollama)."""

    QUERY_PREFIX = "Instruct: Given a question about research papers, retrieve passages that answer it\nQuery: "

    def __init__(self, base_url: str, model: str, api_key: str = "none"):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=30)
        self.model = model

    def embed(self, texts: list[str], query: bool = False) -> np.ndarray:
        if query:
            texts = [self.QUERY_PREFIX + t for t in texts]
        vecs = []
        for i in range(0, len(texts), 64):
            r = self.client.embeddings.create(model=self.model, input=texts[i:i + 64])
            vecs += [d.embedding for d in r.data]
        v = np.array(vecs, dtype=np.float32)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def _load(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p)] if p.exists() else []


class Corpus:
    def __init__(self, documents, sections, chunks, assets, references, embedder: Embedder | None = None,
                 cache_dir: Path | None = None, table_index: str | None = None, schema=None, enforced: dict | None = None):
        from sar.ingest.mineru_records import normalize_asset
        from sar.retrieval.filters import Schema, attach_meta
        from sar.retrieval.tables import table_index_text, table_parse_flags
        self.table_index = table_index or os.environ.get("SAR_TABLE_INDEX", "headers")
        self.cache_dir, self.schema = cache_dir, schema or Schema.load()
        self.enforced = enforced                          # the caller's access filter this corpus was cut down by
        self._restricted: dict[str, "Corpus"] = {}
        for a in assets:                                  # in memory only: the records stay as built
            if a.get("kind") == "table":
                normalize_asset(a)                        # adapter: legacy MinerU table HTML -> neutral rows
                a["parse_flags"] = table_parse_flags(a)
        self._asset_extra = ([table_index_text(a) for a in assets] if self.table_index == "headers"
                             else [""] * len(assets))
        self.documents = {d["doc_id"]: d for d in documents}
        self.sections = {(s["doc_id"], s["section_id"]): s for s in sections}
        self.chunks = chunks
        self.chunk_by_id = {c["chunk_id"]: c for c in chunks}
        self.assets = assets
        self.asset_by_id = {a["asset_id"]: a for a in assets}
        self.references = {r["ref_id"]: r for r in references}
        attach_meta(self.schema, self.documents, self.sections, chunks, assets)
        # reading order per paper and per section
        self.doc_chunks: dict[str, list[dict]] = defaultdict(list)
        self.section_chunks: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for c in sorted(chunks, key=lambda c: (c["doc_id"], c["order"])):
            self.doc_chunks[c["doc_id"]].append(c)
            self.section_chunks[(c["doc_id"], c["section_id"])].append(c)
        self.children: dict[tuple[str, str], list[str]] = defaultdict(list)
        for s in sections:
            if s.get("parent_id"):
                self.children[(s["doc_id"], s["parent_id"])].append(s["section_id"])
        # lexical indexes
        self.bm25_text = BM25([c["text"] for c in chunks])
        self.bm25_crumb = BM25([c["breadcrumb_text"] for c in chunks])
        self.bm25_asset = BM25([f"{a.get('label') or ''} {a['kind']} {a.get('context') or a.get('caption') or ''} {x}"
                                for a, x in zip(assets, self._asset_extra)])
        self.cards = [self._doc_card(d) for d in documents]
        self.bm25_docs = BM25(self.cards)
        self.doc_order = [d["doc_id"] for d in documents]
        # dense indexes (optional)
        self.embedder = embedder
        self.vec_text = self.vec_crumb = self.vec_asset = self.vec_docs = None
        self._qcache: dict[str, np.ndarray] = {}
        if embedder is not None:
            self._build_dense(cache_dir)

    def restrict(self, expr: dict | None) -> "Corpus":
        """The part of this corpus a caller may see: only records whose metadata pass `expr` (a filter expression,
        usually an access rule over an enforced field). Everything downstream - search, read by id, outlines, cited
        papers, quick answers, figures, traces - works on the returned corpus, so nothing outside it is reachable.
        Lexical statistics are rebuilt over what is visible (no leak through them); vectors come from the cache.
        Cached per expression."""
        from sar.retrieval.filters import evaluate, key, validate
        if not expr:
            return self
        expr = validate(expr, self.schema, caller=True)
        k = key(expr)
        if k not in self._restricted:
            ok = lambda rec, level: evaluate(expr, rec.get("meta") or {}, level, self.schema)
            docs = [d for d in self.documents.values() if ok(d, "document")]
            keep = {d["doc_id"] for d in docs}
            secs = [s for s in self.sections.values() if s["doc_id"] in keep and ok(s, "section")]
            sec_keys = {(s["doc_id"], s["section_id"]) for s in secs}
            chunks = [c for c in self.chunks if c["doc_id"] in keep and (c["doc_id"], c["section_id"]) in sec_keys
                      and ok(c, "chunk")]
            assets = [a for a in self.assets if a["doc_id"] in keep and ok(a, "asset")
                      and (not a.get("section_id") or (a["doc_id"], a["section_id"]) in sec_keys
                           or (a["doc_id"], a["section_id"]) not in self.sections)]
            refs = [{**r, "matched_doc_id": r.get("matched_doc_id") if r.get("matched_doc_id") in keep else None}
                    for r in self.references.values() if r.get("doc_id", str(r["ref_id"]).split(":")[0]) in keep]
            self._restricted[k] = Corpus(docs, secs, chunks, assets, refs, self.embedder, self.cache_dir,
                                         self.table_index, self.schema, enforced=expr)
        return self._restricted[k]

    def _doc_card(self, d: dict) -> str:
        """Paper card: title, year, authors, first-page text before the abstract, abstract. When the parser found
        no abstract, the paper's opening text stands in, so a paper is findable even with empty metadata."""
        abstract = " ".join(c["text"] for c in self.section_chunks.get((d["doc_id"], "s_abstract"), []))
        if not abstract:
            abstract = " ".join(c["text"] for c in self.doc_chunks.get(d["doc_id"], [])[:2])[:2500]
        authors = ", ".join(a["name"] for a in d.get("authors") or [])[:300]
        parts = [d["title"], str(d.get("year") or ""), authors, (d.get("front_matter") or "")[:800], abstract]
        return "\n".join(p for p in parts if p)

    def _build_dense(self, cache_dir: Path | None):
        """Embeddings are cached per text (sha1 of model + text), so adding papers embeds only the new texts
        and a changed text is never served a stale vector."""
        model = getattr(self.embedder, "model", "embedder")

        def cached(name: str, texts: list[str], seed: str | None = None) -> np.ndarray | None:
            if not any(t.strip() for t in texts):
                return None
            keys = [hashlib.sha1(f"{model}\0{t}".encode()).hexdigest() for t in texts]
            have: dict[str, np.ndarray] = {}
            fv, fk = (cache_dir / f"emb_{name}.npy", cache_dir / f"emb_{name}.keys.json") if cache_dir else (None, None)
            if fv and fv.exists() and fk.exists():
                old_k, old_v = json.loads(fk.read_text()), np.load(fv)
                if len(old_k) == len(old_v):
                    have = dict(zip(old_k, old_v))
            if seed and cache_dir:                       # same text, same vector: only changed texts are embedded
                sv, sk = cache_dir / f"emb_{seed}.npy", cache_dir / f"emb_{seed}.keys.json"
                if sv.exists() and sk.exists():
                    sk_, sv_ = json.loads(sk.read_text()), np.load(sv)
                    if len(sk_) == len(sv_):
                        have = {**dict(zip(sk_, sv_)), **have}
            todo = {k: t for k, t in zip(keys, texts) if k not in have}
            if todo:
                have.update(zip(todo, self.embedder.embed([t if t.strip() else "-" for t in todo.values()])))
            v = np.stack([have[k] for k in keys])
            if fv and todo:
                cache_dir.mkdir(parents=True, exist_ok=True)
                np.save(fv, v)
                fk.write_text(json.dumps(keys))
            return v
        self.vec_text = cached("text", [c["text"] for c in self.chunks])
        self.vec_crumb = cached("breadcrumb", [c["breadcrumb_text"] for c in self.chunks])
        asset_texts = [(a.get("context") or a.get("caption") or a["kind"]) + (f"\nColumns and rows: {x}" if x else "")
                       for a, x in zip(self.assets, self._asset_extra)]
        # the header index keeps its own cache file, so switching back to the caption index reuses the old vectors
        self.vec_asset = (cached("asset_h", asset_texts, seed="asset") if self.table_index == "headers"
                          else cached("asset", asset_texts))
        self.vec_docs = cached("card", self.cards)

    @classmethod
    def load(cls, records_dir: str | Path = "data/store/records", embedder: Embedder | None = None,
             try_embedder: bool = False, schema=None) -> "Corpus":
        """schema: a filters.Schema, or a path to its yaml; default: <records_dir>/metadata.yaml if present, else
        config/metadata.yaml (or SAR_METADATA_SCHEMA)."""
        d = Path(records_dir)
        if embedder is None and try_embedder:
            from sar.config import settings
            try:
                e = OpenAIEmbedder(settings.embed_base_url, settings.embed_served_name, settings.llm_api_key)
                e.embed(["ping"])
                embedder = e
            except Exception:
                embedder = None
        from sar.retrieval.filters import Schema
        if schema is None and (d / "metadata.yaml").exists():
            schema = d / "metadata.yaml"
        if schema is not None and not isinstance(schema, Schema):
            schema = Schema.load(schema)
        return cls(_load(d / "documents.jsonl"), _load(d / "sections.jsonl"), _load(d / "chunks.jsonl"),
                   _load(d / "assets.jsonl"), _load(d / "references.jsonl"), embedder, d / "cache", schema=schema)

    # ---- helpers used by operators
    def section(self, doc_id: str, section_id: str) -> dict | None:
        return self.sections.get((doc_id, section_id))

    def subtree_chunks(self, doc_id: str, section_id: str) -> list[dict]:
        out = []
        for c in self.doc_chunks[doc_id]:
            if c["section_id"] == section_id or section_id in c.get("ancestor_section_ids", []):
                out.append(c)
        return out

    def dense_scores(self, which: str, query: str, allowed: np.ndarray | None) -> dict[int, float]:
        """Cosine top 200 *within* the allowed rows (the mask is applied before the cut, not after)."""
        mat = {"text": self.vec_text, "breadcrumb": self.vec_crumb, "asset": self.vec_asset, "card": self.vec_docs}[which]
        if mat is None or self.embedder is None or not query.strip():
            return {}
        rows = np.arange(len(mat)) if allowed is None else np.flatnonzero(allowed)
        if not len(rows):
            return {}
        sims = mat[rows] @ self.query_vec(query)
        return {int(rows[j]): float(sims[j]) for j in np.argsort(-sims)[:200]}

    def query_vec(self, query: str) -> np.ndarray:
        if query not in self._qcache:
            if len(self._qcache) > 500:
                self._qcache.clear()
            self._qcache[query] = self.embedder.embed([query], query=True)[0]
        return self._qcache[query]
