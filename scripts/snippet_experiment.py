"""Snippet experiment (read-only): how often is a gold point's key text visible in a ~420-character snippet?
Variants: a first 420 chars, b today's word-based sentences, c sentences by meaning (local Qwen embedding),
d word + meaning combined, e best 2-3 sentence window (combined score), f full text for top-5 hits.
"""
import glob, json, math, re, sys, time
from pathlib import Path
import numpy as np, yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sar.config import settings
from sar.retrieval.index import Corpus, OpenAIEmbedder, tokenize
from sar.agent.searchfirst_tools import focused_snippet

OUT = ROOT / "reports" / "eval" / "snippet_experiment"   # working files (ignored by git)
OUT.mkdir(parents=True, exist_ok=True)
N = 420
corpus = Corpus.load(ROOT / "data/store/records")
idf = corpus.bm25_text.idf
emb = OpenAIEmbedder(settings.embed_base_url, settings.embed_served_name)

SETS = {"X": "eval/cases_complex.yaml", "Y": "eval/cases_holdout.yaml", "Z/L": "eval/cases_chains.yaml"}
RUNS = {"X": ["20261223-or-tab-x", "20261228-or-v3-x"], "Y": ["20261223-or-tab-y", "20261228-or-v3-y"],
        "Z/L": ["20261228-or-chains-full", "20261228-or-v3-chains"]}
NUM = re.compile(r"\d+(?:[.,]\d+)?")


def norm(t):
    t = re.sub(r"\$|\\mathrm|\\text|[{}]|\\,|~", "", t)
    return " ".join(t.split()).lower()


def keys(point, quote, chunk_text):
    """Key numbers of the point found in the chunk; else content words of the quote."""
    ct = norm(chunk_text)
    nums = [x for x in dict.fromkeys(NUM.findall(norm(quote))) if x in ct and len(x.replace(".", "")) >= 1]
    pnums = set(NUM.findall(norm(point)))
    nums_p = [x for x in nums if x in pnums] or nums
    if nums_p:
        return "number", nums_p
    words = [w for w in dict.fromkeys(tokenize(quote)) if w in set(tokenize(chunk_text))]
    return "phrase", words


def visible(kind, ks, snip):
    s = norm(snip)
    if not ks:
        return None
    if kind == "number":
        return all(re.search(r"(?<![\d.])" + re.escape(k) + r"(?![\d])", s) for k in ks)
    st = set(tokenize(snip))
    return sum(w in st for w in ks) >= 0.75 * len(ks)


# ---------------------------------------------------------------- samples from saved searches
def parse_search(f):
    t = open(f).read()
    qs = re.findall(r"^- query: `(.*)`$", t, re.M)
    hits = re.findall(r"^### H\d+ = (\S+) \(score [0-9.]+, (\w+), (\d+) tok\)", t, re.M)
    return qs, hits


samples, searches = [], []
for s, path in SETS.items():
    cases = {c["id"]: c for c in yaml.safe_load(open(ROOT / path))["cases"]}
    for run in RUNS[s]:
        for cid, c in cases.items():
            seen = set()
            for f in sorted(glob.glob(str(ROOT / f"reports/eval/{run}/calls/{cid}/*search*"))):
                qs, hits = parse_search(f)
                searches.append((s, run, cid, qs, hits))
                refs = [h[0] for h in hits]
                for ev in c.get("evidence") or []:
                    for ch in ev.get("chunk_ids") or []:
                        if ch in seen or ch not in refs:
                            continue
                        seen.add(ch)
                        rank = refs.index(ch)
                        kind = hits[rank][1]
                        samples.append({"set": s, "run": run, "case": cid, "point": ev["point"], "quote": ev.get("quote", ""),
                                        "chunk": ch, "kind": kind, "rank": rank + 1, "queries": qs or [c["question"]],
                                        "chunk_rank_among_chunks": [h[0] for h in hits if h[1] == "chunk"].index(ch) + 1
                                        if kind == "chunk" else None})
print("samples", len(samples), "searches", len(searches))

# ---------------------------------------------------------------- sentence scoring
SPLIT = re.compile(r"(?<=[.!?])\s+")
_cache = {}


def vecs(texts, query=False):
    need = [t for t in texts if (t, query) not in _cache]
    for i in range(0, len(need), 256):
        part = need[i:i + 256]
        if part:
            for t, v in zip(part, emb.embed(part, query=query)):
                _cache[(t, query)] = v
    return np.array([_cache[(t, query)] for t in texts])


def pick(sents, score, n=N):
    order = sorted(range(len(sents)), key=lambda i: (-score[i], i))
    keep, size = [], 0
    for i in order:
        if keep and size + len(sents[i]) > n:
            continue
        keep.append(i); size += len(sents[i]) + 1
        if size >= n:
            break
    keep.sort()
    out, prev = [], -1
    for i in keep:
        if i != prev + 1:
            out.append("[...]")
        out.append(sents[i] if len(sents[i]) <= n else sents[i][:n] + " [...]")
        prev = i
    return " ".join(out)


def lex(sents, q):
    qs = set(tokenize(q))
    return [sum(idf.get(w, 1.0) for w in qs & set(tokenize(x))) for x in sents]


def sem(units, queries):
    U = vecs(units); Q = vecs(queries, query=True)
    return list((U @ Q.T).max(axis=1))


def fuse(a, b):
    ra = {i: r for r, i in enumerate(sorted(range(len(a)), key=lambda i: -a[i]))}
    rb = {i: r for r, i in enumerate(sorted(range(len(b)), key=lambda i: -b[i]))}
    return [1 / (10 + ra[i]) + 1 / (10 + rb[i]) for i in range(len(a))]


def windows(sents, n=N):
    """2-3 sentence windows (or a single long sentence) of at most n characters."""
    out = []
    for i in range(len(sents)):
        for k in (3, 2, 1):
            w = " ".join(sents[i:i + k])
            if i + k <= len(sents) and (len(w) <= n or k == 1):
                out.append((i, w if len(w) <= n else w[:n] + " [...]")); break
    return out


def snippets(text, queries):
    t = " ".join(text.split())
    q = " ".join(queries)
    if len(t) <= N:
        return {v: t for v in "abcde"}
    sents = [x for x in SPLIT.split(t) if x]
    L, S = lex(sents, q), sem(sents, queries)
    W = windows(sents)
    wl, ws = lex([w for _, w in W], q), sem([w for _, w in W], queries)
    best = max(range(len(W)), key=lambda j: fuse(wl, ws)[j])
    i0, wtxt = W[best]
    return {"a": t[:N] + " [...]", "b": focused_snippet(t, q, N, idf), "c": pick(sents, S), "d": pick(sents, fuse(L, S)),
            "e": ("[...] " if i0 else "") + wtxt + " [...]"}


rows = []
for x in samples:
    if x["kind"] != "chunk":
        a = corpus.asset_by_id.get(x["chunk"]) or {}
        cap = a.get("caption") or ""
        full = (a.get("caption") or "") + " " + (a.get("html") or a.get("text") or a.get("content") or "")
        kind, ks = keys(x["point"], x["quote"], full)
        rows.append({**x, "keykind": kind, "keys": ks, "caption_vis": visible(kind, ks, cap), "full_vis": visible(kind, ks, full)})
        continue
    text = corpus.chunk_by_id[x["chunk"]]["text"]
    kind, ks = keys(x["point"], x["quote"], text)
    sn = snippets(text, x["queries"])
    r = {**x, "keykind": kind, "keys": ks, "full_vis": visible(kind, ks, text), "chunk_chars": len(" ".join(text.split()))}
    for v, s in sn.items():
        r[v] = visible(kind, ks, s)
    r["f"] = True if x["chunk_rank_among_chunks"] <= 5 else r["b"]
    r["snips"] = sn
    rows.append(r)
json.dump(rows, open(OUT / "rows.json", "w"), indent=1, default=str)

# ---------------------------------------------------------------- timing: one search of ~128 chunk hits
big = max(searches, key=lambda z: sum(1 for h in z[4] if h[1] == "chunk"))
hs = [h[0] for h in big[4] if h[1] == "chunk"][:128]
sents = [s for h in hs for s in SPLIT.split(" ".join(corpus.chunk_by_id[h]["text"].split())) if s]
fresh = [s + " " for s in sents]                    # not cached
t0 = time.time(); emb.embed(fresh[:64]); t64 = time.time() - t0
t0 = time.time(); V = emb.embed(fresh); tall = time.time() - t0
t0 = time.time(); Q = emb.embed(big[3], query=True); tq = time.time() - t0
t0 = time.time(); _ = (V @ Q.T).max(axis=1); tdot = time.time() - t0
lib_sents = sum(len([s for s in SPLIT.split(" ".join(c["text"].split())) if s]) for c in corpus.chunk_by_id.values())
# (f) tokens added: top-5 chunk hits in full instead of snippets
added = []
for s, run, cid, qs, hits in searches:
    top = [int(h[2]) for h in hits if h[1] == "chunk"][:5]
    added.append(sum(max(0, t - 100) for t in top))
json.dump({"hits": len(hs), "sentences": len(sents), "t_first64": t64, "t_all_batched": tall, "t_query": tq, "t_dot": tdot,
           "library_sentences": lib_sents, "library_chunks": len(corpus.chunk_by_id),
           "f_added_tokens_mean": sum(added) / len(added), "f_added_tokens_max": max(added), "searches": len(added)},
          open(OUT / "timing.json", "w"), indent=1)
print("done")
