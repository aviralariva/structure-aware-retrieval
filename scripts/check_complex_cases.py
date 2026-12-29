"""How far does one search get on the multi-section cases? No LLM is used.

For every case in eval/cases_complex.yaml: run (1) the plain hybrid search (BM25 + dense on text and breadcrumbs, no
hints) with the raw question, and (2) the search-first agent's first search tool with the paper hints that code reads
from the question. Report how many gold sections and gold papers the top-k chunks reach. A case needs several hops if
one plain search reaches under half of its gold sections.

    python scripts/check_complex_cases.py [--k 10] [--out reports/eval/complex_plain_search.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sar.agent.searchfirst_tools import Toolbox  # noqa: E402
from sar.retrieval import Corpus  # noqa: E402
from sar.retrieval.ops import Mix, search_chunks  # noqa: E402
from sar.retrieval.spec import Scope  # noqa: E402
from sar.retrieval.workflow import analyse as read_question  # noqa: E402


def coverage(case: dict, chunk_ids: list[str], corpus) -> dict:
    gold = {(g["doc_id"], g["section_id"]) for g in case["gold_sections"]}
    got = {(corpus.chunk_by_id[c]["doc_id"], corpus.chunk_by_id[c]["section_id"]) for c in chunk_ids}
    docs = {corpus.chunk_by_id[c]["doc_id"] for c in chunk_ids}
    return {"gold_sections_reached": len(gold & got), "gold_sections": len(gold),
            "share": round(len(gold & got) / len(gold), 2),
            "papers_reached": len(set(case["gold_docs"]) & docs), "papers": len(case["gold_docs"]),
            "reached": sorted(f"{d}#{s}" for d, s in gold & got)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--cases", default="eval/cases_complex.yaml")
    ap.add_argument("--out", default="reports/eval/complex_plain_search.json")
    a = ap.parse_args()
    corpus = Corpus.load(try_embedder=True)
    if corpus.embedder is None:
        print("WARNING: no embedder, dense signals are off - results are BM25 only")
    box = Toolbox(corpus)
    rows = []
    for case in yaml.safe_load(open(ROOT / a.cases))["cases"]:
        q = case["question"]
        plain = [h.chunk_id for h in search_chunks(corpus, q, Scope(), Mix(), k=a.k)]
        docs = list(read_question(corpus, q).doc_ids)
        first = [h["ref"] for h in box.search([q], papers=docs[:5], k=a.k, n_assets=0, n_papers=0)]
        rows.append({"id": case["id"], "category": case["category"], "plain": coverage(case, plain, corpus),
                     "searchfirst_first_search": coverage(case, first, corpus), "papers_named": docs})
        p, f = rows[-1]["plain"], rows[-1]["searchfirst_first_search"]
        print(f"{case['id']} {case['category']:<18} plain {p['gold_sections_reached']}/{p['gold_sections']} sections "
              f"{p['papers_reached']}/{p['papers']} papers | first agent search {f['gold_sections_reached']}/"
              f"{f['gold_sections']} sections {f['papers_reached']}/{f['papers']} papers | named {docs}")
    n_multi = sum(r["plain"]["share"] < 0.5 for r in rows)
    print(f"plain search reaches under half the gold sections in {n_multi}/{len(rows)} cases; mean share "
          f"{sum(r['plain']['share'] for r in rows) / len(rows):.2f} (first agent search "
          f"{sum(r['searchfirst_first_search']['share'] for r in rows) / len(rows):.2f})")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"k": a.k, "dense": corpus.embedder is not None, "cases": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
