"""Run the retrieval workflow on every eval case and write a report.

Usage: python scripts/demo_retrieval.py [--records data/store/records] [--out reports/retrieval_demo.md]
No LLM or embedding server is needed: dense signals and LLM summaries are used
only when the endpoints in .env are reachable (pass --dense / --llm to try them).
"""

import argparse
import pathlib
import sys
import time

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from sar.retrieval import Corpus, retrieve  # noqa: E402
from sar.retrieval.spec import Budget  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="data/store/records")
    ap.add_argument("--cases", default="eval/cases.yaml")
    ap.add_argument("--out", default="reports/retrieval_demo.md")
    ap.add_argument("--dense", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    corpus = Corpus.load(args.records, try_embedder=args.dense)
    load_s = time.time() - t0
    cases = yaml.safe_load(open(args.cases))
    defaults = cases.get("defaults", {})
    md = ["# Retrieval workflow demo on the eval cases", "",
          f"Corpus: {len(corpus.documents)} papers, {len(corpus.chunks)} chunks, {len(corpus.assets)} assets. "
          f"Dense signal: {'on' if corpus.embedder else 'off (lexical + breadcrumb BM25 only)'}. "
          "Summaries: extractive fallback (no LLM reachable). Index build: %.1fs." % load_s, "",
          "Paper recall = share of the case's gold papers present in the evidence. Answerable = the workflow's own "
          "judgement (negative cases should say no). Max tokens = largest context the generator would see.", "",
          "| case | type | intent | papers found | paper recall | answerable | items | tokens | ms |",
          "|---|---|---|---|---:|---|---:|---:|---:|"]
    details = []
    agg = {"recall": [], "neg_ok": 0, "neg": 0}
    for c in cases["cases"]:
        budget = Budget(context_tokens=min(c.get("max_context", defaults.get("max_context", 16000)), 6000),
                        summary_window=c.get("max_context", 12000))
        t = time.time()
        ev = retrieve(corpus, c["question"], budget=budget)
        ms = int((time.time() - t) * 1000)
        gold = set(c.get("gold_docs") or [])
        present = gold & (set(corpus.documents))
        found = set(ev.doc_ids) | {a["asset_id"].split(":")[0] for a in ev.assets}
        recall = len(found & present) / len(present) if present else None
        if recall is not None:
            agg["recall"].append(recall)
        if c["type"] == "negative":
            agg["neg"] += 1
            _ok = (not ev.answerable) or (not present)
            agg["neg_ok"] += int(not ev.answerable)
        md.append(f"| {c['id']} | {c['type']} | {ev.intent.value} | {', '.join(sorted(found))[:60]} | "
                  f"{'' if recall is None else f'{recall:.2f}'} | {ev.answerable} | {len(ev.items)} | {ev.tokens} | {ms} |")
        details += [f"### {c['id']}: {c['question']}", "", "```", ev.explain(), "```", ""]
        for n, it in enumerate(ev.items[:6], 1):
            details.append(f"{n}. *{it.kind}* {it.breadcrumb} ({it.tokens} tok): {it.text[:220].replace(chr(10), ' ')}…")
        for a in ev.assets:
            details.append(f"- image: `{a['asset_id']}` {a.get('label')}: {(a.get('caption') or '')[:120]} -> `{a.get('image_path')}`")
        if ev.notes:
            details.append(f"- notes: {' '.join(ev.notes)}")
        details.append("")
    r = agg["recall"]
    md += ["", f"**Mean paper recall** over cases with gold papers in the corpus: {sum(r) / len(r):.2f} ({len(r)} cases). "
           f"**Negative cases flagged unanswerable:** {agg['neg_ok']}/{agg['neg']}.", "", "## Traces", ""] + details
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text("\n".join(md))
    print("\n".join(md[:40]))


if __name__ == "__main__":
    main()
