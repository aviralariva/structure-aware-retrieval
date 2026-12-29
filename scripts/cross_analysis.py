"""Cross-analysis of hard-set runs: per gold point, the first stage where it was lost.

python scripts/cross_analysis.py  ->  reports/eval/cross_analysis_points.tsv (+ a summary on stdout as JSON)

Stages (first that applies, for a point not found in the answer):
  1 not_in_hits     neither the gold passage nor its section appeared in any search hit list
  2 not_opened      it appeared in the hits, but no evidence item holds its section or its text
  3 cut_for_answer  it was read, but the answer call's evidence was shortened to fit (evidence_cut_to_fit > 0)
  4 left_out        it was in the evidence given to the answer call, and the answer does not contain it
                    (overlap >= 0.4 is flagged 'near': partly written, possibly a scorer miss - check by hand)
Scored points are 'found'. Uses the same scorer (src/sar/eval/score.py) as the runs, re-applied to the saved records.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))   # PYTHONPATH (e.g. the copy with the newer scorer) wins
from sar.eval.score import score_complex  # noqa: E402

RUNS = {
    "local": {"X10": "20261223-inkling-smoke", "X16": "20261223-inkling-x16-check", "X12": "20261223-inkling-x12-repeat", "*": "20261223-inkling-final"},
    "or1": {"*": "20261223-or-all"},
    "or2": {"*": "20261223-or-all-r2"},
    "or3": {"*": "20261223-or-all-r3"},
    "opt1": {"*": "20261223-or-opt-r1"},     # reading changes 1, 2, 4 (abstracts first, read before re-search,
    "opt2": {"*": "20261223-or-opt-r2"},     # snippets are leads)
    "opt3": {"*": "20261223-or-opt-r3"},
    "notes1": {"*": "20261223-or-notes-r1"},  # + notes merged across rounds and the answer repair
    "notes2": {"*": "20261223-or-notes-r2"},
    "notes3": {"*": "20261223-or-notes-r3"},
    "tabink": {"*": "20261223-or-tables-ink"},    # + tables in reads, 3 tables per number search, re-read hint
    "tabqwen": {"*": "20261223-or-tables-qwen"},  # same code, qwen3-vl-8b-instruct (Parasail)
}
NOTES = {("local", "X10"): "older code", ("local", "X12"): "repeat after the answer-cap fix"}
UNFAIR = {("X16", 1), ("X16", 4)}           # RAPTOR linear cost (a strength, not a limit); GraphRAG chunk trade-off


def sec_of(ref: str) -> tuple[str, str]:
    if "#" in ref:
        d, s = ref.split("#")[:2]
        return d, s
    if "/" in ref:
        d, s = ref.split("/", 1)
        return d, s
    return ref, ""


def load(run: str, cid: str):
    d = RUNS[run].get(cid) or RUNS[run]["*"]
    p = ROOT / "reports/eval" / d / "cases" / f"{cid}.json"
    return json.loads(p.read_text()) if p.exists() else None


def analyse(c: dict) -> list[dict]:
    rec = {k: v for k, v in c.items() if k not in ("case", "scores")}
    sc = score_complex(c["case"], rec)
    hits = [h for s in c["steps"] if s["node"] == "search" for h in (s["data"].get("hits") or [])]
    hit_refs = {h["ref"] for h in hits}
    hit_secs = {sec_of(h["ref"]) for h in hits}
    comp = [t for t in (c.get("final") or {}).get("trace") or [] if t.get("node") == "composer"]
    cut = (comp[-1].get("evidence_cut_to_fit") or 0) if comp else 0
    rows = []
    for i, (p, g) in enumerate(zip(sc["points"], c["case"]["evidence"])):
        in_hits = bool(set(g.get("chunk_ids") or []) & hit_refs) or any((g["doc_id"], s) in hit_secs for s in g["section_ids"])
        read = p["section_read"] or p["in_evidence"]
        if p["found"]:
            stage = "found"
        elif not in_hits and not read:
            stage = "1 not_in_hits"
        elif not read:
            stage = "2 not_opened"
        elif cut:
            stage = "3 cut_for_answer"
        else:
            stage = "4 left_out" + (" (near)" if p["overlap"] >= 0.4 else "")
        rows.append({"i": i, "point": g["point"], "stage": stage, "overlap": p["overlap"], "in_hits": in_hits,
                     "read": read, "unfair": (c["case"]["id"], i) in UNFAIR})
    return rows, sc


def main():
    import yaml
    cases = [c["id"] for c in yaml.safe_load(open(ROOT / "eval/cases_complex.yaml"))["cases"]]
    out, summ = [], {}
    for run in RUNS:
        for cid in cases:
            c = load(run, cid)
            if not c:
                continue
            rows, sc = analyse(c)
            fin = c.get("final") or {}
            _llm = c.get("llm_calls") or []
            summ.setdefault(run, {})[cid] = {
                "found": sum(r["stage"] == "found" for r in rows), "n": len(rows),
                "found_fair": sum(r["stage"] == "found" for r in rows if not r["unfair"]),
                "n_fair": sum(not r["unfair"] for r in rows), "seconds": c.get("seconds"),
                "rounds": fin.get("rounds"), "evidence_tokens": fin.get("ledger_tokens"),
                "gold_secs": sc.get("gold_section_recall_evidence"), "note": NOTES.get((run, cid), "")}
            for r in rows:
                out.append({"run": run, "case": cid, **r, "note": NOTES.get((run, cid), "")})
    cols = ["run", "case", "i", "stage", "overlap", "in_hits", "read", "unfair", "note", "point"]
    tsv = "\t".join(cols) + "\n" + "\n".join("\t".join(str(r[k]) for k in cols) for r in out) + "\n"
    (ROOT / os.environ.get("CROSS_TSV", "reports/eval/cross_analysis_points.tsv")).write_text(tsv)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
