"""Compare any number of eval runs side by side, per case, per domain and per type.

Usage: python scripts/eval_compare_runs.py <out_dir> "label=reports/eval/<run>" "label2=reports/eval/<run2>" ...
Writes <out_dir>/compare.md. If <out_dir>/notes.md exists it is placed at the top. The first run is the reference.
Verdicts come from the deterministic word-match scorer (crude): read differences of one or two cases as noise.
"""

import json
import pathlib
import statistics as st
import sys
from collections import Counter

V = {"pass": "✅", "partial": "🟡", "fail": "❌", None: "–"}
RANK = {"pass": 2, "partial": 1, "fail": 0}


def mean(xs, nd=2):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), nd) if xs else None


def load(d):
    res = {}
    for line in (pathlib.Path(d) / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        res[r["id"]] = r
    return res


def agg(rs):
    v = Counter(r.get("verdict") for r in rs)
    return {"pass / partial / fail": f"{v['pass']} / {v['partial']} / {v['fail']}",
            "required points in answer": mean([r.get("must_include_rate") for r in rs]),
            "right papers found": mean([r.get("paper_recall_evidence") for r in rs]),
            "right papers cited": mean([r.get("paper_recall_cited") for r in rs]),
            "right sections found": mean([r.get("section_recall") for r in rs]),
            "answers with valid citations": f"{sum(bool(r.get('citations_ok')) for r in rs)}/{len(rs)}",
            "figure cases with image cited": f"{sum(bool(r.get('image_ok')) for r in rs if r.get('needs_image'))}/"
                                             f"{sum(bool(r.get('needs_image')) for r in rs)}",
            "mean seconds": mean([r.get("seconds") for r in rs], 0), "median seconds": st.median([r.get("seconds") or 0 for r in rs]),
            "max seconds": max(r.get("seconds") or 0 for r in rs),
            "mean prompt tokens": mean([r.get("input_tokens") for r in rs], 0),
            "mean output tokens": mean([r.get("output_tokens") for r in rs], 0),
            "mean LLM calls": mean([r.get("llm_calls") for r in rs], 1),
            "mean tool calls": mean([r.get("tool_calls") for r in rs], 1),
            "over budget": sum(not r.get("budget_ok", True) for r in rs), "errors": sum(bool(r.get("error")) for r in rs)}


def main():
    import yaml
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    runs = [(a.split("=", 1)[0], a.split("=", 1)[1]) for a in sys.argv[2:]]
    data = [(n, load(d)) for n, d in runs]
    cases = [c for c in yaml.safe_load(open("eval/cases.yaml"))["cases"] if all(c["id"] in r for _, r in data)]
    names = [n for n, _ in data]
    L = ["# Agent comparison", ""]
    if (out / "notes.md").exists():
        L += [(out / "notes.md").read_text().strip(), ""]
    L += ["Runs: " + "; ".join(f"**{n}** = `{d}`" for n, d in runs), "", f"## Overall ({len(cases)} cases)", "",
          "| metric | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
    A = [agg([r[c["id"]] for c in cases]) for _, r in data]
    L += [f"| {k} | " + " | ".join(str(a[k]) for a in A) + " |" for k in A[0]]
    for title, key in (("domain", lambda c: c.get("domain", "ml")), ("question type", lambda c: c["type"])):
        L += ["", f"## By {title}", "", "Cells: pass/partial/fail · required points · right papers cited · mean seconds", "",
              f"| {title} | n | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 2)]
        for g in dict.fromkeys(key(c) for c in cases):
            ids = [c["id"] for c in cases if key(c) == g]
            cells = []
            for _, r in data:
                a = agg([r[i] for i in ids])
                cells.append(f"{a['pass / partial / fail'].replace(' ', '')} · {a['required points in answer']} · "
                             f"{a['right papers cited']} · {a['mean seconds']:.0f}s")
            L.append(f"| {g} | {len(ids)} | " + " | ".join(cells) + " |")
    L += ["", "## Per case", "", "Cells: verdict · required points · right papers cited · seconds · tool calls", "",
          "| case | domain | type | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 3)]
    for c in cases:
        cells = [f"{V.get(r[c['id']].get('verdict'))} {r[c['id']].get('must_include_rate')} · {r[c['id']].get('paper_recall_cited')} · "
                 f"{r[c['id']].get('seconds') or 0:.0f}s · {r[c['id']].get('tool_calls')}" for _, r in data]
        L.append(f"| {c['id']} | {c.get('domain', 'ml')} | {c['type']} | " + " | ".join(cells) + " |")
    ref = data[0][1]
    for n, r in data[1:]:
        d = {c["id"]: RANK.get(r[c["id"]].get("verdict"), 0) - RANK.get(ref[c["id"]].get("verdict"), 0) for c in cases}
        L += ["", f"- **{n}** vs {names[0]}: better {[i for i, x in d.items() if x > 0] or 'none'}; "
                  f"worse {[i for i, x in d.items() if x < 0] or 'none'}"]
    (out / "compare.md").write_text("\n".join(L) + "\n")
    print(f"wrote {out / 'compare.md'}")


if __name__ == "__main__":
    main()
