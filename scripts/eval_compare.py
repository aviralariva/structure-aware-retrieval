"""Compare two eval runs written by run_eval.py; writes <after>/compare.md.

Usage: python scripts/eval_compare.py reports/eval/<before> reports/eval/<after>
"""

import json
import pathlib
import statistics as st
import sys
from collections import Counter

V = {"pass": "✅", "partial": "🟡", "fail": "❌", None: "–"}
RANK = {"pass": 2, "partial": 1, "fail": 0}


def load(d):
    res = {}
    for line in (d / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        res[r["id"]] = r
    full = {p.stem: json.loads(p.read_text()) for p in (d / "cases").glob("*.json")}
    return res, full


def node_stats(full):
    sec, turns, single, book = Counter(), 0, 0, 0
    for c in full.values():
        for s in c.get("steps", []):
            sec[s["node"]] += s["seconds"]
            if s["node"] == "researcher" and s["data"]["tool_calls"]:
                turns += 1
                single += len(s["data"]["tool_calls"]) == 1
                book += sum(t["name"] in ("list_papers", "get_outline") for t in s["data"]["tool_calls"])
    return sec, turns, single, book


def m(xs, nd=1):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), nd) if xs else None


def main():
    b, a = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    rb, fb = load(b)
    ra, fa = load(a)
    import yaml
    ids = [c["id"] for c in yaml.safe_load(open("eval/cases.yaml"))["cases"] if c["id"] in rb and c["id"] in ra]
    L = [f"# Eval comparison: {b.name} (before) → {a.name} (after)", "",
         "Changes between the runs: summary output capped at 600 tokens (`max_tokens`), code `scope` node "
         "(papers resolved, outlines + abstract preloaded), code `verify` pass (question-specific passages, "
         "figure/table auto-fetch), missing paper accepted as an answer, trailing citation lines stripped. "
         "Verdicts are the deterministic word-match scorer's (crude; see summary.md of each run).", "",
         "## Per case", "",
         "| case | type | verdict | must_incl | paper recall (cited) | seconds | tool calls | researcher turns | LLM calls | prompt tok | out tok | rounds |",
         "|" + "---|" * 12]

    def pair(x, y, nd=0):
        f = (lambda v: "–" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v)))
        return f"{f(x)} → {f(y)}"

    for i in ids:
        x, y = rb[i], ra[i]
        arrow = ""
        if x.get("verdict") in RANK and y.get("verdict") in RANK:
            d = RANK[y["verdict"]] - RANK[x["verdict"]]
            arrow = " ⬆" if d > 0 else " ⬇" if d < 0 else ""
        L.append("| " + " | ".join([
            i, x.get("type", ""), f"{V.get(x.get('verdict'))} → {V.get(y.get('verdict'))}{arrow}",
            pair(x.get("must_include_rate"), y.get("must_include_rate"), 2),
            pair(x.get("paper_recall_cited"), y.get("paper_recall_cited"), 2),
            pair(x.get("seconds"), y.get("seconds")), pair(x.get("tool_calls"), y.get("tool_calls")),
            pair(x.get("researcher_turns"), y.get("researcher_turns")), pair(x.get("llm_calls"), y.get("llm_calls")),
            pair(x.get("input_tokens"), y.get("input_tokens")), pair(x.get("output_tokens"), y.get("output_tokens")),
            pair(x.get("rounds"), y.get("rounds"))]) + " |")

    def agg(rs):
        v = Counter(r.get("verdict") for r in rs)
        return {"pass": v.get("pass", 0), "partial": v.get("partial", 0), "fail": v.get("fail", 0),
                "must_incl": m([r.get("must_include_rate") for r in rs], 2),
                "recall_cited": m([r.get("paper_recall_cited") for r in rs], 2),
                "recall_evid": m([r.get("paper_recall_evidence") for r in rs], 2),
                "mean_s": m([r.get("seconds") for r in rs], 0), "max_s": max(r.get("seconds") or 0 for r in rs),
                "total_s": round(sum(r.get("seconds") or 0 for r in rs)),
                "tool_calls": m([r.get("tool_calls") for r in rs]), "llm_calls": m([r.get("llm_calls") for r in rs]),
                "prompt_tok": m([r.get("input_tokens") for r in rs], 0), "out_tok": m([r.get("output_tokens") for r in rs], 0),
                "rounds": m([r.get("rounds") for r in rs], 2),
                "budget_breaches": sum(1 for r in rs if not r.get("budget_ok", True)),
                "errors": sum(1 for r in rs if r.get("error"))}

    L += ["", "## Overall", "", "| metric | before | after |", "|---|---|---|"]
    A, B = agg([ra[i] for i in ids]), agg([rb[i] for i in ids])
    for k in A:
        L.append(f"| {k} | {B[k]} | {A[k]} |")
    L += ["", "## By type (pass/partial/fail · mean must_incl · mean s)", "", "| type | before | after |", "|---|---|---|"]
    for t in dict.fromkeys(rb[i]["type"] for i in ids):
        xs, ys = [rb[i] for i in ids if rb[i]["type"] == t], [ra[i] for i in ids if ra[i]["type"] == t]
        f = (lambda g: f"{g['pass']}/{g['partial']}/{g['fail']} · {g['must_incl']} · {g['mean_s']} s")
        L.append(f"| {t} | {f(agg(xs))} | {f(agg(ys))} |")
    sb, tb, s1b, bkb = node_stats(fb)
    sa, ta, s1a, bka = node_stats(fa)
    L += ["", "## Where time goes (seconds, all cases)", "", "| node | before | after |", "|---|---|---|"]
    for n in sorted(set(sb) | set(sa), key=lambda n: -(sb.get(n, 0) + sa.get(n, 0))):
        L.append(f"| {n} | {sb.get(n, 0):.0f} | {sa.get(n, 0):.0f} |")
    L += ["", f"- Researcher tool turns: {tb} → {ta}; single-call turns {s1b} → {s1a}; "
              f"`list_papers`/`get_outline` calls {bkb} → {bka}"]
    up = [i for i in ids if rb[i].get("verdict") in RANK and ra[i].get("verdict") in RANK
          and RANK[ra[i]["verdict"]] > RANK[rb[i]["verdict"]]]
    down = [i for i in ids if rb[i].get("verdict") in RANK and ra[i].get("verdict") in RANK
            and RANK[ra[i]["verdict"]] < RANK[rb[i]["verdict"]]]
    L += [f"- Verdict up: {up or 'none'}; down: {down or 'none'}"]
    ins = a / "compare_notes.md"
    if ins.exists():
        L += ["", ins.read_text()]
    L += ["", "## Answers that changed verdict", ""]
    for i in up + down:
        L += [f"### {i} — {fa[i]['case']['question']}", "", "**Before:**", "",
              (fb[i].get("final") or {}).get("answer") or "(none)", "", "**After:**", "",
              (fa[i].get("final") or {}).get("answer") or "(none)", ""]
    (a / "compare.md").write_text("\n".join(L))
    print(f"wrote {a / 'compare.md'}")


if __name__ == "__main__":
    main()
