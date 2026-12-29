"""Quick mode ('answer now' from the first search) against the full passes, per set, question and point.

python scripts/quick_compare.py  ->  reports/eval/quick_compare/{points.tsv,summary.json}
Scores are the runs' own (same scorer as the full passes). For a point quick mode misses, the stage:
  not_in_hits    the gold section/chunk is not among the first search's hits
  not_in_evidence  it was a hit but not among the evidence passed to the answer (cut by the 10k quick budget)
  left_out       it was in the evidence; the answer does not contain it (scorer overlap >= 0.4: 'near', check by hand)
"""
import json, pathlib, statistics as st, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
E = ROOT / "reports/eval"
SETS = {
    "X": ("eval/cases_complex.yaml", "20261228-or-quick-x", ["20261223-or-opt-r1", "20261223-or-opt-r2", "20261223-or-opt-r3"], "20261223-or-tab-x"),
    "Y": ("eval/cases_holdout.yaml", "20261228-or-quick-y", ["20261223-or-hold-r1", "20261223-or-hold-r2", "20261223-or-hold-r3"], "20261223-or-tab-y"),
    "easy": ("eval/cases.yaml", "20261228-or-quick-easy", ["20261223-or-opt-easy"], "20261223-or-tab-easy"),
}


def res(run):
    return {json.loads(l)["id"]: json.loads(l) for l in (E / run / "results.jsonl").read_text().splitlines()}


def costs(run):
    c = {}
    f = E / run / "cost.jsonl"
    for l in (f.read_text().splitlines() if f.exists() else []):
        r = json.loads(l)
        c[r["case"]] = c.get(r["case"], 0) + (r.get("cost") or 0)
    return c


def hits(r):
    return [int(bool(m.get("hit"))) for m in r.get("must_include") or []]


def secref(ref):
    d, _, s = ref.replace("#", "/").partition("/")
    return d, s


def covers(refs, g):
    """refs (evidence or hits) hold the gold chunk, its section, or a section that contains it."""
    chunks = set(g.get("chunk_ids") or [])
    if chunks & set(refs):
        return True
    for r in refs:
        d, s = secref(r)
        if d != g["doc_id"]:
            continue
        for gs in g.get("section_ids") or []:
            if s and (gs == s or gs.startswith(s + ".") or gs.startswith(s + "/")):
                return True
    return False


def main():
    import yaml
    rows, summ = [], {}
    for name, (cf, qrun, fulls, latest) in SETS.items():
        cases = yaml.safe_load(open(ROOT / cf))["cases"]
        q, lt, fr = res(qrun), res(latest), [res(f) for f in fulls]
        qc, lc = costs(qrun), costs(latest)
        per = []
        for c in cases:
            cid = c["id"]
            if cid not in q:
                continue
            rec = json.loads((E / qrun / "cases" / f"{cid}.json").read_text())
            fin = rec.get("final") or {}
            ev = [e["ref"] for e in fin.get("ledger") or []]
            fh = [h["ref"] for h in fin.get("first_hits") or []]
            qh, lh = hits(q[cid]), hits(lt[cid])
            fm = [sum(hits(f[cid])) for f in fr if cid in f]
            per.append({"id": cid, "type": c.get("type"), "quick": sum(qh), "n": len(qh), "latest": sum(lh),
                        "full_mean": round(st.mean(fm), 2) if fm else None, "quick_verdict": q[cid].get("verdict"),
                        "latest_verdict": lt[cid].get("verdict"), "s_quick": q[cid].get("seconds"),
                        "s_full": lt[cid].get("seconds"), "usd_quick": round(qc.get(cid, 0), 5),
                        "usd_full": round(lc.get(cid, 0), 5), "bits": "".join(map(str, qh)),
                        "bits_full": "".join(map(str, lh)), "says_missing": q[cid].get("says_missing"),
                        "full_says_missing": lt[cid].get("says_missing"), "evidence_items": len(ev)})
            for i, (m, g) in enumerate(zip(q[cid].get("must_include") or [], c.get("evidence") or [None] * len(qh))):
                stage = "found"
                if not m.get("hit"):
                    if g is None:
                        stage = "?"
                    elif covers(ev, g):
                        stage = "left_out" + (" (near)" if (m.get("overlap") or 0) >= 0.4 else "")
                    elif covers(fh, g):
                        stage = "not_in_evidence"
                    else:
                        stage = "not_in_hits"
                full_n = sum(hits(f[cid])[i] for f in fr if cid in f and i < len(hits(f[cid])))
                rows.append({"set": name, "case": cid, "i": i + 1, "quick": int(bool(m.get("hit"))),
                             "latest": lh[i] if i < len(lh) else "", "full_passes": f"{full_n}/{len(fr)}",
                             "stage": stage, "overlap": m.get("overlap"), "item": m.get("item")})
        summ[name] = {"cases": per,
                      "quick_points": sum(p["quick"] for p in per), "latest_points": sum(p["latest"] for p in per),
                      "n_points": sum(p["n"] for p in per),
                      "full_passes_points": [sum(sum(hits(f[p["id"]])) for p in per if p["id"] in f) for f in fr],
                      "quick_pass": sum(p["quick_verdict"] == "pass" for p in per),
                      "latest_pass": sum(p["latest_verdict"] == "pass" for p in per),
                      "full_passes_pass": [sum(f[p["id"]].get("verdict") == "pass" for p in per if p["id"] in f) for f in fr],
                      "median_s_quick": st.median([p["s_quick"] for p in per]), "max_s_quick": max(p["s_quick"] for p in per),
                      "median_s_full": st.median([p["s_full"] for p in per]), "max_s_full": max(p["s_full"] for p in per),
                      "usd_quick": round(sum(p["usd_quick"] for p in per), 4), "usd_full": round(sum(p["usd_full"] for p in per), 4)}
    out = E / "quick_compare"
    out.mkdir(exist_ok=True)
    cols = ["set", "case", "i", "quick", "latest", "full_passes", "stage", "overlap", "item"]
    (out / "points.tsv").write_text("\t".join(cols) + "\n" + "\n".join("\t".join(str(r[k]) for k in cols) for r in rows) + "\n")
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    for k, v in summ.items():
        print(k, {a: b for a, b in v.items() if a != "cases"})


if __name__ == "__main__":
    main()
