"""Where does v3 lose gold points on X compared with v2? Offline, from saved runs."""
import json, re, sys, statistics as st, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import yaml
from sar.eval.score import score_complex

V2 = ["20261223-or-opt-r2", "20261223-or-opt-r3", "20261223-or-tables-ink", "20261223-or-tab-x", "20261229-or-v2-x-inferact"]
V3 = ["20261228-or-v3-x", "20261228-or-v3-x-longanswer", "20261228-or-v3-x-recheck", "20261229-or-v3-x-nooutline-noextract",
      "20261229-or-v3-x-tables-top5", "20261229-or-v3-x-tables-top5-filters"]
CASES = {c["id"]: c for c in yaml.safe_load(open(ROOT / "eval/cases_complex.yaml"))["cases"] if c["id"].startswith("X")}
NUM = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])")


def at(ref, ev):
    """Is a record ref at the point's location (asset, chunk, section or below/above it)?"""
    d = ev["doc_id"]
    if not ref.startswith(d):
        return False
    if ev.get("asset_id") and ref == ev["asset_id"]:
        return True
    if ref in (ev.get("chunk_ids") or []):
        return True
    sid = ref.split("#")[1] if "#" in ref else ref.split("/")[1] if "/" in ref else None
    if sid is None:
        return False
    for s in ev.get("section_ids") or []:
        if sid == s or sid.startswith(s + ".") or s.startswith(sid + "."):
            return True
    return False


def has_quote(text, quote):
    nums = NUM.findall(quote)
    t = text or ""
    if len(nums) >= 2:
        have = set(NUM.findall(t))
        return sum(n in have for n in nums) >= 0.7 * len(nums)
    words = [w for w in re.findall(r"[a-z0-9]+", quote.lower()) if len(w) > 2]
    tw = set(re.findall(r"[a-z0-9]+", t.lower()))
    return bool(words) and sum(w in tw for w in words) >= 0.8 * len(words)


def point_states(run, cid):
    f = ROOT / "reports/eval" / run / "cases" / f"{cid}.json"
    c = json.loads(f.read_text())
    sc = score_complex(c["case"], {k: v for k, v in c.items() if k not in ("case", "scores")})
    fin = c.get("final") or {}
    shown = set(fin.get("seen") or []) | {h.get("ref") for h in fin.get("pool") or []} | {h.get("ref") for h in fin.get("first_hits") or []}
    led = fin.get("ledger") or []
    out = []
    for i, ev in enumerate(CASES[cid]["evidence"]):
        hit = sc["must_include"][i]["hit"] if i < len(sc["must_include"]) else False
        in_shown = any(at(r, ev) for r in shown if r)
        read_loc = [e for e in led if at(e["ref"], ev)]
        text_in = any(has_quote(e.get("text", ""), ev["quote"]) for e in led)
        if hit:
            s = "found"
        elif text_in:
            s = "read, not written"
        elif read_loc:
            s = "opened, text cut"
        elif in_shown:
            s = "shown, not opened"
        else:
            s = "never shown"
        out.append((ev["point"], s, hit))
    return out, c, fin


def run_stats(run, cid):
    c = json.loads((ROOT / "reports/eval" / run / "cases" / f"{cid}.json").read_text())
    fin = c.get("final") or {}
    tr = fin.get("trace") or []
    first = next((t.get("queries") for t in tr if t.get("node") == "search"), []) or []
    plan = fin.get("plan") or {}
    nsearch = len(plan.get("searches") or [])
    papers = {r.split("#")[0].split("/")[0].split(":")[0] for r in (fin.get("seen") or [])}
    led = fin.get("ledger") or []
    secs = [e for e in led if e.get("kind") == "section"]
    tok = sum(e.get("tokens") or len(e.get("text", "")) // 4 for e in led)
    costs = [json.loads(l) for l in open(ROOT / "reports/eval" / run / "cost.jsonl")] if (ROOT / "reports/eval" / run / "cost.jsonl").exists() else []
    out_by = collections.defaultdict(int)
    for x in costs:
        if x.get("case") == cid:
            out_by[x["step"].split()[0]] += x.get("output_tokens", 0)
    return dict(first_queries=len(first), plan_searches=nsearch, papers_seen=len(papers), n_read=len(led), n_sections=len(secs),
                read_tokens=tok, rounds=fin.get("rounds", 0), out=dict(out_by), first_q=first[:5])


rows = collections.defaultdict(lambda: {"v2": [], "v3": []})
for fam, runs in (("v2", V2), ("v3", V3)):
    for run in runs:
        for cid in CASES:
            try:
                pts, _, _ = point_states(run, cid)
            except FileNotFoundError:
                continue
            for p, s, h in pts:
                rows[(cid, p)][fam].append(s)

lost = []
print("points:", len(rows))
for (cid, p), v in sorted(rows.items()):
    f2 = sum(s == "found" for s in v["v2"]) / max(1, len(v["v2"]))
    f3 = sum(s == "found" for s in v["v3"]) / max(1, len(v["v3"]))
    if f2 >= 0.6 and f3 <= 0.5:
        lost.append((cid, p, f2, f3, collections.Counter(v["v3"]), collections.Counter(v["v2"])))
print(f"\nPOINTS v2 finds (>=60% of runs) and v3 mostly misses (<=50%): {len(lost)}")
stage = collections.Counter()
for cid, p, f2, f3, c3, c2 in lost:
    print(f"{cid} | {p[:70]} | v2 {f2:.0%} v3 {f3:.0%} | v3: {dict(c3)}")
    for k, n in c3.items():
        if k != "found":
            stage[k] += n
print("\nv3 misses of those points by stage:", dict(stage))
allstage = {"v2": collections.Counter(), "v3": collections.Counter()}
for v in rows.values():
    for fam in ("v2", "v3"):
        allstage[fam].update(v[fam])
for fam in ("v2", "v3"):
    n = sum(allstage[fam].values())
    print(fam, "all points by stage (share):", {k: f"{c / n:.0%}" for k, c in allstage[fam].most_common()})

print("\nper-run means")
for fam, runs in (("v2", V2), ("v3", V3)):
    for run in runs:
        S = [run_stats(run, cid) for cid in CASES]
        m = lambda k: round(st.mean(s[k] for s in S), 1)
        o = collections.Counter()
        for s in S:
            o.update(s["out"])
        print(fam, run[-28:], "plan searches", m("plan_searches"), "first queries", m("first_queries"), "papers seen", m("papers_seen"),
              "items read", m("n_read"), "sections", m("n_sections"), "read tok", m("read_tokens"), "rounds", m("rounds"),
              "out tok/q by step", {k: v // 12 for k, v in o.most_common(4)})
json.dump([(c, p, f2, f3, dict(c3)) for c, p, f2, f3, c3, _ in lost], open(ROOT / "reports/eval/x_loss_points.json", "w"), indent=1)


# ---- is a missed point absent from the answer checklist?
def checklist_of(run, cid):
    d = ROOT / "reports/eval" / run / "calls" / cid
    fs = sorted(d.glob("*answer*")) if d.exists() else []
    if not fs:
        return None
    t = fs[-1].read_text(errors="ignore")
    if "Checklist - the parts" not in t:
        return None
    return t.split("Checklist - the parts", 1)[1].split("\nEvidence:", 1)[0]


tab = collections.Counter()
for run in V3:
    for cid in CASES:
        try:
            pts, _, _ = point_states(run, cid)
        except FileNotFoundError:
            continue
        cl = checklist_of(run, cid)
        if cl is None:
            continue
        for (p, s, h), ev in zip(pts, CASES[cid]["evidence"]):
            if s in ("found", "read, not written"):
                tab[(s, "in checklist" if has_quote(cl, ev["quote"]) or has_quote(cl, p) else "not in checklist")] += 1
print("\nv3 points with the evidence read: written or not, vs. in the answer checklist or not")
for k, n in sorted(tab.items()):
    print(" ", k, n)


# ---- of v3's "read, not written": is part of the point in the answer anyway (shorter wording / partial)?
def partial(answer, ev):
    pn = NUM.findall(ev["point"])
    a = set(NUM.findall(answer))
    if pn:
        return sum(n in a for n in pn) >= 0.5 * len(pn)
    words = [w for w in re.findall(r"[a-z0-9]+", ev["point"].lower()) if len(w) > 3]
    aw = set(re.findall(r"[a-z0-9]+", answer.lower()))
    return bool(words) and sum(w in aw for w in words) >= 0.6 * len(words)


cnt = collections.Counter()
for run in V3:
    for cid in CASES:
        pts, c, fin = point_states(run, cid)
        ans = fin.get("answer") or ""
        cl = checklist_of(run, cid) or ""
        for (p, s, h), ev in zip(pts, CASES[cid]["evidence"]):
            if s == "read, not written":
                cnt[("partly in answer" if partial(ans, ev) else "absent from answer",
                     "in checklist" if (has_quote(cl, ev["quote"]) or has_quote(cl, p)) else "not in checklist")] += 1
print("\nv3 'read, not written' split:", dict(cnt))
L2 = [len(((json.loads((ROOT / "reports/eval" / r / "cases" / f"{c}.json").read_text()).get("final") or {}).get("answer") or "")) for r in V2 for c in CASES]
L3 = [len(((json.loads((ROOT / "reports/eval" / r / "cases" / f"{c}.json").read_text()).get("final") or {}).get("answer") or "")) for r in V3 for c in CASES]
print("answer length chars: v2 median", st.median(L2), "v3 median", st.median(L3))
