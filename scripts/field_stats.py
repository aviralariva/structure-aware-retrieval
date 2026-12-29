"""Per-field statistics over the built records, and where the variance comes from.

Usage: python scripts/field_stats.py [--records data/store/records] [--out reports/field_stats]
Writes <out>.md (readable report) and <out>.json (all numbers).

For every record type and field:
  fill      share of records where the field is non-empty
  distinct  number of distinct values
  numeric   mean, std, coefficient of variation (CV = std/mean), min, p50, p90, max
  list      the same statistics over list length
  text      the same statistics over string length (characters)
  category  top values and normalised entropy (0 = constant, 1 = uniform)
Variance sources (numeric fields of chunks, sections, assets): eta squared, the
share of a field's variance explained by grouping on paper (doc_id) and on a
structural label (section_kind / kind / region). The rest is within-group.
Paper-level variation: how much each field's fill rate differs between papers.
"""

import argparse
import json
import math
import pathlib
import statistics as st
from collections import Counter, defaultdict

SKIP = {"raw", "text", "breadcrumb_text", "content_html", "context", "code", "latex", "text_sha1", "summary"}
GROUPS = {"chunks": ["doc_id", "section_kind", "region", "depth"],
          "sections": ["doc_id", "kind", "region", "depth"],
          "assets": ["doc_id", "kind"],
          "references": ["doc_id"],
          "blocks": ["doc_id", "type", "role"]}


def load(p):
    return [json.loads(l) for l in open(p)]


def empty(v):
    return v is None or v == "" or v == [] or v == {} or v is False


def q(xs, f):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * f
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def num_summary(xs):
    xs = [float(x) for x in xs]
    if not xs:
        return {}
    m = st.fmean(xs)
    sd = st.pstdev(xs) if len(xs) > 1 else 0.0
    return {"n": len(xs), "mean": round(m, 3), "std": round(sd, 3), "cv": round(sd / m, 3) if m else None,
            "min": min(xs), "p50": round(q(xs, .5), 3), "p90": round(q(xs, .9), 3), "max": max(xs)}


def entropy(counter):
    n = sum(counter.values())
    if n == 0 or len(counter) < 2:
        return 0.0
    h = -sum(c / n * math.log(c / n) for c in counter.values())
    return round(h / math.log(len(counter)), 3)


def eta2(values, groups):
    pairs = [(g, float(v)) for v, g in zip(values, groups) if v is not None]
    if len(pairs) < 3:
        return None
    allv = [v for _, v in pairs]
    m = st.fmean(allv)
    sst = sum((v - m) ** 2 for v in allv)
    if sst == 0:
        return None
    by = defaultdict(list)
    for g, v in pairs:
        by[str(g)].append(v)
    ssb = sum(len(vs) * (st.fmean(vs) - m) ** 2 for vs in by.values())
    return round(ssb / sst, 3)


def field_kind(vals):
    v = next((x for x in vals if x is not None), None)
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "numeric"
    if isinstance(v, list):
        return "list"
    if isinstance(v, dict):
        return "dict"
    return "text"


def profile(name, recs):
    fields = sorted({k for r in recs for k in r})
    out = {}
    for f in fields:
        vals = [r.get(f) for r in recs]
        kind = field_kind(vals)
        fill = sum(0 if empty(v) else 1 for v in vals) / len(vals)
        d = {"kind": kind, "fill": round(fill, 3)}
        if kind == "dict":
            d["distinct"] = len({json.dumps(v, sort_keys=True) for v in vals})
        elif kind == "list":
            d["distinct"] = len({json.dumps(v) for v in vals})
            d["length"] = num_summary([len(v or []) for v in vals])
            items = Counter(json.dumps(x) if isinstance(x, (dict, list)) else x for v in vals for x in (v or []))
            d["distinct_items"] = len(items)
            if items and f not in {"block_keys", "regions", "ancestor_section_ids", "ancestor_ids", "children"}:
                d["top_items"] = items.most_common(5)
        else:
            c = Counter(json.dumps(v) if isinstance(v, (list, dict)) else v for v in vals)
            d["distinct"] = len(c)
            if kind == "numeric":
                d["stats"] = num_summary([v for v in vals if v is not None])
            elif kind == "bool":
                d["true_rate"] = round(sum(1 for v in vals if v) / len(vals), 3)
            else:
                d["length"] = num_summary([len(v) for v in vals if isinstance(v, str)])
                if d["distinct"] <= 40 and f not in SKIP:
                    d["top"] = c.most_common(8)
                    d["entropy"] = entropy(c)
        out[f] = d
    return out


def variance_sources(name, recs):
    res = {}
    groups = GROUPS.get(name, [])
    for f, kind in [(f, field_kind([r.get(f) for r in recs])) for f in sorted({k for r in recs for k in r})]:
        if f in groups or f in {"order", "index", "page_idx", "part"}:
            continue
        if kind == "numeric":
            vals = [r.get(f) for r in recs]
        elif kind == "list":
            vals = [len(r.get(f) or []) for r in recs]
            f = f + " (len)"
        elif kind == "bool":
            vals = [1.0 if r.get(f.split(" ")[0]) else 0.0 for r in recs]
        else:
            continue
        row = {g: eta2(vals, [r.get(g) for r in recs]) for g in groups}
        allv = [float(v) for v in vals if v is not None]
        row["cv"] = round(st.pstdev(allv) / st.fmean(allv), 3) if allv and st.fmean(allv) else None
        if any(v for k, v in row.items() if k != "cv"):
            res[f] = row
    return res


def paper_fill_variation(name, recs):
    by = defaultdict(list)
    for r in recs:
        by[r.get("doc_id")].append(r)
    fields = sorted({k for r in recs for k in r} - {"doc_id"})
    res = {}
    for f in fields:
        rates = [sum(0 if empty(r.get(f)) else 1 for r in rs) / len(rs) for rs in by.values()]
        if len(rates) > 1:
            res[f] = {"min": round(min(rates), 3), "max": round(max(rates), 3), "std": round(st.pstdev(rates), 3)}
    return res


def fmt(x):
    return "" if x is None else (f"{x:.3g}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="data/store/records")
    ap.add_argument("--out", default="reports/field_stats")
    a = ap.parse_args()
    rec_dir = pathlib.Path(a.records)
    report = {}
    md = ["# Field statistics of the built records", "",
          "Generated by `scripts/field_stats.py` from `data/store/records/` (25 papers, MinerU 4.4.0).",
          "Token counts are an approximation (word/punctuation count x 1.1) until the real tokenizer is wired in.", ""]
    names = ["documents", "sections", "chunks", "assets", "references", "blocks"]
    counts = {n: sum(1 for _ in open(rec_dir / f"{n}.jsonl")) for n in names}
    md += ["## Record counts", "", "| record | count |", "|---|---:|"] + [f"| {n} | {c} |" for n, c in counts.items()] + [""]
    for n in names:
        recs = load(rec_dir / f"{n}.jsonl")
        if n == "blocks":
            for r in recs:
                r.pop("raw", None)
        prof = profile(n, recs)
        var = variance_sources(n, recs) if n in GROUPS else {}
        pfv = paper_fill_variation(n, recs) if n != "documents" else {}
        report[n] = {"count": len(recs), "fields": prof, "variance_sources": var, "paper_fill_variation": pfv}
        md += [f"## {n} ({len(recs)})", "", "| field | kind | fill | distinct | mean | std | CV | p50 | p90 | max | notes |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for f, d in prof.items():
            s = d.get("stats") or d.get("length") or {}
            note = ""
            if "top" in d:
                note = "top: " + ", ".join(f"{k} ({v})" for k, v in d["top"][:4]) + f"; H={d['entropy']}"
            elif "top_items" in d:
                note = "top items: " + ", ".join(f"{str(k)[:30]} ({v})" for k, v in d["top_items"][:3])
            elif "true_rate" in d:
                note = f"true {d['true_rate']}"
            if d["kind"] in {"list", "text"} and s:
                note = ("len " if d["kind"] == "list" else "chars ") + note
            md.append(f"| {f} | {d['kind']} | {d['fill']} | {d.get('distinct', '')} | {fmt(s.get('mean'))} | {fmt(s.get('std'))} | "
                      f"{fmt(s.get('cv'))} | {fmt(s.get('p50'))} | {fmt(s.get('p90'))} | {fmt(s.get('max'))} | {note.replace('|', '/')} |")
        md.append("")
        if var:
            gs = GROUPS[n]
            md += [f"**Where the variance comes from** (eta²: share of variance explained by each grouping; 1 = fully explained)", "",
                   "| field | CV | " + " | ".join(gs) + " |", "|---|---:|" + "---:|" * len(gs)]
            for f, row in sorted(var.items(), key=lambda kv: -(kv[1].get("cv") or 0)):
                md.append(f"| {f} | {fmt(row.get('cv'))} | " + " | ".join(fmt(row.get(g)) for g in gs) + " |")
            md.append("")
        if pfv:
            top = sorted(pfv.items(), key=lambda kv: -kv[1]["std"])[:10]
            md += ["**Fields whose fill rate varies most between papers**", "", "| field | min | max | std |", "|---|---:|---:|---:|"]
            md += [f"| {f} | {v['min']} | {v['max']} | {v['std']} |" for f, v in top if v["std"] > 0]
            md.append("")
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=1, default=str))
    out.with_suffix(".md").write_text("\n".join(md))
    print(f"wrote {out.with_suffix('.md')} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
