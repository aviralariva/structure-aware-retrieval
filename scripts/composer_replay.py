"""Replay only the answer-writing step on evidence saved by earlier runs.

For each saved run and question: rebuild the evidence the composer had (every item added, in order), run the v2
composer on it N times in one or more composer modes, and score each answer with the same scorer as the full runs.
This separates answer-writing from retrieval: the same evidence goes in, so any spread is the composer's.

  python scripts/composer_replay.py --runs reports/eval/20261223-fixes-12k reports/eval/20261223-v2-A-log \
      --modes single extract --reps 3 --out reports/eval/20261223-composer-replay
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics as st
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sar.agent.graph import openai_llm  # noqa: E402
from sar.agent.searchfirst_v2 import build_searchfirst_v2, load_v2  # noqa: E402
from sar.eval.score import score_complex  # noqa: E402
from sar.retrieval.index import Corpus  # noqa: E402

EVIDENCE_NODES = ("ledger", "scope", "verify", "explore")


def saved_state(rec: dict) -> dict:
    led = [e for s in rec["steps"] if s["node"] in EVIDENCE_NODES for e in (s["data"].get("added") or [])]
    missing = next((s["data"].get("missing_papers") for s in rec["steps"] if s["data"].get("missing_papers")), []) or []
    return {"question": rec["question"], "ledger": led, "missing_papers": missing, "notebook": [],
            "ledger_tokens": sum(e.get("tokens", 0) for e in led)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--modes", nargs="+", default=["single"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--cases-file", default="eval/cases_complex.yaml")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cases = {c["id"]: c for c in yaml.safe_load((ROOT / a.cases_file).read_text())["cases"]}
    want = a.cases or sorted(cases)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.jsonl"
    done = set()
    if res_path.exists():
        for line in res_path.read_text().splitlines():
            r = json.loads(line)
            if not r.get("error"):
                done.add((r["run"], r["id"], r["mode"], r["rep"]))

    llm = openai_llm()
    corpus = Corpus.load(ROOT / "data/store/records", try_embedder=False)
    # one worker per request: the per-paper fact calls run one at a time inside a job, so at most `workers`
    # requests are open at once (the server has 4 slots; queued requests would count against the timeout)
    nodes = {m: build_searchfirst_v2(corpus, llm, settings={**load_v2()[0], "composer_mode": m, "parallel": 1})
             .nodes["composer"].bound for m in a.modes}
    jobs = []
    for run in a.runs:
        for cid in want:
            p = pathlib.Path(run) / "cases" / f"{cid}.json"
            if not p.exists():
                continue
            rec = json.loads(p.read_text())
            if rec.get("error") or not rec.get("steps"):
                continue
            for m in a.modes:
                for r in range(a.reps):
                    if (pathlib.Path(run).name, cid, m, r) not in done:
                        jobs.append((pathlib.Path(run).name, cid, rec, m, r))
    print(f"{len(jobs)} jobs ({len(done)} done before)", flush=True)
    lock = threading.Lock()

    def one(job):
        run, cid, rec, m, r = job
        t = time.time()
        row = {"run": run, "id": cid, "mode": m, "rep": r}
        try:
            res = nodes[m].invoke(saved_state(rec))
            tr = res["trace"][-1]
            sc = score_complex(cases[cid], {**rec, "final": {"answer": res["answer"], "citations": res["citations"]}})
            row.update(found=sum(p["found"] for p in sc["points"]), supported=sc.get("points_supported"),
                       total=len(sc["points"]), complete=sc.get("complete"), seconds=round(time.time() - t, 1),
                       facts=tr.get("facts"), image_stage=tr.get("image_stage"), answer=res["answer"],
                       found_points=[p["point"] for p in sc["points"] if p["found"]])
        except Exception as e:  # noqa: BLE001
            row.update(error=f"{type(e).__name__}: {str(e)[:300]}", seconds=round(time.time() - t, 1))
        with lock:
            with res_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{run} {cid} {m} rep{r}: " + (f"{row.get('found')}/{row.get('total')} {row['seconds']}s"
                                                 if "error" not in row else row["error"]), flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(one, jobs))

    rows = [json.loads(x) for x in res_path.read_text().splitlines()]
    rows = [x for x in rows if not x.get("error")]
    lines = ["# Composer replay", "", "Points found per question: mean (min-max) over repeats, same saved evidence.", ""]
    keys = sorted({(x["run"], x["mode"]) for x in rows})
    lines.append("| case | " + " | ".join(f"{r} / {m}" for r, m in keys) + " |")
    lines.append("|---" * (len(keys) + 1) + "|")
    tot = {k: [] for k in keys}
    for cid in want:
        cells = []
        for k in keys:
            v = [x["found"] for x in rows if (x["run"], x["mode"]) == k and x["id"] == cid]
            n = next((x["total"] for x in rows if x["id"] == cid), "?")
            cells.append(f"{st.mean(v):.1f} ({min(v)}-{max(v)}) of {n}" if v else "-")
            if v:
                tot[k].append(st.mean(v))
        lines.append(f"| {cid} | " + " | ".join(cells) + " |")
    lines.append("| **sum of means** | " + " | ".join(f"**{sum(tot[k]):.1f}**" for k in keys) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
