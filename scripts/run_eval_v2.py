"""Run the search-first agent v2 (sar.agent.searchfirst_v2) on eval cases; same output as scripts/run_eval.py.

Settings come from config/searchfirst_v2.yaml; override any with --set key=value (repeatable), e.g.
  --set mode=sections --set k=auto --set max_rounds=6

Original notes of run_eval.py:

Usage:
  python scripts/run_eval.py [--agent baseline|searchfirst] [--strip] [--cases F01,C01] [--budget 6000] [--out reports/eval/<ts>] [--timeout 600]

Writes <out>/cases/<id>.json (full trace + scores) and appends one line per case to <out>/results.jsonl as it
goes. Re-running with the same --out resumes: cases already in results.jsonl are skipped (use --retry-errors to
rerun the ones that errored). Budget per case: the case's own max_context if it sets one, else --budget.
Then build the report with: python scripts/eval_report.py <out>
"""

import argparse
import datetime as dt
import json
import pathlib
import sys
import os
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from sar.agent.graph import build_graph, openai_llm  # noqa: E402
from sar.agent.searchfirst import build_searchfirst_graph  # noqa: E402
from sar.agent.searchfirst_v2 import build_searchfirst_v2, load_v2  # noqa: E402
from sar.eval.recorder import run_recorded  # noqa: E402
from sar.eval.worstcase import load_stripped  # noqa: E402
from sar.eval.score import score_case, score_complex  # noqa: E402
from sar.retrieval import Corpus  # noqa: E402
from sar.retrieval.ops import Summarizer  # noqa: E402


def _cut_note(rec: dict) -> str:
    """' ANSWER CUT OFF ...' when the answer call hit its output cap (so a lost point is not read as left out)."""
    comp = [t for t in ((rec.get("final") or {}).get("trace") or []) if t.get("node") == "composer"]
    cut = (comp[-1].get("cut_off") or {}) if comp else {}
    if not cut:
        return ""
    return (f" ANSWER CUT OFF (kept {cut.get('chars_kept')} chars; continued={cut.get('continued')}, "
            f"+{cut.get('chars_added', 0)} chars, then finish={cut.get('finish_after')})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="all", help="comma-separated ids, or all")
    ap.add_argument("--cases-file", default="eval/cases.yaml", help="eval/cases_complex.yaml for the multi-section set")
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--window", type=int, default=12000)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--records", default="data/store/records")
    ap.add_argument("--out", default=f"reports/eval/{dt.datetime.now():%Y%m%d-%H%M}")
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--agent", choices=["baseline", "searchfirst", "v2"], default="v2")
    ap.add_argument("--set", action="append", default=[], help="v2 setting key=value")
    ap.add_argument("--config", default=None, help="agent config file (default config/searchfirst_v2.yaml; e.g. "
                                                    "config/searchfirst_v3.yaml)")
    ap.add_argument("--strip", action="store_true", help="worst case: no headings, breadcrumbs, section kinds or years")
    ap.add_argument("--backend", choices=["local", "openrouter"], default="local",
                    help="local: LLM_* from .env (LM Studio); openrouter: OPENROUTER_API_KEY, pinned provider")
    ap.add_argument("--model", default=None, help="model id for the backend (default: LLM_SERVED_NAME)")
    ap.add_argument("--provider", default="inferact-vllm/openrouter", help="openrouter: endpoint to pin (fallbacks off)")
    ap.add_argument("--max-usd", type=float, default=2.0, help="openrouter: hard spending limit of the run")
    ap.add_argument("--quick", action="store_true", help="answer from the first search, no rounds ('answer now')")
    ap.add_argument("--workers", type=int, default=1, help="questions run in parallel (one process each)")
    a = ap.parse_args()
    if a.quick:
        os.environ["SAR_QUICK"] = "1"                  # read by sar.agent.quick in every worker

    spec = yaml.safe_load(open(ROOT / a.cases_file))
    cases = spec["cases"]
    if a.cases != "all":
        want = a.cases.split(",")
        cases = [c for c in cases if c["id"] in want]
    out = pathlib.Path(a.out)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    res_path = out / "results.jsonl"
    done = {}
    if res_path.exists():
        for line in res_path.read_text().splitlines():
            r = json.loads(line)
            done[r["id"]] = r
    (out / "config.json").write_text(json.dumps({**vars(a), "started": dt.datetime.now().isoformat()}, indent=1))

    if a.workers > 1 and len(cases) > 1:
        return run_parallel(a, cases, out)
    if a.backend == "openrouter":
        from sar.agent import openrouter as orr
        key = orr.api_key()
        if not key:
            raise SystemExit("OPENROUTER_API_KEY is not set (environment or .env); nothing was sent")
        os.environ["SAR_BACKEND"] = "openrouter"
        os.environ["SAR_OR_PROVIDER"] = a.provider
        os.environ.setdefault("SAR_COST_FILE", str(out / "cost.jsonl"))
        os.environ["SAR_MAX_USD"] = str(a.max_usd)
        llm = openai_llm(base_url=orr.BASE_URL, model=a.model or "thinkingmachines/inkling-2-mini", api_key=key)
    else:
        llm = openai_llm(model=a.model)
    if a.config:                                       # every load_v2() in this process reads this file
        os.environ["SAR_V2_CONFIG"] = a.config
    for kv in a.set:                                   # the asset index is chosen before the corpus is built
        if kv.startswith("table_index="):
            os.environ["SAR_TABLE_INDEX"] = kv.split("=", 1)[1]
    if a.agent == "v2" and "SAR_TABLE_INDEX" not in os.environ:
        os.environ["SAR_TABLE_INDEX"] = str(load_v2()[0].get("table_index", "headers"))
    corpus = Corpus.load(a.records, try_embedder=True)
    print(f"corpus: {len(corpus.documents)} docs, dense={'yes' if corpus.embedder else 'no'}; "
          f"model={llm.model_name}; out={out}", flush=True)
    if a.strip:
        corpus = load_stripped(a.records, corpus.embedder)
    sets = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        sets[k] = int(v) if v.lstrip("-").isdigit() else float(v) if v.replace(".", "", 1).isdigit() else \
            {"true": True, "false": False}.get(v.lower(), v)
    if a.agent == "v2":
        settings = {**load_v2()[0], **sets}
        graph = build_searchfirst_v2(corpus, llm, summarizer=Summarizer(llm), settings=settings)
        (out / "config.json").write_text(json.dumps({**vars(a), "v2_settings": settings,
                                                     "started": dt.datetime.now().isoformat()}, indent=1))
    else:
        build = build_searchfirst_graph if a.agent == "searchfirst" else build_graph
        graph = build(corpus, llm, summarizer=Summarizer(llm), max_rounds=a.rounds)
    print(f"agent={a.agent} stripped={a.strip} settings={sets}", flush=True)

    for i, case in enumerate(cases, 1):
        prev = done.get(case["id"])
        if prev and not (a.retry_errors and prev.get("error")):
            print(f"[{i}/{len(cases)}] {case['id']} skip (done)", flush=True)
            continue
        budget = int(case.get("max_context") or a.budget)
        print(f"[{i}/{len(cases)}] {case['id']} ({case['type']}, budget {budget}): {case['question']}", flush=True)
        os.environ["SAR_CASE"] = case["id"]                  # labels this question's calls in the live log
        os.environ["SAR_CALLS_DIR"] = str(pathlib.Path(a.out) / "calls" / case["id"])   # one file per call, nothing cut
        t = time.time()
        try:
            rec = run_recorded(graph, case["question"], context_tokens=budget, summary_window=a.window,
                               timeout_s=a.timeout)
        except Exception as e:  # noqa: BLE001
            rec = {"question": case["question"], "budget": budget, "steps": [], "final": {}, "llm_calls": [],
                   "seconds": round(time.time() - t, 2), "error": f"{type(e).__name__}: {e}\n{traceback.format_exc()}"}
        try:
            sc = score_complex(case, rec) if case.get("type") == "complex" else score_case(case, rec)
        except Exception as e:  # noqa: BLE001
            sc = {"id": case["id"], "type": case["type"], "score_error": f"{type(e).__name__}: {e}"}
        (out / "cases" / f"{case['id']}.json").write_text(
            json.dumps({"case": case, "scores": sc, **rec}, indent=1, ensure_ascii=False, default=str))
        with open(res_path, "a") as f:
            f.write(json.dumps(sc, ensure_ascii=False, default=str) + "\n")
        manual = [f"{case['id']}.{i + 1}" for i, it in enumerate(sc.get("must_include") or []) if it.get("manual_check")]
        if manual:
            print(f"    CHECK BY HAND: {', '.join(manual)} (keyword match cannot judge these points)")
        print(f"    -> {sc.get('verdict')} must_include={sc.get('must_include_rate')} "
              f"recall={sc.get('paper_recall_cited')} "
              + (f"points={sc.get('point_recall')} gold_secs={sc.get('gold_section_recall_evidence')} "
                 f"complete={sc.get('complete')} " if case.get("type") == "complex" else "")
              + f"rounds={sc.get('rounds')} tools={sc.get('tool_calls')} "
              f"{rec.get('seconds')}s" + (f" ERROR {sc.get('error')}" if sc.get("error") else "") + _cut_note(rec), flush=True)
    if a.backend == "openrouter":
        from sar.agent import openrouter as orr
        print(f"spent {orr.spent():.4f} USD of {orr.limit():.2f}", flush=True)
    print("done", flush=True)


def run_parallel(a, cases, out):
    """One child process per question, at most a.workers at a time; each with its own live logs. The children
    share the run's cost ledger, so the spending limit holds for the whole run."""
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor
    (out / "live").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    base = [sys.executable, str(pathlib.Path(__file__).resolve())]
    skip = {"--workers", "--cases"}
    argv, it = [], iter(sys.argv[1:])
    for x in it:
        k = x.split("=", 1)[0]
        if k in skip:
            if "=" not in x:
                next(it, None)
            continue
        argv.append(x)

    def one(case):
        env = {**os.environ, "SAR_LIVE_LOG": str(out / "live" / f"{case['id']}.log"),
               "SAR_LIVE_FULL_LOG": str(out / "live" / f"{case['id']}_full.log"),
               "SAR_COST_FILE": str(out / "cost.jsonl")}
        with open(out / "logs" / f"{case['id']}.log", "a") as log:
            r = subprocess.run(base + argv + ["--cases", case["id"], "--workers", "1", "--out", str(out)],
                               env=env, stdout=log, stderr=subprocess.STDOUT)
        tail = (out / "logs" / f"{case['id']}.log").read_text().strip().splitlines()[-3:]
        print(f"{case['id']} exit {r.returncode}: " + " | ".join(tail), flush=True)
        return r.returncode

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        codes = list(ex.map(one, cases))
    print(f"parallel run done: {sum(c == 0 for c in codes)}/{len(codes)} exited cleanly", flush=True)


if __name__ == "__main__":
    main()
