"""Run the research graph on eval cases, recording every step, and score each run.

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
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from sar.agent.graph import build_graph, openai_llm  # noqa: E402
from sar.agent.searchfirst import build_searchfirst_graph  # noqa: E402
from sar.eval.recorder import run_recorded  # noqa: E402
from sar.eval.worstcase import load_stripped  # noqa: E402
from sar.eval.score import score_case, score_complex  # noqa: E402
from sar.retrieval import Corpus  # noqa: E402
from sar.retrieval.ops import Summarizer  # noqa: E402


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
    ap.add_argument("--agent", choices=["baseline", "searchfirst"], default="baseline")
    ap.add_argument("--strip", action="store_true", help="worst case: no headings, breadcrumbs, section kinds or years")
    a = ap.parse_args()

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

    llm = openai_llm()
    corpus = Corpus.load(a.records, try_embedder=True)
    print(f"corpus: {len(corpus.documents)} docs, dense={'yes' if corpus.embedder else 'no'}; "
          f"model={llm.model_name}; out={out}", flush=True)
    if a.strip:
        corpus = load_stripped(a.records, corpus.embedder)
    build = build_searchfirst_graph if a.agent == "searchfirst" else build_graph
    print(f"agent={a.agent} stripped={a.strip}", flush=True)
    graph = build(corpus, llm, summarizer=Summarizer(llm), max_rounds=a.rounds)

    for i, case in enumerate(cases, 1):
        prev = done.get(case["id"])
        if prev and not (a.retry_errors and prev.get("error")):
            print(f"[{i}/{len(cases)}] {case['id']} skip (done)", flush=True)
            continue
        budget = int(case.get("max_context") or a.budget)
        print(f"[{i}/{len(cases)}] {case['id']} ({case['type']}, budget {budget}): {case['question']}", flush=True)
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
        print(f"    -> {sc.get('verdict')} must_include={sc.get('must_include_rate')} "
              f"recall={sc.get('paper_recall_cited')} "
              + (f"points={sc.get('point_recall')} gold_secs={sc.get('gold_section_recall_evidence')} "
                 f"complete={sc.get('complete')} " if case.get("type") == "complex" else "")
              + f"rounds={sc.get('rounds')} tools={sc.get('tool_calls')} "
              f"{rec.get('seconds')}s" + (f" ERROR {sc.get('error')}" if sc.get("error") else ""), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
