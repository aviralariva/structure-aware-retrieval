"""Ask the research graph a question against the configured LLM server.

Usage:
  python scripts/ask.py "Compare how DPR and ColBERT represent documents" [--budget 6000] [--trace]
Needs an OpenAI-compatible server with tool calling (vLLM serving Qwen3-VL with --enable-auto-tool-choice,
or LM Studio on the Mac); see .env.example / mac.env.example.
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from sar.agent.graph import build_graph, openai_llm, research  # noqa: E402
from sar.retrieval import Corpus  # noqa: E402
from sar.retrieval.ops import Summarizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--records", default="data/store/records")
    ap.add_argument("--budget", type=int, default=6000)
    ap.add_argument("--window", type=int, default=12000)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--trace", action="store_true")
    a = ap.parse_args()
    llm = openai_llm()
    corpus = Corpus.load(a.records, try_embedder=True)
    graph = build_graph(corpus, llm, summarizer=Summarizer(llm), max_rounds=a.rounds)
    out = research(graph, a.question, context_tokens=a.budget, summary_window=a.window)
    print(out["answer"])
    print("\nSources:")
    for e in out["ledger"]:
        if e["id"] in out["citations"]:
            print(f"  [{e['id']}] {e['breadcrumb']}")
    if a.trace:
        print("\nTrace:")
        for t in out["trace"]:
            print("  " + json.dumps(t, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
