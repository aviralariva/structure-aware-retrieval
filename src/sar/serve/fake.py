"""A fake corpus and graph with the v2 agent's node names and state shapes, for tests of the service (no model)."""
from __future__ import annotations

import time

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict


class _S(TypedDict, total=False):
    question: str
    budget: dict
    rounds: int
    hits: list
    ledger: list
    analysis: dict
    answer: str
    citations: list
    ledger_tokens: int
    trace: list
    plan: dict
    hints: dict
    quick: dict


class FakeCorpus:
    documents = {"p1": {"title": "Paper One <b>bold</b>"}, "p2": {"title": "Paper Two"}}


def fake_graph_and_corpus(delay: float = 0.2):
    from sar.agent import streaming

    def say(step, rnd, think, out):
        lv = streaming.Live(None)
        lv.write(f"\n\n===== 00:00:00 | case | {step}" + (f" round {rnd}" if rnd is not None else "") + " | m | prompt ~10 tok | cap 10 + 100 thinking =====\n")
        lv.write(think)
        lv.write("\n[answer]\n")
        for piece in [out[i:i + 3] for i in range(0, len(out), 3)]:
            lv.write(piece)                        # token by token, as a streamed answer arrives
        lv.write("\n----- done: finish stop -----\n")

    def plan(s):
        time.sleep(delay)
        return {"plan": {"searches": [{"keyphrases": ["alpha", "beta"]}], "why": "plan why"}, "hints": {"papers": ["p1"]},
                "rounds": 0, "trace": [{"node": "plan"}]}

    def search(s):
        time.sleep(delay)
        return {"hits": [{"doc_id": "p1"}, {"doc_id": "p2"}, {"doc_id": "p1"}],
                "trace": [{"node": "search", "queries": ["alpha beta"], "scopes": [[]]}]}

    from sar.agent import quick

    def analyse(s):
        if quick.requested():
            return {"trace": [{"node": "analyse", "skipped": quick.REASON}]}
        say("analyse", s["rounds"] + 1, "thinking about <hits>", '{"why": "x"}')
        time.sleep(delay)
        return {"rounds": s["rounds"] + 1, "analysis": {"why": "need section 2", "found": [{"asked": "a", "value": "1"}],
                                                       "missing": ["b"], "actions": [{"tool": "read", "ids": ["p1/s2"]}]},
                "trace": [{"node": "analyse"}]}

    def explore(s):
        if quick.requested():
            return {"trace": [{"node": "explore", "skipped": quick.REASON}]}
        time.sleep(delay)
        return {"ledger": [{"id": "E1", "ref": "p1/s2", "doc_id": "p1", "kind": "section", "tokens": 50,
                            "breadcrumb": "Paper One > 2 Method", "text": "The value is 1 </details> <script>x</script>",
                            "image_path": "images/t1.jpg"}],
                "trace": [{"node": "explore", "notes": ["read p1/s2 (50 tok) -> E1"]}]}

    def composer(s):
        say("answer", None, "", "The value is 1 [E1].")
        time.sleep(delay)
        out = {"answer": "The value is 1 [E1].", "citations": ["E1"], "ledger_tokens": 50, "trace": [{"node": "composer"}]}
        if quick.requested():
            out["quick"] = {"rounds": s.get("rounds", 0), "searches": 1, "added": 0, "evidence": 1}
        return out

    g = StateGraph(_S)
    for n, f in [("plan_step", plan), ("search", search), ("analyse", analyse), ("explore", explore), ("composer", composer)]:
        g.add_node(n, f)
    g.add_edge(START, "plan_step")
    g.add_edge("plan_step", "search")
    g.add_edge("search", "analyse")
    g.add_edge("analyse", "explore")
    g.add_conditional_edges("explore", lambda s: "composer" if s["rounds"] >= 2 or quick.requested() else "analyse",
                            {"analyse": "analyse", "composer": "composer"})
    g.add_edge("composer", END)
    return g.compile(), FakeCorpus()
