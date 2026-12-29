"""End-to-end test of the LangGraph research workflow with a scripted model.

The scripted model replays the decisions an LLM would make (plan, tool calls, critique, answer), so the
test checks the graph mechanics without a GPU: routing, the evidence ledger and stubs, the budget refusal
(C3), the critic loop, image attachment and the citation check (C1).
"""
import pathlib
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

REC = pathlib.Path(__file__).resolve().parents[1] / "data/store/records"


class Scripted(BaseChatModel):
    script: list[Any]
    seen: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        self.seen.append(messages)
        step = self.script.pop(0)
        assert isinstance(step, AIMessage), f"expected a chat turn, script has {step!r}"
        return ChatResult(generations=[ChatGeneration(message=step)])

    def bind_tools(self, tools, **kw):
        return self

    def with_structured_output(self, schema, **kw):
        def run(messages):
            self.seen.append(messages)
            step = self.script.pop(0)
            assert isinstance(step, dict), f"expected structured output for {schema.__name__}, got {step!r}"
            return schema(**step)
        return RunnableLambda(run)


def call(name, **args):
    return {"name": name, "args": args, "id": f"call_{name}_{abs(hash(str(args))) % 10**6}", "type": "tool_call"}


@pytest.fixture(scope="module")
def corpus():
    if not (REC / "chunks.jsonl").exists():
        pytest.skip("records not built")
    from sar.retrieval import Corpus
    return Corpus.load(REC)


def test_research_graph_end_to_end(corpus):
    from sar.agent.graph import build_graph, research
    script = [
        # planner
        {"strategy": "visual", "sub_questions": ["How many heads does the base Transformer use?",
                                                  "What does the architecture figure show?"],
         "target_papers": ["Transformer"], "needs_image": True},
        # researcher round 1: resolve the paper, search, look for the figure (parallel calls)
        AIMessage("", tool_calls=[call("list_papers", query="Transformer"),
                                  call("search_chunks", query="parallel attention layers heads h = 8", doc_ids=["1706.03762"]),
                                  call("search_assets", query="Transformer model architecture", doc_ids=["1706.03762"])]),
        # round 1b: read evidence, and try a section that is too big (must be refused by C3)
        AIMessage("", tool_calls=[call("get_chunks", chunk_ids=["1706.03762#s3.2.2#1"]),
                                  call("get_figure", asset_id="1706.03762:fig1"),
                                  call("get_section", doc_id="2307.09288", section_id="s3")]),
        AIMessage("I have the heads and the figure."),
        # critic: not sufficient yet (wants d_model), drop nothing
        {"covered": {"How many heads does the base Transformer use?": ["E1"]},
         "missing": ["model dimension"], "drop": [], "sufficient": False,
         "next_step": "fetch the multi-head attention passage that states d_model"},
        # researcher round 2
        AIMessage("", tool_calls=[call("get_chunks", chunk_ids=["1706.03762#s3.2.2#0"])]),
        AIMessage("Done."),
        # critic: sufficient
        {"covered": {"How many heads does the base Transformer use?": ["E1", "E3"],
                     "What does the architecture figure show?": ["E2"]}, "missing": [], "drop": [], "sufficient": True},
        # composer (cites a non-existent E9 that must be removed)
        AIMessage("The base model uses h = 8 heads [E1] with d_model = 512 [E3]. Figure 1 shows the encoder and "
                  "decoder stacks [E2] [E9]."),
    ]
    llm = Scripted(script=script)
    graph = build_graph(corpus, llm, max_rounds=3, preload=False, verify=False)   # mechanics only
    out = research(graph, "How many heads does the Transformer use, and what does its architecture figure show?",
                   context_tokens=3000)

    assert not llm.script, "every scripted step was consumed"
    ids = [e["id"] for e in out["ledger"]]
    assert ids == ["E1", "E2", "E3"]
    assert out["ledger"][1]["image_path"] == "images/page_2_image_0.jpg"
    assert "[E9]" not in out["answer"] and out["citations"] == ["E1", "E2", "E3"]
    assert out["ledger_tokens"] <= 3000
    # the oversized section was refused, and tool output in the conversation was replaced by stubs
    refused = [m for m in out["messages"] if getattr(m, "name", "") == "get_section"]
    assert refused and "REFUSED (C3)" in refused[0].content
    stubs = [m.content for m in out["messages"] if getattr(m, "name", "") == "get_chunks"]
    assert all("Stored as evidence" in s for s in stubs)
    nodes = [t["node"] for t in out["trace"]]
    assert nodes[0] == "planner" and nodes[-1] == "composer" and nodes.count("critic") == 2
    # commandments reached the model
    assert any("C3 Map before you read" in str(m) for m in llm.seen[0])


def test_parallel_sections_respect_budget(corpus):
    """Parallel get_section calls each see the same remaining budget; the ledger must still cap the total (C9)
    and tell the researcher what was not stored. Evidence carries the paper's aliases for the critic."""
    from sar.agent.graph import _ledger_view, build_graph, research
    script = [
        {"strategy": "compare", "sub_questions": ["DPR?", "ColBERT?", "Contriever?"], "needs_image": False},
        AIMessage("", tool_calls=[call("get_section", doc_id="2004.04906", section_id="s3"),
                                  call("get_section", doc_id="2004.12832", section_id="s3"),
                                  call("get_section", doc_id="2112.09118", section_id="s3")]),
        AIMessage("Enough."),
        {"covered": {}, "missing": [], "drop": [], "sufficient": True},
        AIMessage("Answer [E1]."),
    ]
    llm = Scripted(script=script)
    out = research(build_graph(corpus, llm, max_rounds=1), "Compare DPR, ColBERT and Contriever.",
                   context_tokens=6000)
    assert out["ledger_tokens"] <= 6000
    stubs = [m.content for m in out["messages"] if getattr(m, "name", "") == "get_section"]
    assert len(stubs) == 3 and any("NOT stored (C9" in s for s in stubs)
    contriever = next((e for e in out["ledger"] if e["doc_id"] == "2112.09118"), None)
    if contriever:
        assert "contriever" in _ledger_view([contriever]).lower()


def _plan(strategy="lookup", targets=(), needs_image=False, subs=("q?",)):
    return {"strategy": strategy, "sub_questions": list(subs), "target_papers": list(targets), "needs_image": needs_image}


def _ok():
    return {"covered": {}, "missing": [], "drop": [], "sufficient": True}


def test_scope_preloads_abstract_verify_adds_specifics_and_strips_citations(corpus):
    from sar.agent.graph import build_graph, research
    script = [_plan(targets=["ViT"]), AIMessage("Nothing more to fetch."), _ok(),
              AIMessage("ViT uses 16x16 patches [E1] and learnable 1D position embeddings [E2].\n\n[E1]\n[E2] [E3]")]
    llm = Scripted(script=script)
    out = research(build_graph(corpus, llm, max_rounds=2), "What patch size and what kind of position embeddings "
                   "does ViT use?", context_tokens=6000)
    led = out["ledger"]
    assert led[0]["ref"] == "2010.11929/s_abstract"                     # preloaded by the scope node
    assert any(e["kind"] == "chunk" and e["doc_id"] == "2010.11929" for e in led[1:])   # verify pass
    scope_msg = next(m.content for m in out["messages"] if "[scope]" in str(m.content))
    assert "2010.11929" in scope_msg and "s_abstract" in scope_msg      # outline given to the researcher
    assert out["answer"].endswith("embeddings [E2].")                   # trailing bare citations stripped
    assert [t["node"] for t in out["trace"]][:2] == ["planner", "scope"]


def test_missing_paper_is_an_answer(corpus):
    from sar.agent.graph import build_graph, research
    script = [_plan(targets=["Mamba"]), AIMessage("The paper is not in the collection."),
              {"covered": {}, "missing": ["the Mamba paper"], "drop": [], "sufficient": False, "next_step": "search"},
              AIMessage("The Mamba paper is not in the collection.")]
    llm = Scripted(script=script)
    out = research(build_graph(corpus, llm, max_rounds=3), "What learning-rate schedule does the Mamba paper use?")
    assert not llm.script
    assert out["critique"]["sufficient"] is True and out["rounds"] == 1   # no loop to the round limit
    assert out["ledger"] == []
    assert "Not in the collection: Mamba" in str(llm.seen[-1][-1].content)


def test_verify_fetches_figure_when_asked(corpus):
    from sar.agent.graph import build_graph, research
    script = [_plan(strategy="visual", targets=["RAPTOR"], needs_image=True), AIMessage("Done."), _ok(),
              AIMessage("Figure shows the tree [E2].")]
    llm = Scripted(script=script)
    out = research(build_graph(corpus, llm), "Show me the figure that illustrates RAPTOR's tree construction "
                   "and explain it.")
    assets = [e for e in out["ledger"] if e["kind"] == "asset"]
    assert assets and assets[0]["doc_id"] == "2401.18059" and assets[0]["image_path"]
    assert any(t["node"] == "verify" and t["added"] for t in out["trace"])


def test_summary_is_capped(corpus):
    from sar.agent.tools import SUMMARY_OUT_CAP, make_tools
    from sar.retrieval.ops import Summarizer

    class Rec(Summarizer):
        sizes: list = []

        def __call__(self, text, focus, por, max_tokens):
            self.sizes.append(max_tokens)
            return "summary " * 20

    rec = Rec()
    tools = {t.name: t for t in make_tools(corpus, rec)}
    st = {"budget": {"context_tokens": 12000, "summary_window": 12000}, "ledger_tokens": 0, "question": "q"}
    r = tools["summarize"].invoke({"type": "tool_call", "id": "x", "name": "summarize",
                                   "args": {"doc_id": "2005.14165", "section_id": "s3", "direction": "top_down",
                                            "state": st}})
    assert rec.sizes and max(rec.sizes) <= 2 * SUMMARY_OUT_CAP and rec.sizes[-1] <= SUMMARY_OUT_CAP
    assert r.artifact and r.artifact[0]["kind"] == "summary"


def test_langchain_summarizer_sends_max_tokens():
    from sar.retrieval.ops import Summarizer
    seen = {}

    class Fake:
        def bind(self, **kw):
            seen.update(kw)
            return self

        def invoke(self, msgs):
            return AIMessage("short")

    assert Summarizer(Fake())("text", "focus", "", 600) == "short"
    assert seen["max_tokens"] == 950


def test_strip_trailing_citations():
    from sar.agent.graph import strip_trailing_citations as s
    assert s("Claim [E1].\n\n[E1]\n[E3]") == "Claim [E1]."
    assert s("Claim [E1].\n\nSources: [E1], [E2]") == "Claim [E1]."
    assert s("Claim [E1] and more [E2].") == "Claim [E1] and more [E2]."
