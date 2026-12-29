"""Search-first v3 (config/searchfirst_v3.yaml): the seven switches on top of v2, with a scripted model."""
import pytest
from langchain_core.messages import AIMessage

from sar.agent.graph_tools import GraphTools
from sar.agent.nodestore import TreeStore
from sar.retrieval.index import Corpus
from tests.test_agent import REC, Scripted

V3 = "config/searchfirst_v3.yaml"


@pytest.fixture(scope="module")
def corpus():
    if not (REC / "chunks.jsonl").exists():
        pytest.skip("records not built")
    c = Corpus.load(REC)
    if "2307.10422" not in c.documents:
        pytest.skip("needs the 100-paper library")
    return c


def _v3(**over):
    from sar.agent.searchfirst_v2 import load_v2
    s, r = load_v2(V3)
    # the reading rules that add their own rounds are off, so the script below stays short
    return {**s, "read_abstracts": False, "read_before_search": False, "snippets_are_leads": False,
            "answer_continue": False, "k": 10, "max_rounds": 4, **over}, r


def _plan():
    return {"why": "find PreDiff's baseline details", "searches": [{"subject": "PreDiff", "keyphrases": ["ConvLSTM baseline"]}],
            "papers": [], "heading": "", "kinds": [], "year_min": None, "year_max": None, "strict": False}


def test_v3_config_builds_on_v2():
    from sar.agent.searchfirst_v2 import load_v2
    s2, r2 = load_v2("config/searchfirst_v2.yaml")
    s3, r3 = load_v2(V3)
    assert "stop_on_done" not in s2 and s3["stop_on_done"] is True
    assert s3["max_rounds"] == s2["max_rounds"] and s3["model_tools"] == ["read", "search", "done"]
    assert '"tool": "outline"' not in r3["analyse_actions"] and '"tool": "outline"' in r2["analyse_actions"]


def test_v3_read_brings_outline_and_cited_library_papers_and_done_ends_the_run(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    s, r = _v3()
    llm = Scripted(script=[
        _plan(),
        {"why": "the appendix lists baseline settings", "missing": ["2307.10422 ConvLSTM reference"],
         "actions": [{"tool": "read", "ids": ["2307.10422/sB.2"]}]},
        {"why": "enough", "found": [{"asked": "baseline", "value": "ConvLSTM, reverse enc-dec [E1]"}],
         "actions": [{"tool": "done"}], "done": True},
        AIMessage("ConvLSTM uses the reversed encoder-decoder [E1].")])
    g = build_searchfirst_v2(corpus, llm, settings=s, roles=r)
    out = research(g, "Which encoder-decoder arrangement does PreDiff use for its ConvLSTM baseline?", context_tokens=8000)
    second = llm.seen[2][1].content
    assert "Outline of" in second and "2307.10422:tab" in second           # outline and table ids came with the read
    assert "1706.03458" in second and "cites" in second                    # [48] resolved to the library paper
    assert '"tool": "outline"' not in llm.seen[1][0].content and "- neighbors:" not in llm.seen[1][0].content
    assert out["answer"].startswith("ConvLSTM") and not llm.script            # no recheck round after done
    assert "Checklist" in llm.seen[-1][1].content[0]["text"] if isinstance(llm.seen[-1][1].content, list) \
        else "Checklist" in llm.seen[-1][1].content


def test_v3_paper_ids_in_queries_become_the_scope(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    s, r = _v3()
    llm = Scripted(script=[
        _plan(),
        {"why": "search inside the paper", "missing": ["2307.10422 ConvLSTM kernels"],
         "actions": [{"tool": "search", "subject": "2307.10422", "keyphrases": ["ConvLSTM kernels"]}]},
        {"why": "enough", "found": [], "actions": [{"tool": "done"}], "done": True},
        AIMessage("x [E1]"), AIMessage("x [E1]")])
    g = build_searchfirst_v2(corpus, llm, settings=s, roles=r)
    out = research(g, "What kernels does the PreDiff ConvLSTM baseline use?", context_tokens=8000)
    searches = [t for t in out["trace"] if t["node"] == "search"]
    assert any(["2307.10422"] in t["scopes"] for t in searches[1:])
    later = [q for t in searches[1:] for q in t["queries"]]
    assert later and not any("2307.10422" in q for q in later)


def test_v3_long_section_comes_back_as_an_extract(corpus):
    from sar.agent.searchfirst_tools import Toolbox
    from sar.retrieval.ops import Summarizer
    store = TreeStore(corpus)
    gt = GraphTools(store, Toolbox(corpus, Summarizer(None)))
    gt.long_extract = True
    big = max((n for n in store.descendants("2307.10422") if (store.get(n) or {}).get("kind") == "section"),
              key=lambda n: store.get(n).get("tokens", 0))
    notes, items = gt.read([big], room=600, cap=600, focus="ConvLSTM baseline kernels")
    assert items and items[0]["breadcrumb"].startswith("EXTRACT of") and items[0]["tokens"] <= 600
    assert "EXTRACT" in notes[0] and "[passage " in items[0]["text"]


def test_v3_failed_plan_falls_back_to_the_question(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    s, r = _v3()
    bad = {**_plan(), "searches": [{"subject": "x", "keywords": ["y"]}]}
    llm = Scripted(script=[bad, bad, {"why": "enough", "found": [], "actions": [{"tool": "done"}], "done": True},
                           AIMessage("x [E1]"), AIMessage("x [E1]")])
    g = build_searchfirst_v2(corpus, llm, settings=s, roles=r)
    out = research(g, "What does PreDiff compare against on SEVIR?", context_tokens=8000)
    assert out["answer"].startswith("x") and "planning failed" in out["trace"][0]["why"]


def test_not_in_collection_wording():
    from sar.agent.searchfirst_v2 import _NOT_IN_COLLECTION
    assert _NOT_IN_COLLECTION.search("the paper is not in the collection")
    assert _NOT_IN_COLLECTION.search("not part of the provided collection")
    assert not _NOT_IN_COLLECTION.search("not covered by the evidence")


def test_table_snippet_shows_header_and_best_rows():
    from sar.agent.searchfirst_tools import table_snippet
    html = ("<table><tr><td>Parameter</td><td>Value</td></tr><tr><td>dim</td><td>4096</td></tr>"
            "<tr><td>n_layers</td><td>32</td></tr><tr><td>n_heads</td><td>32</td></tr>"
            "<tr><td>n_kv_heads</td><td>8</td></tr><tr><td>window_size</td><td>4096</td></tr></table>")
    s = table_snippet("Table 1: Model architecture.", html, "n_kv_heads key value heads", 420)
    lines = s.split("\n")
    assert lines[0].startswith("Table 1") and lines[1] == "Parameter | Value"
    assert "n_kv_heads | 8" in s and len(s) <= 440 and "[... 6 rows]" in s
    assert table_snippet("cap", "<p>no rows</p>", "x") == ""
    # parser-neutral: plain rows give the same snippet as the HTML
    rows = [["Parameter", "Value"], ["dim", "4096"], ["n_layers", "32"], ["n_heads", "32"], ["n_kv_heads", "8"],
            ["window_size", "4096"]]
    assert table_snippet("Table 1: Model architecture.", rows, "n_kv_heads key value heads", 420) == s
    two = [["Model", "CSI", "CSI"], ["", "POOL1", "POOL16"], ["A", "0.1", "0.2"], ["EarthFormer", "0.15", "0.28"]]
    t = table_snippet("Table 4", two, "EarthFormer POOL16", 420).split("\n")
    assert t[1:3] == ["Model | CSI | CSI", " | POOL1 | POOL16"] and "EarthFormer | 0.15 | 0.28" in t


def test_table_snippets_switch_in_hits(corpus):
    from sar.agent.searchfirst_tools import Toolbox
    from sar.retrieval.ops import Summarizer
    box = Toolbox(corpus, Summarizer(None))
    aid = next(a["asset_id"] for a in corpus.assets if a["kind"] == "table" and a.get("content_html"))
    doc = corpus.asset_by_id[aid]["doc_id"]
    off = box._lead("asset", aid, doc, 0.1, "results")["snippet"]
    box.table_snippets = True
    on = box._lead("asset", aid, doc, 0.1, "results")["snippet"]
    assert "|" in on and on != off


class _Flex(Scripted):
    """Plan once, then 'done' for every analysis, and a cited answer for every chat turn (rounds may vary)."""
    def _generate(self, messages, stop=None, run_manager=None, **kw):
        from langchain_core.outputs import ChatGeneration, ChatResult
        self.seen.append(messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage("x [E1]"))])

    def with_structured_output(self, schema, **kw):
        from langchain_core.runnables import RunnableLambda
        def run(messages):
            self.seen.append(messages)
            if schema.__name__.startswith("SearchPlan"):
                return schema(**_plan())
            return schema(why="enough", found=[], actions=[{"tool": "done"}], done=True)
        return RunnableLambda(run)


def test_v3_top_hits_read_in_full_and_not_shown_twice(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    q = "Which encoder-decoder arrangement does PreDiff use for its ConvLSTM baseline?"
    s, r = _v3(top_full=3)
    llm = _Flex(script=[], seen=[])
    out = research(build_searchfirst_v2(corpus, llm, settings=s, roles=r), q, context_tokens=8000)
    top = [e for e in out["ledger"] if e.get("via") == "top hit"]
    assert 1 <= len(top) <= 6 and all(e["id"].startswith("E") for e in top)
    first = next(t for t in out["trace"] if t["node"] == "search")
    shown = llm.seen[1][1].content if isinstance(llm.seen[1][1].content, str) else llm.seen[1][1].content[0]["text"]
    first_top = [e for e in top][:3]
    assert not any(f"] {e['ref']} " in shown or f"= {e['ref']} " in shown for e in first_top)   # not listed again as hits
    assert not any(e["ref"] in first["hits"] for e in first_top)
    s0, _ = _v3()
    out0 = research(build_searchfirst_v2(corpus, _Flex(script=[], seen=[]), settings=s0, roles=r), q, context_tokens=8000)
    assert not any(e.get("via") == "top hit" for e in out0["ledger"])          # off by default
