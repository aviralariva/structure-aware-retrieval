"""Search-first v2: node store (tree and non-tree), graph tools, dynamic k, run log and the loop (scripted model)."""
import pytest
from langchain_core.messages import AIMessage

from sar.agent.graph_tools import GraphTools, KConfig, dynamic_k
from sar.agent.nodestore import MemoryGraph, TreeStore
from sar.retrieval.index import Corpus
from tests.test_agent import REC, Scripted


@pytest.fixture(scope="module")
def corpus():
    if not (REC / "chunks.jsonl").exists():
        pytest.skip("records not built")
    return Corpus.load(REC)


OFF = {"read_abstracts": False, "read_before_search": False, "snippets_are_leads": False, "notes": False,
       "answer_repair": False, "abstracts_overview": False, "tables_in_reads": False, "number_tables": False,
       "reread_hint": False, "answer_continue": False, "answer_thinking_cap": 0}


@pytest.fixture(autouse=True)
def _new_reading_rules_off(monkeypatch):
    """The scripted tests below were written for the agent without the reading rules of 2026-12-23 (abstracts first,
    read before searching again, snippets are leads); those rules have their own tests at the end, switched on there."""
    import sar.agent.searchfirst_v2 as v2
    real = v2.load_v2

    def load(*a, **k):
        s, r = real(*a, **k)
        return {**s, **OFF}, r
    monkeypatch.setattr(v2, "load_v2", load)


def diamond():
    """R contains A and B; X has two parents (A and B); Y under A, Z under B; next-edges form a cycle."""
    nodes = {"R": {"kind": "paper", "doc_id": "R", "label": "Root"},
             "A": {"kind": "section", "doc_id": "R", "label": "A", "order": 1},
             "B": {"kind": "section", "doc_id": "R", "label": "B", "order": 2},
             "X": {"kind": "passage", "doc_id": "R", "label": "x", "text": "shared passage about cyclones", "order": 3},
             "Y": {"kind": "passage", "doc_id": "R", "label": "y", "text": "only under A " * 200, "order": 4},
             "Z": {"kind": "passage", "doc_id": "R", "label": "z", "text": "only under B", "order": 5},
             "Q": {"kind": "paper", "doc_id": "Q", "label": "Other paper"}}
    edges = [("R", "contains", "A"), ("R", "contains", "B"), ("A", "contains", "X"), ("B", "contains", "X"),
             ("A", "contains", "Y"), ("B", "contains", "Z"), ("X", "next", "Y"), ("Y", "next", "X"), ("Z", "cites", "Q")]
    return MemoryGraph(nodes, edges)


def test_connect_on_a_non_tree_graph():
    g = diamond()
    keep = g.connect(["Y", "Z"])
    assert set(keep) == {"Y", "A", "R", "Z", "B"}
    keep = g.connect(["X"])                          # two parents: one shortest path to the root, not both
    assert keep[0] == "X" and "R" in keep and len(keep) == 3
    assert set(g.connect(["X", "Z"])) == {"X", "A", "R", "Z", "B"} or set(g.connect(["X", "Z"])) == {"X", "B", "R", "Z"}
    assert sorted(g.descendants("R")) == ["A", "B", "X", "Y", "Z"]      # X once, though reachable twice


def test_view_draws_shared_node_once_and_counts_pruned_siblings():
    g = diamond()
    v = g.view(["R", "A", "B", "X"], counts={"R": 1})
    assert v.count("[X]") == 2 and "(shown above)" in v
    assert "+1 other part not shown" in v           # Y under A, Z under B are counted, not listed


def test_hit_counts_count_each_hit_once_per_node():
    g = diamond()
    keep = g.connect(["X", "Y"])
    c = g.hit_counts(keep, ["X", "Y"])
    assert c["R"] == 2 and c["X"] == 1


def test_tools_on_a_graph_store():
    gt = GraphTools(diamond())
    out = gt.outline("R", depth=2, passages=True, read={"Y"})
    assert "[Y]" in out and "read" in out.split("[Y]")[1].split("\n")[0]
    notes, items = gt.read(["A", "Z"], room=5000, cap=4000)
    assert {i["ref"] for i in items} == {"A", "Z"} and set(items[0]["cites"]) == {"X", "Y"}
    notes, items = gt.read(["A"], room=5000, cap=400)          # too large: a summary, labelled, with the true size
    assert items and items[0]["kind"] == "summary" and "SUMMARY" in items[0]["breadcrumb"] and "full text" in items[0]["breadcrumb"]
    note, leads = gt.neighbors("Z", ["cites"])
    assert [x["ref"] for x in leads] == ["Q"]
    note, leads = gt.neighbors("X", ["next"])                  # cycle over next-edges: each neighbour once
    assert [x["ref"] for x in leads] == ["Y"]
    assert gt.hit_map(["X", "Z"]).startswith("[R]")


def test_dynamic_k_from_context():
    cfg = KConfig(context_limit=131072, share=0.5, output_reserve=4096, hit_tokens=112, k_min=10, k_cap=256)
    k, ar = dynamic_k(cfg, system_tokens=1500, log_tokens=1000, evidence_tokens=2000)
    assert k == 256 and ar["room"] == 65536 - 4096 - 4500
    small = KConfig(context_limit=8192, share=0.5, output_reserve=2048, hit_tokens=112, k_min=10, k_cap=256)
    assert dynamic_k(small, 1500, 0, 0)[0] == 10                  # floor
    mid = KConfig(context_limit=32768, share=0.5, output_reserve=4096, hit_tokens=100, k_min=10, k_cap=256)
    assert dynamic_k(mid, 1000, 0, 0)[0] == (16384 - 4096 - 1000) // 100


def test_notebook_keeps_newest_rounds():
    from sar.agent.searchfirst_v2 import notebook_text
    nb = [{"round": i, "why": f"reason {i} " + "word " * 200, "calls": [f"search x{i} -> 3 hits"]} for i in range(1, 6)]
    t = notebook_text(nb, max_tokens=500)
    assert "Round 5" in t and "Round 1" not in t


def test_tree_store_hit_map_has_ancestors_only(corpus):
    st = TreeStore(corpus)
    d = next(iter(corpus.doc_chunks))
    hits = [x["chunk_id"] for x in corpus.doc_chunks[d]][:: max(1, len(corpus.doc_chunks[d]) // 3)][:3]
    keep = st.connect(hits)
    assert keep[0] == hits[0] and d in keep
    for n in keep:                                              # every kept node is a hit or an ancestor of one
        assert n in hits or any(n in st.path_up(h) for h in hits)
    assert "other part" in st.view(keep)


def _plan_v2(**kw):
    return {"why": "need the training curriculum", "searches": [{"keyphrases": ["fine-tuning", "autoregressive steps"]}],
            "papers": ["FuXi"], **kw}


def test_v2_sections_mode_reads_a_section_and_logs_it(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if ("2306.12873", "s3.3.2") not in corpus.sections:
        pytest.skip("needs the 100-paper library")
    llm = Scripted(script=[
        _plan_v2(),
        {"why": "the fine-tuning section states the curriculum", "found": [{"asked": "steps", "value": "2 to 12"}],
         "missing": [], "actions": [{"tool": "read", "ids": ["2306.12873/s3.3.2"]}, {"tool": "done"}]},
        AIMessage("FuXi raises the steps from 2 to 12 [E1].")])
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "sections", "k": "auto", "max_rounds": 1, "notebook": True})
    out = research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=6000)
    assert out["ledger"][0]["ref"] == "2306.12873/s3.3.2" and out["ledger"][0]["kind"] == "section"
    nb = out["notebook"]
    assert nb[0]["why"] == "need the training curriculum"
    assert any(c.startswith("read 2306.12873/s3.3.2") for e in nb for c in e.get("calls", []))
    k = next(t for t in out["trace"] if t["node"] == "search")["k"]
    assert k["k"] > 10 and not k.get("fixed")
    assert "Run log so far" in llm.seen[-2][1].content       # the analyse prompt carried the log


def test_v2_tools_mode_outline_then_done(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if "2306.12873" not in corpus.documents:
        pytest.skip("needs the 100-paper library")
    llm = Scripted(script=[
        _plan_v2(),
        {"why": "look at the paper's structure first", "missing": ["curriculum"], "actions": [{"tool": "outline", "ids": ["2306.12873"], "depth": 2}]},
        {"why": "3.3.2 is the fine-tuning section", "found": [{"asked": "steps", "value": "2 to 12"}],
         "actions": [{"tool": "read", "ids": ["2306.12873/s3.3.2"]}, {"tool": "done"}]},
        {"why": "the confirming search adds nothing new", "actions": [{"tool": "done"}]},   # S8 recheck round
        AIMessage("2 to 12 steps [E1].")])
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "tools", "k": 10, "max_rounds": 3, "notebook": True})
    out = research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=6000)
    second = llm.seen[2][1].content
    assert "Outline you asked for" in second and "[2306.12873/s3.3]" in second and "[2306.12873/s3.3.2]" not in second   # depth 2
    assert out["ledger"] and out["ledger"][0]["ref"] == "2306.12873/s3.3.2"


def test_v2_hits_mode_without_notebook_matches_v1_shape(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    llm = Scripted(script=[_plan_v2(), {"why": "x", "decisions": [], "done": True}, AIMessage("x [E1]")])
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "hits", "k": 10, "max_rounds": 1, "notebook": False})
    out = research(g, "What does FuXi fine-tune?", context_tokens=6000)
    assert out["notebook"] == [] and "Run log" not in llm.seen[-2][1].content


def test_composer_drops_images_when_the_server_drops_image_requests(corpus, tmp_path):
    from PIL import Image
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if "2306.12873:tab1" not in corpus.asset_by_id:
        pytest.skip("needs the 100-paper library")
    a = corpus.asset_by_id["2306.12873:tab1"]
    (tmp_path / "2306.12873" / "img").mkdir(parents=True)
    Image.new("RGB", (1600, 1200), "white").save(tmp_path / "2306.12873" / "img" / "t.jpg")
    old = a.get("image_path")
    a["image_path"] = "img/t.jpg"

    class DropsImages(Scripted):
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            if any(isinstance(m.content, list) and any(p.get("type") == "image_url" for p in m.content) for m in messages):
                self.seen.append(messages)
                raise TimeoutError("request dropped")
            return super()._generate(messages, stop, run_manager, **kw)

    try:
        llm = DropsImages(script=[
            _plan_v2(), {"why": "the table", "actions": [{"tool": "read", "ids": ["2306.12873:tab1"]}, {"tool": "done"}]},
            AIMessage("from the table [E1]")])
        g = build_searchfirst_v2(corpus, llm, settings={"mode": "sections", "k": 10, "max_rounds": 1}, image_root=tmp_path)
        out = research(g, "What does FuXi's table 1 show?", context_tokens=6000)
    finally:
        a["image_path"] = old
    comp = next(t for t in out["trace"] if t["node"] == "composer")
    assert [x["images"] for x in comp["image_attempts"]] == ["full", "downscaled", "none"]
    assert comp["image_stage"] == "none" and comp["images"] == 0 and out["answer"].startswith("from the table")


def test_extract_mode_lists_facts_per_paper_before_the_answer(corpus):
    from langchain_core.messages import HumanMessage
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    led = [{"id": "E1", "kind": "chunk", "ref": "a", "doc_id": "2306.12873", "breadcrumb": "FuXi > 3", "text": "FuXi uses 3 models",
            "tokens": 5, "cites": [], "image_path": None},
           {"id": "E2", "kind": "chunk", "ref": "b", "doc_id": "2212.12794", "breadcrumb": "GraphCast > 2", "text": "GraphCast RMSE",
            "tokens": 5, "cites": [], "image_path": None}]
    if not all(e["doc_id"] in corpus.documents for e in led):
        pytest.skip("needs the 100-paper library")
    llm = Scripted(script=[{"facts": [{"fact": "FuXi cascades 3 models", "ids": ["E1"]}, {"fact": "made up", "ids": ["E9"]}]},
                           {"facts": [{"fact": "GraphCast reports RMSE", "ids": ["E2"]}]},
                           AIMessage("FuXi cascades [E1]; GraphCast RMSE [E2]")])
    node = build_searchfirst_v2(corpus, llm, settings={"composer_mode": "extract", "parallel": 1}).nodes["composer"].bound
    out = node.invoke({"question": "q", "ledger": led, "missing_papers": [], "notebook": [], "ledger_tokens": 10})
    tr = out["trace"][-1]
    assert tr["facts"]["facts"] == 2 and tr["facts"]["papers"] == 2       # the fact citing an unknown id is dropped
    last = [m for m in llm.seen[-1] if isinstance(m, HumanMessage)][0].content[0]["text"]
    assert "FuXi cascades 3 models [E1]" in last and "made up" not in last and last.index("Facts") < last.index("Evidence:")
    assert out["citations"] == ["E1", "E2"]


def test_tree_store_resolves_ids_written_in_the_other_style(corpus):
    st = TreeStore(corpus)
    sec = next(f"{d}/{s}" for (d, s) in corpus.sections if f"{d}#{s}#0" in corpus.chunk_by_id)
    d, sid = sec.split("/", 1)
    assert st.resolve(f"{d}#{sid}") == sec                      # chunk-style section id, as models copy it
    assert st.resolve(f"[{sec}]") == sec
    assert st.resolve(f"{d}/{sid}#0") == f"{d}#{sid}#0"          # section-style passage id
    assert st.resolve("nope#s9") == "nope#s9" and st.get("nope#s9") is None
    tools = GraphTools(st)
    notes, ev = tools.read([f"{d}#{sid}"], room=100000, cap=100000)
    assert ev and ev[0]["ref"] == sec and "unknown" not in " ".join(notes)


def test_v2_search_action_scope_reaches_the_search_and_action_modes_get_their_s4_s5(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if ("2306.12873", "s3.3") not in corpus.sections:
        pytest.skip("needs the 100-paper library")
    llm = Scripted(script=[
        _plan_v2(),
        {"why": "search inside the training section", "missing": ["curriculum"],
         "actions": [{"tool": "search", "subject": "FuXi", "keyphrases": ["autoregressive steps"],
                      "scope": ["2306.12873#s3.3"]}]},                  # chunk-style section id, as models write it
        {"why": "enough", "actions": [{"tool": "done"}]},
        AIMessage("FuXi [E1].")])
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "sections", "k": 10, "max_rounds": 2})
    out = research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=6000)
    second = [t for t in out["trace"] if t["node"] == "search"][1]
    assert second["scopes"] == [["2306.12873/s3.3"]]
    assert second["hits"] and all(h.startswith("2306.12873#s3.3") for h in second["hits"])
    sys_msg = llm.seen[1][0].content
    assert "Read what states the answer" in sys_msg and "drop the rest" not in sys_msg
    assert "drop the rest" in llm.seen[0][0].content                  # plan keeps the shared commandments


def test_v2_prompts_fit_the_context_budget_auto_and_timeouts_grow(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2, _timed
    from langchain_openai import ChatOpenAI
    if ("2306.12873", "s3.3.2") not in corpus.sections:
        pytest.skip("needs the 100-paper library")
    llm = Scripted(script=[
        _plan_v2(),
        {"why": "read it", "actions": [{"tool": "read", "ids": ["2306.12873/s3.3.2"]}, {"tool": "done"}]},
        AIMessage("FuXi [E1].")])
    small = 9000                                            # a tiny served context forces every guard to act
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "tools", "k": 128, "max_rounds": 1, "budget": "auto",
                                                    "context_limit": small, "image_reserve": 0})
    out = research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=12000)
    plan = next(t for t in out["trace"] if t["node"] == "plan")
    assert plan["budget"]["auto"] and plan["budget"]["context_tokens"] < small     # derived from the context, not --budget
    srch = next(t for t in out["trace"] if t["node"] == "search")
    assert srch["k"]["k"] < 128 and srch["k"]["ceiling"] == 128                   # k lowered to what fits
    ana = next(t for t in out["trace"] if t["node"] == "analyse")
    comp = next(t for t in out["trace"] if t["node"] == "composer")
    for t, cap in ((ana, 4096), (comp, 3000)):
        assert t["prompt_tokens_real_est"] + cap + 2048 <= small
    m = ChatOpenAI(model="x", api_key="x", base_url="http://localhost:9")
    assert _timed(m, 120000, 300, 150).request_timeout == 300 + 800


def test_v2_reads_without_done_get_another_turn_with_the_unread_hits(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if ("2306.12873", "s3.3.2") not in corpus.sections:
        pytest.skip("needs the 100-paper library")
    llm = Scripted(script=[
        _plan_v2(),
        {"why": "read one, then look again", "actions": [{"tool": "read", "ids": ["2306.12873/s3.3.2"]}]},
        {"why": "that is enough", "actions": [{"tool": "done"}]},
        AIMessage("2 to 12 [E1].")])
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "sections", "k": 10, "max_rounds": 4, "carry_hits": 5})
    out = research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=6000)
    analyses = [t for t in out["trace"] if t["node"] == "analyse"]
    assert len(analyses) >= 2 and analyses[1]["hits_shown"] >= 1        # the second turn saw carried-over hits
    assert out["ledger"][0]["ref"] == "2306.12873/s3.3.2"


def test_v2_reading_a_passage_reads_its_section_when_it_fits(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if "2306.12873#s3.3.2#0" not in corpus.chunk_by_id:
        pytest.skip("needs the 100-paper library")
    llm = Scripted(script=[_plan_v2(), {"why": "read the passage", "actions": [{"tool": "read", "ids": ["2306.12873#s3.3.2#0"]},
                                                                                {"tool": "done"}]},
                           AIMessage("2 to 12 [E1].")])
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "tools", "k": 10, "max_rounds": 3})
    out = research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=6000)
    assert out["ledger"][0]["ref"] == "2306.12873/s3.3.2" and out["ledger"][0]["kind"] == "section"


def test_v2_hints_repairs_and_example_ids(corpus):
    """Search without keyphrases is repaired or dropped, neighbors on a section is skipped, ids of the format example
    are never run, the prompt puts this round's results last, and the answer step carries the reporting note."""
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import EXAMPLE_PREFIX, build_searchfirst_v2
    if "2306.12873" not in corpus.documents:
        pytest.skip("needs the 100-paper library")
    assert not any(d.startswith(EXAMPLE_PREFIX) for d in corpus.documents)
    llm = Scripted(script=[
        _plan_v2(),
        {"why": "try things", "missing": ["FuXi steps"], "actions": [
            {"tool": "search", "subject": "FuXi"},                                        # no keyphrases, none to borrow
            {"tool": "neighbors", "ids": ["2306.12873/s3.3"], "edges": ["next"]},          # a section, not a passage
            {"tool": "read", "ids": ["ex0000.11111/s3.2", "2306.12873/s3.3.2"]}]},        # one example id
        {"why": "enough", "found": [{"asked": "steps", "value": "2 to 12"}], "actions": [{"tool": "done"}]},
        {"why": "still enough", "actions": [{"tool": "done"}]},
        AIMessage("2 to 12 steps [E1].")])
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "tools", "k": 10, "max_rounds": 3, "notebook": True})
    out = research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=6000)
    notes = " ".join(n for t in out["trace"] if t["node"] == "explore" for n in t.get("notes", []))
    assert "dropped, a search needs keyphrases" in notes
    assert "skipped, it is a section" in notes
    assert "ignored, an id from the format example" in notes
    assert any(e["ref"] == "2306.12873/s3.3.2" for e in out["ledger"])
    first = llm.seen[1][1].content
    assert first.index("Question:") < first.index("New search results") < first.rindex("Round 1 of")
    assert "keep its hedges" in llm.seen[-1][0].content
    assert "Format example only" in llm.seen[1][0].content


def test_tree_resolver_tolerant_and_nearby(corpus):
    st = TreeStore(corpus)
    if "2401.18059" not in corpus.documents:
        pytest.skip("needs the 100-paper library")
    sec = next(sid for (d, sid) in corpus.sections if d == "2401.18059" and f"2401.18059#{sid}#0" in corpus.chunk_by_id)
    cid = f"2401.18059#{sec}#0"
    for w in (f"2401.18059/{sec}#{sec}#0", f"2401.18059/{sec}/0", f"[2401.18059 #{sec} #0]", f"2401.18059#{sec}/0", cid):
        assert st.resolve(w) == cid, w
    for w in (f"2401.18059#{sec}", f"2401.18059 / {sec}", f"2401.18059/{sec}/{sec}"):
        assert st.resolve(w) == f"2401.18059/{sec}", w
    assert st.resolve("2401.18059/s999#0") == "2401.18059/s999#0"           # names no node: left as written
    assert st.resolve("ex0000.11111/s3.2") == "ex0000.11111/s3.2"
    near = st.nearby("2401.18059/s999.1#0")
    assert near == ["2401.18059"] or all(n.startswith("2401.18059/") for n in near)


def test_v2_failed_reads_get_another_turn_and_guard(corpus):
    """A round whose reads all name unknown ids is not the end: the error with nearby ids goes to the run log, the
    read-more guard opens a section of the named paper, and the model gets another turn."""
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if "2306.12873" not in corpus.documents:
        pytest.skip("needs the 100-paper library")
    llm = Scripted(script=[
        _plan_v2(),
        {"why": "read it", "missing": ["FuXi steps"], "actions": [{"tool": "read", "ids": ["2306.12873/s99#s99#0"]}]},
        {"why": "now enough", "found": [{"asked": "steps", "value": "2 to 12"}], "actions": [{"tool": "done"}]},
        {"why": "still enough", "actions": [{"tool": "done"}]},
        AIMessage("2 to 12 steps [E1].")])
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "tools", "k": 10, "max_rounds": 3, "notebook": True})
    out = research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=60000)
    notes = " ".join(n for t in out["trace"] if t["node"] == "explore" for n in t.get("notes", []))
    assert "unknown id" in notes and "valid ids nearby" in notes
    assert "guard (once): no evidence yet from" in notes
    assert sum(1 for t in out["trace"] if t["node"] == "analyse") >= 2
    assert "unknown id" in llm.seen[2][1].content               # the error reached the model's next turn


def test_v2_tool_logs_are_complete(corpus, tmp_path, monkeypatch):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if "2306.12873" not in corpus.documents:
        pytest.skip("needs the 100-paper library")
    monkeypatch.setenv("SAR_CALLS_DIR", str(tmp_path / "calls"))
    llm = Scripted(script=[
        _plan_v2(),
        {"why": "read it", "found": [{"asked": "steps", "value": "2 to 12"}],
         "actions": [{"tool": "read", "ids": ["2306.12873/s3.3.2"]}, {"tool": "done"}]},
        {"why": "still enough", "actions": [{"tool": "done"}]},
        AIMessage("2 to 12 steps [E1].")])
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "tools", "k": 10, "max_rounds": 2, "notebook": True})
    out = research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=6000)
    names = sorted(f.name for f in (tmp_path / "calls").glob("*.md"))
    assert any(n.endswith("_search_r1.md") for n in names) and any("_tools_r1" in n for n in names)
    search = next((tmp_path / "calls").glob("*_search_r1.md")).read_text()
    h = next(x for x in out["trace"] if x["node"] == "search")["hits"][0]
    assert corpus.chunk_by_id[h]["text"] in search if h in corpus.chunk_by_id else h in search
    tools = next((tmp_path / "calls").glob("*_tools_r1.md")).read_text()
    assert out["ledger"][0]["text"] in tools


def test_v2_evidence_full_in_analyse_and_shortened_to_fit(corpus):
    """Round 2's analyse prompt shows read evidence in full; with a small context the oldest items are shortened,
    and the prompt says so and that they can be read again."""
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if "2306.12873" not in corpus.documents:
        pytest.skip("needs the 100-paper library")
    script = lambda: [
        _plan_v2(),
        {"why": "read it", "missing": ["more"], "actions": [{"tool": "read", "ids": ["2306.12873/s3.3.2", "2306.12873/s3.3"]}]},
        {"why": "enough", "found": [{"asked": "steps", "value": "2 to 12"}], "actions": [{"tool": "done"}]},
        AIMessage("2 to 12 steps [E1].")]
    llm = Scripted(script=script())
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "tools", "k": 10, "max_rounds": 2, "notebook": True})
    out = research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=6000)
    second = llm.seen[2][1].content
    assert out["ledger"][0]["text"] in second and "shortened to fit" not in second
    llm = Scripted(script=script())
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "tools", "k": 10, "max_rounds": 2, "notebook": True,
                                                    "context_limit": 4500, "context_margin": 200, "output_reserve": 500,
                                                    "budget": "given", "token_factor": 1.0})
    research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=6000)
    assert "shortened to fit the context - read their ids again" in llm.seen[2][1].content


def test_focused_snippet():
    from sar.agent.searchfirst_tools import focused_snippet
    text = ("Effects of inference-time customization. We vary the weights of the critique tokens. " * 3
            + "When generation gets longer and more fluent, there are often more claims that are not fully supported "
              "by citations. " + "Training data size also matters for the scores. " * 4)
    s = focused_snippet(text, "claims not fully supported citations", 420)
    assert "not fully supported by citations" in s and s.startswith("[...]") and len(s) <= 470
    assert focused_snippet(text, "zebra quokka", 100).startswith("Effects of inference-time")   # no match: opening
    assert focused_snippet("short text.", "x") == "short text."


def test_v2_reread_feedback_and_one_more_turn(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if "2306.12873" not in corpus.documents:
        pytest.skip("needs the 100-paper library")
    llm = Scripted(script=[
        _plan_v2(),
        {"why": "read it", "found": [{"asked": "steps", "value": ""}], "actions": [{"tool": "read", "ids": ["2306.12873/s3.3.2"]}]},
        {"why": "it looked cut off", "found": [{"asked": "steps", "value": ""}],
         "actions": [{"tool": "read", "ids": ["2306.12873/s3.3.2"]}]},
        {"why": "now I see it", "found": [{"asked": "steps", "value": "2 to 12"}], "actions": [{"tool": "done"}]},
        AIMessage("2 to 12 steps [E1].")])
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "tools", "k": 10, "max_rounds": 3, "notebook": True})
    out = research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=60000)
    notes = " ".join(n for t in out["trace"] if t["node"] == "explore" for n in t.get("notes", []))
    assert "already in the evidence as E1 (complete, shown above); nothing new" in notes
    assert "you have not said done; still empty: steps" in notes
    assert sum(1 for t in out["trace"] if t["node"] == "analyse") == 3
    assert "you have not said done" in llm.seen[3][1].content


def test_answer_retries_once_when_its_thinking_loops(corpus, monkeypatch):
    import sar.agent.searchfirst_v2 as v2
    from sar.agent.graph import research
    from sar.agent.streaming import StreamStop
    seen = []
    real = v2.stream_call

    def fake(llm, msgs, **kw):
        if kw.get("step", "").startswith("answer"):
            seen.append((kw["step"], kw.get("extra")))
            if len(seen) == 1:
                raise StreamStop("the thinking repeats itself", "")
        return real(llm, msgs, **kw)
    monkeypatch.setattr(v2, "stream_call", fake)
    llm = Scripted(script=[_plan_v2(), {"why": "x", "decisions": [], "done": True}, AIMessage("x [E1]")])
    g = v2.build_searchfirst_v2(corpus, llm, settings={"mode": "hits", "k": 10, "max_rounds": 1, "notebook": False,
                                                       "reasoning_effort": "medium"})
    out = research(g, "What does FuXi fine-tune?", context_tokens=6000)
    assert out["answer"].startswith("x") and len(seen) == 2
    assert seen[1][0].endswith("retry)") and seen[1][1]["reasoning_effort"] == "low"


def test_plan_retries_once_on_a_misnamed_field(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    bad = {**_plan_v2(), "searches": [{"subject": "FuXi", "keywords": ["fine-tune"]}]}
    llm = Scripted(script=[bad, _plan_v2(), {"why": "x", "decisions": [], "done": True}, AIMessage("x [E1]")])
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "hits", "k": 10, "max_rounds": 1, "notebook": False})
    out = research(g, "What does FuXi fine-tune?", context_tokens=6000)
    assert out["answer"].startswith("x") and "Your last output failed" in llm.seen[1][-1].content


def test_parenthesised_citations_become_brackets():
    from sar.agent.searchfirst_v2 import _bracket_citations
    assert _bracket_citations("on QuALITY (E6, E9) and QASPER (E4).") == "on QuALITY [E6][E9] and QASPER [E4]."
    assert _bracket_citations("a model (E5 in Table 2) does") == "a model (E5 in Table 2) does"


def test_number_hint_is_in_the_stop_rule():
    from sar.agent.searchfirst_v2 import load_v2
    rules = " ".join(str(c) for c in load_v2()[1].get("commandments_actions", [])) if isinstance(load_v2()[1], dict) else str(load_v2())
    assert "abstract and its results passages" in rules


ON = {"read_abstracts": True, "read_before_search": True, "snippets_are_leads": True}


def test_abstracts_of_named_papers_are_read_before_the_first_analysis(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if ("2306.12873", "s3.3.2") not in corpus.sections:
        pytest.skip("needs the 100-paper library")
    llm = Scripted(script=[_plan_v2(), {"why": "x", "found": [], "missing": [], "actions": [{"tool": "done"}]},
                           AIMessage("x [E1]")])
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "sections", "k": 10, "max_rounds": 1, "notebook": True, **ON})
    out = research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=6000)
    assert out["ledger"] and out["ledger"][0]["ref"].startswith("2306.12873") and "abstract" in out["ledger"][0]["ref"]
    first_analyse = llm.seen[1][-1].content
    assert "Evidence so far" in first_analyse and "[E1]" in first_analyse
    assert any("abstracts of the named papers" in line for e in out["notebook"] for line in e.get("calls", []))


def test_paper_without_an_abstract_node_gets_its_first_passage(corpus):
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    nodes = [d for d in corpus.documents if not any(c.get("section_id") == "s_abstract" for c in corpus.chunks
                                                     if c["doc_id"] == d)]
    if not nodes:
        pytest.skip("every paper has an abstract")
    d = nodes[0]
    g = build_searchfirst_v2(corpus, Scripted(script=[]), settings={"mode": "sections", **ON})
    fn = g.nodes["search"].bound.func.__closure__
    ra = next(c.cell_contents for c in fn if callable(getattr(c, "cell_contents", None))
              and getattr(c.cell_contents, "__name__", "") == "read_abstracts")
    out, note = ra({"ledger": [], "ledger_tokens": 0, "budget": {"context_tokens": 6000}, "question": "q"}, [d])
    assert "no abstract node" in note and out["ledger"][0]["ref"].startswith(d + "#")


def test_snippet_only_values_and_best_sections():
    from sar.agent.searchfirst_v2 import best_unread_sections, snippet_only

    class St:
        up = {"p#s2#0": "p/s2", "p#s3#0": "p/s3"}
        nodes = {"p/s2": {"kind": "section", "tokens": 300}, "p/s3": {"kind": "section", "tokens": 90000}}

        def get(self, i):
            return self.nodes.get(i)
    f = [{"asked": "speed", "value": "under 60 seconds"}, {"asked": "years", "value": "1979-2017 [E2]"}, {"asked": "x", "value": ""}]
    assert [x["asked"] for x in snippet_only(f)] == ["speed"]
    hits = [{"ref": "p#s3#0", "doc_id": "p", "snippet": "training data years 1979", "breadcrumb": "Data", "kind": "chunk"},
            {"ref": "p#s2#0", "doc_id": "p", "snippet": "a 10-day forecast in under 60 seconds on one TPU", "breadcrumb": "Speed", "kind": "chunk"}]
    assert best_unread_sections(hits, ["speed under 60 seconds"], set(), St(), 6000) == ["p/s2"]
    # a section too large to read gives the passage itself
    assert best_unread_sections(hits, ["training years 1979"], set(), St(), 6000) == ["p#s3#0"]
    assert best_unread_sections(hits, ["speed under 60 seconds"], set(), St(), 6000, papers=["q"]) == []


def test_done_on_snippet_values_is_sent_back_once_and_dry_searches_turn_into_reads(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if ("2306.12873", "s3.3.2") not in corpus.sections:
        pytest.skip("needs the 100-paper library")
    srch = {"tool": "search", "subject": "FuXi", "keyphrases": ["autoregressive steps"]}
    analyses = [
        {"why": "search more", "found": [{"asked": "steps", "value": ""}], "missing": ["FuXi steps"], "actions": [srch]},
        {"why": "search again", "found": [{"asked": "steps", "value": ""}], "missing": ["FuXi autoregressive steps"],
         "actions": [{**srch, "keyphrases": ["fine-tuning steps"]}]},
        {"why": "and again", "found": [{"asked": "steps", "value": ""}], "missing": ["FuXi fine-tuning steps"],
         "actions": [{**srch, "keyphrases": ["cascade fine-tuning"]}]},
        {"why": "snippet says 2 to 12", "found": [{"asked": "steps", "value": "2 to 12"}], "missing": [],
         "actions": [{"tool": "done"}]}] + [
        {"why": "read it", "found": [{"asked": "steps", "value": "2 to 12 [E2] [E3]"}], "missing": [],
         "actions": [{"tool": "done"}]}] * 6

    class Split(Scripted):                       # structured turns and chat turns from separate queues
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            from langchain_core.outputs import ChatGeneration, ChatResult
            self.seen.append(messages)
            return ChatResult(generations=[ChatGeneration(message=AIMessage("2 to 12 [E2]"))])
    llm = Split(script=[_plan_v2()] + analyses)
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "sections", "k": 10, "max_rounds": 6, "notebook": True,
                                                    "read_abstracts": False, "read_before_search": True,
                                                    "snippets_are_leads": True})
    out = research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=6000)
    lines = [line for e in out["notebook"] for line in e.get("calls", [])]
    assert any("searches in a row read nothing" in x for x in lines)
    assert sum("those values come from snippets" in x for x in lines) <= 1


def test_notes_merge_and_values():
    from sar.agent.searchfirst_v2 import _merge_notes, abstract_only, key_values, missing_notes
    m = _merge_notes(["A has 12 layers [E1]"], ["a has 12  layers [E1]", "B reaches 41.7 nDCG@10 [E3]"])
    assert m == ["A has 12 layers [E1]", "B reaches 41.7 nDCG@10 [E3]"]
    assert key_values("B reaches 41.7 nDCG@10 on 3 sets, 85% less memory [E3]") == ["41.7", "10", "85%"]
    ans = "B reaches 41.7 [E3]. Memory drops by 85 % [E2]."
    assert missing_notes(["B reaches 41.7 [E3]", "85% less memory [E2]", "C uses 1,400 ms [E4]", "a finding [E5]"], ans) \
        == ["C uses 1,400 ms [E4]"]
    assert missing_notes(["C uses 1,400 ms [E4]"], "C takes 1400 ms [E4]") == []
    led = [{"id": "E1", "ref": "p/s_abstract"}, {"id": "E2", "ref": "p/s4"}]
    f = [{"asked": "speed", "value": "60 s [E1]"}, {"asked": "years", "value": "1979 [E1][E2]"}, {"asked": "x", "value": "y"}]
    assert [x["asked"] for x in abstract_only(f, led)] == ["speed"]


def test_notes_are_kept_across_rounds_and_the_answer_is_repaired_once(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if ("2306.12873", "s3.3.2") not in corpus.sections:
        pytest.skip("needs the 100-paper library")
    analyses = [
        {"why": "read it", "notes": [], "found": [{"asked": "steps", "value": ""}], "missing": ["steps"],
         "actions": [{"tool": "read", "ids": ["2306.12873/s3.3.2"]}]},
        {"why": "noted", "notes": ["FuXi raises the steps from 2 to 12 [E1]", "a snippet-only fact"],
         "found": [{"asked": "steps", "value": "2 to 12 [E1]"}], "missing": [], "actions": [{"tool": "done"}]}] + [
        {"why": "x", "notes": [], "found": [{"asked": "steps", "value": "2 to 12 [E1]"}], "missing": [],
         "actions": [{"tool": "done"}]}] * 4
    answers = ["FuXi fine-tunes in a cascade [E1].", "FuXi raises the steps from 2 to 12 in a cascade [E1]."]

    class Split(Scripted):
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            from langchain_core.outputs import ChatGeneration, ChatResult
            self.seen.append(messages)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(answers.pop(0) if answers else "x [E1]"))])
    llm = Split(script=[_plan_v2()] + analyses)
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "sections", "k": 10, "max_rounds": 3, "notebook": True,
                                                    "notes": True, "answer_repair": True})
    out = research(g, "How many autoregressive steps does FuXi fine-tune with?", context_tokens=6000)
    assert out["notes"] == ["FuXi raises the steps from 2 to 12 [E1]"]          # the note without [E#] is dropped
    comp = [t for t in out["trace"] if t["node"] == "composer"][-1]
    assert comp["repair"]["missing_before"] == 1 and comp["repair"]["repaired"] and comp["repair"]["missing_after"] == 0
    assert "2 to 12" in out["answer"]
    first_answer_prompt = [m for m in llm.seen if not isinstance(m, dict)][-2][-1].content
    text = first_answer_prompt if isinstance(first_answer_prompt, str) else first_answer_prompt[0]["text"]
    assert "Notes taken while reading" in text
    analyse_sys = llm.seen[1][0].content
    assert '"notes": ["12 sensors per hive' in analyse_sys and "In `notes`, write down" in analyse_sys


def test_table_rows_and_tables_named_in_read_sections(corpus):
    from sar.agent.graph_tools import GraphTools, table_rows
    from sar.agent.nodestore import TreeStore
    from sar.agent.searchfirst_tools import Toolbox
    assert table_rows("<table><tr><td>a</td><td>1.5</td></tr><tr><td></td><td></td></tr><tr><td>b &amp; c</td>"
                      "<td>2</td></tr></table>") == "a | 1.5\nb & c | 2"
    if ("2212.03533", "s5.3") not in corpus.sections:
        pytest.skip("needs the 100-paper library")
    gt = GraphTools(TreeStore(corpus), Toolbox(corpus))
    _, plain = gt.read(["2212.03533/s5.3"], room=20000, cap=6000)
    assert "41.7" not in plain[0]["text"] and "2212.03533:tab1" not in plain[0]["text"]
    gt.inline_tables = True
    _, items = gt.read(["2212.03533/s5.3"], room=20000, cap=6000)
    it = items[0]
    assert "[Table 1 = 2212.03533:tab1, rows below:" in it["text"] and "41.7" in it["text"]
    assert "2212.03533:tab1" in it["inline_assets"] and it["tokens"] <= 6000
    _, small = gt.read(["2212.03533/s5.3"], room=20000, cap=900)      # no room for rows: the id and size only
    assert small[0]["kind"] == "summary" or ("read it by its id" in small[0]["text"] and "41.7" not in small[0]["text"])


def test_number_questions_ask_search_for_tables():
    from sar.agent.searchfirst_v2 import _NUMBERS_ASKED
    assert _NUMBERS_ASKED.search("Collect the NQ retrieval numbers that DPR reports")
    assert _NUMBERS_ASKED.search("how well did it perform, and by how much does it improve")
    assert not _NUMBERS_ASKED.search("Describe the Transformer architecture figure")


def test_rereads_list_unread_tables_and_appendices(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if ("2212.03533", "s5.3") not in corpus.sections:
        pytest.skip("needs the 100-paper library")
    rd = {"tool": "read", "ids": ["2212.03533/s5.3"]}
    analyses = [{"why": "read", "found": [{"asked": "x", "value": ""}], "missing": ["x"], "actions": [rd]},
                {"why": "again", "found": [{"asked": "x", "value": ""}], "missing": ["x"], "actions": [rd]}] + \
               [{"why": "done", "found": [], "missing": [], "actions": [{"tool": "done"}]}] * 4

    class Split(Scripted):
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            from langchain_core.outputs import ChatGeneration, ChatResult
            self.seen.append(messages)
            return ChatResult(generations=[ChatGeneration(message=AIMessage("x [E1]"))])
    llm = Split(script=[_plan_v2()] + analyses)
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "sections", "k": 10, "max_rounds": 3, "notebook": True,
                                                    "reread_hint": True, "tables_in_reads": True})
    out = research(g, "What does E5 report on BEIR?", context_tokens=8000)
    lines = [x for e in out["notebook"] for x in e.get("calls", [])]
    hint = next(x for x in lines if x.startswith("not read yet in those papers"))
    assert "2212.03533:tab4" in hint and "2212.03533/sB" in hint
    assert "2212.03533:tab1 " not in hint and "2212.03533:tab2 " not in hint   # they came inline with s5.3


def test_table_row_limits(corpus):
    from sar.agent.graph_tools import GraphTools
    from sar.agent.nodestore import TreeStore
    from sar.agent.searchfirst_tools import Toolbox
    if ("2212.03533", "s5.3") not in corpus.sections:
        pytest.skip("needs the 100-paper library")
    gt = GraphTools(TreeStore(corpus), Toolbox(corpus))
    gt.inline_tables, gt.table_max = True, 50                    # every table is longer: ids and sizes only
    it = gt.read(["2212.03533/s5.3"], room=20000, cap=6000)[1][0]
    assert not it.get("inline_assets") and "2212.03533:tab1 (" in it["text"] and "read it by its id" in it["text"]
    gt.table_max, gt.tables_item_max = 0, 400                    # all tables of one item together under 400 tokens
    it = gt.read(["2212.03533/s5.3"], room=20000, cap=6000)[1][0]
    from sar.agent.graph_tools import table_rows
    from sar.retrieval.ops import ntok
    sizes = {a["asset_id"]: ntok(table_rows(a["content_html"])) for a in corpus.assets if a["asset_id"] in it.get("inline_assets", [])}
    assert sum(sizes.values()) <= 400


def test_openrouter_thinking_budget_replaces_effort(monkeypatch):
    from sar.agent import openrouter as orr
    monkeypatch.delenv("SAR_BACKEND", raising=False)
    assert "reasoning_max_tokens" not in orr.shape({"model": "m", "reasoning_max_tokens": 9000})
    monkeypatch.setenv("SAR_BACKEND", "openrouter")
    b = orr.shape({"model": "m", "reasoning_effort": "medium", "reasoning_max_tokens": 9000})
    assert b["extra_body"]["reasoning"] == {"max_tokens": 9000} and "reasoning_max_tokens" not in b
    assert orr.shape({"model": "m", "reasoning_effort": "low"})["extra_body"]["reasoning"] == {"effort": "low"}


def test_cut_off_answer_is_continued_once(corpus):
    from langchain_core.outputs import ChatGeneration, ChatResult
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    if ("2212.03533", "s5.3") not in corpus.sections:
        pytest.skip("needs the 100-paper library")
    rd = {"tool": "read", "ids": ["2212.03533/s5.3"]}
    analyses = [{"why": "read", "found": [{"asked": "x", "value": ""}], "missing": ["x"], "actions": [rd]}] + \
               [{"why": "done", "found": [], "missing": [], "actions": [{"tool": "done"}]}] * 4
    answers = [AIMessage("Part one is done [E1]. Part two sta", response_metadata={"finish": "length"}),
               AIMessage("Part two: E5 is strong on BEIR [E1].", response_metadata={"finish": "stop"})]

    class Split(Scripted):
        def _generate(self, messages, stop=None, run_manager=None, **kw):
            self.seen.append(messages)
            return ChatResult(generations=[ChatGeneration(message=answers.pop(0))])
    llm = Split(script=[_plan_v2()] + analyses)
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "sections", "k": 10, "max_rounds": 2, "notebook": True,
                                                    "answer_continue": True})
    out = research(g, "What does E5 report on BEIR?", context_tokens=8000)
    assert out["answer"].startswith("Part one is done [E1].") and "Part two: E5 is strong" in out["answer"]
    assert "Part two sta" not in out["answer"] and not answers
    last = llm.seen[-1][-1].content
    last = last if isinstance(last, str) else last[0]["text"]
    assert "was cut off here" in last and "Part one is done [E1]." in last
    cut = [t for t in out["trace"] if t["node"] == "composer"][-1]["cut_off"]
    assert cut["continued"] and cut["finish_after"] == "stop" and cut["chars_cut"] == len(" Part two sta")
