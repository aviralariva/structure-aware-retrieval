"""Search-first agent: year extraction, filter-before-rank, soft hints, tools and the loop (scripted model)."""
import numpy as np
import pytest
from langchain_core.messages import AIMessage

from sar.ingest.headings import first_page_year
from sar.retrieval.index import Corpus
from sar.retrieval.ops import search_chunks
from sar.retrieval.spec import Hints, Mix, Scope
from tests.test_agent import REC, Scripted


@pytest.fixture(scope="module")
def corpus():
    if not (REC / "chunks.jsonl").exists():
        pytest.skip("records not built")
    return Corpus.load(REC)


@pytest.mark.parametrize("text,want", [
    ("Received: 4 March 2018; Accepted: 2 May 2019; Published online: 28 November 2019", (2019, "published")),
    ("© The Author(s). 2018 Open Access", (2018, "copyright")),
    ("Wood et al. Genome Biology (2019) 20:257", (2019, "citation")),
    ("published: 01 May 2020\ndoi: 10.3389/fimmu.2020.00827", (2020, "published")),
    ("We trained on 2012 ImageNet images.", None),
    ("", None)])
def test_first_page_year(text, want):
    assert first_page_year(text) == want


class FakeEmbedder:
    """Vectors chosen so the only relevant-scope chunks rank far below the global top 200."""
    model = "fake"

    def embed(self, texts, query=False):
        v = np.array([[1.0, 0.0] if query or t.startswith("other") else [0.5, 0.5] for t in texts], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def _mini(year_b=None):
    def ch(doc, i, text, year, kind="method"):
        return {"chunk_id": f"{doc}#s#{i}", "doc_id": doc, "section_id": "s", "ancestor_section_ids": [], "breadcrumb": ["S"],
                "breadcrumb_text": f"{doc} > S", "section_kind": kind, "region": "body", "order": i, "part": 0,
                "n_parts": 1, "text": text, "n_tokens": 5, "year": year}
    chunks = [ch("a", i, f"other text {i}", 2020) for i in range(300)] + [ch("b", i, f"wanted passage {i}", year_b) for i in range(5)]
    docs = [{"doc_id": "a", "title": "Paper A", "year": 2020}, {"doc_id": "b", "title": "Paper B", "year": year_b}]
    return docs, chunks


def test_dense_filter_is_applied_before_top_k():
    docs, chunks = _mini()
    c = Corpus(docs, [], chunks, [], [], FakeEmbedder())
    allowed = np.array([x["doc_id"] == "b" for x in chunks])
    assert len(c.dense_scores("text", "anything", allowed)) == 5      # post-filtering the global top 200 gave 0


def test_unknown_year_is_never_excluded_unless_strict():
    docs, chunks = _mini(year_b=None)
    c = Corpus(docs, [], chunks, [], [])
    found = lambda s: {h.chunk_id.split("#")[0] for h in search_chunks(c, "wanted passage", s, Mix(), k=5)}
    assert found(Scope(year_min=2024)) == {"b"}
    assert found(Scope(year_min=2024, strict=True)) == set()


def test_hints_raise_rank_but_do_not_exclude(corpus):
    q = "contrastive learning of dense text embeddings"
    plain = [h.chunk_id for h in search_chunks(corpus, q, Scope(), Mix(), k=40)]
    hinted = [h.chunk_id for h in search_chunks(corpus, q, Scope(), Mix(), k=40, hints=Hints(doc_ids=["2103.00020"]))]
    pos = lambda xs: next((i for i, x in enumerate(xs) if x.startswith("2103.00020")), 99)
    assert pos(hinted) < pos(plain) and any(not x.startswith("2103.00020") for x in hinted)


def test_toolbox_search_and_expand(corpus):
    from sar.agent.searchfirst_tools import Toolbox
    box = Toolbox(corpus)
    hits = box.search(["parallel attention layers, or heads, h = 8"], papers=["1706.03762"], heading="multi-head attention")
    docs = [h["doc_id"] for h in hits]
    assert docs == sorted(docs, key=docs.index) and "1706.03762" in docs       # grouped by paper
    h = next(x for x in hits if x["kind"] == "chunk" and x["doc_id"] == "1706.03762")
    for how in ("neighbors", "section", "parent", "figure"):
        _, items, _ = box.expand(h, how, room=6000)
        assert all(i["doc_id"] == "1706.03762" for i in items)
    _, _, similar = box.expand(h, "similar", room=6000)
    assert similar and h["ref"] not in [x["ref"] for x in similar]
    note, items, _ = box.expand(h, "section", room=100)
    assert "too large" in note
    assert "outline" in box.expand(h, "outline", room=6000)[0]
    assert box.summarize("1706.03762", room=5000)["tokens"] <= 700


def test_stripped_corpus_still_answers():
    from sar.agent.searchfirst_tools import Toolbox
    from sar.eval.worstcase import load_stripped
    if not (REC / "chunks.jsonl").exists():
        pytest.skip("records not built")
    c = load_stripped(REC)
    assert all(x["year"] is None and x["breadcrumb_text"] == "" for x in c.chunks)
    hits = Toolbox(c).search(["masked language model next sentence prediction"], year_min=2018, kinds=["method"], heading="Pre-training")
    assert "1810.04805" in {h["doc_id"] for h in hits}
    _, items, _ = Toolbox(c).expand(next(h for h in hits if h["kind"] == "chunk"), "section", room=3000)
    assert items                                       # whole paper does not fit: falls back to neighbours


def _plan(**kw):
    return {"searches": [{"keyphrases": ["multi-head attention", "heads h = 8"]}], "papers": ["Transformer"], **kw}


def test_loop_search_analyse_expand_answer(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst import build_searchfirst_graph
    llm = Scripted(script=[
        _plan(strict=True, year_min=2017),                           # strict without a demand in the question: ignored
        {"decisions": [{"hit": "H1", "action": "keep"}, {"hit": "H2", "action": "expand", "how": "neighbors"},
                       ], "missing": ["d_model"],
         "next_searches": [{"keyphrases": ["model dimension d_model = 512"]}], "done": False},
        {"decisions": [], "done": True},
        AIMessage("It uses 8 heads [E1] [E42].\n\n[E1]")])
    out = research(build_searchfirst_graph(corpus, llm), "How many attention heads does the Transformer use?", context_tokens=4000)
    assert not llm.script
    assert [t["node"] for t in out["trace"]] == ["plan", "search", "analyse", "explore", "search", "analyse", "explore", "composer"]
    assert out["hints"]["strict"] is False and out["hints"]["papers"] == ["1706.03762"] and out["hints"]["year_min"] is None
    assert out["asked"][0].startswith("How many attention heads")      # the raw question is always searched
    assert len(out["seen"]) == len(set(out["seen"]))                   # nothing is shown twice
    assert out["answer"] == "It uses 8 heads [E1]." and out["citations"] == ["E1"]
    assert out["ledger_tokens"] <= 4000 and len({e["id"] for e in out["ledger"]}) == len(out["ledger"])


def test_budget_round_cap_and_guards(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst import build_searchfirst_graph
    keep_all = {"decisions": [{"hit": f"H{i}", "action": "expand", "how": "section"} for i in range(1, 9)],
                "next_searches": [{"keyphrases": ["another angle"]}], "done": False}
    llm = Scripted(script=[_plan(), keep_all, AIMessage("x [E1]")])      # eight section expansions, small budget
    out = research(build_searchfirst_graph(corpus, llm, max_rounds=1), "How does attention work?", context_tokens=1500)
    assert 0 < out["ledger_tokens"] <= 1500 and out["expansions"] <= 8
    more = lambda q: {"decisions": [], "next_searches": [{"keyphrases": [q]}], "done": False}
    llm = Scripted(script=[_plan(), more("angle one"), more("angle two"), AIMessage("x [E1]")])   # round cap
    out = research(build_searchfirst_graph(corpus, llm, max_rounds=2), "How does attention work?", context_tokens=6000)
    assert out["rounds"] == 2 and not llm.script and out["ledger"]
    # nothing kept: the best passages are used anyway; a figure question gets its image
    llm = Scripted(script=[_plan(papers=["RAPTOR"], needs_image=True), {"decisions": [], "done": True}, AIMessage("Tree [E1].")])
    out = research(build_searchfirst_graph(corpus, llm), "Show me the figure of RAPTOR's tree construction.")
    assert any(e["kind"] == "asset" and e["doc_id"] == "2401.18059" for e in out["ledger"])


def test_analysis_only_accepts_ids_on_screen():
    from pydantic import ValidationError
    from sar.agent.searchfirst import analysis_schema, visual_kinds
    S = analysis_schema(["H1", "H2"])
    assert S(decisions=[{"hit": "H2", "action": "keep"}], done=True).decisions[0].hit == "H2"
    with pytest.raises(ValidationError):
        S(decisions=[{"hit": "[H1] chunk, 349 tok", "action": "keep"}], done=True)
    assert visual_kinds("Show me the figure of X", False) == ["figure", "chart"]
    assert visual_kinds("From the results table, how ...", True) == ["table"] and visual_kinds("How many heads?", False) is None


def test_every_named_paper_gets_a_slot(corpus):
    from sar.agent.searchfirst_tools import Toolbox
    docs = ["2004.04906", "2004.12832", "2112.09118"]
    hits = Toolbox(corpus).search(["how queries and documents are represented"], papers=docs, k=10)
    assert all(sum(h["doc_id"] == d and h["kind"] == "chunk" for h in hits) >= 2 for d in docs)


def test_missing_paper(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst import build_searchfirst_graph
    llm = Scripted(script=[_plan(papers=["Mamba"]), {"decisions": [], "done": True}, AIMessage("The Mamba paper is not in the collection.")])
    out = research(build_searchfirst_graph(corpus, llm), "What learning-rate schedule does the Mamba paper use?")
    assert out["ledger"] == [] and "Not in the collection: Mamba" in str(llm.seen[-1][-1].content)


# ---------------------------------------------------------------- the three fixes of 2026-12-18
def test_done_is_rechecked_until_the_asked_values_are_confirmed(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst import build_searchfirst_graph
    early = {"decisions": [{"hit": "H1", "action": "keep"}], "done": True,
             "found": [{"asked": "patch size", "value": "32"}, {"asked": "position embeddings", "value": ""}]}
    llm = Scripted(script=[_plan(searches=[{"subject": "ViT", "keyphrases": ["patch size"]}], papers=["ViT"]), early, {**early, "decisions": []}, AIMessage("x [E1]")])
    out = research(build_searchfirst_graph(corpus, llm), "What patch size and what kind of position embeddings does ViT use?")
    assert out["rounds"] == 2 and not llm.script                        # one extra search, then "done" is accepted
    assert any("position embeddings" in q and q != out["question"] for q in out["asked"])
    assert any("recheck" in n for t in out["trace"] if t["node"] == "explore" for n in t["notes"])


def test_confirmed_values_need_no_second_search():
    from sar.agent.searchfirst import unconfirmed
    ev = [{"text": "we employ $h = 8$ heads"}, {"text": "The base model has 8 heads."}, {"text": "16 × 16 patches"}]
    assert unconfirmed([{"asked": "heads", "value": "8 heads"}], [ev[1], ev[1]]) == []
    assert unconfirmed([{"asked": "heads", "value": "8 heads"}], ev) == []                   # "$h = 8$ heads" counts too
    assert unconfirmed([{"asked": "heads", "value": "8 heads"}], ev[1:]) == ["heads"]       # only one passage states it
    assert unconfirmed([{"asked": "heads", "value": "8"}], [ev[1], {"text": "128 tokens"}]) == ["heads"]
    assert unconfirmed([{"asked": "patch", "value": ""}], ev) == ["patch"]


@pytest.mark.parametrize("q,name,want", [
    ("How were the data changed to test whether FourCastNet can forecast cyclones?", "FourCastNet", True),
    ("Which papers that use BERT report SQuAD results?", "BERT", True),
    ("What do evaluations of GraphCast find?", "GraphCast", True),
    ("Which datasets are used to evaluate DPR?", "DPR", False),
    ("What patch size does ViT use?", "ViT", False),
    ("What tests of the FourCastNet paper are reported?", "FourCastNet", False),
    ("Summarise the ablation studies in the ColBERT paper.", "ColBERT", False)])
def test_studied_by_others(q, name, want):
    from sar.agent.searchfirst import studied_by_others
    assert studied_by_others(q, name) is want


def test_studied_name_is_a_query_term_not_a_paper_hint(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst import build_searchfirst_graph
    if "2410.14932" not in corpus.documents:
        pytest.skip("needs the 100-paper library")
    q = "How were the training data changed to test whether FourCastNet can forecast gray swan tropical cyclones?"
    llm = Scripted(script=[_plan(searches=[{"keyphrases": ["training without strong tropical cyclones"]}], papers=["FourCastNet"]),
                           {"decisions": [], "done": True}, AIMessage("x [E1]")])
    g = build_searchfirst_graph(corpus, llm, max_rounds=1)
    out = research(g, q)
    assert out["hints"]["papers"] == [] and out["hints"]["studied"] == ["2202.11214"]
    shown = [r.split("#")[0] for r in out["seen"] if "#" in r]
    assert shown.count("2202.11214") <= 2 and "2410.14932" in shown


def test_uncited_answer_is_rewritten_once_then_marked(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst import build_searchfirst_graph
    keep = {"decisions": [{"hit": "H1", "action": "keep"}], "done": True}
    ask = lambda *answers: research(build_searchfirst_graph(corpus, Scripted(script=[_plan(), keep, *map(AIMessage, answers)]),
                                                            max_rounds=1), "How many heads does the Transformer use?")
    out = ask("Eight heads.", "Eight heads [E1].")
    assert out["answer"] == "Eight heads [E1]." and out["citations"] == ["E1"] and out["uncited"] is False
    out = ask("Eight heads.", "Still eight [E77].")
    assert out["uncited"] is True and "Uncited" in out["answer"] and "[E77]" not in out["answer"]
    assert ask("Eight heads [E1, E1].")["citations"] == ["E1"]


# ---------------------------------------------------------------- keyphrase searches (2026-12-19)
def test_searches_are_keyphrases_not_questions():
    from sar.agent.searchfirst import search_text, to_keyphrases
    assert to_keyphrases("What patch size does Vision Transformer (ViT) use?") == "patch size Vision Transformer ViT"
    assert to_keyphrases("What is the patch size used in ViT as described in H5?") == "patch size ViT"
    assert to_keyphrases("learnable 1D position embeddings") == "learnable 1D position embeddings"
    assert to_keyphrases("Masked LM, next sentence prediction [E3]") == "Masked LM, next sentence prediction"
    assert search_text({"subject": "ViT", "keyphrases": ["patch size", "position embeddings", "ViT"]}) == "ViT patch size position embeddings"
    assert search_text({"subject": "ViT", "keyphrases": []}) == ""
    q = "How does the tree construction in RAPTOR affect the QuALITY results?"         # guesses are limited to one per search
    assert search_text({"subject": "RAPTOR", "keyphrases": ["tree construction", "phylogenetic alignment", "gene families"]}, q
                       ) == "RAPTOR tree construction phylogenetic alignment"


def test_question_is_kept_and_missing_parts_become_keyphrases(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst import build_searchfirst_graph
    llm = Scripted(script=[_plan(searches=[{"subject": "ViT", "keyphrases": ["What patch size does ViT use?"]}], papers=["ViT"]),
                           {"decisions": [{"hit": "H1", "action": "keep"}], "missing": ["Which position embeddings does it use?"],
                            "done": False},
                           {"decisions": [], "done": True}, AIMessage("x [E1]")])
    q = "What patch size and position embeddings does ViT use?"
    asked = research(build_searchfirst_graph(corpus, llm, max_rounds=2), q)["asked"]
    assert asked == [q, "ViT patch size ViT", "position embeddings"]


def test_named_papers_keeps_every_name_not_only_the_x_paper(corpus):
    from sar.agent.searchfirst import named_papers
    if "2306.12873" not in corpus.documents:
        pytest.skip("needs the 100-paper library")
    q = "What does FuXi say about GraphCast, and what did the GraphCast paper itself report?"
    assert set(named_papers(corpus, q)) == {"2306.12873", "2212.12794"}


def test_summary_cites_do_not_count_as_read():
    from sar.agent.searchfirst import _read_refs
    led = [{"kind": "summary", "cites": ["a#s1#0", "a#s2#0"]}, {"kind": "chunk", "cites": ["a#s3#0"]}]
    assert _read_refs(led) == {"a#s3#0"}
