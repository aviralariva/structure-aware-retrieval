"""A second adapter (plain Markdown) with other metadata than research papers: the core (store, filters, tools, agent)
works on its records unchanged; metadata is inherited; an enforced access filter cannot be bypassed."""
from pathlib import Path

import pytest

from sar.agent.graph_tools import GraphTools
from sar.agent.nodestore import TreeStore
from sar.agent.searchfirst_tools import Toolbox, table_snippet, table_rows_of
from sar.ingest.markdown import build_folder
from sar.retrieval.filters import FilterError, evaluate, validate
from sar.retrieval.index import Corpus
from sar.retrieval.ops import Summarizer, search_chunks
from sar.retrieval.spec import Mix, Scope

SAMPLE = Path(__file__).parent / "data" / "md_sample"
PUBLIC = {"field": "access_group", "in": ["public"]}


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    out = build_folder(SAMPLE, tmp_path_factory.mktemp("md"), SAMPLE / "metadata.yaml")
    return Corpus.load(out)


def test_records_and_inheritance(corpus):
    assert set(corpus.documents) == {"handbook", "deploy", "reisekosten"}
    sec = corpus.section("handbook", "s3.1")                 # Band B exceptions, under 'Salary bands {access_group=hr}'
    assert sec["meta"]["access_group"] == "hr" and sec["meta"]["department"] == "hr"
    c = corpus.chunk_by_id["handbook#s1.1#0"]                # sick leave: inherits the document's values
    assert c["meta"] == {**c["meta"], "doc_id": "handbook", "department": "hr", "language": "en", "access_group": "public"}
    assert corpus.chunk_by_id["reisekosten#s2#0"]["meta"]["language"] == "en"     # section overrides the document
    assert corpus.chunk_by_id["reisekosten#s1#0"]["meta"]["language"] == "de"
    t = corpus.asset_by_id["handbook:tab1"]
    assert t["rows"][0] == ["Band", "Minimum", "Maximum"] and t["meta"]["access_group"] == "hr"
    assert "content_html" not in t                           # no MinerU fields anywhere


def test_filter_expression_and_shorthands(corpus):
    sch = corpus.schema
    de = search_chunks(corpus, "Kilometer Hotel", Scope(filter={"field": "language", "eq": "de"}), Mix(), k=10)
    assert de and all(corpus.chunk_by_id[h.chunk_id]["meta"]["language"] == "de" for h in de)
    both = Scope(doc_ids=["handbook", "deploy"], filter={"and": [{"field": "doc_type", "in": ["runbook"]},
                                                                  {"not": {"field": "version", "range": [None, 5]}}]})
    hits = search_chunks(corpus, "rollback", both, Mix(), k=10)
    assert hits and {corpus.chunk_by_id[h.chunk_id]["doc_id"] for h in hits} == {"deploy"}
    assert evaluate({"field": "version", "range": [3, 3]}, corpus.documents["handbook"]["meta"], "document", sch)
    with pytest.raises(FilterError, match="unknown field 'dept'.*department"):
        validate({"field": "dept", "eq": "hr"}, sch)
    with pytest.raises(FilterError, match="not allowed; allowed: en, de"):
        validate({"field": "language", "eq": "fr"}, sch)
    with pytest.raises(FilterError, match="unknown field 'access_group'"):  # the model may not name enforced fields
        validate({"field": "access_group", "eq": "hr"}, sch)
    assert validate({"field": "access_group", "eq": "hr"}, sch, caller=True)
    assert "access_group" not in sch.describe() and "department" in sch.describe()


def test_toolbox_filter_argument(corpus):
    box = Toolbox(corpus, Summarizer(None))
    hits = box.search(["leave days"], filter={"field": "department", "eq": "hr"}, k=10, n_assets=1, n_papers=1)
    assert hits and {h["doc_id"] for h in hits} == {"handbook"}
    with pytest.raises(FilterError):
        box.search(["leave"], filter={"field": "access_group", "eq": "public"})


def test_enforced_access_cannot_be_bypassed(corpus):
    view = corpus.restrict(PUBLIC)
    assert view is corpus.restrict(PUBLIC)                    # cached per rule
    assert ("handbook", "s3") not in view.sections and ("handbook", "s3.1") not in view.sections
    assert "handbook:tab1" not in view.asset_by_id and "deploy#s3#0" not in view.chunk_by_id
    # search
    hits = search_chunks(view, "salary band exceptions CFO approval", Scope(), Mix(), k=20)
    assert not any("#s3" in h.chunk_id and h.chunk_id.startswith("handbook") for h in hits)
    box = Toolbox(view, Summarizer(None))
    found = box.search(["salary bands", "vault credentials", "rollback"], k=20, n_assets=4, n_papers=3)
    assert found and not any(h["ref"].startswith(("handbook#s3", "deploy#s3")) or h["ref"] == "handbook:tab1"
                             for h in found)
    # read by id, outline, paper card
    gt = GraphTools(TreeStore(view), box)
    notes, items = gt.read(["handbook/s3", "handbook#s3.1#0", "handbook:tab1", "deploy/s3"], room=4000, cap=2000)
    assert not items and all("unknown" in n or "not" in n for n in notes)
    outline = gt.outline("handbook")
    assert "Salary" not in outline and "Leave" in outline
    assert "64000" not in view.cards[view.doc_order.index("handbook")]
    # the full corpus still has it (the caller with the right group sees it)
    hr = corpus.restrict({"field": "access_group", "in": ["public", "hr"]})
    assert ("handbook", "s3.1") in hr.sections and ("deploy", "s3") not in hr.sections


def test_table_snippet_on_neutral_rows(corpus):
    t = corpus.asset_by_id["deploy:tab1"]
    s = table_snippet(t["caption"], table_rows_of(t), "web rollback time", 420)
    assert s.split("\n")[1] == "Service | Max rollback time | Owner" and "web | 15 min | frontend" in s


def test_v3_agent_runs_on_markdown_with_enforced_access(corpus):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2, load_v2
    from tests.test_searchfirst_v3 import _Flex
    s, r = load_v2("config/searchfirst_v3.yaml")
    s = {**s, "read_abstracts": False, "read_before_search": False, "snippets_are_leads": False, "answer_continue": False,
         "k": 10, "max_rounds": 2, "top_full": 3, "table_snippets": True}
    llm = _Flex(script=[], seen=[])
    g = build_searchfirst_v2(corpus, llm, settings=s, roles=r, enforce=PUBLIC)
    out = research(g, "How many days of annual leave do staff get, what are the salary bands and who approves "
                      "Band B exceptions?", context_tokens=6000)
    refs = {e["ref"] for e in out["ledger"]}
    assert any(x.startswith("handbook#s1") for x in refs)     # the visible part was found and read
    assert not any(x.startswith("handbook#s3") or x.startswith("handbook/s3") or x == "handbook:tab1" for x in refs)
    seen = " ".join(str(m.content) for call in llm.seen for m in call)
    assert "64000" not in seen and "CFO" not in seen and "access_group" not in seen
    # control: without the access rule the same run does reach the salary section, so the check above is not empty
    llm0 = _Flex(script=[], seen=[])
    research(build_searchfirst_v2(corpus, llm0, settings=s, roles=r),
                    "How many days of annual leave do staff get, what are the salary bands and who approves "
                    "Band B exceptions?", context_tokens=6000)
    seen0 = " ".join(str(m.content) for call in llm0.seen for m in call)
    assert "64000" in seen0 or "CFO" in seen0


class _FilterPlan:
    """Scripted model: plans one search with the given filter conditions, then stops."""

    def __init__(self, filters, keyphrases):
        from tests.test_searchfirst_v3 import _Flex
        self.filters, self.kp = filters, keyphrases
        outer = self

        class M(_Flex):
            def with_structured_output(self, schema, **kw):
                from langchain_core.runnables import RunnableLambda

                def run(messages):
                    self.seen.append(messages)
                    if schema.__name__.startswith("SearchPlan"):
                        outer.plan_fields = set(schema.model_fields)
                        return schema(why="plan", searches=[{"subject": "", "keyphrases": outer.kp}], papers=[],
                                      filters=outer.filters)
                    return schema(why="enough", found=[], actions=[{"tool": "done"}], done=True)
                return RunnableLambda(run)
        self.llm = M(script=[], seen=[])


def _run_filters(corpus, filters, keyphrases, question):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2, load_v2
    s, r = load_v2("config/searchfirst_v3.yaml")
    s = {**s, "read_abstracts": False, "read_before_search": False, "snippets_are_leads": False,
         "answer_continue": False, "k": 10, "max_rounds": 1, "top_full": 2, "schema_filters": True}
    fp = _FilterPlan(filters, keyphrases)
    out = research(build_searchfirst_v2(corpus, fp.llm, settings=s, roles=r, enforce=PUBLIC), question,
                   context_tokens=6000)
    plan_prompt = fp.llm.seen[0][0].content
    notes = [c for e in out.get("notebook") or [] for c in e.get("calls", [])]
    return out, plan_prompt, notes, fp


def test_plan_filters_from_schema_applied(corpus):
    out, prompt, notes, fp = _run_filters(corpus, [{"field": "language", "op": "is", "value": "de"}],
                                          ["Hotel Kilometer"], "Wie werden Hotelkosten erstattet?")
    assert "filters" in fp.plan_fields and "- language (str, per document)" in prompt
    assert "access_group" not in prompt                         # enforced: never offered
    refs = {e["ref"] for e in out["ledger"]}
    assert refs and all(r.startswith("reisekosten#s1") for r in refs)          # only the German section
    assert "plan filter: language is de" in notes


def test_plan_filter_relaxed_when_empty_and_bad_values_dropped(corpus):
    out, _, notes, _ = _run_filters(corpus, [{"field": "doc_type", "op": "is", "value": "runbook"},
                                             {"field": "language", "op": "is", "value": "de"},
                                             {"field": "language", "op": "is", "value": "fr"}],
                                    ["rollback"], "How fast must a rollback finish?")
    assert any("language is 'fr'" in n or "'fr'" in n and "dropped" in n for n in notes)
    assert any(n.startswith("filter doc_type is runbook and language is de found nothing; searched with "
                            "doc_type is runbook") for n in notes)
    assert {e["ref"].split("#")[0] for e in out["ledger"]} == {"deploy"}
