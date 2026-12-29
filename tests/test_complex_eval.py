"""The multi-section eval set (eval/cases_complex.src.yaml) and its scorer (score_complex)."""
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
pytestmark = pytest.mark.skipif(not (ROOT / "data/store/records/chunks.jsonl").exists(), reason="no record store")


@pytest.fixture(scope="module")
def built(monkeypatch_module=None):
    import os
    from build_complex_cases import build
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        data, errors = build(yaml.safe_load(open("eval/cases_complex.src.yaml")))
    finally:
        os.chdir(cwd)
    return data, errors


def test_every_quote_is_in_its_paper_and_cases_need_several_sections(built):
    data, errors = built
    assert errors == []
    cases = data["cases"]
    assert len(cases) >= 12
    for c in cases:
        assert len(c["gold_docs"]) >= 2, c["id"]
        assert len(c["gold_sections"]) >= 3, c["id"]
        assert len({e["doc_id"] for e in c["evidence"]}) >= 2, c["id"]
    cats = Counter(c["category"] for c in cases)
    assert all(cats[k] >= 2 for k in ("claim_vs_test", "method_comparison", "numbers_alignment", "limitations",
                                       "cross_domain", "citation_chain")), cats
    new = {"immunology", "metagenomics", "meteorology"}
    assert sum(bool(new & set(c["domains"])) for c in cases) >= 4
    assert new | {"ml"} <= {d for c in cases for d in c["domains"]}


def test_reference_answers_contain_every_point(built):
    from sar.eval.score import item_hit
    for c in built[0]["cases"]:
        missed = [p for p in c["must_include"] if not item_hit(p, c["reference_answer"])["hit"]]
        assert not missed, (c["id"], missed)


def _rec(answer, evidence, cited=None):
    return {"final": {"answer": answer, "citations": cited if cited is not None else [e["id"] for e in evidence]},
            "steps": [{"node": "explore", "seconds": 1, "data": {"added": evidence, "tool_calls": [],
                                                                  "over_budget": []}}]}


def _evidence_for(case, only_doc=None):
    ev, n = [], 0
    for p in case["evidence"]:
        if only_doc and p["doc_id"] != only_doc:
            continue
        n += 1
        ref = p.get("asset_id") or p["chunk_ids"][0]
        ev.append({"id": f"E{n}", "kind": "asset" if p.get("asset_id") else "chunk", "ref": ref, "cites": [ref],
                   "doc_id": p["doc_id"], "breadcrumb": "", "text": ""})
    return ev


def test_complete_needs_every_point_and_its_section(built):
    from sar.eval.score import score_complex
    case = next(c for c in built[0]["cases"] if c["id"] == "X20")
    good = score_complex(case, _rec(case["reference_answer"], _evidence_for(case)))
    assert good["point_recall"] == 1.0 and good["gold_section_recall_evidence"] == 1.0
    assert good["gold_section_recall_cited"] == 1.0 and good["complete"]
    # right answer, but only one paper read: points from the other paper are not grounded
    half = score_complex(case, _rec(case["reference_answer"], _evidence_for(case, only_doc="1806.07810")))
    assert half["point_recall"] == 1.0 and not half["complete"]
    assert half["gold_section_recall_evidence"] < 0.5
    # everything read, answer says little
    thin = score_complex(case, _rec("VirFinder is a tool.", _evidence_for(case)))
    assert thin["point_recall"] < 0.3 and not thin["complete"]


def test_summary_cites_count_as_read_but_not_direct(built):
    from sar.eval.score import score_complex
    case = next(c for c in built[0]["cases"] if c["id"] == "X21")
    refs = [p["chunk_ids"][0] for p in case["evidence"]]
    summ = [{"id": "E1", "kind": "summary", "ref": "summary:x", "cites": refs, "doc_id": "2212.12794",
             "breadcrumb": "", "text": ""}]
    s = score_complex(case, _rec(case["reference_answer"], summ))
    assert s["gold_section_recall_evidence"] == 1.0 and s["gold_section_recall_direct"] == 0.0
    assert s["complete"]


def test_ref_section():
    from sar.eval.score import ref_section
    assert ref_section("2212.12794#s3.2#1") == ("2212.12794", "s3.2")
    assert ref_section("2004.04906:tab2", {"2004.04906:tab2": ("2004.04906", "s5")}) == ("2004.04906", "s5")
    assert ref_section("nothing", {}) is None


def test_point_supported_by_evidence_outside_gold_section(built):
    from sar.eval.score import score_complex
    case = next(c for c in built[0]["cases"] if c["id"] == "X20")
    other = [{"id": "E1", "kind": "chunk", "ref": "1806.07810#s1#1", "cites": ["1806.07810#s1#1"], "doc_id": "1806.07810",
              "breadcrumb": "", "text": "Note that the optimal k-mer length is 8 in VirFinder; the motif length is 10."}]
    s = score_complex(case, _rec("VirFinder's optimal k-mer length is 8; DeepVirFinder motif length 10.", other))
    p = next(x for x in s["points"] if x["point"].startswith("optimal k-mer"))
    assert p["found"] and not p["section_read"] and p["in_evidence"] and p["supported"]
    bare = score_complex(case, _rec("VirFinder's optimal k-mer length is 8; DeepVirFinder motif length 10.", []))
    assert bare["points_unsupported"] and not bare["complete"]


def test_norm_treats_kappa_as_k():
    from sar.eval.score import norm
    assert norm("NF-κB and STAT1") == norm("NF-kB and STAT1") == norm("NF\u2011κB and STAT1")
