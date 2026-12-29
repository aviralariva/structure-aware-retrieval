"""Retrieval tests on the built records; skipped when data/store/records is absent."""
import pathlib

import pytest

from sar.retrieval import Corpus, Intent, Scope, retrieve
from sar.retrieval.index import BM25, tokenize
from sar.retrieval.ops import pack, Item

REC = pathlib.Path(__file__).resolve().parents[1] / "data/store/records"


def test_tokenize_and_bm25():
    assert tokenize("The Transformers use attention heads") == ["transformer", "attention", "head"]
    bm = BM25(["attention heads in transformers", "residual blocks", "attention attention"])
    s = bm.scores("attention head")
    assert max(s, key=s.get) == 0


def test_pack_respects_budget_and_dedup():
    items = [Item("chunk", "a", "d", "x", "t", 400, 0.9, ("d", 2), ["a"]),
             Item("section", "s", "d", "x", "t", 500, 0.8, ("d", 1), ["a", "b"]),
             Item("chunk", "b", "d", "x", "t", 300, 0.7, ("d", 3), ["b"])]
    packed, over = pack(items, 800)
    assert sum(i.tokens for i in packed) <= 800
    assert [i.ref for i in packed] == ["a", "b"]          # reading order
    assert [i.ref for i in over] == ["s"]


@pytest.fixture(scope="module")
def corpus():
    if not (REC / "chunks.jsonl").exists():
        pytest.skip("records not built")
    return Corpus.load(REC)


def test_alias_scopes_to_paper(corpus):
    ev = retrieve(corpus, "How many attention heads does the base Transformer use?")
    assert ev.intent == Intent.LOOKUP and ev.doc_ids == ["1706.03762"]
    assert any("8" in i.text and "head" in i.text.lower() for i in ev.items)


def test_budget_never_exceeded(corpus):
    from sar.retrieval import Budget
    for q in ["Give me a section-by-section summary of the Llama 2 paper.",
              "Compare how DPR, ColBERT and Contriever represent queries and documents."]:
        ev = retrieve(corpus, q, budget=Budget(context_tokens=3000, summary_window=8000))
        assert ev.tokens <= 3000 * 1.05
        for t in ev.trace:
            if t.get("step") == "rolling_summary":
                assert t["max_prompt_tokens"] <= 8000


def test_visual_returns_image(corpus):
    ev = retrieve(corpus, "Describe the Transformer architecture figure")
    assert ev.intent == Intent.VISUAL and ev.assets[0]["asset_id"] == "1706.03762:fig1"


def test_negative(corpus):
    ev = retrieve(corpus, "What learning-rate schedule does the Mamba paper use?")
    assert not ev.answerable


def test_scope_filter(corpus):
    ev = retrieve(corpus, "contrastive learning", scope=Scope(year_min=2024, year_max=2024))
    assert ev.items and all(corpus.documents[d]["year"] == 2024 for d in ev.doc_ids)
