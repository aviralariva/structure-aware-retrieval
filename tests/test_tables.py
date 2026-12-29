"""Table improvements of 2026-12-23: header-row index, parse flags, map markers, flagged-table images, read-first
over earlier hits."""
import pytest

from sar.ingest.mineru_records import normalize_asset
from sar.retrieval import tables as _t
from tests.test_agent import REC


# MinerU records go through the load-time adapter first (HTML -> neutral rows), as Corpus does
def table_parse_flags(a):
    return _t.table_parse_flags(normalize_asset(dict(a)))


def table_index_text(a):
    return _t.table_index_text(normalize_asset(dict(a)))

GARBLED = {"kind": "table", "content_html": "<table><tr><td>layer</td><td>18-layer</td></tr><tr><td>conv2</td>"
           "<td>\x1433××33,, 6644\x15×2</td></tr></table>"}
MERGED = {"kind": "table", "content_html": "<table><tr><td>z</td><td>6 12 18 24</td><td>232.8 469.2 667.2 893.7</td>"
          "<td>273.4 329.5 543.0 494.8</td></tr></table>"}
CLEAN = {"kind": "table", "content_html": "<table><tr><td>Method</td><td>Params (M)</td><td>RMSE</td></tr>"
         "<tr><td>ClimaX</td><td>107</td><td>687.0</td></tr><tr><td>Ours</td><td>2.8</td><td>478.7 ± 48.3</td></tr></table>"}


def test_parse_flags():
    assert table_parse_flags(GARBLED) == ["garbled"]
    assert table_parse_flags(MERGED) == ["merged"]
    assert table_parse_flags(CLEAN) == []
    assert table_parse_flags({**CLEAN, "quality_flags": ["truncated_html"]}) == ["truncated"]
    assert table_parse_flags({"kind": "table", "content_html": ""}) == ["empty"]
    assert table_parse_flags({"kind": "chart"}) == []
    # another parser writes neutral rows directly; the same checks apply
    assert _t.table_parse_flags({"kind": "table", "rows": [["a", "6 12 18 24"], ["b", "1.0 2.0 3.0"]]}) == ["merged"]
    assert _t.table_parse_flags({"kind": "table", "rows": []}) == ["empty"]


def test_index_text_has_header_and_row_names_not_values():
    t = table_index_text(CLEAN)
    assert "Params" in t and "ClimaX" in t and "Ours" in t and "687.0" not in t and "107" not in t
    assert table_index_text({"kind": "chart", "content_html": "<table/>"}) == ""


@pytest.fixture(scope="module")
def corpora():
    if not (REC / "assets.jsonl").exists():
        pytest.skip("records not built")
    from sar.retrieval.index import Corpus
    from sar.retrieval.index import _load
    d = REC
    parts = [_load(d / f) for f in ("documents.jsonl", "sections.jsonl", "chunks.jsonl", "assets.jsonl", "references.jsonl")]
    if "2404.10024:tab1" not in {a["asset_id"] for a in parts[3]}:
        pytest.skip("needs the 100-paper library")
    return {m: Corpus(*parts, table_index=m) for m in ("caption", "headers")}


def test_header_index_finds_a_table_by_a_column_name_only(corpora):
    from sar.agent.searchfirst_tools import Toolbox
    ranks = {}
    for m, c in corpora.items():
        hs = Toolbox(c).search(["ClimODE parameters million model size"], papers=["2404.10024"], k=40, n_assets=3,
                               asset_kinds=["table"], n_papers=0)
        ranks[m] = "2404.10024:tab1" in {h["ref"] for h in hs}
    assert ranks == {"caption": False, "headers": True}
    assert corpora["headers"].asset_by_id["1512.03385:tab1"]["parse_flags"] == ["garbled"]


def test_map_markers_name_section_tables_and_skip_read_ones():
    from sar.agent.searchfirst_v2 import table_markers
    tabs = {("p1", "s2"): [{"asset_id": "p1:tab1", "label": "Table 1",
                            "caption": "Table 1: Overview of current deep learning methods for weather forecasting."}]}
    view = ("  [p1/s2] 2 RELATED WORKS (section, 597 tok, 2 hits)\n    [p1#s2#0] passage 1 (passage, 368 tok, 1 hit)\n"
            "        [H61] snippet text")
    text = {"p1#s2#0": "before [Table 1: Overview of current deep learning methods.] after"}
    out = table_markers(view, tabs, text.get, set())
    lines = out.split("\n")
    assert lines[0].endswith("· tables: p1:tab1 Table 1: Overview of current deep learning methods for we…")
    assert lines[1].endswith("· shows Table 1") and lines[2] == "        [H61] snippet text"
    assert table_markers(view, tabs, text.get, {"p1:tab1"}).split("\n")[0] == "  [p1/s2] 2 RELATED WORKS (section, 597 tok, 2 hits)"


def test_flagged_table_in_a_read_brings_its_image(corpora):
    from sar.agent.graph_tools import GraphTools
    from sar.agent.nodestore import TreeStore
    from sar.agent.searchfirst_tools import Toolbox
    c = corpora["headers"]
    sec = c.asset_by_id["1512.03385:tab1"]["section_id"]
    gt = GraphTools(TreeStore(c), Toolbox(c))
    gt.inline_tables = True
    _, items = gt.read([f"1512.03385/{sec}"], room=20000, cap=6000)
    assert not items[0].get("flag_images")
    gt.flag_images = True
    _, items = gt.read([f"1512.03385/{sec}"], room=20000, cap=6000)
    it = items[0]
    if it["kind"] == "summary":
        pytest.skip("section too large to read whole")
    assert it["flag_images"] == [c.asset_by_id["1512.03385:tab1"]["image_path"]]
    assert "parsed badly: garbled; its image is attached" in it["text"]


def test_read_first_can_use_table_text_of_an_earlier_hit():
    from sar.agent.searchfirst_v2 import best_unread_sections

    class St:
        up = {"p1#s2#0": "p1/s2"}

        def get(self, n):
            return {"kind": "section", "tokens": 600} if n == "p1/s2" else None
    hits = [{"ref": "p1#s2#0", "doc_id": "p1", "kind": "passage", "snippet": "backbones such as ViT and UNet",
             "breadcrumb": "ClimODE > 2 Related works"}]
    assert best_unread_sections(hits, ["ClimODE parameters million"], set(), St(), 6000) == []
    assert best_unread_sections(hits, ["ClimODE parameters million"], set(), St(), 6000,
                                extra_text=lambda h: "Method Parameters (M) ClimaX") == ["p1/s2"]
