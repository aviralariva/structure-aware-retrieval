from sar.schema import Asset, Chunk, PageRegion


def test_chunk_roundtrip():
    c = Chunk(
        chunk_id="1706.03762#s3.1#0", doc_id="1706.03762", section_id="s3.1",
        parent_section_id="s3", ancestor_section_ids=["s3"],
        breadcrumb=["3 Model Architecture", "3.1 Encoder and Decoder Stacks"],
        breadcrumb_text="Attention Is All You Need > 3 Model Architecture > 3.1 Encoder and Decoder Stacks",
        ordinal_path=[3, 1], depth=2, section_kind="method", order=7,
        text="Encoder: ...", n_tokens=120, run_in_labels=["Encoder:", "Decoder:"],
        block_keys=["1706.03762:p2:b4", "1706.03762:p2:b5"], page_start=2, page_end=2,
        regions=[PageRegion(page_idx=2, bbox=(0.171, 0.633, 0.828, 0.845))],
        asset_refs=["1706.03762:fig1"], has_equation=True, n_inline_equations=1,
        title="Attention Is All You Need", year=2017,
    )
    assert Chunk.model_validate(c.payload()) == c


def test_asset_full_bbox():
    a = Asset(asset_id="1706.03762:fig1", doc_id="1706.03762", kind="figure", label="Figure 1",
              page_idx=2, bbox_body=(0.322, 0.09, 0.678, 0.498),
              bbox_full=(0.322, 0.09, 0.678, 0.525), section_id="s3")
    assert a.bbox_full[3] > a.bbox_body[3]
