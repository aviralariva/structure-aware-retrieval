from sar.ingest.headings import looks_mislabelled, ordinal_path, parse_arxiv_stamp, parse_heading


def test_numbered():
    h = parse_heading("3.2.1 Scaled Dot-Product Attention")
    assert (h.number, h.title, h.depth) == ("3.2.1", "Scaled Dot-Product Attention", 3)


def test_trailing_dot():
    h = parse_heading("1. Introduction")
    assert (h.number, h.depth) == ("1", 1)


def test_special():
    assert parse_heading("Abstract").special == "abstract"
    assert parse_heading("ABSTRACT").special == "abstract"
    assert parse_heading("References").depth == 1


def test_letter_only_in_appendix():
    assert parse_heading("A Simple Baseline").number is None
    assert parse_heading("A Simple Baseline", in_appendix=True).number == "A"
    h = parse_heading("B.1 Datasets")
    assert (h.number, h.depth, h.is_appendix_number) == ("B.1", 2, True)


def test_appendix_heading_with_letter():
    h = parse_heading("A Appendix", in_appendix=True)
    assert h.special == "appendix"


def test_ordinal_path():
    assert ordinal_path("3.2.1") == [3, 2, 1]
    assert ordinal_path("B.1") == [102, 1]


def test_mislabelled():
    assert looks_mislabelled("• 1 - Severe safety violations")
    assert looks_mislabelled("llama-2-13b-chat")
    assert looks_mislabelled("Example:")
    assert not looks_mislabelled("Scaled Dot-Product Attention")


def test_arxiv_stamp():
    s = parse_arxiv_stamp("arXiv:1706.03762v7 [cs.CL] 2 Aug 2023")
    assert s == {"arxiv_id": "1706.03762", "version": 7, "primary_category": "cs.CL", "date": "2023-08-02"}
