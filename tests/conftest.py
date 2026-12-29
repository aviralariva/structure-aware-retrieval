"""Tests that need the locally built paper library (data/store/records, built from MinerU output of the papers,
which are not in the repository) carry the marker needs_library. On a clean checkout they are skipped with a
visible reason; `pytest -m "not needs_library"` runs only the self-contained tests (Markdown sample library,
synthetic records, scripted models)."""
from pathlib import Path

import pytest

LIBRARY = Path(__file__).resolve().parents[1] / "data" / "store" / "records"
# modules whose `corpus`/`corpora` fixture loads the paper library (test_markdown_adapter builds its own)
_LIBRARY_MODULES = {"test_complex_eval", "test_retrieval", "test_tables", "test_agent", "test_searchfirst_v3", "test_answer_now",
                    "test_searchfirst_v2", "test_searchfirst"}
_LIBRARY_TESTS = {"test_stripped_corpus_still_answers"}


def pytest_collection_modifyitems(config, items):
    have = (LIBRARY / "chunks.jsonl").exists()
    for item in items:
        mod = item.module.__name__.rsplit(".", 1)[-1]
        uses = {"corpus", "corpora"} & set(getattr(item, "fixturenames", ()))
        if mod == "test_complex_eval" or (mod in _LIBRARY_MODULES and uses) or item.name in _LIBRARY_TESTS:
            item.add_marker(pytest.mark.needs_library)
            if not have:
                item.add_marker(pytest.mark.skip(reason="needs_library: paper library data/store/records not built "
                                                        "(papers and parsed text are not in the repository)"))
