"""Table helpers used when the records are loaded (the records themselves are not changed).

table_rows(asset)         the table's rows (neutral field 'rows'; the MinerU adapter fills it from the HTML at load)
table_index_text(asset)   the table's header row and row names, added to what the asset index searches, so a search for a
                          column ("parameters") finds a table whose caption never names it
table_parse_flags(asset)  how the parse of a table went wrong: 'garbled' (bracket glyphs, control characters, doubled
                          digits), 'merged' (several rows' numbers in one cell), 'truncated' (flagged at ingest), 'empty'.
                          A flagged table's image is the reliable source; the agent attaches it when the table is opened.
"""

from __future__ import annotations

import html as _html
import re

_CELL = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S)
_ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
_GARBLED = re.compile(r"[\uf8e0-\uf8ff\x00-\x08\x0b-\x1f\ufffd]|××|,,")
_NUMSEQ = re.compile(r"(?:^|\s)[-+]?\d+(?:\.\d+)?%?(?:\s+(?:±\s*)?[-+]?\d+(?:\.\d+)?%?){2,}(?:\s|$)")
_PM = re.compile(r"±\s*\d+(?:\.\d+)?")
_NUM = re.compile(r"\d+(?:\.\d+)?")


def _clean(cell: str) -> str:
    return " ".join(_html.unescape(re.sub(r"<[^>]+>", " ", cell)).split())


def rows_of(html: str) -> list[list[str]]:
    return [[_clean(c) for c in _CELL.findall(tr)] for tr in _ROW.findall(html or "")]


def table_rows(asset: dict) -> list[list[str]]:
    """A table record's rows (the neutral field; rows with no text left out)."""
    return [r for r in asset.get("rows") or [] if any(r)]


def table_index_text(asset: dict, max_words: int = 80) -> str:
    """Header row (the first row with text in most cells, plus the row before it when that one is a group header) and
    the first cell of every other row, deduplicated, capped at max_words words."""
    if asset.get("kind") != "table":
        return ""
    rows = table_rows(asset)
    if not rows:
        return ""
    head_i = next((i for i, r in enumerate(rows[:3]) if sum(bool(x) for x in r) >= max(2, len(r) // 2)), 0)
    parts = [x for r in rows[: head_i + 1] for x in r if x]
    parts += [r[0] for r in rows[head_i + 1:] if r and r[0] and not _NUM.fullmatch(r[0].replace(",", ""))]
    words, seen = [], set()
    for p in parts:
        for w in p.split():
            if w.lower() not in seen:
                seen.add(w.lower())
                words.append(w)
    return " ".join(words[:max_words])


def table_parse_flags(asset: dict) -> list[str]:
    """Generic checks on the cells (any parser), plus the flags the adapter set (truncated, empty)."""
    if asset.get("kind") != "table":
        return []
    flags = list(asset.get("table_flags") or [])
    if "empty" in flags:
        return flags
    cells = [c for r in asset.get("rows") or [] for c in r]
    if "table_flags" not in asset and not table_rows(asset):
        return flags + ["empty"]                    # a record from another parser with a table and no rows
    if _GARBLED.search(" ".join(cells)):
        flags.append("garbled")
    merged = [c for c in cells if _NUMSEQ.search(c) and not re.search(r"[A-Za-z]{3,}", c)
              and len(_NUM.findall(_PM.sub("", c))) >= 3]
    if len(merged) >= 2:
        flags.append("merged")
    return flags
