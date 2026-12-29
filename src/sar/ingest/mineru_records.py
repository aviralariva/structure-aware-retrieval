"""MinerU adapter, load-time part: turns the MinerU-specific parts of stored records into the neutral fields the
core reads, in memory (the stored records stay as built, so existing libraries load without parsing PDFs again).

  table HTML (content_html)        -> rows: list of rows of cell texts
  quality flag 'truncated_html'    -> table_flags: ['truncated'];  no HTML at all -> ['empty']
  content_html                     -> table_text: the table as printed by the parser (shown to the model as before)

Nothing outside the adapter should read content_html or MinerU's flag names.
"""
from __future__ import annotations

from sar.retrieval.tables import rows_of


def normalize_asset(a: dict) -> dict:
    """Add the neutral table fields to one asset record (idempotent); other parsers write them directly."""
    if a.get("kind") != "table" or "rows" in a:
        return a
    h = a.get("content_html") or ""
    a["rows"] = rows_of(h) if h and h != "None" else []
    flags = ["truncated"] if "truncated_html" in (a.get("quality_flags") or []) else []
    if not h.strip() or h == "None":
        flags.append("empty")
    a["table_flags"] = flags
    a["table_text"] = h if h and h != "None" else ""      # the table as the parser printed it (here: HTML)
    return a
