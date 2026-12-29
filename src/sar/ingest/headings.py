"""Heading parsing and arXiv-stamp parsing (docs/data-model.md sections 2 and 4).

MinerU 4.4.0 marks every section heading as level 2, so depth comes from the
section number in the heading text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_NUM_RE = re.compile(r"^(?P<num>(?:\d+|[A-Z])(?:\.\d+)*)\.?\s+(?P<title>\S.*)$")
_SPECIAL = {
    "abstract": "abstract",
    "references": "references",
    "bibliography": "references",
    "acknowledgments": "acknowledgments",
    "acknowledgements": "acknowledgments",
    "acknowledgment": "acknowledgments",
    "acknowledgement": "acknowledgments",
    "appendix": "appendix",
    "appendices": "appendix",
    "contents": "toc",
    "limitations": "limitations",
    "ethics statement": "ethics",
    "broader impact": "ethics",
    "broader impacts": "ethics",
}
_ARXIV_RE = re.compile(
    r"arXiv:(?P<id>\d{4}\.\d{4,5})v(?P<v>\d+)\s*\[(?P<cat>[\w.-]+)\]\s*(?P<date>\d{1,2}\s+\w{3}\s+\d{4})"
)
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


@dataclass
class ParsedHeading:
    raw: str
    number: str | None
    title: str
    depth: int | None          # None = unnumbered, decided by the tree builder
    is_appendix_number: bool
    special: str | None        # abstract / references / acknowledgments / appendix / toc / ...


def parse_heading(raw: str, in_appendix: bool = False) -> ParsedHeading:
    """Parse one heading string.

    A leading single capital letter ("A Simple Approach") counts as an appendix
    number only when `in_appendix` is true or it is followed by sub-numbers
    ("B.1 Datasets").
    """
    text = " ".join(raw.split())
    key = text.lower().rstrip(":. ")
    if key in _SPECIAL:
        return ParsedHeading(text, None, text, 1, False, _SPECIAL[key])
    m = _NUM_RE.match(text)
    if m:
        num, title = m.group("num"), m.group("title")
        is_letter = num[0].isalpha()
        if is_letter and "." not in num and not in_appendix:
            return ParsedHeading(text, None, text, None, False, None)
        special = _SPECIAL.get(title.lower().rstrip(":. "))
        return ParsedHeading(text, num, title, num.count(".") + 1, is_letter, special)
    return ParsedHeading(text, None, text, None, False, None)


def ordinal_path(number: str) -> list[int]:
    """'3.2.1' -> [3, 2, 1]; appendix 'B.1' -> [102, 1]."""
    out = []
    for seg in number.split("."):
        out.append(int(seg) if seg.isdigit() else 100 + ord(seg.upper()) - ord("A") + 1)
    return out


def looks_mislabelled(title: str) -> bool:
    """Heuristics for MinerU paragraph_title blocks that are not section headings."""
    t = title.strip()
    if not t:
        return True
    if t[0] in "•·-–*➤" or t.endswith(":"):
        return True
    if t[0].islower():
        return True
    if re.search(r"[_/\\]|\w-\d+b", t):      # code-like tokens such as llama-2-13b-chat
        return True
    return False


_YEAR = r"((?:19|20)\d{2})"
_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE = rf"(?:\d{{1,2}}(?:st|nd|rd|th)?\s+{_MON},?\s+{_YEAR}|{_MON}\s+(?:\d{{1,2}},?\s+)?{_YEAR}|\d{{4}}[-/]\d{{2}}[-/]\d{{2}})"
# strongest first: the publication date, then the copyright / citation lines, then acceptance, then submission
_YEAR_RULES = [
    ("published", re.compile(rf"(?:published(?:\s+online)?|publication date|epub)\s*:?\s*(?:on\s+)?{_DATE}", re.I)),
    ("copyright", re.compile(rf"(?:©|\(c\)|copyright)\s*(?:the\s+author\(?s?\)?[.,]?\s*)?{_YEAR}", re.I)),
    ("citation", re.compile(rf"(?:citation|cite this article|et al\.?)[^\n]{{0,200}}?\(?\b{_YEAR}\b\)?", re.I)),
    ("journal", re.compile(rf"\(\s*{_YEAR}\s*\)\s*\d+\s*:\s*\w+|\b{_YEAR}\s*[;,|]\s*(?:vol(?:ume)?\.?\s*)?\d+", re.I)),
    ("accepted", re.compile(rf"accepted\s*:?\s*(?:for publication\s+)?(?:on\s+)?{_DATE}", re.I)),
    ("received", re.compile(rf"received\s*:?\s*(?:on\s+)?{_DATE}", re.I)),
]


def first_page_year(text: str, max_year: int = 2100) -> tuple[int, str] | None:
    """Publication year stated on the first page -> (year, rule). None when the page does not say."""
    for rule, rx in _YEAR_RULES:
        for m in rx.finditer(text):
            y = next((g for g in m.groups() if g), None) or re.search(_YEAR, m.group(0)).group(1)
            if 1900 <= int(y) <= max_year:
                return int(y), rule
    return None


def parse_arxiv_stamp(text: str) -> dict | None:
    """'arXiv:1706.03762v7 [cs.CL] 2 Aug 2023' -> id, version, category, ISO date."""
    m = _ARXIV_RE.search(text)
    if not m:
        return None
    d, mon, y = m.group("date").split()
    return {
        "arxiv_id": m.group("id"),
        "version": int(m.group("v")),
        "primary_category": m.group("cat"),
        "date": f"{y}-{_MONTHS[mon[:3].lower()]:02d}-{int(d):02d}",
    }
