"""Build the v2 records (docs/data-model.md) from one MinerU middle_json.json.

    build_paper(middle_json_path, doc_id, catalog) -> PaperRecords

Pure Python, no models or network: token counts use a word/punctuation
approximation (`approx_tokens`) until the real embedding tokenizer is wired in.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from sar.config import settings
from sar.ingest.headings import looks_mislabelled, ordinal_path, first_page_year, parse_arxiv_stamp, parse_heading
from sar.schema import (
    ArxivStamp, Asset, Author, Block, Chunk, Document, PageRegion, Reference, Section, Source, SpanStats,
)

FURNITURE = {"header", "footer", "page_number", "aside_text"}
FLOATS = {"image", "table", "chart", "equation", "code"}
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_LABEL_RE = re.compile(r"^\s*(Figure|Fig\.|Table|Algorithm|Listing)\s*([A-Z]?\d+(?:\.\d+)?)", re.I)
_MENTION_RE = re.compile(r"\b(Fig(?:ure|\.)?|Table|Tab\.|Algorithm|Alg\.)\s*~?([A-Z]?\d+(?:\.\d+)?)", re.I)
_NUM_CITE_RE = re.compile(r"\[(\d+(?:\s*[,–-]\s*\d+)*)\]")
_AY_CITE_RE = re.compile(r"([A-Z][A-Za-z'\-]+)(?:\s+et\s+al\.?|\s+(?:and|&)\s+[A-Z][A-Za-z'\-]+)?,?\s*\(?((?:19|20)\d{2})[a-z]?\)?")
_YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-3]\d)\b")
_ARXIV_ID_RE = re.compile(r"(?:arXiv[:\s]*|abs/)(\d{4}\.\d{4,5})", re.I)
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s,;]+)")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?%?")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_VENUE_RES = [
    re.compile(r"Conference on Neural Information Processing Systems \((NeurIPS|NIPS) (\d{4})\)"),
    re.compile(r"(?:Published as a conference paper at|Accepted (?:at|to)) (ICLR|ICML|NeurIPS|ACL|EMNLP|NAACL|COLM|TMLR|CVPR|ICCV|ECCV|SIGIR|KDD)\s*'?(\d{2,4})?", re.I),
    re.compile(r"\b(SIGIR|EMNLP|ACL|NAACL|ICML|ICLR|CVPR|NeurIPS|KDD|EACL|COLING)\s*[’']?\s*(\d{2,4})\b"),
]
_KIND_RULES = [
    ("abstract", r"^abstract"),
    ("intro", r"introduction|^overview$|motivation"),
    ("related", r"related work|prior work|background and related|literature"),
    ("background", r"background|preliminar|problem (?:setup|formulation|definition)|notation"),
    ("limitations", r"limitation"),
    ("ethics", r"ethic|broader impact|societal|safety consideration|responsible"),
    ("acknowledgments", r"acknowledg"),
    ("conclusion", r"conclusion|concluding|summary and|future work"),
    ("discussion", r"discussion"),
    ("analysis", r"ablation|analysis|analyses|case stud|qualitative|error"),
    ("results", r"result|evaluation|benchmark|comparison|performance|main findings"),
    ("experiments", r"experiment|setup|implementation|training|dataset|data\b|hyperparameter|baselines|fine-?tuning|pretraining|pre-training"),
    ("method", r"method|approach|model|architecture|framework|algorithm|proposed|objective|our "),
    ("references", r"^references$|bibliography"),
    ("appendix", r"^appendix|appendices|supplementary"),
]


def clean_name(name: str) -> str | None:
    name = re.sub(r"\$[^$]*\$?|[∗*†‡§¶˘´`^{}\d]", " ", name)
    name = " ".join(name.split()).strip(" ,.;")
    toks = [t for t in name.split() if re.search(r"[A-Za-zÀ-ÿŁł]{2,}", t) or re.match(r"^[A-Z]\.$", t)]
    if not 2 <= len(toks) <= 5 or not name[:1].isupper():
        return None
    return " ".join(toks)


def approx_tokens(text: str) -> int:
    return int(len(_TOKEN_RE.findall(text)) * 1.1)


# ---------------------------------------------------------------- spans
def render_spans(content, urls: list[str], stats: SpanStats) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for i, sp in enumerate(content or []):
        t = sp.get("type")
        c = sp.get("content")
        if t == "equation_inline":
            stats.n_inline_eq += 1
            parts.append(f"${c}$")
        elif t == "hyperlink":
            stats.n_links += 1
            if sp.get("url"):
                urls.append(sp["url"])
            parts.append(render_spans(c, urls, stats))
        elif isinstance(c, list):
            parts.append(render_spans(c, urls, stats))
        else:
            styles = sp.get("styles") or []
            for s in styles:
                if s not in stats.styles:
                    stats.styles.append(s)
            if i == 0 and "bold" in styles and c and len(c.split()) <= 6 and len(content) > 1:
                stats.bold_prefix = c.strip()
            parts.append(c or "")
    return "".join(parts)


def _union(boxes):
    boxes = [b for b in boxes if b]
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _join(a: str, b: str) -> str:
    a = a.rstrip()
    if a.endswith("-") and b[:1].islower():
        return a[:-1] + b.lstrip()
    return a + " " + b.lstrip()


@dataclass
class PaperRecords:
    document: Document
    blocks: list[Block] = field(default_factory=list)
    sections: list[Section] = field(default_factory=list)
    assets: list[Asset] = field(default_factory=list)
    references: list[Reference] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    log: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- main
def build_paper(path: str | Path, doc_id: str, catalog: dict[str, dict] | None = None) -> PaperRecords:
    catalog = catalog or {}
    path = Path(path)
    mj = json.loads(path.read_text())
    layout = {p["page_idx"]: (p["width_pt"], p["height_pt"])
              for p in mj.get("extensions", {}).get("docvortex_layout", {}).get("pages", [])}
    meta = mj.get("metadata", {})
    ext = mj.get("extensions", {}).get("mineru", {})
    log: list[str] = []

    # ---- 1. flatten blocks
    blocks: list[Block] = []
    nested: dict[str, list[Block]] = {}
    order = 0
    for page in mj["pages"]:
        p = page["page_idx"]
        for b in page["blocks"]:
            t = b["type"]
            key = f"{doc_id}:p{p}:b{b['index']}"
            urls: list[str] = []
            st = SpanStats()
            text = "" if t in {"image", "table", "chart", "code"} else render_spans(b.get("content"), urls, st)
            if t == "equation":
                text = f"$${b.get('content', '')}$$"
            role = ("furniture" if t in FURNITURE else "float" if t in FLOATS else
                    "reference" if t == "ref_text" else "footnote" if t == "page_footnote" else
                    "heading" if t in {"paragraph_title", "doc_title"} else
                    "toc" if t == "index" else "body")
            blk = Block(block_key=key, doc_id=doc_id, page_idx=p, index=b["index"], order=order, type=t,
                        role=role, bbox=tuple(b["bbox"]), text=text, spans=st,
                        image_path=b.get("image_path"), raw=b)
            blk.raw["_urls"] = urls
            blocks.append(blk)
            order += 1
            if t in {"image", "table", "chart", "code"}:
                parts = []
                for j, sub in enumerate(b.get("content") or []):
                    s_urls: list[str] = []
                    s_st = SpanStats()
                    stype = sub["type"]
                    s_text = sub["content"] if isinstance(sub.get("content"), str) else render_spans(sub.get("content"), s_urls, s_st)
                    s_role = "caption" if stype.endswith("_caption") else "footnote" if stype.endswith("_footnote") else "float"
                    parts.append(Block(block_key=f"{key}.{stype}{j}", doc_id=doc_id, page_idx=p,
                                       index=sub.get("index", b["index"]), order=blk.order, type=stype, role=s_role,
                                       bbox=tuple(sub.get("bbox") or b["bbox"]), text=s_text, spans=s_st,
                                       image_path=sub.get("image_path"), raw={k: v for k, v in sub.items() if k != "content"}))
                nested[key] = parts
                blocks.extend(parts)

    top = [b for b in blocks if "." not in b.block_key.rsplit(":", 1)[1]]

    # ---- 2. continues_prev
    n_cont = n_unresolved = 0
    for i, b in enumerate(top):
        if not b.raw.get("continues_prev"):
            continue
        n_cont += 1
        for prev in reversed(top[:i]):
            if prev.type == b.type:
                b.continues_from = prev.block_key
                break
            if prev.role in {"float", "footnote", "furniture", "caption"} or prev.type in {"text", "ref_text", "table"}:
                continue
            break
        if not b.continues_from:
            n_unresolved += 1

    # ---- 3. front matter, headings and sections
    corpus_titles = {d: v.get("title", "") for d, v in catalog.items()}
    letter_with_sub = {m.group(1) for b in top if b.type == "paragraph_title"
                       for m in [re.match(r"^([A-Z])\.\d", b.text.strip())] if m}
    letter_only = [m.group(1) for b in top if b.type == "paragraph_title"
                   for m in [re.match(r"^([A-Z])\.?\s+\S", b.text.strip())] if m]
    if "A" in letter_only and "B" in letter_only:          # a run A, B, ... = appendix numbering
        letter_with_sub |= set(letter_only)
    heading_blocks = [b for b in top if b.type in {"paragraph_title", "doc_title"}]
    first_doc_title = next((b for b in heading_blocks if b.type == "doc_title"), None)

    sections: list[Section] = []
    by_id: dict[str, Section] = {}
    stack: list[Section] = []
    in_appendix = seen_refs = in_toc = False
    n_demoted = n_unnumbered = 0
    current: Section | None = None
    front = Section(section_id="s_front", doc_id=doc_id, heading_raw="(front matter)", title="Front matter",
                    depth=1, depth_source="special", order=0, region="front", kind="other", page_start=0, page_end=0)
    sections.append(front)
    by_id[front.section_id] = front
    current = front
    sec_order = 1

    def new_id(base: str) -> str:
        sid, k = base, 2
        while sid in by_id:
            sid, k = f"{base}_{k}", k + 1
        return sid

    def add_section(sid, raw, number, title, depth, src, parent, page):
        nonlocal sec_order
        anc = (parent.ancestor_ids + [parent.section_id]) if parent and parent.section_id != "s_front" else []
        s = Section(section_id=new_id(sid), doc_id=doc_id, heading_raw=raw, number=number, title=title,
                    depth=depth, depth_source=src, parent_id=parent.section_id if parent and parent.section_id != "s_front" else None,
                    ancestor_ids=anc, ordinal_path=ordinal_path(number) if number else [], order=sec_order,
                    page_start=page, page_end=page)
        sec_order += 1
        sections.append(s)
        by_id[s.section_id] = s
        return s

    for b in top:
        if b.type == "doc_title" and b is first_doc_title:
            b.role = "front_matter"
            b.section_id = "s_front"
            continue
        if b.type in {"paragraph_title", "doc_title"}:
            raw = b.text.strip()
            if b.type == "doc_title" and looks_mislabelled(raw):
                b.role = "body"
                b.section_id = current.section_id
                n_demoted += 1
                continue
            h = parse_heading(raw, in_appendix=in_appendix or seen_refs)
            if h.number is None and h.depth is None:
                m = re.match(r"^([A-Z])\s+\S", raw)
                if m and m.group(1) in letter_with_sub:
                    h = parse_heading(raw, in_appendix=True)
            if h.special == "toc":
                in_toc = True
                b.role = "toc"
                continue
            if h.number is None and h.special is None and looks_mislabelled(raw):
                b.role = "body"
                b.section_id = current.section_id
                b.spans.bold_prefix = b.spans.bold_prefix or raw
                n_demoted += 1
                continue
            in_toc = False
            if h.special:
                if h.special == "references":
                    seen_refs = True
                if h.special == "appendix":
                    in_appendix = True
                sid = {"abstract": "s_abstract", "references": "s_refs", "acknowledgments": "s_ack",
                       "appendix": "s_appendix", "limitations": "s_limitations", "ethics": "s_ethics"}[h.special]
                if h.number:   # e.g. "A Appendix", "6 Limitations"
                    sid = "s" + h.number
                depth = h.depth if h.number else 1
                while stack and stack[-1].depth >= depth:
                    stack.pop()
                parent = stack[-1] if stack else None
                s = add_section(sid, raw, h.number, h.title, depth, "numbering" if h.number else "special", parent, b.page_idx)
                s.kind = h.special if h.special in {"abstract", "references", "acknowledgments", "appendix", "limitations", "ethics"} else "other"
                stack.append(s)
            elif h.number:
                if h.is_appendix_number:
                    in_appendix = True
                while stack and stack[-1].depth >= h.depth:
                    stack.pop()
                parent = stack[-1] if stack else None
                s = add_section("s" + h.number, raw, h.number, h.title, h.depth, "numbering", parent, b.page_idx)
                stack.append(s)
            else:
                n_unnumbered += 1
                parent = stack[-1] if stack else None
                depth = parent.depth + 1 if parent else 1
                s = add_section(f"s_u{n_unnumbered}", raw, None, raw, depth, "inherited", parent, b.page_idx)
                # unnumbered headings are leaves: do not push, so the next numbered heading pops correctly
                current = s
                b.section_id = s.section_id
                continue
            current = s
            b.section_id = s.section_id
            continue
        if in_toc and b.role not in {"furniture"}:
            b.role = "toc"
        b.section_id = current.section_id
        if b.page_idx > current.page_end:
            current.page_end = b.page_idx
    top_sid = {x.block_key: x.section_id for x in top}
    for ckey, parts in nested.items():
        for p in parts:
            p.section_id = top_sid.get(ckey) or "s_front"

    # abstract without a heading (e.g. 2203.15556): longest front-matter text block on page 0
    if "s_abstract" not in by_id:
        cands = [b for b in top if b.section_id == "s_front" and b.type == "text" and b.page_idx == 0]
        if cands:
            best = max(cands, key=lambda b: len(b.text))
            if approx_tokens(best.text) > 80:
                s = Section(section_id="s_abstract", doc_id=doc_id, heading_raw="(abstract, no heading)", title="Abstract",
                            depth=1, depth_source="special", order=0, region="front", kind="abstract",
                            page_start=0, page_end=0)
                sections.insert(1, s)
                by_id[s.section_id] = s
                best.section_id = "s_abstract"
                log.append("abstract_synthesized")

    # ---- 4. region and kind
    for s in sections:
        if s.kind == "other" and s.section_id != "s_front":
            for kind, pat in _KIND_RULES:
                if re.search(pat, s.title.lower()):
                    s.kind = kind
                    break
    for s in sections:
        if s.section_id in {"s_front"}:
            s.region = "front"
            continue
        top_sec = by_id[s.ancestor_ids[0]] if s.ancestor_ids else s
        if s.kind == "abstract":
            s.region = "front"
        elif s.kind == "references" or top_sec.kind == "references":
            s.region = "references"
        elif top_sec.number and top_sec.number[0].isalpha() or top_sec.kind == "appendix":
            s.region = "appendix"
        elif (s.kind in {"acknowledgments", "ethics"} or top_sec.kind in {"acknowledgments", "ethics"}) and any(
                x.kind == "conclusion" and x.order < top_sec.order for x in sections):
            s.region = "back"
        elif any(x.kind == "references" for x in sections if x.order < s.order) and not s.number:
            s.region = "appendix" if in_appendix else "back"
        else:
            s.region = "body"
        if s.kind == "other":
            title = s.title.lower()
            for kind, pat in _KIND_RULES:
                if re.search(pat, title):
                    s.kind = kind
                    break
        if s.kind == "other" and s.parent_id:
            s.kind = by_id[s.parent_id].kind
        if s.kind == "other" and s.region == "appendix":
            s.kind = "appendix"

    # ---- 5. document
    page0 = [b for b in top if b.page_idx == 0]
    stamp = next((parse_arxiv_stamp(b.text) for b in page0 if b.type == "aside_text" and parse_arxiv_stamp(b.text)), None)
    cat = catalog.get(doc_id, {})
    title = cat.get("title") or (first_doc_title.text.strip() if first_doc_title else doc_id)
    authors: list[Author] = []
    front_text = [b for b in top if b.section_id == "s_front" and b.type == "text" and b.page_idx == 0]
    emails: list[str] = []
    for b in front_text:
        emails += _EMAIL_RE.findall(b.text)
        content = b.raw.get("content") or []
        bold = [sp.get("content", "").strip() for sp in content if isinstance(sp, dict)
                and "bold" in (sp.get("styles") or []) and sp.get("content", "").strip()]
        for span in bold:
            if span.endswith(":"):
                continue
            pieces = [x for x in re.split(r",|\band\b|\s{2,}", span) if x.strip()]
            if len(pieces) == 1 and len(span.split()) > 5 and len(span.split()) % 2 == 0:
                w = span.split()
                pieces = [" ".join(w[i:i + 2]) for i in range(0, len(w), 2)]
            for name in pieces:
                name = clean_name(name)
                if name:
                    authors.append(Author(name=name, equal_contribution="∗" in b.text or "*" in b.text))
    if not authors:
        # fallback: first front text block, split by separators
        if front_text:
            first = re.sub(r"[∗*†‡§¶\d,]+", ",", front_text[0].text.split("@")[0])
            for name in re.split(r",|\band\b", first):
                name = clean_name(name)
                if name:
                    authors.append(Author(name=name))
            if authors:
                log.append("authors_from_plain_text")
    for a, e in zip(authors, emails):
        a.email = e
    venue = None
    for b in top:
        if b.page_idx > 1 or b.type not in {"footer", "page_footnote", "header", "text"}:
            continue
        for rx in _VENUE_RES:
            m = rx.search(b.text)
            if m:
                g = [x for x in m.groups() if x]
                venue = " ".join(g)
                break
        if venue:
            break
    all_urls = [u for b in blocks for u in b.raw.get("_urls", [])]
    code_url = next((u for b in top if b.page_idx <= 2 for u in b.raw.get("_urls", [])
                     if re.search(r"github\.com|gitlab\.com|huggingface\.co", u)), None)
    # first-submission year from the arXiv id (YYMM); the stamp date is the latest version's date
    # otherwise what the first page says, then the stamp, then the catalog; None = unknown, never guessed
    page0_text = "\n".join(b.text for b in page0 if b.type != "ref_text" and b.text)
    stated = first_page_year(page0_text)
    if re.match(r"^\d{4}\.\d{4,5}$", doc_id):
        year, year_source = 2000 + int(doc_id[:2]), "arxiv_id"
    elif stated:
        year, year_source = stated[0], f"first_page:{stated[1]}"
    elif stamp:
        year, year_source = int(stamp["date"][:4]), "arxiv_stamp"
    elif cat.get("year"):
        year, year_source = cat["year"], "catalog"
    else:
        year, year_source = None, None
    front = [b.text.strip() for b in page0 if b.section_id == "s_front" and b.text.strip()]
    front_matter = "\n".join(front)[:1500]
    doc_flags = []
    if ext.get("parse_mode") == "ocr":
        doc_flags.append("ocr_parsed")
    if "abstract_synthesized" in log:
        doc_flags.append("abstract_heading_missing")
    n_head = sum(1 for s in sections if s.depth_source in {"numbering", "inherited"})
    if n_head and sum(1 for s in sections if s.depth_source == "inherited") / n_head > 0.15:
        doc_flags.append("heading_numbering_weak")
    page_count = meta.get("document", {}).get("page_count") or len(mj["pages"])
    document = Document(
        doc_id=doc_id,
        source=Source(pdf_path=f"data/pdfs/{doc_id}.pdf", pdf_sha256="", mineru_version=meta.get("producer", {}).get("version", ""),
                      tier=ext.get("tier", ""), parse_mode=ext.get("parse_mode", ""), schema_version=mj.get("schema_version", "")),
        title=title, title_source="catalog" if cat.get("title") else "doc_title", authors=authors,
        arxiv=ArxivStamp(**stamp) if stamp else None, year=year, year_source=year_source,
        venue=venue, front_matter=front_matter, page_count=page_count,
        page_sizes_pt=[layout.get(i, (0, 0)) for i in range(len(mj["pages"]))],
        has_abstract="s_abstract" in by_id, has_appendix=any(s.region == "appendix" for s in sections),
        has_toc=any(b.role == "toc" for b in top), urls=sorted(set(all_urls)), code_url=code_url,
        quality_flags=doc_flags,
    )

    # ---- 6. assets
    assets: list[Asset] = []
    label_seen: dict[str, int] = {}
    asset_by_block: dict[str, Asset] = {}
    for b in top:
        if b.type not in FLOATS:
            continue
        parts = nested.get(b.block_key, [])
        caps = [p for p in parts if p.role == "caption"]
        foots = [p for p in parts if p.role == "footnote"]
        flags = []
        # a table_footnote that starts with "Table N:" is really the caption
        if not caps:
            promoted = [f for f in foots if _LABEL_RE.match(f.text)]
            if promoted:
                caps, foots = promoted, [f for f in foots if f not in promoted]
                for c in caps:
                    c.role = "caption"
                flags.append("caption_from_footnote")
        caption = " ".join(c.text.strip() for c in caps) or None
        body = next((p for p in parts if p.role == "float"), None)
        kind = {"image": "figure", "chart": "chart", "table": "table", "equation": "equation"}.get(b.type)
        if b.type == "code":
            kind = "algorithm" if b.raw.get("sub_type") == "algorithm" else "code"
        m = _LABEL_RE.match(caption or "")
        if not m and body is not None and kind == "algorithm":
            m = _LABEL_RE.match(body.text or "")
        label = f"{m.group(1).title().replace('Fig.', 'Figure')} {m.group(2)}" if m else None
        label_num = m.group(2) if m else None
        if kind == "equation":
            tm = re.search(r"\\tag\{([^}]+)\}", b.raw.get("content", ""))
            if tm:
                label, label_num = f"Eq. ({tm.group(1)})", tm.group(1)
        prefix = {"figure": "fig", "chart": "fig", "table": "tab", "equation": "eq", "algorithm": "alg", "code": "code"}[kind]
        if label_num:
            base = f"{doc_id}:{prefix}{label_num}"
            label_seen[base] = label_seen.get(base, 0) + 1
            aid = base if label_seen[base] == 1 else f"{base}_{label_seen[base]}"
        else:
            aid = f"{doc_id}:{prefix}:p{b.page_idx}b{b.index}"
        html = body.text if (body is not None and kind == "table") else None
        shape = None
        if html:
            rows = re.findall(r"<tr>(.*?)</tr>", html, re.S)
            ncols = max((len(re.findall(r"<t[dh][^>]*>", r)) for r in rows), default=0)
            shape = (len(rows), ncols)
            if len(rows) >= 2:
                last = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", rows[-1], re.S)
                first = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", rows[0], re.S)
                if last and sum(1 for c in last if not c.strip()) > len(last) / 2 and sum(1 for c in first if not c.strip()) <= len(first) / 2:
                    flags.append("truncated_html")
            if not html.rstrip().endswith("</table>"):
                flags.append("truncated_html")
        if not caption and kind in {"figure", "chart", "table"}:
            flags.append("no_caption")
        if len(caps) > 2:
            flags.append("many_captions")
        a = Asset(
            asset_id=aid, doc_id=doc_id, kind=kind, label=label, label_num=label_num, caption=caption,
            footnotes=[f.text for f in foots], page_idx=b.page_idx, bbox_body=b.bbox,
            bbox_full=_union([b.bbox] + [p.bbox for p in caps + foots]),
            image_path=(body.image_path if body is not None else b.image_path),
            content_html=html, table_shape=shape,
            latex=b.raw.get("content") if kind == "equation" else None,
            code=body.text if (body is not None and kind in {"code", "algorithm"}) else None,
            code_lang=b.raw.get("guess_lang"), section_id=b.section_id or "s_front",
            quality_flags=sorted(set(flags)),
        )
        assets.append(a)
        asset_by_block[b.block_key] = a

    # ---- 7. references
    references: list[Reference] = []
    ref_blocks = [b for b in top if b.type == "ref_text"]
    merged: list[list[Block]] = []
    for b in ref_blocks:
        if b.continues_from and merged:
            merged[-1].append(b)
        else:
            merged.append([b])
    for i, group in enumerate(merged, 1):
        raw = group[0].text
        for g in group[1:]:
            raw = _join(raw, g.text)
        m = re.match(r"^\s*\[(\d+)\]", raw)
        if m:
            marker = f"[{m.group(1)}]"
        else:
            sm = re.match(r"^\s*([A-Z][^\s,.]+)", raw)
            ym = _YEAR_RE.search(raw)
            marker = f"{sm.group(1)} {ym.group(1)}" if sm and ym else None
        ym = _YEAR_RE.search(raw)
        am = _ARXIV_ID_RE.search(raw)
        dm = _DOI_RE.search(raw)
        low = raw.lower()
        matched = None
        if am and am.group(1) in corpus_titles and am.group(1) != doc_id:
            matched = am.group(1)
        else:
            for d, t in corpus_titles.items():
                key = " ".join(re.sub(r"[^a-z0-9 ]", " ", t.lower()).split()[:6])
                if d != doc_id and len(key) > 12 and key in " ".join(re.sub(r"[^a-z0-9 ]", " ", low).split()):
                    matched = d
                    break
        tg = None
        parts = re.split(r"\.\s+", raw)
        if len(parts) >= 3:
            tg = parts[1].strip()
        references.append(Reference(ref_id=f"{doc_id}:ref{i}", doc_id=doc_id, order=i, marker=marker, raw=raw,
                                    year=int(ym.group(1)) if ym else None, arxiv_id=am.group(1) if am else None,
                                    doi=dm.group(1).rstrip(".") if dm else None, title_guess=tg, matched_doc_id=matched))
        for g in group:
            g.section_id = g.section_id or "s_refs"
    numeric_refs = {r.marker.strip("[]"): r for r in references if r.marker and r.marker.startswith("[")}
    # author-year index: every capitalised token of the first author (handles "Dai, A." and "Andrew M Dai")
    ay_refs: dict[tuple[str, int], Reference] = {}
    for r in references:
        if r.marker and not r.marker.startswith("[") and r.year:
            first_author = re.split(r",|\band\b|&|\.\s", r.raw, maxsplit=1)[0]
            for tok in re.findall(r"[A-Z][A-Za-zÀ-ÿ'\-]{1,}", first_author):
                ay_refs.setdefault((tok.lower(), r.year), r)

    # ---- 8. chunks
    chunks: list[Chunk] = []
    n_chunk_order = 0
    target, cmax, cmin = settings.chunk_target_tokens, settings.chunk_max_tokens, settings.chunk_min_tokens
    units_by_section: dict[str, list[tuple[str, list[Block]]]] = {}
    for b in top:
        if b.role in {"furniture", "reference", "toc", "front_matter", "heading", "footnote"}:
            continue
        sid = b.section_id or "s_front"
        if sid == "s_front":
            continue
        if by_id[sid].region == "references":
            continue
        if b.role == "float":
            a = asset_by_block.get(b.block_key)
            if a is None:
                continue
            if a.kind == "equation":
                text = b.text
            elif a.kind == "table":
                text = f"[{a.caption or 'Table'}]"
            elif a.kind in {"code", "algorithm"}:
                text = f"[{a.label or a.kind}] " + (a.caption or "") + "\n" + (a.code or "")[:1500]
            else:
                text = f"[{a.caption or (a.label or 'Figure')}]"
            units_by_section.setdefault(sid, []).append((text, [b] + nested.get(b.block_key, [])))
            continue
        units = units_by_section.setdefault(sid, [])
        if b.continues_from and units and any(x.block_key == b.continues_from for x in units[-1][1]):
            t, bs = units[-1]
            units[-1] = (_join(t, b.text), bs + [b])
        else:
            units.append((b.text, [b]))

    footnotes_by_page: dict[int, list[str]] = {}
    for b in top:
        if b.type == "page_footnote":
            footnotes_by_page.setdefault(b.page_idx, []).append(b.text)

    def breadcrumb(s: Section) -> list[str]:
        return [by_id[a].heading_raw for a in s.ancestor_ids] + [s.heading_raw]

    # merge tiny parent sections into the first child section
    carry: dict[str, tuple[str, list[Block]]] = {}
    ordered = [s for s in sections if s.section_id in units_by_section]
    for s in ordered:
        own = units_by_section[s.section_id]
        tok = sum(approx_tokens(t) for t, _ in own)
        child = next((c for c in sections if c.parent_id == s.section_id and c.section_id in units_by_section), None)
        if tok < cmin and child is not None:
            carry[child.section_id] = ("\n\n".join(t for t, _ in own), [x for _, bs in own for x in bs])
            units_by_section[s.section_id] = []

    for s in sections:
        units = units_by_section.get(s.section_id) or []
        if s.section_id in carry:
            units = [carry[s.section_id]] + units
        if not units:
            continue
        # split oversize units on sentences
        expanded = []
        for t, bs in units:
            if approx_tokens(t) <= cmax:
                expanded.append((t, bs))
                continue
            buf = ""
            for sent in re.split(r"(?<=[.!?])\s+", t):
                if buf and approx_tokens(buf + " " + sent) > target:
                    expanded.append((buf, bs))
                    buf = sent
                else:
                    buf = (buf + " " + sent).strip()
            if buf:
                expanded.append((buf, bs))
        packs: list[list[tuple[str, list[Block]]]] = [[]]
        cur = 0
        for t, bs in expanded:
            n = approx_tokens(t)
            if packs[-1] and cur + n > target and cur >= cmin:
                packs.append([])
                cur = 0
            packs[-1].append((t, bs))
            cur += n
        bc = breadcrumb(s)
        for pi, pack in enumerate(packs):
            text = "\n\n".join(t for t, _ in pack)
            bl = []
            for _, bs in pack:
                for x in bs:
                    if x not in bl:
                        bl.append(x)
            pages = sorted({x.page_idx for x in bl})
            regions = []
            for pg in pages:
                regions.append(PageRegion(page_idx=pg, bbox=_union([x.bbox for x in bl if x.page_idx == pg])))
            n_inline = sum(x.spans.n_inline_eq for x in bl)
            placed = [asset_by_block[x.block_key] for x in bl if x.block_key in asset_by_block]
            words = text.split()
            nums = len(_NUMBER_RE.findall(text))
            urls = sorted({u for x in bl for u in x.raw.get("_urls", [])})
            fns = [f for pg in pages for f in footnotes_by_page.get(pg, [])
                   if any(f.strip()[:2] and f.strip()[0] in "∗*†‡§¶0123456789" and f.strip()[0] in text for _ in [0])]
            cited: list[str] = []
            for m in _NUM_CITE_RE.finditer(text):
                for piece in re.split(r"\s*,\s*", m.group(1)):
                    rng = re.split(r"\s*[–-]\s*", piece)
                    if len(rng) == 2 and rng[0].isdigit() and rng[1].isdigit() and int(rng[1]) - int(rng[0]) < 30:
                        ids = [str(k) for k in range(int(rng[0]), int(rng[1]) + 1)]
                    else:
                        ids = [piece.strip()]
                    for k in ids:
                        if k in numeric_refs:
                            cited.append(numeric_refs[k].ref_id)
            for m in _AY_CITE_RE.finditer(text):
                r = ay_refs.get((m.group(1).lower(), int(m.group(2))))
                if r:
                    cited.append(r.ref_id)
            cited = sorted(set(cited))
            ref_by_id = {r.ref_id: r for r in references}
            cdocs = sorted({ref_by_id[c].matched_doc_id for c in cited if ref_by_id[c].matched_doc_id})
            ch = Chunk(
                chunk_id=f"{doc_id}#{s.section_id}#{pi}", doc_id=doc_id, section_id=s.section_id,
                parent_section_id=s.parent_id, ancestor_section_ids=s.ancestor_ids, breadcrumb=bc,
                breadcrumb_text=" > ".join([document.title] + bc), ordinal_path=s.ordinal_path, depth=s.depth,
                section_kind=s.kind, region=s.region, order=n_chunk_order, part=pi, n_parts=len(packs),
                text=text, n_tokens=approx_tokens(text),
                run_in_labels=[x.spans.bold_prefix for x in bl if x.spans.bold_prefix and x.role == "body"],
                footnotes=fns, block_keys=[x.block_key for x in bl], page_start=pages[0], page_end=pages[-1],
                regions=regions, asset_ids=[a.asset_id for a in placed],
                has_equation=n_inline > 0 or any(a.kind == "equation" for a in placed), n_inline_equations=n_inline,
                has_table=any(a.kind == "table" for a in placed), has_figure=any(a.kind in {"figure", "chart"} for a in placed),
                has_code=any(a.kind in {"code", "algorithm"} for a in placed),
                has_numbers=(nums / max(len(words), 1)) > 0.08, cited_ref_ids=cited, cited_doc_ids=cdocs, urls=urls,
                title=document.title, year=document.year, venue=document.venue,
                arxiv_category=document.arxiv.primary_category if document.arxiv else None,
                quality_flags=sorted({f for a in placed for f in a.quality_flags}),
                text_sha1=hashlib.sha1(text.encode()).hexdigest(),
            )
            chunks.append(ch)
            n_chunk_order += 1
    for c in chunks:
        c.position = round(c.order / max(len(chunks) - 1, 1), 4)

    # asset mentions (both directions)
    label_index: dict[tuple[str, str], list[Asset]] = {}
    for a in assets:
        if a.label_num:
            fam = "table" if a.kind == "table" else "algorithm" if a.kind == "algorithm" else "figure"
            label_index.setdefault((fam, a.label_num), []).append(a)
    for c in chunks:
        refs = []
        for m in _MENTION_RE.finditer(c.text):
            w = m.group(1).lower()
            fam = "table" if w.startswith("tab") else "algorithm" if w.startswith("alg") else "figure"
            for a in label_index.get((fam, m.group(2)), []):
                if c.chunk_id not in a.mentioned_in and a.asset_id not in c.asset_ids:
                    a.mentioned_in.append(c.chunk_id)
                if a.asset_id not in refs:
                    refs.append(a.asset_id)
        c.asset_refs = refs
    chunk_by_id = {c.chunk_id: c for c in chunks}
    for a in assets:
        ctx = [a.caption or ""]
        for cid in a.mentioned_in[:3]:
            for sent in re.split(r"(?<=[.!?])\s+", chunk_by_id[cid].text):
                if a.label and a.label.split()[-1] in sent and _MENTION_RE.search(sent):
                    ctx.append(sent.strip())
        a.context = " | ".join(x for x in ctx if x)[:2000]

    # ---- 9. section stats
    own_tok: dict[str, int] = {}
    for c in chunks:
        own_tok[c.section_id] = own_tok.get(c.section_id, 0) + c.n_tokens
    for s in sections:
        s.n_own_tokens = own_tok.get(s.section_id, 0)
        s.n_assets = sum(1 for a in assets if a.section_id == s.section_id)
    for s in sorted(sections, key=lambda x: -x.depth):
        s.n_tokens = s.n_own_tokens + sum(c.n_tokens for c in sections if c.parent_id == s.section_id)
        for c in sections:
            if c.parent_id == s.section_id:
                s.page_end = max(s.page_end, c.page_end)

    document.n_sections = len(sections)
    document.n_chunks = len(chunks)
    document.n_references = len(references)
    document.total_tokens = sum(c.n_tokens for c in chunks)
    na: dict[str, int] = {}
    for a in assets:
        na[a.kind] = na.get(a.kind, 0) + 1
    document.n_assets = na
    if any("truncated_html" in a.quality_flags for a in assets):
        document.quality_flags.append("truncated_table")
    log += [f"continues_prev={n_cont}", f"continues_unresolved={n_unresolved}",
            f"headings_demoted={n_demoted}", f"headings_unnumbered={n_unnumbered}"]
    for b in blocks:
        b.raw.pop("_urls", None)
    return PaperRecords(document, blocks, sections, assets, references, chunks, log)
