"""Plain-Markdown adapter: writes the same records as the PDF/MinerU adapter (documents, sections, chunks, assets,
references), so everything after ingest works unchanged. It is the proof that the core does not depend on MinerU.

Input: a folder of .md files.
  - YAML front matter sets the document's title and metadata, e.g.
        ---
        title: Staff handbook
        department: hr
        language: en
        doc_type: policy
        access_group: public
        ---
  - '#'..'######' headings make the section tree (ids s1, s1.2, ... by position; breadcrumbs from the titles).
    A heading may end with {key=value ...} to set section metadata that its subsections and passages inherit:
        ## Salary bands {access_group=hr}
  - Pipe tables become table assets with neutral rows; a line 'Table: caption' right above or below names it.
  - Text before the first heading goes to a section 'front'.
Output: <out>/{documents,sections,chunks,assets,references}.jsonl and, if given, a copy of the metadata schema.

usage: python -m sar.ingest.markdown IN_DIR OUT_DIR [--schema metadata.yaml]
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import yaml

CHUNK_TOKENS = 300
_HEAD = re.compile(r"^(#{1,6})\s+(.*?)\s*(\{([^}]*)\})?\s*$")
_ATTR = re.compile(r"(\w+)=(\"[^\"]*\"|\S+)")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def ntok(t: str) -> int:
    return max(1, len(t) // 4)


def _attrs(s: str | None) -> dict:
    out = {}
    for k, v in _ATTR.findall(s or ""):
        v = v.strip('"')
        out[k] = int(v) if v.isdigit() else v
    return out


def _cells(line: str) -> list[str]:
    t = line.strip()
    if t.startswith("|"):
        t = t[1:]
    if t.endswith("|"):
        t = t[:-1]
    return [c.strip() for c in t.split("|")]


def parse_file(path: Path) -> dict:
    raw = path.read_text()
    meta = {}
    if raw.startswith("---"):
        end = raw.index("\n---", 3)
        meta = yaml.safe_load(raw[3:end]) or {}
        raw = raw[end + 4:]
    return {"meta": meta, "lines": raw.splitlines()}


def build_doc(path: Path, doc_id: str | None = None) -> dict[str, list[dict]]:
    p = parse_file(path)
    meta = dict(p["meta"])
    doc_id = doc_id or meta.pop("doc_id", None) or path.stem
    title = str(meta.pop("title", None) or path.stem)
    year = meta.pop("year", None)
    sections, chunks, assets = [], [], []
    counters: list[int] = []
    stack: list[dict] = []                       # open sections, root first
    cur = {"section_id": "front", "title": "Front", "depth": 1, "parent_id": None, "ancestor_ids": [], "path": [0],
           "lines": [], "metadata": {}}
    order = 0
    blocks: list[tuple[dict, list[str]]] = []
    secs: list[dict] = []

    def open_section(depth: int, text: str, attrs: dict):
        nonlocal cur
        while len(counters) < depth:
            counters.append(0)
        del counters[depth:]
        counters[depth - 1] += 1
        for i in range(depth - 1):
            counters[i] = counters[i] or 1
        while stack and stack[-1]["depth"] >= depth:
            stack.pop()
        sid = "s" + ".".join(str(x) for x in counters[:depth])
        s = {"section_id": sid, "title": text, "depth": depth, "parent_id": stack[-1]["section_id"] if stack else None,
             "ancestor_ids": [x["section_id"] for x in stack], "path": list(counters[:depth]), "lines": [],
             "metadata": attrs}
        stack.append(s)
        secs.append(s)
        cur = s

    front = cur
    for line in p["lines"]:
        m = _HEAD.match(line)
        if m:
            open_section(len(m.group(1)), m.group(2).strip(), _attrs(m.group(4)))
            continue
        cur["lines"].append(line)
    all_secs = ([front] if any(x.strip() for x in front["lines"]) else []) + secs
    by_id = {s["section_id"]: s for s in all_secs}
    for o, s in enumerate(all_secs):
        crumbs = [by_id[a]["title"] for a in s["ancestor_ids"] if a in by_id] + [s["title"]]
        # tables out of the text
        lines, body, t_i = s["lines"], [], 0
        i = 0
        while i < len(lines):
            if i + 1 < len(lines) and "|" in lines[i] and _TABLE_SEP.match(lines[i + 1]):
                j = i + 2
                rows = [_cells(lines[i])]
                while j < len(lines) and "|" in lines[j] and lines[j].strip():
                    rows.append(_cells(lines[j]))
                    j += 1
                cap = ""
                if body and body[-1].startswith("Table:"):
                    cap = body.pop()[6:].strip()
                elif j < len(lines) and lines[j].startswith("Table:"):
                    cap = lines[j][6:].strip()
                    j += 1
                t_i += 1
                n = sum(1 for a in assets if a["doc_id"] == doc_id and a["kind"] == "table") + 1
                aid = f"{doc_id}:tab{n}"
                assets.append({"asset_id": aid, "doc_id": doc_id, "kind": "table", "label": f"Table {n}",
                               "label_num": str(n), "caption": cap or f"Table {n}", "footnotes": [], "page_idx": 0,
                               "section_id": s["section_id"], "mentioned_in": [], "context": cap or f"Table {n}",
                               "rows": rows, "table_flags": [], "table_text": "\n".join(" | ".join(r) for r in rows),
                               "image_path": None, "quality_flags": []})
                body.append(f"[{aid}]")
                i = j
                continue
            body.append(lines[i])
            i += 1
        paras = [x.strip() for x in "\n".join(body).split("\n\n") if x.strip()]
        groups, buf = [], []
        for para in paras:
            if buf and ntok(" ".join(buf + [para])) > CHUNK_TOKENS:
                groups.append(buf)
                buf = []
            buf.append(para)
        if buf:
            groups.append(buf)
        own = 0
        for k, g in enumerate(groups):
            text = "\n\n".join(g)
            cid = f"{doc_id}#{s['section_id']}#{k}"
            aids = [a for a in re.findall(r"\[(" + re.escape(doc_id) + r":tab\d+)\]", text)]
            chunks.append({"chunk_id": cid, "doc_id": doc_id, "section_id": s["section_id"],
                           "parent_section_id": s["parent_id"], "ancestor_section_ids": s["ancestor_ids"],
                           "breadcrumb": crumbs, "breadcrumb_text": " > ".join([title] + crumbs),
                           "ordinal_path": s["path"], "depth": s["depth"], "section_kind": "other", "region": "body",
                           "order": order, "part": k, "n_parts": len(groups), "position": 0.0, "text": text,
                           "n_tokens": ntok(text), "run_in_labels": [], "footnotes": [], "block_keys": [],
                           "page_start": 0, "page_end": 0, "regions": [], "asset_ids": aids, "asset_refs": [],
                           "cited_ref_ids": [], "cited_doc_ids": [], "urls": [], "title": title, "year": year,
                           "quality_flags": [], "text_sha1": hashlib.sha1(text.encode()).hexdigest()})
            order += 1
            own += ntok(text)
        sections.append({"section_id": s["section_id"], "doc_id": doc_id, "heading_raw": s["title"],
                         "number": ".".join(map(str, s["path"])) if s["section_id"] != "front" else None,
                         "title": s["title"], "depth": s["depth"], "depth_source": "numbering", "parent_id": s["parent_id"],
                         "ancestor_ids": s["ancestor_ids"], "ordinal_path": s["path"], "order": o, "region": "body",
                         "kind": "other", "page_start": 0, "page_end": 0, "n_tokens": 0, "n_own_tokens": own,
                         "n_assets": sum(1 for a in assets if a["section_id"] == s["section_id"]),
                         "metadata": s["metadata"]})
    # subtree sizes
    for s in sections:
        s["n_tokens"] = sum(x["n_own_tokens"] for x in sections
                            if x["section_id"] == s["section_id"] or s["section_id"] in x["ancestor_ids"])
    doc = {"doc_id": doc_id, "source": {"parser": "markdown", "path": str(path)}, "title": title, "authors": [],
           "year": year, "venue": None, "front_matter": "", "page_count": 0, "page_sizes_pt": [], "has_abstract": False,
           "has_appendix": False, "has_toc": False, "n_sections": len(sections), "n_chunks": len(chunks),
           "n_assets": {"table": len(assets)} if assets else {}, "n_references": 0,
           "total_tokens": sum(c["n_tokens"] for c in chunks), "urls": [], "quality_flags": [], "metadata": meta}
    return {"documents": [doc], "sections": sections, "chunks": chunks, "assets": assets, "references": []}


def build_folder(src: str | Path, out: str | Path, schema: str | Path | None = None) -> Path:
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    recs: dict[str, list[dict]] = {k: [] for k in ("documents", "sections", "chunks", "assets", "references")}
    for f in sorted(src.glob("*.md")):
        for k, v in build_doc(f).items():
            recs[k] += v
    for k, v in recs.items():
        (out / f"{k}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in v))
    if schema:
        shutil.copy(schema, out / "metadata.yaml")
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    sch = a[a.index("--schema") + 1] if "--schema" in a else None
    print(build_folder(a[0], a[1], sch))
