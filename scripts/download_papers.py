"""Download the demo corpus PDFs listed in data/papers.yaml into data/pdfs/.

Usage: python scripts/download_papers.py [--yaml data/papers.yaml] [--out data/pdfs] [--limit N] [--domains a,b]
source: arxiv -> arxiv.org; source: pmc -> PMC's official open-data bucket (pmc-oa-opendata on AWS).
A failed paper is reported and skipped; re-running fetches only what is missing.
Checks each PDF's first page title against the YAML title and warns on mismatch.
"""

import argparse
import pathlib
import re
import time

import httpx
import yaml


PMC_BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com"


def pdf_url(client: httpx.Client, p: dict) -> str:
    if p.get("source", "arxiv") == "arxiv":
        return f"https://arxiv.org/pdf/{p['arxiv']}"
    pid = p["arxiv"]
    r = client.get(f"{PMC_BUCKET}/", params={"list-type": "2", "prefix": f"{pid}."})
    r.raise_for_status()
    main = [k for k in re.findall(r"<Key>([^<]+)</Key>", r.text) if re.fullmatch(rf"{pid}\.(\d+)/{pid}\.\1\.pdf", k)]
    if not main:
        raise FileNotFoundError(f"no article PDF for {pid} in the PMC open-data bucket")
    return f"{PMC_BUCKET}/{max(main, key=lambda k: int(k.split('/')[0].split('.')[1]))}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", default="data/papers.yaml")
    ap.add_argument("--out", default="data/pdfs")
    ap.add_argument("--limit", type=int, default=None, help="only the first N papers")
    ap.add_argument("--domains", default=None, help="comma-separated domains, default all")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    papers = yaml.safe_load(open(args.yaml))["papers"][:args.limit]
    if args.domains:
        papers = [p for p in papers if p.get("domain") in args.domains.split(",")]
    failed = []
    with httpx.Client(follow_redirects=True, timeout=60,
                      headers={"User-Agent": "structure-aware-retrieval/0.1"}) as client:
        for p in papers:
            dest = out / f"{p['arxiv']}.pdf"
            if dest.exists():
                continue
            try:
                r = client.get(pdf_url(client, p))
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    raise ValueError("response is not a PDF")
            except (httpx.HTTPError, FileNotFoundError, ValueError) as e:
                failed.append(p["arxiv"])
                print(f"FAIL {p['arxiv']}  {type(e).__name__}: {e}")
                time.sleep(3)
                continue
            dest.write_bytes(r.content)
            print(f"ok  {p['arxiv']}  {p['title']}")
            time.sleep(3)  # arXiv asks for polite crawling
    try:
        import fitz  # pymupdf
        for p in papers:
            if p["arxiv"] in failed:
                continue
            first = fitz.open(out / f"{p['arxiv']}.pdf")[0].get_text()[:600].lower()
            words = [w for w in p["title"].lower().split()[:4] if len(w) > 3]
            if words and not any(w.strip(":,") in first for w in words):
                print(f"WARN title mismatch for {p['arxiv']}: expected '{p['title']}'")
    except ImportError:
        pass
    print(f"{len(papers) - len(failed)} of {len(papers)} PDFs present; failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
