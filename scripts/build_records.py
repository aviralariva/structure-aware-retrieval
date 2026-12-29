"""Fill the v2 data model from MinerU output for every paper.

Usage: python scripts/build_records.py [--mineru data/mineru] [--out data/store/records]
Writes one JSONL file per record type (documents, blocks, sections, assets,
references, chunks) plus build_log.json.
"""

import argparse
import json
import pathlib
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from sar.ingest.build import build_paper  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mineru", default="data/mineru")
    ap.add_argument("--out", default="data/store/records")
    ap.add_argument("--papers", default="data/papers.yaml")
    args = ap.parse_args()
    catalog = {p["arxiv"]: p for p in yaml.safe_load(open(args.papers))["papers"]}
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {k: open(out / f"{k}.jsonl", "w") for k in ["documents", "blocks", "sections", "assets", "references", "chunks"]}
    logs = {}
    for d in sorted(pathlib.Path(args.mineru).iterdir()):
        mj = d / "middle_json.json"
        if not mj.exists():
            continue
        r = build_paper(mj, d.name, catalog)
        files["documents"].write(r.document.model_dump_json() + "\n")
        for name in ["blocks", "sections", "assets", "references", "chunks"]:
            for rec in getattr(r, name):
                files[name].write(rec.model_dump_json() + "\n")
        logs[d.name] = r.log
        print(f"{d.name}: {len(r.sections)} sections, {len(r.chunks)} chunks, {len(r.assets)} assets, "
              f"{len(r.references)} refs  {' '.join(r.log)}")
    for f in files.values():
        f.close()
    (out / "build_log.json").write_text(json.dumps(logs, indent=1))


if __name__ == "__main__":
    main()
