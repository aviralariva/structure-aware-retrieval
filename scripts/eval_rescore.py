"""Re-score a finished eval run from its saved traces (after a scorer change); rewrites results.jsonl
and the scores inside cases/<id>.json. The previous results.jsonl is kept as results.<n>.bak.jsonl.

Usage: python scripts/eval_rescore.py reports/eval/<ts>
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from sar.eval.score import score_case  # noqa: E402

d = pathlib.Path(sys.argv[1])
res = d / "results.jsonl"
n = 1
while (d / f"results.{n}.bak.jsonl").exists():
    n += 1
res.rename(d / f"results.{n}.bak.jsonl")
with open(res, "w") as f:
    for p in sorted((d / "cases").glob("*.json")):
        c = json.loads(p.read_text())
        c["scores"] = score_case(c["case"], c)
        p.write_text(json.dumps(c, indent=1, ensure_ascii=False, default=str))
        f.write(json.dumps(c["scores"], ensure_ascii=False, default=str) + "\n")
print(f"rescored {d}")
