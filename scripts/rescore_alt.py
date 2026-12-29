"""Re-score saved hard runs twice: as the gold stands, and with accepted alternatives for points whose question
admits several correct numbers (the scorer itself is unchanged). Run with PYTHONPATH pointing at the src to use.

X14 point 3 (index 2): Contriever's own NQ table (Table 1, unsupervised R@100 82.1) is also an answer to
"the NQ retrieval numbers that Contriever reports". X14 point 6 (index 5): E5-base R@20 86.1 counts as well as
E5-large 86.4, when the same line names E5-base."""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from sar.eval.score import score_complex  # noqa: E402


def _blocks(answer: str) -> list[str]:
    return [b for b in re.split(r"\n\s*\n", answer) if b.strip()]


def alt_found(cid: str, i: int, answer: str) -> bool:
    if cid == "X14" and i == 2:
        return any("82.1" in b and re.search(r"contriever", b, re.I) for b in _blocks(answer))
    if cid == "X14" and i == 5:
        return any(re.search(r"(?<![\d.])86\.1(?!\d)", ln) and re.search(r"E5[\s_\-]*(base|\{?base)", ln, re.I)
                   for ln in answer.splitlines())
    return False


def main(runs: list[str]):
    for run in runs:
        d = ROOT / "reports/eval" / run / "cases"
        orig = alt = n = 0
        x14 = None
        for f in sorted(d.glob("X*.json")):
            c = json.loads(f.read_text())
            if not (c.get("final") or {}).get("answer") and not c.get("steps"):
                continue
            sc = score_complex(c["case"], {k: v for k, v in c.items() if k not in ("case", "scores")})
            ans = (c.get("final") or {}).get("answer") or ""
            o = sum(p["found"] for p in sc["points"])
            a = sum(p["found"] or alt_found(f.stem, i, ans) for i, p in enumerate(sc["points"]))
            orig, alt, n = orig + o, alt + a, n + len(sc["points"])
            if f.stem == "X14":
                x14 = (o, a)
        print(f"{run:32s} original {orig}/{n}  with alternatives {alt}/{n}  X14 {x14}")


if __name__ == "__main__":
    main(sys.argv[1:])
