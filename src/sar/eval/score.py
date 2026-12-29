"""Deterministic scoring of one recorded run against an eval case (no LLM judge).

must_include items in eval/cases.yaml are short descriptions ("8 heads", "masked language model (MLM)",
"DPR: single dense vector, dual BERT encoders, supervised"), not literal strings, so matching is fuzzy:

  * an item is split into alternatives on " / ", " or " and parentheses ("masked language model (MLM)" ->
    the phrase, or "MLM"); a leading "Label:" is kept as a required term
  * an alternative hits when every number in it appears in the answer and at least 60% of its content words
    (stemmed by a crude suffix strip) appear in the answer
  * descriptive items ("values read from the table", "states the paper is not in the collection") cannot be
    checked literally; negative-type items are checked with a "says it is missing" phrase list instead

This is crude: it rewards the right vocabulary, not correctness, and misses paraphrases. Treat must_include
rates as a signal for triage, not a grade.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

STOP = set("""a an the of on in to for and or with by from is are be as at it its that this these those their
their each one which what how does do vs versus into over e g eg i.e ie than via per not no any""".split())

MISSING = re.compile(r"not (?:in|part of|included in|present in|available in|found in) (?:the |this |our )?"
                     r"(?:collection|library|corpus|ledger|evidence|provided)|"
                     r"(?:no|not any) (?:evidence|information|mention|data|result|results)|"
                     r"does not (?:report|contain|mention|include|provide|state|appear)|"
                     r"do(?:es)? not (?:have|find)|could not (?:find|locate)|cannot (?:find|answer|determine)|"
                     r"not (?:reported|mentioned|stated|available|found|covered)|is missing|unable to", re.I)

DESCRIPTIVE = re.compile(r"^(?:states|values read|points stated|image returned|any specific|an? \w+ (?:number|value))",
                         re.I)


def norm(t: str) -> str:
    t = unicodedata.normalize("NFKC", t or "").lower()
    t = t.replace("×", "x").replace("−", "-").replace("–", "-").replace("—", "-").replace("δ", "delta ").replace("κ", "k").replace("\u2010", "-").replace("\u2011", "-")
    t = re.sub(r"\\(?:mathrm|text|mathbf|mathcal|boldsymbol|operatorname|mathit)\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\(?:left|right)\b", "", t)
    t = re.sub(r"[\\$`*{}]", " ", t)
    t = re.sub(r"_\s*", "_", t)
    t = re.sub(r"(\d)\s*x\s*(\d)", r"\1x\2", t)
    t = re.sub(r"(\d),(\d{3})", r"\1\2", t)
    t = re.sub(r"\s*=\s*", "=", t)
    t = re.sub(r"\s*%", "%", t)
    return re.sub(r"\s+", " ", t)


def stem(w: str) -> str:
    for suf in ("ations", "ation", "ings", "ing", "ies", "ied", "ers", "er", "es", "ed", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _words(t: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z][a-z0-9\-]+", t) if w not in STOP and len(w) > 1]


def _numbers(t: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?(?:x\d+)?%?", t)


def alternatives(item: str) -> list[str]:
    it = norm(item)
    alts = []
    for part in re.split(r"\s+/\s+|\s+or\s+", it):
        inner = re.findall(r"\(([^)]*)\)", part)
        outer = re.sub(r"\([^)]*\)", " ", part).strip()
        if outer:
            alts.append(outer)
        alts += [i.strip() for i in inner if i.strip()]
    return alts or [it]


def alt_hit(alt: str, ans: str, ans_words: set[str]) -> tuple[bool, float]:
    nums = _numbers(alt)
    if nums and not all(n in ans for n in nums):
        return False, 0.0
    ws = _words(alt)
    if not ws and not nums:          # symbolic item such as "F(x) + x": compare without spaces
        hit = re.sub(r"\s+", "", alt) in re.sub(r"\s+", "", ans)
        return hit, 1.0 if hit else 0.0
    if not ws:
        return bool(nums), 1.0 if nums else 0.0
    frac = sum(w in ans_words for w in ws) / len(ws)
    return frac >= 0.6, frac


def item_hit(item: str, answer: str) -> dict:
    ans = norm(answer)
    aw = set(_words(ans))
    best = (False, 0.0, "")
    for a in alternatives(item):
        h, f = alt_hit(a, ans, aw)
        if (h, f) > best[:2]:
            best = (h, f, a)
    return {"item": item, "hit": best[0], "overlap": round(best[1], 2), "matched_alt": best[2],
            "descriptive": bool(DESCRIPTIVE.search(item.strip()))}


# ---------------------------------------------------------------- per case
def score_case(case: dict, rec: dict) -> dict:
    final = rec.get("final") or {}
    answer = final.get("answer") or ""
    steps = rec.get("steps", [])
    ctype = case.get("type", "")
    negative = ctype == "negative"
    budget = rec.get("budget")

    # evidence ever added (critic may drop some later), and what the answer cited
    added = [e for s in steps if s["node"] in ("ledger", "scope", "verify", "explore") for e in (s["data"].get("added") or [])]
    by_id = {e["id"]: e for e in added}
    cited = final.get("citations") or []
    ev_docs = sorted({e["doc_id"] for e in added})
    cited_docs = sorted({by_id[c]["doc_id"] for c in cited if c in by_id})
    gold = case.get("gold_docs") or []

    def recall(xs):
        return round(len(set(gold) & set(xs)) / len(gold), 2) if gold else None

    gold_secs = case.get("gold_sections") or []
    crumbs = " || ".join(norm(e.get("breadcrumb") or "") for e in added)
    sec_hits = [g for g in gold_secs if norm(g) in crumbs]

    # must_include / must_not_include
    items = [item_hit(i, answer) for i in case.get("must_include", [])]
    for it, ev in zip(items, case.get("evidence") or []):
        if ev.get("manual_check"):
            it["manual_check"] = True  # keyword match is not enough here; check by hand
    says_missing = bool(MISSING.search(answer))
    if negative:
        for it in items:
            if it["descriptive"] or "not in the collection" in it["item"] or "no imagenet" in it["item"].lower():
                it["hit"], it["how"] = says_missing, "missing-phrase check"
    checkable = [i for i in items if not i["descriptive"] or i.get("how")]
    rate = round(sum(i["hit"] for i in checkable) / len(checkable), 2) if checkable else None
    verdict = None if rate is None else ("pass" if rate >= 0.8 else "partial" if rate >= 0.4 else "fail")

    must_not = []
    for m in case.get("must_not_include", []) or []:
        if DESCRIPTIVE.search(m.strip()) or len(m.split()) > 3:
            # descriptive: for negatives, flag numbers in the answer that are not in the question
            q_nums = set(_numbers(norm(case["question"])))
            extra = [n for n in _numbers(norm(answer)) if n not in q_nums and not re.fullmatch(r"\d{4}", n)]
            must_not.append({"item": m, "violated": bool(extra) and not says_missing, "how": "numbers heuristic",
                             "numbers": extra[:10]})
        else:
            must_not.append({"item": m, "violated": bool(re.search(r"(?<!\w)" + re.escape(norm(m)) + r"(?!\w)",
                                                                   norm(answer))), "how": "literal"})
    if verdict and any(m["violated"] for m in must_not):
        verdict = "partial" if verdict == "pass" else verdict

    # process metrics
    composer = next((s for s in steps if s["node"] == "composer"), None)
    cdata = composer["data"] if composer else {}
    tool_calls = [c for s in steps if s["node"] in ("researcher", "search", "explore")
                  for c in s["data"]["tool_calls"]]
    tool_results = [r for s in steps if s["node"] == "tools" for r in s["data"]["results"]]
    critics = [s for s in steps if s["node"] in ("critic", "analyse")]
    ledger_tokens = [s["data"].get("ledger_tokens") or 0 for s in steps if s["node"] in ("ledger", "scope", "verify", "explore")]
    node_time = Counter()
    for s in steps:
        node_time[s["node"]] += s["seconds"]
    llm = rec.get("llm_calls", [])
    asset_cited = any(by_id.get(c, {}).get("kind") == "asset" for c in cited)
    needs_image = bool(case.get("needs_image"))
    n_cites_in_text = len(re.findall(r"\[E\d+\]", answer))

    return {
        "id": case["id"], "type": ctype, "verdict": verdict, "must_include_rate": rate,
        "must_include": items, "must_not_include": must_not, "says_missing": says_missing,
        "paper_recall_evidence": recall(ev_docs), "paper_recall_cited": recall(cited_docs),
        "extra_papers_cited": sorted(set(cited_docs) - set(gold)), "evidence_docs": ev_docs, "cited_docs": cited_docs,
        "section_recall": round(len(sec_hits) / len(gold_secs), 2) if gold_secs else None, "sections_hit": sec_hits,
        "citations_ok": (not cdata.get("removed_unknown")) and (n_cites_in_text > 0 or negative),
        "citations_removed": cdata.get("removed_unknown", []), "n_citations": len(cited),
        "needs_image": needs_image, "images_sent": cdata.get("images", 0), "asset_cited": asset_cited,
        "image_ok": (cdata.get("images", 0) > 0 and asset_cited) if needs_image else None,
        "budget": budget, "max_ledger_tokens": max(ledger_tokens or [0]),
        "budget_ok": max(ledger_tokens or [0]) <= (budget or 10**9),
        "rounds": len(critics), "researcher_turns": sum(s["node"] == "researcher" for s in steps),
        "tool_calls": len(tool_calls), "tool_mix": dict(Counter(c["name"] for c in tool_calls)),
        "refusals_c3": sum(1 for r in tool_results if r["refused"]),
        "over_budget_c9": sum(len(s["data"]["over_budget"]) for s in steps if s["node"] in ("ledger", "explore")),
        "critic_sent_back": sum(1 for s in critics if not (s["data"]["critique"] or {}).get("sufficient")),
        "critic_missing": [m for s in critics for m in (s["data"]["critique"] or {}).get("missing", [])],
        "evidence_dropped": [d for s in critics for d in (s["data"]["critique"] or {}).get("drop", [])],
        "seconds": rec.get("seconds"), "node_seconds": {k: round(v, 1) for k, v in node_time.items()},
        "llm_calls": len(llm), "input_tokens": sum(c.get("input_tokens") or 0 for c in llm),
        "output_tokens": sum(c.get("output_tokens") or 0 for c in llm),
        "max_prompt_tokens": max([c.get("input_tokens") or 0 for c in llm] or [0]),
        "error": (rec.get("error") or "").split("\n")[0] or None,
    }


# ---------------------------------------------------------------- complex multi-section cases (eval/cases_complex.yaml)
_ASSET_SECTIONS: dict[str, tuple[str, str]] | None = None


def _asset_sections(records: str = "data/store/records") -> dict[str, tuple[str, str]]:
    """asset_id -> (doc_id, section_id), read once from assets.jsonl (empty if the store is missing)."""
    global _ASSET_SECTIONS
    if _ASSET_SECTIONS is None:
        import json
        from pathlib import Path
        p = Path(records) / "assets.jsonl"
        _ASSET_SECTIONS = {}
        if p.exists():
            for line in open(p):
                a = json.loads(line)
                _ASSET_SECTIONS[a["asset_id"]] = (a["doc_id"], a["section_id"])
    return _ASSET_SECTIONS


def ref_section(ref: str, assets: dict | None = None) -> tuple[str, str] | None:
    """(doc_id, section_id) of a chunk id 'doc#section#part' or of an asset id; None if unknown."""
    if "#" in ref:
        parts = ref.split("#")
        return (parts[0], parts[1]) if len(parts) >= 2 else None
    return (assets if assets is not None else _asset_sections()).get(ref)


def sections_read(evidence: list[dict], assets: dict | None = None) -> tuple[set, set]:
    """Sections the agent read: (directly, through a summary). Direct = an evidence item that is a chunk or asset of
    that section; a summary's `cites` count separately, because a summary is a compression the answer may not keep."""
    direct, summarised = set(), set()
    for e in evidence:
        cites = e.get("cites") or [e.get("ref")]
        target = summarised if e.get("kind") == "summary" else direct
        for r in cites:
            s = ref_section(str(r), assets) if r else None
            if s:
                target.add(s)
    return direct, summarised - direct


def score_complex(case: dict, rec: dict, assets: dict | None = None) -> dict:
    """Scores of score_case plus multi-section metrics. Per must_include point: found in the answer (same keyword +
    number match as item_hit), its gold section read (directly or via summary), in_evidence (the same match against
    each single evidence passage the agent read: papers repeat facts in other sections than the gold one), and cited (an
    [E#] whose evidence is in that section). supported = found AND (gold section read OR in_evidence).
    complete = every point supported; points that are found but not supported came from outside the evidence.

    Crude in the same ways as item_hit: a point counts as found when its words and numbers appear anywhere in the
    answer, even in a wrong sentence; a section counts as read when any chunk of it reached the evidence list, even if
    the chunk read is not the one holding the quote."""
    base = score_case({**case, "gold_sections": [s["title"] for s in case.get("gold_sections", [])]}, rec)
    final = rec.get("final") or {}
    answer = final.get("answer") or ""
    steps = rec.get("steps", [])
    added = [e for s in steps if s["node"] in ("ledger", "scope", "verify", "explore") for e in (s["data"].get("added") or [])]
    by_id = {e["id"]: e for e in added}
    direct, via_summary = sections_read(added, assets)
    read = direct | via_summary
    cited_ev = [by_id[c] for c in (final.get("citations") or []) if c in by_id]
    cited_secs, _ = sections_read([{**e, "kind": "chunk"} for e in cited_ev], assets)
    gold = {(g["doc_id"], g["section_id"]) for g in case.get("gold_sections", [])}

    ev_texts = [e.get("text") or "" for e in added if e.get("text")]
    points = []
    for ev in case.get("evidence", []):
        hit = item_hit(ev["point"], answer)
        # one passage must hold the point on its own: matched against all evidence joined, common words hit anywhere
        in_ev = any(item_hit(ev["point"], t)["hit"] for t in ev_texts)
        secs = {(ev["doc_id"], s) for s in ev["section_ids"]}
        points.append({"point": ev["point"], "found": hit["hit"], "overlap": hit["overlap"],
                       "section_read": bool(secs & read), "section_read_directly": bool(secs & direct),
                       "section_cited": bool(secs & cited_secs), "in_evidence": in_ev,
                       "supported": hit["hit"] and (bool(secs & read) or in_ev)})

    def frac(xs):
        return round(sum(xs) / len(xs), 2) if xs else None

    complete = bool(points) and all(p["supported"] for p in points)
    return {**base,
            "point_recall": frac([p["found"] for p in points]),
            "points_grounded": frac([p["found"] and p["section_read"] for p in points]),
            "points_supported": frac([p["supported"] for p in points]),
            "points_unsupported": [p["point"] for p in points if p["found"] and not p["supported"]],
            "gold_section_recall_evidence": frac([g in read for g in gold]),
            "gold_section_recall_direct": frac([g in direct for g in gold]),
            "gold_section_recall_cited": frac([g in cited_secs for g in gold]),
            "sections_read": len(read), "sections_read_directly": len(direct),
            "min_sections": case.get("min_sections"), "enough_sections": len(read) >= (case.get("min_sections") or 0),
            "complete": complete, "points": points}
