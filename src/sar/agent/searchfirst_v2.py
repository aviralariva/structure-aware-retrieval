"""Search-first agent v2: the v1 loop (sar.agent.searchfirst) plus changes that can be switched on one at a time.

    plan ──▶ search ──▶ analyse ──▶ explore ──┬──(searches queued)──▶ search
                                              ├──(new leads / maps)─▶ analyse
                                              └──(done / caps)──────▶ composer ──▶ END

1. notebook   every analyse call gets a run log: per round its reasoning (`why`, the first field of the plan and the
              analysis), each tool call with a one-line result, kept/dropped ids and the open facts.
2. k          hits per search fixed (10) or `auto`: sized from the model's context (graph_tools.dynamic_k).
3. mode       hits     = v1: per-hit keep/expand/drop, next searches.
              sections = analyse sees the hits grouped as a map per paper and returns actions on sections
                         (read / search / done) - its output stays small however many hits there are.
              tools    = sections + outline and neighbors, maps with pruned siblings (hit_map), more rounds.
Explore is code in every mode; the only model calls are plan, analyse (one per round), summaries and the composer.
Settings and role prompts: config/searchfirst_v2.yaml. The store sits behind sar.agent.nodestore (tree today).
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
import operator
import re
from pathlib import Path
from typing import Annotated, Literal, TypedDict

import yaml
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, create_model

from sar.agent.graph import (
    ROOT, _commandments_text, _last_id, _ledger_view, _merge_ledger, load_commandments,
    strip_trailing_citations,
)
from sar.agent.graph_tools import NEIGHBOR_EDGES, GraphTools, KConfig, dynamic_k
from sar.agent.nodestore import TreeStore
from sar.agent.searchfirst import (
    _DEMAND, _OVERVIEW, EXPANSIONS, KINDS, ROLE as ROLE_V1, Found, HitDecision, KeyphraseSearch, SearchPlan,
    _read_refs, hits_view, named_papers, search_text, short_name, studied_by_others, to_keyphrases, unconfirmed,
    visual_kinds,
)
from sar.agent.searchfirst_tools import Toolbox
from sar.agent import quick
from sar.agent.streaming import Live, StreamStop, log_tools, stream_call
from sar.retrieval.index import Corpus
from sar.retrieval.ops import Summarizer, ntok
from sar.retrieval.workflow import analyse as read_question

CONFIG = ROOT / "config" / "searchfirst_v2.yaml"
_VISUAL_Q = re.compile(r"\b(figure|fig\.|diagram|illustrat\w*|plot|chart|table)\b", re.I)


def load_v2(path: str | Path | None = None, **override) -> tuple[dict, dict]:
    # SAR_V2_CONFIG picks another config file (e.g. config/searchfirst_v3.yaml) for runs; the service keeps the default
    path = Path(path or os.environ.get("SAR_V2_CONFIG") or CONFIG)
    spec = yaml.safe_load(open(path))
    if spec.get("base"):                      # a version on top of another: its settings and roles override the base's
        b_s, b_r = load_v2(path.parent / spec["base"])
        spec = {"settings": {**b_s, **(spec.get("settings") or {})}, "roles": {**b_r, **(spec.get("roles") or {})}}
    s = dict(spec["settings"])
    for k, v in override.items():
        if v is not None:
            s[k] = v
    return s, spec["roles"]


# ---------------------------------------------------------------- structured outputs (why first)
EXAMPLE_PREFIX = "ex0000."            # ids of the invented paper in the prompt's format example; never executed
_WHY = (str, Field(description="first: in 1-3 sentences, what you know, what is missing and what you do next and why"))
SearchPlanV2 = create_model("SearchPlan", __doc__=SearchPlan.__doc__, why=_WHY,
                            **{k: (f.annotation, f) for k, f in SearchPlan.model_fields.items()})


class AnalysisHits(BaseModel):
    """Reading of the search results."""
    why: str = _WHY[1]
    found: list[Found] = Field(default_factory=list, description="every specific thing the question asks for (number, "
                               "name, setting, finding) with the value the text states")
    decisions: list[HitDecision] = Field(description="one entry per hit worth keeping or expanding; others are dropped")
    answered: list[str] = Field(default_factory=list, description="parts of the question the kept text answers")
    missing: list[str] = Field(default_factory=list, description="parts of the question with no evidence yet, a few words each")
    next_searches: list[KeyphraseSearch] = Field(default_factory=list, max_length=3, description="0-3 new keyphrase "
                                                 "searches for what is missing, with other words than the searches already run")
    done: bool = Field(description="true when the kept evidence answers the question or more searching will not help")


def hits_schema(hit_ids: list[str]) -> type[AnalysisHits]:
    if not hit_ids:
        return AnalysisHits
    one = create_model("HitDecision", __base__=HitDecision, hit=(Literal[tuple(hit_ids)], Field(description="hit id")))
    return create_model("Analysis", __base__=AnalysisHits, __doc__=AnalysisHits.__doc__,
                        decisions=(list[one], Field(description=AnalysisHits.model_fields["decisions"].description)))


class Fact(BaseModel):
    fact: str = Field(description="one fact as the evidence states it: numbers with metric, dataset and setting; names; findings")
    ids: list[str] = Field(description="evidence ids that state it, e.g. ['E3']")


class FactList(BaseModel):
    """Every fact in the evidence that answers part of the question."""
    facts: list[Fact] = Field(default_factory=list, max_length=25)


class Action(BaseModel):
    tool: str = Field(description="read | search | outline | neighbors | done")
    ids: list[str] = Field(default_factory=list, max_length=8, description="at most 8 ids from the map (sections, passages, figures, papers) "
                           "or hit ids like H3; for outline and neighbors one id")
    subject: str = Field(default="", description="search: the paper or thing the search is about")
    keyphrases: list[str] = Field(default_factory=list, max_length=4, description="search: 1-4 keyphrases")
    scope: list[str] = Field(default_factory=list, description="search: optional ids of papers or sections the search "
                             "must stay inside; empty = the whole library")
    edges: list[str] = Field(default_factory=list, description=f"neighbors: from {', '.join(NEIGHBOR_EDGES)}")
    depth: int = Field(default=2, description="outline: levels to show, 1-3")


NOTES_FIELD = (list[str], Field(default_factory=list, max_length=16, description=(
    "facts from the evidence items added since your last turn: every fact that answers any part of the question "
    "(a number with its metric, dataset and setting; a table row; a name; a finding), one per entry, each ending with "
    "its [E#]; earlier notes are kept for you - do not repeat them")))


def actions_schema(tools: list[str], max_actions: int, notes: bool = False) -> type[BaseModel]:
    act = create_model("Action", __base__=Action, tool=(Literal[tuple(tools)], Field(description=" | ".join(tools))))
    extra = {"notes": NOTES_FIELD} if notes else {}
    return create_model(
        "Analysis", __doc__="Reading of the results and what to do next.", why=_WHY, **extra,
        found=(list[Found], Field(default_factory=list, description="every specific thing the question asks for with "
                                  "the value the evidence states, or empty")),
        missing=(list[str], Field(default_factory=list, description="per paper, the facts still lacking, a few words each")),
        actions=(list[act], Field(max_length=max_actions, description=f"at most {max_actions} actions, most important first")))


# ---------------------------------------------------------------- state
class V2State(TypedDict, total=False):
    guarded: bool                     # the read-more guard has fired (at most once per run)
    nudged: bool                      # the run got one more turn instead of ending on a round with nothing new
    dry: int                          # searches in a row with no read (read_before_search)
    notes: Annotated[list[str], _merge_notes]   # facts noted while reading, merged across rounds (notes)
    snippet_checked: bool             # a 'done' on values not backed by read evidence was sent back once
    imaged: list[str]                 # flagged-table images already shown to the analysis (flag_table_images)
    pool: list[dict]                  # every hit shown so far, compact (read_first_history)
    first_hits: list[dict]            # the first search's hits, ranked, compact (for an 'answer now' answer)
    quick: dict                       # set when the answer was asked for early (answer now / mode quick)
    question: str
    budget: dict
    plan: dict
    hints: dict
    missing_papers: list[str]
    queries: list[dict]               # [{"text", "scope"}] to run in the next search
    asked: list[str]
    hits: list[dict]
    seen: list[str]
    n_hits: int
    ledger: Annotated[list[dict], _merge_ledger]
    ledger_tokens: int
    rounds: int
    expansions: int
    rechecked: bool
    uncited: bool
    analysis: dict
    finish: bool
    answer: str
    citations: list[str]
    notebook: list[dict]              # one entry per round: why, tool calls with results, kept/dropped, open facts
    views: list[str]                  # outlines asked for, shown in the next analyse call
    outlined: list[str]               # v3 read_outline: papers whose outline came with a read already
    trace: Annotated[list[dict], operator.add]


_NUMBERS_ASKED = re.compile(
    r"\b(how (many|much|well|fast|large|big)|numbers?|accuracy|scores?|percent(age)?|rates?|speed|memory|sizes?|"
    r"metrics?|results?|performance|faster|slower|improv\w*|gains?|compar\w*|auroc|auc|f1|bleu|rouge|top-\d+|"
    r"recall|precision|ndcg|error|rmse|acc|parameters?|tokens|epochs?|batch|learning rate|data sizes?|compute)\b|%", re.I)
_EID = re.compile(r"\[?E\d+\]?")
_NOT_IN_COLLECTION = re.compile(r"\b(?:is |are )?not (?:in|part of|included in|present in|available in) (?:the |this )?"
                                r"(?:provided )?(?:collection|library|corpus)\b", re.I)


def snippet_only(found: list[dict]) -> list[dict]:
    """Found values that cite no read evidence (no [E#]): seen in snippets only, so they are leads, not evidence."""
    return [f for f in found if str(f.get("value", "")).strip() and not _EID.search(str(f.get("value", "")))]


def _words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9.\-]*", (t or "").lower()) if len(w) > 2}


def best_unread_sections(hits: list[dict], targets: list[str], got: set[str], store, cap: int, n: int = 3,
                         papers: list[str] | None = None, min_overlap: float = 0.5, extra_text=None) -> list[str]:
    """Sections (or passages, when the section is too large) of the hits that bear most on the targets (missing items
    or snippet-only values); the hit's own passage need not be the one that states it - its section is read."""
    want = [_words(t) for t in targets if t]
    if not want:
        return []
    scored = []
    for rank, h in enumerate(hits):
        if h.get("kind") == "paper" or h["ref"] in got or (papers and h.get("doc_id") not in papers):
            continue
        text = _words(f"{h.get('snippet', '')} {h.get('breadcrumb', '')} {extra_text(h) if extra_text else ''}")
        best = max((len(w & text) / len(w) for w in want if w), default=0)
        if best < min_overlap:
            continue
        sec = store.up.get(h["ref"])
        node = store.get(sec) if sec else None
        pick = sec if node and node["kind"] == "section" and node["tokens"] <= cap else h["ref"]
        if pick in got:
            continue
        scored.append((-best, rank, pick))
    out = []
    for _, _, pick in sorted(scored):
        if pick not in out:
            out.append(pick)
        if len(out) >= n:
            break
    return out


def _merge_notes(old: list[str], new: list[str]) -> list[str]:
    """Notes taken while reading, kept across rounds; a repeat (same text, case and spaces aside) is dropped."""
    seen = {re.sub(r"\s+", " ", x.lower()).strip() for x in old}
    out = list(old)
    for x in new or []:
        k = re.sub(r"\s+", " ", x.lower()).strip()
        if k and k not in seen:
            seen.add(k)
            out.append(x)
    return out


_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:\s?%|×|x\b)?")


def key_values(note: str) -> list[str]:
    """The values a note stands on: numbers (not evidence ids, not single digits alone), as written."""
    body = re.sub(r"\[?E\d+\]?", " ", note)
    vals = []
    for m in _NUM.finditer(body):
        v = m.group(0).strip()
        core = re.sub(r"[^\d.]", "", v)
        if len(core.replace(".", "")) >= 2 or "." in core or "%" in v:
            vals.append(v)
    return vals


def _norm_num(t: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3})", "", t).replace(" %", "%")


def missing_notes(notes: list[str], answer: str) -> list[str]:
    """Notes with a value the answer does not state (numbers only: names and findings are too loosely worded to check)."""
    a = _norm_num(answer)
    out = []
    for n in notes:
        vals = [_norm_num(v).rstrip("%×x ").strip() for v in key_values(n)]
        vals = [v for v in vals if v]
        if vals and any(not re.search(r"(?<![\d.])" + re.escape(v) + r"(?![\d])", a) for v in vals):
            out.append(n)
    return out


def abstract_only(found: list[dict], ledger: list[dict]) -> list[dict]:
    """Found values whose only evidence is an abstract: an overview, not the section that reports the detail."""
    ab = {e["id"] for e in ledger if "abstract" in str(e.get("ref", "")).lower()}
    out = []
    for f in found:
        ids = set(re.findall(r"E\d+", str(f.get("value", ""))))
        if ids and ids <= ab:
            out.append(f)
    return out


def _bracket_citations(t: str) -> str:
    """Citations written as (E6, E9) or (E6) become [E6][E9]; text in parentheses that is not only ids stays."""
    return re.sub(r"\((\s*E\d+(?:\s*[,;]\s*E\d+)*\s*)\)", lambda m: "".join(f"[{x}]" for x in re.findall(r"E\d+", m[1])), t)


def notebook_text(nb: list[dict], max_tokens: int = 3000) -> str:
    """The run log as the model sees it; oldest rounds are cut first when it grows past max_tokens."""
    blocks = []
    for e in nb:
        lines = [f"Round {e['round']}" + (f" - why: {e['why']}" if e.get("why") else "")]
        lines += [f"  {c}" for c in e.get("calls", [])]
        if e.get("kept"):
            lines.append(f"  kept: {', '.join(e['kept'])}")
        if e.get("dropped"):
            lines.append(f"  dropped: {', '.join(e['dropped'])}")
        if e.get("open"):
            lines.append(f"  still open: {'; '.join(e['open'])}")
        blocks.append("\n".join(lines))
    while len(blocks) > 1 and ntok("\n".join(blocks)) > max_tokens:
        blocks.pop(0)
    return "\n".join(blocks) or "(nothing yet)"


def _note(nb: list[dict], rnd: int, line: str) -> list[dict]:
    """Append a tool line to round `rnd` (creating it), returning a new list."""
    nb = [dict(e) for e in nb]
    if not nb or nb[-1]["round"] != rnd:
        nb.append({"round": rnd, "calls": []})
    nb[-1]["calls"] = nb[-1].get("calls", []) + [line]
    return nb


_MAP_SECTION = re.compile(r"^(\s*)\[([^\]\s/#:]+)/([^\]\s]+)\]")
_MAP_PASSAGE = re.compile(r"^(\s*)\[([^\]\s/#:]+#[^\]\s]+)\]")
_TABLE_IN_TEXT = re.compile(r"\[(Table\s+[A-Z]?\d+[a-z]?)\b")


def short_caption(a: dict, n: int = 48) -> str:
    cap = re.sub(r"^\s*(Table|Tab\.)\s*[A-Z]?\d+[a-z]?\s*[:.|]?\s*", "", (a.get("caption") or "").strip())
    cap = " ".join(cap.split())
    return cap[:n].rstrip() + ("…" if len(cap) > n else "")


def table_markers(view: str, tables_by_section: dict, chunk_text, done: set[str], per_line: int = 3) -> str:
    """Name the tables a mapped section holds (id + short caption) on its line, and the table a mapped passage
    shows by number, so a table whose caption the snippets never show can still be opened. Tables already read
    are left out."""
    out = []
    for line in view.split("\n"):
        m = _MAP_SECTION.match(line)
        if m:
            ts = [a for a in tables_by_section.get((m.group(2), m.group(3)), []) if a["asset_id"] not in done]
            if ts:
                names = "; ".join(f"{a['asset_id']} {a.get('label') or 'table'}: {short_caption(a)}" for a in ts[:per_line])
                line += f"  · tables: {names}" + (f" (+{len(ts) - per_line} more)" if len(ts) > per_line else "")
        else:
            m = _MAP_PASSAGE.match(line)
            if m:
                labels = list(dict.fromkeys(_TABLE_IN_TEXT.findall(chunk_text(m.group(2)) or "")))
                if labels:
                    line += f"  · shows {', '.join(labels[:3])}"
        out.append(line)
    return "\n".join(out)


def _image_b64(path: Path, max_px: int | None) -> str:
    """JPEG as base64; max_px scales the long side down (never up)."""
    if not max_px:
        return base64.b64encode(path.read_bytes()).decode()
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def _capped(model, max_tokens, timeout):
    """An OpenAI-compatible chat model with an output cap and a per-request timeout (one retry). v1 had neither: one
    composer call waited 19 minutes on the server for a 378-token answer. Other model classes pass unchanged."""
    upd = {}
    if max_tokens and "max_tokens" in getattr(type(model), "model_fields", {}):
        upd["max_tokens"] = int(max_tokens)
    if timeout and "request_timeout" in getattr(type(model), "model_fields", {}):
        upd.update(request_timeout=float(timeout), max_retries=1)
    return model.model_copy(update=upd) if upd else model


def _timed(model, est_tokens: int, base: float, prefill_tps: float):
    """Request timeout grown with the prompt: base seconds plus the time to read the prompt at prefill_tps."""
    if "request_timeout" not in getattr(type(model), "model_fields", {}):
        return model
    return model.model_copy(update={"request_timeout": float(base) + est_tokens / float(prefill_tps)})


def build_searchfirst_v2(corpus: Corpus, llm, composer_llm=None, summarizer: Summarizer | None = None,
                         commandments: list[dict] | None = None, settings: dict | None = None, roles: dict | None = None,
                         image_root: str | Path | None = None, max_rounds: int | None = None,
                         enforce: dict | None = None, **_):
    """enforce: the caller's access filter (an expression over enforced metadata fields). The whole graph then works on
    corpus.restrict(enforce), so no path - search, read by id, outline, cited papers, quick answer, figures, traces -
    reaches a record it excludes; the model never sees the rule and cannot relax it."""
    corpus = corpus.restrict(enforce) if enforce else corpus
    s0, r0 = load_v2()
    S = {**s0, **(settings or {})}
    R = {**r0, **(roles or {})}
    if max_rounds is not None and not (settings or {}).get("max_rounds"):
        S["max_rounds"] = max_rounds
    mode, rounds_cap = S["mode"], int(S["max_rounds"])
    llm = _capped(llm, None, S.get("llm_timeout"))
    composer_llm = _capped(composer_llm or llm, S.get("composer_max_tokens"), S.get("llm_timeout"))
    cmds = commandments or load_commandments(ROOT / "config" / "commandments_searchfirst.yaml")
    box = Toolbox(corpus, summarizer or Summarizer(llm))
    store = TreeStore(corpus)
    gt = GraphTools(store, box)
    # v3 switch schema_filters: the plan may set metadata filters; the fields offered come from the library's schema
    # (enforced fields are never offered: they are applied by the caller through corpus.restrict)
    PlanModel, filter_text = SearchPlanV2, ""
    fschema = getattr(corpus, "schema", None) if S.get("schema_filters", False) else None
    if fschema is not None and fschema.model_fields():
        from sar.retrieval.filters import condition_model
        PlanModel = create_model("SearchPlan", __base__=SearchPlanV2, __doc__=SearchPlan.__doc__, filters=(
            list[condition_model(fschema)], Field(default_factory=list, max_length=3, description=(
                "optional metadata filters, all must hold; set one only when the question itself restricts what "
                "counts (a year, a kind of figure, a part of the paper); leave empty otherwise"))))
        filter_text = ("\n\nMetadata filters you may set in 'filters' (only when the question restricts what counts; "
                       "a filter that finds nothing is relaxed step by step):\n" + fschema.describe())
    tables_by_section: dict[tuple[str, str], list[dict]] = {}
    for a_ in corpus.assets:
        if a_.get("kind") == "table" and a_.get("section_id"):
            tables_by_section.setdefault((a_["doc_id"], a_["section_id"]), []).append(a_)

    def flagged_images(e: dict) -> list[str]:
        """Images (relative to the paper's folder) of badly parsed tables in an evidence item."""
        if e.get("flag_images"):
            return list(e["flag_images"])
        a = corpus.asset_by_id.get(e.get("ref", "")) or {}
        return [e["image_path"]] if e.get("image_path") and a.get("parse_flags") else []

    def pending_images(led: list[dict], shown: set[str]) -> list[tuple[str, Path]]:
        """(key, path) of flagged-table images not yet shown to the analysis, newest evidence first."""
        out = []
        for e in reversed(led):
            for rel in flagged_images(e):
                key = f"{e['doc_id']}/{rel}"
                pth = Path(image_root or _asset_root()) / e["doc_id"] / rel
                if key not in shown and key not in {k for k, _ in out} and pth.exists():
                    out.append((key, pth))
        return out

    from sar.retrieval.tables import table_index_text

    def section_tables_text(h: dict) -> str:
        """Captions and header rows of the tables in a hit's section: what its map line names (table_markers)."""
        sec = store.up.get(h["ref"]) or ""
        d, _, sid = sec.partition("/")
        return " ".join(f"{a.get('caption') or ''} {table_index_text(a)}" for a in tables_by_section.get((d, sid), []))

    def done_assets(led: list[dict]) -> set[str]:
        """Tables whose rows are already in the evidence (read directly or inline in a read section)."""
        return {e["ref"] for e in led} | {x for e in led for x in (e.get("inline_assets") or [])}
    gt.inline_tables = bool(S.get("tables_in_reads", False))
    gt.flag_images = bool(S.get("flag_table_images", False))
    box.table_snippets = bool(S.get("table_snippets", False))    # v3 switch: table hits show header + best rows
    box.table_snippet_chars = int(S.get("table_snippet_chars", 420))
    gt.long_extract = bool(S.get("long_extract", False))        # v3: a too-long section comes back as its best passages
    gt.table_max = int(S.get("table_rows_max_tokens", 0) or 0)
    gt.tables_item_max = int(S.get("table_rows_item_max_tokens", 0) or 0)
    factor = float(S.get("token_factor", 1.0))        # real model tokens per ntok estimate, with margin

    def real(est: int) -> int:
        return int(est * factor)

    def fits(est: int, out_tokens: int) -> bool:
        return real(est) + int(out_tokens) + int(S.get("context_margin", 2048)) <= int(S["context_limit"])

    kcfg = KConfig(context_limit=int(int(S["context_limit"]) / factor), share=float(S["k_share"]), output_reserve=int(S["output_reserve"]),
                   hit_tokens=float(S["hit_tokens"]), k_min=int(S["k_min"]), k_cap=int(S["k_cap"]))
    tools = ["read", "search", "done"] + (["outline", "neighbors"] if mode == "tools" else [])
    if S.get("model_tools"):                  # v3: the tools the model is offered (outline/neighbors done in code)
        tools = [t for t in S["model_tools"] if t in ("read", "search", "done", "outline", "neighbors")]

    def system(role: str) -> SystemMessage:
        text = R[role]
        if role == "analyse_actions":
            text = text.replace("{max_actions}", str(S["max_actions"])).replace(
                "{tools}", "\n".join(f"- {R['tool_' + t]}" for t in tools))
        use = cmds
        if role == "analyse_actions" and R.get("commandments_actions"):
            over = {c["id"]: c for c in R["commandments_actions"]}
            use = [{**c, **over[c["id"]]} if c["id"] in over else c for c in cmds]
        if role == "analyse_actions" and S.get("notes", False) and R.get("notes_rule"):
            # the format example shows notes too (without it the model copied the example and left notes empty)
            text = text.replace('"found": [{"asked": "sensor count"',
                                '"notes": ["12 sensors per hive, one per frame [E1]", "sensors log temperature and humidity '
                                '[E1]"],\n"found": [{"asked": "sensor count"', 1)
            text = f"{text}\n{R['notes_rule']}"
        return SystemMessage(f"{text}\n\nCommandments (always follow):\n{_commandments_text(use)}")

    analyse_role = "analyse_hits" if mode == "hits" else "analyse_actions"
    live = Live(os.environ.get("SAR_LIVE_LOG") or S.get("live_log"),             # per-worker logs when run in parallel
                os.environ.get("SAR_LIVE_FULL_LOG") or S.get("live_full_log"))
    think = int(S.get("thinking_tokens", 0) or 0)
    extra = {"reasoning_effort": S["reasoning_effort"]} if S.get("reasoning_effort") else None
    if think and hasattr(box.summarizer, "extra_tokens"):
        box.summarizer.extra_tokens = think               # summaries of oversized sections: room to think too
        box.summarizer.extra_body = dict(extra or {})

    def full_text(ref: str) -> str:
        """The complete text behind an id, for the logs (passages, figures/tables with their whole HTML, sections)."""
        if ref in corpus.chunk_by_id:
            return corpus.chunk_by_id[ref]["text"]
        if ref in corpus.asset_by_id:
            a = corpus.asset_by_id[ref]
            return "\n".join(x for x in (a.get("caption"), a.get("table_text")) if x)
        if "/" in ref:
            d, sid = ref.split("/", 1)
            ps = sorted((c for c in corpus.chunk_by_id.values() if c["doc_id"] == d and c["id"].startswith(f"{d}#{sid}#")),
                        key=lambda c: c.get("order", 0))
            return "\n\n".join(c["text"] for c in ps)
        return ""

    def originals_of(hits: list[dict], led: list[dict]) -> str:
        """What the analyse prompt showed shortened (hit snippets, evidence digests), in full, labelled."""
        out = []
        for h in hits:
            out.append(f"### hit {h['id']} = {h['ref']} (score {h.get('score')}; the model saw a {len(h.get('snippet', ''))}"
                       f"-character snippet)\n\n````text\n{full_text(h['ref']) or h.get('snippet', '')}\n````\n")
        for e in led:
            out.append(f"### evidence {e['id']} = {e['ref']} ({e['tokens']} tok; full text - the prompt says above whether "
                       f"it was shown shortened)\n\n"
                       f"````text\n{e['text']}\n````\n")
        return "\n".join(out)

    def scall(model, schema, msgs, step, rnd=None, est=0, originals="", images=None, extra_over=None, think_over=None):
        """One streamed call (live log, stops); with a schema the parsed object, else an AIMessage."""
        ex = extra if extra_over is None else extra_over
        if think and step.startswith("answer") and S.get("answer_thinking_cap"):
            # a thinking budget in tokens, so thinking cannot use up the answer's room (OpenRouter; local servers drop it)
            ex = {**(ex or {}), "reasoning_max_tokens": int(S["answer_thinking_cap"])}
        return stream_call(model, msgs, schema=schema, step=step, rnd=rnd, prompt_tokens=int(real(est)) if est else 0,
                           originals=originals, images=images,
                           first_s=float(getattr(model, "request_timeout", None) or S["llm_timeout"]),
                           gap_s=float(S.get("gap_timeout", 60)), live=live,
                           extra=ex,
                           # the answer gets more thinking room: a long multi-paper answer was cut off after its first part
                           think_tokens=think_over if think_over is not None else (max(think, int(S.get("composer_thinking_tokens", 0) or 0))
                                         if think and step.startswith("answer") else think),
                           json_mode=str(S.get("json_mode", "schema")))
    COMPOSER_ROLE = ROLE_V1["composer"] + (f"\n{R['composer_extra']}" if R.get("composer_extra") else "")
    if S.get("answer_brief", False):          # v3: a focused answer (switchable, to measure what brevity costs)
        COMPOSER_ROLE += ("\nKeep the answer focused: answer every part of the question, each in a few sentences with its "
                          "numbers and [E#], without restating the question or adding background.")

    _ID_IN_TEXT = re.compile(r"\b(?:\d{4}\.\d{4,5}|PMC\d{5,9})\b")

    def papers_in_text(text: str) -> tuple[list[str], str]:
        """v3: library papers a text names (by id, or by a known alias of 4+ characters), and the text without them."""
        docs, rest = [], text or ""
        for m in _ID_IN_TEXT.findall(rest):
            if m in corpus.documents and m not in docs:
                docs.append(m)
        rest = _ID_IN_TEXT.sub(" ", rest)
        for name, d in sorted((getattr(corpus, "_aliases", None) or {}).items(), key=lambda x: -len(x[0])):
            if len(name) >= 4 and d in corpus.documents and re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", rest, re.I):
                if d not in docs:
                    docs.append(d)
                rest = re.sub(rf"(?<![\w-]){re.escape(name)}(?![\w-])", " ", rest, flags=re.I)
        return docs, re.sub(r"\s+", " ", rest).strip(" ,;:-")

    def paper_outline(d: str, read: set[str]) -> str:
        """v3 read_outline: a paper's top-level sections (ids, sizes, read marks) and its tables/figures with ids,
        within read_outline_max_tokens."""
        cap = int(S.get("read_outline_max_tokens", 450))
        secs = gt.outline(d, 1, read=read).splitlines()
        assets = [a for a in corpus.assets if a["doc_id"] == d and a.get("kind") in ("table", "figure")]
        lines = [f"Outline of {short_name(corpus, d)} ({d}), with its tables and figures (read any by id):"]
        for ln in secs:
            if ntok("\n".join(lines + [ln])) > cap * 0.6:
                lines.append("  ...")
                break
            lines.append(ln)
        for a in assets:
            cap_ = re.sub(r"\s+", " ", (a.get("caption") or "").strip())[:70]
            ln = f"  {a['asset_id']} ({a.get('label') or a['kind']}): {cap_}"
            if ntok("\n".join(lines + [ln])) > cap:
                lines.append(f"  ... {len(assets)} tables/figures in all")
                break
            lines.append(ln)
        return "\n".join(lines)

    def cited_in_library(items: list[dict], known_docs: set[str]) -> str:
        """v3 cite_leads: library papers that the read text cites, with the citation marker, title and year."""
        out, seen_ = [], set(known_docs)
        for e in items:
            got = []
            for c in e.get("cites") or []:
                ch = corpus.chunk_by_id.get(c) or {}
                for rid in ch.get("cited_ref_ids") or []:
                    ref = (getattr(corpus, "references", None) or {}).get(rid) or {}
                    d = ref.get("matched_doc_id")
                    if d and d in corpus.documents and d not in seen_:
                        seen_.add(d)
                        doc = corpus.documents[d]
                        got.append(f"[{ref.get('order', '?')}] = {d} \"{(doc.get('title') or '')[:90]}\" ({doc.get('year')})")
                for d in ch.get("cited_doc_ids") or []:
                    if d in corpus.documents and d not in seen_:
                        seen_.add(d)
                        doc = corpus.documents[d]
                        got.append(f"{d} \"{(doc.get('title') or '')[:90]}\" ({doc.get('year')})")
            if got:
                out.append(f"{e['id']} cites: " + "; ".join(got))
        if not out:
            return ""
        lines = "; ".join(out)
        n = int(S.get("cite_leads_max", 6))
        parts = lines.split("; ")
        return ("papers in the library that the evidence just read cites (search inside one, or read its sections, "
                "to follow a citation): " + "; ".join(parts[:n]) + (" ..." if len(parts) > n else ""))

    # ------------------------------------------------------------ plan (as v1, with why)
    def plan(state: V2State):
        q = state["question"]
        sp = system("plan")
        pm = [SystemMessage(sp.content + filter_text) if filter_text else sp, HumanMessage(f"Question: {q}")]
        # v3 plan_thinking_tokens: a smaller thinking room for the plan (a looping plan used all 4800 tokens, twice)
        pthink = int(S["plan_thinking_tokens"]) if S.get("plan_thinking_tokens") and think else None
        try:
            p = scall(_capped(llm, S.get("plan_max_tokens", 800), None), PlanModel, pm, "plan",
                      est=ntok(pm[0].content) + ntok(q), think_over=pthink)
        except (StreamStop, ValueError) as ex:            # e.g. a misnamed field ("keywords" for "keyphrases"): once more
            if quick.requested():                          # answer now: no plan; the question itself is searched
                p = PlanModel.model_construct(searches=[], why="(answer now: planning stopped; searching the question)")
            else:
                pm2 = pm + [HumanMessage(f"Your last output failed: {str(ex)[:300]}. Reply again with one JSON object "
                                         "that follows the schema exactly (field names as given).")]
                try:
                    p = scall(_capped(llm, S.get("plan_max_tokens", 800), None), PlanModel, pm2, "plan (retry)",
                              est=ntok(pm[0].content) + ntok(q), think_over=pthink)
                except (StreamStop, ValueError) as ex2:
                    if not S.get("plan_fallback", False):
                        raise
                    # v3: planning failed twice; the question itself is searched instead of failing the run
                    p = PlanModel.model_construct(searches=[], why=f"(planning failed: {str(ex2)[:120]}; searching "
                                                                      f"the question itself)")
        an = read_question(corpus, q)
        docs = list(an.doc_ids)
        if not _VISUAL_Q.search(q):
            docs += [d for d in named_papers(corpus, q) if d not in docs]
        for name in p.papers:
            for d in read_question(corpus, name).doc_ids:
                if d not in docs and name.lower() in q.lower():
                    docs.append(d)
        aliases = {d: [n for n in (corpus._aliases or {}) if corpus._aliases[n] == d] for d in docs}
        studied = [d for d in docs if any(studied_by_others(q, n) for n in aliases[d])]
        docs = [d for d in docs if d not in studied]
        strict = bool(p.strict and _DEMAND.search(q))
        explicit_year = bool(re.search(r"\b(?:19|20)\d{2}\b", q))
        hints = {"papers": docs[:5], "heading": p.heading.strip(), "kinds": [x for x in p.kinds if x in KINDS],
                 "year_min": p.year_min if explicit_year else None, "year_max": p.year_max if explicit_year else None,
                 "strict": strict, "studied": studied}
        f_notes: list[str] = []
        if filter_text:
            from sar.retrieval.filters import conditions_to_expr, describe_expr
            fexpr, f_notes = conditions_to_expr(list(getattr(p, "filters", None) or []), fschema)
            hints["filter"] = fexpr
            if fexpr:
                f_notes = [f"plan filter: {describe_expr(fexpr)}"] + f_notes
        texts = list(dict.fromkeys([q] + [x for x in (search_text(s.model_dump(), q) for s in p.searches) if x]))[:5]
        nb = [{"round": 0, "why": p.why, "calls": [f"plan: papers named {', '.join(short_name(corpus, d) for d in docs) or 'none'}"]
               + f_notes}] if S["notebook"] else []
        bud = dict(state.get("budget") or {})
        if str(S.get("budget", "")) == "auto":
            # ceiling, not a target: what the answer call can hold = context - system - question - answer - images
            comp_sys = ntok(COMPOSER_ROLE) + ntok(_commandments_text(cmds))
            room = (int(S["context_limit"]) - int(S.get("context_margin", 2048)) - int(S["composer_max_tokens"])
                    - int(S.get("image_reserve", 8000)))
            bud["context_tokens"] = max(2000, int(room / factor) - comp_sys - ntok(q) - 300)
            bud["auto"] = True
        out_budget = {"budget": bud} if bud.get("auto") else {}
        return {**out_budget, "plan": p.model_dump(), "hints": hints, "missing_papers": list(an.unknown_papers),
                "queries": [{"text": t, "scope": []} for t in texts], "asked": [], "hits": [], "seen": [], "n_hits": 0,
                "rounds": 0, "expansions": 0, "rechecked": False, "ledger_tokens": 0, "notebook": nb, "views": [],
                "trace": [{"node": "plan", "why": p.why, "queries": texts, "hints": hints, "missing_papers": an.unknown_papers, "budget": bud}]}

    def _number(state: V2State, leads: list[dict]) -> tuple[list[dict], int]:
        n = state.get("n_hits", 0)
        out = []
        for x in leads:
            n += 1
            out.append({**x, "id": f"H{n}"})
        return out, n

    def _k(state: V2State) -> tuple[int, dict]:
        led = state.get("ledger", [])
        views = sum(ntok(v) for v in state.get("views", []))
        k, ar = dynamic_k(kcfg, ntok(system(analyse_role).content),
                          ntok(notebook_text(state.get("notebook", []), int(S["log_max_tokens"]))) if S["notebook"] else 0,
                          ntok(_ledger_view(led, full=True)), ntok(state["question"]) + 200 + views)
        if str(S["k"]) == "auto":
            return k, ar
        return min(int(S["k"]), k), {**ar, "k": min(int(S["k"]), k), "ceiling": int(S["k"]), "fixed": True}

    # ------------------------------------------------------------ search
    def unread_elsewhere(docs: set[str], ev: list[dict]) -> str:
        """Tables and appendix sections of these papers that no evidence holds (by id), for a round that only re-read."""
        got = {e["ref"] for e in ev} | {a for e in ev for a in e.get("inline_assets") or []}
        parts = []
        for d in sorted(docs):
            tabs = [a for a in corpus.assets if a["doc_id"] == d and a["kind"] == "table" and a["asset_id"] not in got]
            apps = [f"{d}/{sid}" for (dd, sid), sec in corpus.sections.items() if dd == d and re.match(r"s[A-Z](\.|$)", sid)
                    and not any(r == f"{d}/{sid}" or r.startswith(f"{d}/{sid}.") or r.startswith(f"{d}#{sid}") for r in got)]
            items = [f"{a['asset_id']} ({(a.get('caption') or a.get('label') or '')[:70]})" for a in tabs[:6]] + apps[:4]
            if items:
                parts.append("; ".join(items))
        return " | ".join(parts)

    def read_abstracts(state: V2State, docs: list[str]) -> tuple[dict, str]:
        """Before the first analysis: the abstract of every paper the question names (headline numbers live there).
        A large 'abstract' node (MinerU sometimes files the body under it) gives its first passage; a paper with no
        abstract node gives its first passage."""
        led = state.get("ledger", [])
        budget, used = state["budget"]["context_tokens"], state.get("ledger_tokens", 0)
        got = {e["ref"] for e in led} | _read_refs(led)
        picks, none = [], []
        for d in docs:
            ab = store.get(f"{d}/s_abstract")
            if ab and ab["tokens"] <= int(S.get("abstract_max_tokens", 1500)):
                pick = ab["id"]
            else:
                first = next((c["chunk_id"] for c in corpus.chunks if c["doc_id"] == d
                              and (not ab or c.get("section_id") == "s_abstract")), None)
                pick = first
                if not ab:
                    none.append(d)
            if pick and pick not in got:
                picks.append(pick)
        if not picks:
            return {}, ""
        rn, items = gt.read(picks, room=budget - used, cap=int(S["read_cap"]), focus=state["question"],
                            window=int(state["budget"].get("summary_window", 12000)))
        n, new = _last_id(led), []
        for it in items:
            if it["ref"] in got or used + it["tokens"] > budget:
                continue
            n += 1
            used += it["tokens"]
            got.add(it["ref"])
            new.append({**it, "id": f"E{n}"})
        note = (f"abstracts of the named papers: read {', '.join(picks)}"
                + (f" -> {', '.join(e['id'] for e in new)}" if new else "")
                + (f" (no abstract node: {', '.join(none)}; read its first passage)" if none else ""))
        out = {"ledger": new, "ledger_tokens": used} if new else {}
        return out, note

    def search(state: V2State):
        h, qs = state["hints"], state["queries"]
        if S.get("scope_from_text", False) and state["rounds"] > 0:
            # v3: a paper id or known paper name written into a later query becomes the query's scope
            fixed = []
            for q in qs:
                docs_q, rest_q = papers_in_text(q["text"])
                if docs_q and rest_q:
                    sc = list(q.get("scope") or [])
                    fixed.append({**q, "text": rest_q, "scope": sc + [d for d in docs_q[:2] if d not in sc] if not sc
                                  else sc})
                else:
                    fixed.append(q)
            # identical texts with the same scope once
            qs = list({(q["text"].lower(), tuple(q.get("scope") or [])): q for q in fixed}.values())
            fixed = qs
            qs = fixed
        k, karith = _k(state)
        visual = visual_kinds(state["question"], state["plan"].get("needs_image", False))
        survey = not h["papers"] and not h["studied"]
        have = _read_refs(state.get("ledger", []))
        excl = set(state["seen"]) | have
        n_assets, asset_kinds = (4, visual) if visual else (1, visual)
        if not visual and S.get("number_tables", False):
            wants = state["question"] + " " + " ".join((state.get("analysis") or {}).get("missing") or [])
            if _NUMBERS_ASKED.search(wants):
                n_assets, asset_kinds = int(S.get("number_tables_n", 3)), ["table"]
        common = dict(heading=h["heading"], year_min=h["year_min"], year_max=h["year_max"], kinds=h["kinds"],
                      n_assets=n_assets, asset_kinds=asset_kinds, studied=h["studied"])
        if h.get("filter"):
            common["filter"] = h["filter"]
        relaxed_note = ""
        free = [q["text"] for q in qs if not q.get("scope")]
        box.pinned = " ".join(q["text"] for q in qs)       # snippets pick sentences by all searches of this round
        leads = []
        if free:
            leads += box.search(free, papers=h["papers"], strict=h["strict"], k=k, n_papers=5 if survey else 0,
                                exclude=excl, **common)
            if h.get("filter") and not leads:
                # the model's filter found nothing: relax it step by step (enforced filters are not in it)
                from sar.retrieval.filters import describe_expr, relaxations
                for weaker in relaxations(h["filter"]):
                    common = {**{k_: v for k_, v in common.items() if k_ != "filter"},
                              **({"filter": weaker} if weaker else {})}
                    leads += box.search(free, papers=h["papers"], strict=h["strict"], k=k,
                                        n_papers=5 if survey else 0, exclude=excl, **common)
                    if leads:
                        relaxed_note = (f"filter {describe_expr(h['filter'])} found nothing; searched with "
                                        f"{describe_expr(weaker)}")
                        break
        for q in (q for q in qs if q.get("scope")):
            # scoped: exclude only what was read, so a hit shown earlier but skipped can come back
            leads += gt.search([q["text"]], k=max(4, k // 4), scope=q["scope"], exclude=have, n_papers=0, **common)
        box.pinned = ""
        waiting = state.get("hits", [])
        refs = {w["ref"] for w in waiting}
        leads = [x for x in dict((x["ref"], x) for x in leads).values() if x["ref"] not in refs]
        hits, n = _number(state, leads)
        hits = waiting + hits
        log_tools("search", state["rounds"] + 1, "# search - round " + str(state["rounds"] + 1) + "\n\n"
                  + "".join(f"- query: `{q['text']}`" + (f" scope {q['scope']}" if q.get("scope") else "") + "\n" for q in qs)
                  + f"- k: `{json.dumps(karith)}`\n- hints: `{json.dumps(h, default=str)}`\n- excluded (already shown or read): "
                    f"{len(excl)}\n\n## ranked hits ({len(hits)}; new this round: {len(leads)})\n\n"
                  + "\n".join(f"### {x['id']} = {x['ref']} (score {x.get('score')}, {x.get('kind')}, {x.get('tokens')} tok)\n"
                               f"breadcrumb: {x.get('breadcrumb')}\n\nsnippet the model sees:\n````text\n{x.get('snippet', '')}\n"
                               f"````\nfull text:\n````text\n{full_text(x['ref'])}\n````\n" for x in hits))
        nb = state.get("notebook", [])
        extra_out: dict = {}
        if state["rounds"] == 0 and mode != "hits" and S.get("read_abstracts", False) and h["papers"]:
            extra_out, ab_note = read_abstracts(state, list(dict.fromkeys(h["papers"])))
            if ab_note and S["notebook"]:
                nb = _note(nb, 1, ab_note)
        n_full = int(S.get("top_full", 0) or 0)
        if n_full > 0 and mode != "hits" and not quick.requested():
            # v3 switch: the best new passage hits of this search are read in full right away (they get E ids and
            # can be cited) and leave the hit list, so they are not shown twice
            led0 = state.get("ledger", []) + extra_out.get("ledger", [])
            got = {e["ref"] for e in led0} | _read_refs(led0)
            picks = [x["ref"] for x in leads if x["kind"] == "chunk" and x["ref"] not in got][:n_full]
            if picks:
                budget = state["budget"]["context_tokens"]
                used = extra_out.get("ledger_tokens", state.get("ledger_tokens", 0))
                rn, items = gt.read(picks, room=budget - used, cap=int(S["read_cap"]), focus=state["question"],
                                    window=int(state["budget"].get("summary_window", 12000)))
                n_e, new = _last_id(led0), []
                for it in items:
                    if it["ref"] in got or used + it["tokens"] > budget:
                        continue
                    n_e += 1
                    used += it["tokens"]
                    got.add(it["ref"])
                    new.append({**it, "id": f"E{n_e}", "via": "top hit"})
                if new:
                    extra_out = {**extra_out, "ledger": extra_out.get("ledger", []) + new, "ledger_tokens": used}
                    done_refs = {e["ref"] for e in new}
                    hits = [x for x in hits if x["ref"] not in done_refs]
                    if S["notebook"]:
                        nb = _note(nb, state["rounds"] + 1, "top hits read in full: "
                                   + ", ".join(f"{e['ref']} -> {e['id']}" for e in new))
        if relaxed_note and S["notebook"]:
            nb = _note(nb, state["rounds"] + 1, relaxed_note)
        if S["notebook"]:
            papers = len({x["doc_id"] for x in hits})
            nb = _note(nb, state["rounds"] + 1, f"search {' | '.join(q['text'] + (' in ' + ','.join(q['scope']) if q.get('scope') else '') for q in qs)}"
                       f" -> {len(leads)} new hits from {papers} papers (k={k})")
        pool = list(state.get("pool", []))
        if S.get("read_first_history", False):           # earlier hits stay candidates for the read-first rule
            have_p = {x["ref"] for x in pool}
            pool += [{k: x.get(k) for k in ("ref", "doc_id", "kind", "snippet", "breadcrumb", "tokens")}
                     for x in hits if x["ref"] not in have_p]
        if state["rounds"] == 0:                         # the first search, ranked: what an early answer draws on
            extra_out["first_hits"] = [{k: x.get(k) for k in ("ref", "doc_id", "kind", "tokens")} for x in hits]
        return {**extra_out, "hits": hits, "n_hits": n, "pool": pool,
                "seen": list(dict.fromkeys(state["seen"] + [x["ref"] for x in hits])),
                "asked": state["asked"] + [q["text"] for q in qs], "queries": [], "notebook": nb,
                "trace": [{"node": "search", "queries": [q["text"] for q in qs], "scopes": [q.get("scope") for q in qs],
                           "hints": h, "k": karith, "hits": [x["ref"] for x in hits]}]}

    # ------------------------------------------------------------ analyse
    def _map_view(state: V2State) -> str:
        """Hits per paper: a hit map (ancestors only, siblings counted) in mode tools, flat section groups otherwise."""
        hits, read = state["hits"], _read_refs(state.get("ledger", [])) | {e["ref"] for e in state.get("ledger", [])}
        by_doc: dict[str, list[dict]] = {}
        for x in hits:
            by_doc.setdefault(x["doc_id"], []).append(x)
        out = []
        for d, hs in by_doc.items():
            title = corpus.documents[d]["title"]
            head = f"PAPER [{d}] {title} (year {corpus.documents[d].get('year') or 'unknown'})"
            nodes = [x["ref"] for x in hs if x["kind"] != "paper"]
            card = [x for x in hs if x["kind"] == "paper"]
            if mode == "tools" and len(nodes) >= 2:
                body = gt.hit_map(nodes, {x["ref"]: f"[{x['id']}] {x['snippet']}" for x in hs}, read=read)
            else:
                groups: dict[str, list[dict]] = {}
                for x in hs:
                    if x["kind"] == "paper":
                        continue
                    sec = store.up.get(x["ref"], d)
                    groups.setdefault(sec, []).append(x)
                lines = []
                for sec, xs in groups.items():
                    node = store.get(sec) or {"label": "", "tokens": 0}
                    tag = " (read)" if sec in read else ""
                    lines.append(f"[{sec}] {store.label_path(sec).split(' > ', 1)[-1] if sec != d else 'paper'} "
                                 f"({node['tokens']} tok{tag})")
                    lines += [f"    [{x['id']}] {x['ref']} {x['kind']}, {x['tokens']} tok: {x['snippet']}" for x in xs]
                body = "\n".join(lines)
            if card:
                body = f"[{card[0]['id']}] paper card: {card[0]['snippet']}\n" + body
            if S.get("table_markers", False):
                body = table_markers(body, tables_by_section, lambda r: (corpus.chunk_by_id.get(r) or {}).get("text", ""),
                                     done_assets(state.get("ledger", [])))
            out.append(f"{head}\n{body}")
        return "\n\n".join(out) or "(no new hits)"

    def analyse(state: V2State):
        led = state.get("ledger", [])
        left = state["budget"]["context_tokens"] - state.get("ledger_tokens", 0)
        note = ""
        if state.get("missing_papers"):
            note = (f"\n\nNot in the collection (checked): {', '.join(state['missing_papers'])}. If the question is only "
                    "about that paper, drop everything and set done.")
        log = f"Run log so far:\n{notebook_text(state.get('notebook', []), int(S['log_max_tokens']))}\n\n" if S["notebook"] else ""
        views = "".join(f"\n\n{'Outline' if S.get('read_outline') else 'Outline you asked for'}:\n{v}"
                        for v in state.get("views", []))
        rnd = state["rounds"] + 1
        sys_msg = system(analyse_role)
        shown, n_hits = state["hits"], len(state["hits"])

        cut = {"n": 0}                    # evidence items shown shortened (oldest first) when the prompt would not fit

        def ev_view() -> str:
            n = cut["n"]
            if not n:
                return _ledger_view(led, full=True)
            short = _ledger_view(led[:n], max_chars=250)
            rest = _ledger_view(led[n:], full=True) if led[n:] else ""
            return (f"(The first {n} items are shortened to fit the context - read their ids again to see them whole.)\n"
                    f"{short}" + (f"\n\n{rest}" if rest else ""))

        def build(hs: list[dict]) -> str:
            # order kept as before: the measured cache reuse was the same either way (system prompt + question)
            if mode == "hits":
                return (f"Question: {state['question']}\n\n{log}Evidence so far:\n{ev_view()}\n\n"
                        f"New hits, grouped by paper:\n{hits_view(hs)}\n\nQueries already run: "
                        f"{'; '.join(state['asked'])}\nRound {rnd} of {rounds_cap}. Evidence budget left: {left} tokens.{note}")
            kept_notes = state.get("notes", []) if S.get("notes", False) else []
            nview = ("Notes so far (kept for you; add only new facts):\n" + "\n".join(f"- {x}" for x in kept_notes) + "\n\n"
                     if kept_notes else "")
            return (f"Question: {state['question']}\n\n{log}{nview}Evidence so far:\n{ev_view()}\n\n"
                    f"New search results, as a map per paper:\n{_map_view({**state, 'hits': hs})}{views}\n\nSearches already run: "
                    f"{'; '.join(state['asked'])}\nRound {rnd} of {rounds_cap}. Evidence budget left: {left} tokens.{note}")

        # the prompt must fit the served context: first shorten the oldest evidence items, then drop the last hits
        msg = build(shown)
        est = ntok(sys_msg.content) + ntok(msg)
        while not fits(est, int(S["output_reserve"])) and cut["n"] < len(led):
            cut["n"] = min(len(led), cut["n"] + max(1, len(led) // 4))
            msg = build(shown)
            est = ntok(sys_msg.content) + ntok(msg)
        while not fits(est, int(S["output_reserve"])) and len(shown) > 5:
            shown = shown[: int(len(shown) * 0.8)]
            msg = build(shown)
            est = ntok(sys_msg.content) + ntok(msg)
        # badly parsed tables read since the last analysis: their images come along (flag_table_images)
        imgs = pending_images(led, set(state.get("imaged", []))) if S.get("flag_table_images", False) else []
        imgs = imgs[: int(S.get("flag_images_max", 2))]
        img_tok = int(S.get("image_tokens", 2000))
        while imgs and not fits(est + len(imgs) * img_tok, int(S["output_reserve"])):
            imgs = imgs[:-1]
        est += len(imgs) * img_tok

        def human(text: str) -> HumanMessage:
            if not imgs:
                return HumanMessage(text)
            text += ("\n\nAttached images: " + ", ".join(f"{k} (a table whose parsed rows above are unreliable)" for k, _ in imgs)
                     + ". Read the values from the images.")
            return HumanMessage(content=[{"type": "text", "text": text}] + [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _image_b64(pth, None)}} for _, pth in imgs])
        cap = int(S.get("analyse_max_tokens", 2000)) + (int(S.get("notes_extra_tokens", 800)) if S.get("notes") else 0)
        ana_llm = _timed(_capped(llm, cap, None), real(est), S["llm_timeout"],
                         S.get("prefill_tps", 150))
        size = {"prompt_tokens_est": est, "prompt_tokens_real_est": real(est), "hits_shown": len(shown), "hits": n_hits,
                "evidence_shortened": cut["n"],
                "timeout_s": getattr(ana_llm, "request_timeout", None)}
        if mode == "hits":
            a = scall(ana_llm, hits_schema([h["id"] for h in shown]), [sys_msg, human(msg)], "analyse", rnd, est,
                      originals=originals_of(shown, led))
            out = a.model_dump()
            asked = {x.lower().strip() for x in state["asked"]}
            nxt = list(dict.fromkeys(search_text(s.model_dump()) for s in a.next_searches))
            nxt = [x for x in nxt if x and x.lower() not in asked][:3]
            if not nxt and a.missing and not a.done:
                nxt = [x for x in (to_keyphrases(m) for m in a.missing) if x and x.lower() not in asked][:3]
            out["queries"] = [{"text": t, "scope": []} for t in nxt]
            kept = [d.hit for d in a.decisions if d.action != "drop"]
        else:
            schema = actions_schema(tools, int(S["max_actions"]), notes=bool(S.get("notes", False)))
            try:
                a = scall(ana_llm, schema, [sys_msg, human(msg)], "analyse", rnd, est,
                          originals=originals_of(shown, led))
            except (StreamStop, ValueError) as ex:
                # one more try with the reason (the same prompt, so the server's cache makes it cheap); then no actions
                why = ex.reason if isinstance(ex, StreamStop) else "the output was not valid JSON"
                size["retry"] = why
                try:
                    a = scall(ana_llm, schema, [sys_msg, human(msg + f"\n\nYour last output failed: {why}. "
                                                                "Answer again, briefly, with at most 8 ids per action.")],
                              "analyse (retry)", rnd, est)
                except (StreamStop, ValueError) as ex2:
                    size["failed"] = ex2.reason if isinstance(ex2, StreamStop) else "invalid JSON"
                    a = schema(why=f"(no usable output: {size['failed']})", found=[], missing=[], actions=[])
            out = a.model_dump()
            # done next to reads = read these, then answer; done next to a search/outline/neighbors waits for those
            out["done"] = any(x.tool == "done" for x in a.actions) and not any(x.tool in ("search", "outline", "neighbors")
                                                                              for x in a.actions)
            asked = {x.lower().strip() for x in state["asked"]}
            by_hit = {h["id"]: h for h in state["hits"]}
            qs, repairs = [], []
            spare = [k for x in a.actions if x.tool != "search" for k in x.keyphrases]
            for x in a.actions:
                if x.tool == "search":
                    kp = list(x.keyphrases)
                    if not kp and spare and x.subject:
                        kp = spare[:4]
                        repairs.append(f"search {x.subject}: no keyphrases; used those given on other actions ({', '.join(kp)})")
                    if not kp:
                        repairs.append(f"search {x.subject or '(no subject)'}: dropped, a search needs keyphrases")
                        continue
                    t = search_text({"subject": x.subject, "keyphrases": kp})
                    if t and t.lower() not in asked:
                        # scope: the explicit field; ids on a search action are read as scope too (older outputs)
                        sc = [by_hit[i]["ref"] if i in by_hit else store.resolve(i) for i in (x.scope or x.ids)]
                        qs.append({"text": t, "scope": [i for i in dict.fromkeys(sc) if store.get(i)]})
            if not qs and a.missing and not out["done"] and not any(x.tool in ("read", "outline", "neighbors") for x in a.actions):
                # only short items: a missing entry written as a sentence is not a search
                qs = [{"text": t, "scope": []} for t in (to_keyphrases(m) for m in a.missing if len(m.split()) <= 8)
                      if t and t.lower() not in asked][:3]
            out["queries"] = qs[:3]
            out["repairs"] = repairs
            kept = sorted({i for x in a.actions if x.tool == "read" for i in x.ids})
        # S7: several named papers, one without any evidence or kept hit -> a search for it, and not done yet
        named, by_id = state["hints"]["papers"], {h["id"]: h for h in state["hits"]}
        bare = []
        if len(named) >= 2 and rnd < rounds_cap:
            got = {e.get("doc_id") for e in led} | {by_id[i]["doc_id"] for i in kept if i in by_id} | \
                  {(store.get(i) or {}).get("doc_id") for i in kept}
            bare = [d for d in named if d not in got]
            short = [to_keyphrases(m) for m in out.get("missing", []) if len(m.split()) <= 8]   # sentences are no query
            topic = " ".join(short[:2]) or to_keyphrases(state["question"])
            asked = {x.lower().strip() for x in state["asked"]}
            extra = [{"text": f"{short_name(corpus, d)} {topic}".strip(), "scope": [d] if mode != "hits" else []} for d in bare]
            extra = [x for x in extra if x["text"].lower() not in asked]
            if extra:
                out["queries"] = (extra + out["queries"])[:3]
                out["done"] = False
        nb = state.get("notebook", [])
        if S["notebook"]:
            nb = [dict(e) for e in nb]
            if not nb or nb[-1]["round"] != rnd:
                nb.append({"round": rnd, "calls": []})
            shown_ids = [h["id"] for h in shown]
            nb[-1].update({"why": a.why, "kept": kept, "dropped": [i for i in shown_ids if i not in kept and mode == "hits"],
                           "open": out.get("missing", [])})
        new_notes = []
        if S.get("notes", False) and mode != "hits":
            valid_ids = {e["id"] for e in led}
            # a note must name read evidence: facts seen only in snippets are leads, not notes
            new_notes = [x.strip() for x in out.get("notes") or [] if set(re.findall(r"E\d+", x)) & valid_ids]
        if imgs:
            size["images"] = [k for k, _ in imgs]
        return {"analysis": out, "queries": out["queries"], "rounds": rnd, "notebook": nb, "views": [], "notes": new_notes,
                "imaged": list(state.get("imaged", [])) + [k for k, _ in imgs],
                "trace": [{"node": "analyse", **{k: v for k, v in out.items()}, "next_queries": [q["text"] for q in out["queries"]],
                           "papers_without_evidence": bare, "notebook": notebook_text(nb) if S["notebook"] else "",
                           **size}]}

    # ------------------------------------------------------------ explore (code)
    def explore(state: V2State):
        budget, used = state["budget"]["context_tokens"], state.get("ledger_tokens", 0)
        led = state.get("ledger", [])
        have = _read_refs(led) | {e["ref"] for e in led}
        by_id = {h["id"]: h for h in state["hits"]}
        n, new, leads, notes, calls, over, views = _last_id(led), [], [], [], [], [], []
        n_exp = state["expansions"]
        rnd = state["rounds"]
        nb = state.get("notebook", [])

        def log(line: str):
            nonlocal nb
            notes.append(line)
            if S["notebook"]:
                nb = _note(nb, rnd, line)

        def add(item: dict) -> bool:
            nonlocal n, used
            if item["ref"] in have or (item["kind"] in ("chunk", "section") and item["cites"] and set(item["cites"]) <= have):
                return True
            if used + item["tokens"] > budget:
                over.append(f"{item['breadcrumb'][-70:]} ({item['tokens']} tok)")
                return False
            n += 1
            used += item["tokens"]
            new.append({**item, "id": f"E{n}"})
            have.add(item["ref"])
            if item["kind"] != "summary":
                have.update(item["cites"] if item["kind"] in ("chunk", "section") else [])
            return True

        p, hint_docs = state["plan"], state["hints"]["papers"]
        failed = False                           # a read named an unknown id this round
        rereads = 0                              # reads of items already in the evidence this round
        guarded = False                          # the once-per-run guard fired this round
        if state["rounds"] == 1 and p.get("summarize") and _OVERVIEW.search(state["question"]) and hint_docs:
            for d in hint_docs[:2]:
                item = box.summarize(d, direction=p["direction"], focus=state["question"],
                                     window=int(state["budget"].get("summary_window", 12000)), room=budget - used)
                calls.append({"name": "summarize", "args": {"doc_id": d, "direction": p["direction"]}})
                if item and add(item):
                    log(f"summarize {d} -> E{n} ({item['tokens']} tok)")
        an = state["analysis"]
        if mode == "hits":
            decisions = [d for d in an["decisions"] if d["hit"].strip("[] ") in by_id and d["action"] != "drop"]
            whole = ("section", "parent")
            for d in decisions:
                if d["action"] == "keep" or d["how"] not in whole or n_exp >= int(S["max_expansions"]):
                    h = by_id[d["hit"].strip("[] ")]
                    if add(box.read(h)):
                        log(f"read {d['hit']} {h['ref']} -> E{n}")
            for d in decisions:
                if d["action"] != "expand" or n_exp >= int(S["max_expansions"]):
                    continue
                h, how = by_id[d["hit"].strip("[] ")], d["how"] if d["how"] in EXPANSIONS else "neighbors"
                n_exp += 1
                calls.append({"name": "expand", "args": {"hit": h["ref"], "how": how}})
                note, items, found = box.expand(h, how, budget - used, state["question"], set(state["seen"]) | have)
                k0 = len(new)
                for it in items + ([box.read(h)] if how in whole else []):
                    add(it)
                leads += [x for x in found if x["ref"] not in {y["ref"] for y in leads}]
                log(f"expand {d['hit']} {how}: {note}" + (f" -> {', '.join(e['id'] for e in new[k0:])}" if new[k0:] else "")
                    + (f", {len(found)} new leads" if found else ""))
        else:
            for r in an.get("repairs", []):
                log(r)
            for act in an.get("actions", []):
                ids = [by_id[i.strip('[] ')]["ref"] if i.strip("[] ") in by_id else i for i in act.get("ids", [])]
                bad = [i for i in ids if str(i).startswith(EXAMPLE_PREFIX)]
                if bad:                                  # ids from the format example in the prompt are never run
                    log(f"{act['tool']} {', '.join(bad)}: ignored, an id from the format example")
                    ids = [i for i in ids if i not in bad]
                tool = act["tool"]
                if tool == "read":
                    if S.get("passage_reads_section", True):
                        # decide per section: a passage id stands for its section when that section fits read_cap
                        up = []
                        for i in ids:
                            r = store.resolve(i)
                            node, sec = store.get(r), store.up.get(r)
                            snode = store.get(sec) if sec else None
                            if node and node["kind"] == "passage" and snode and snode["kind"] == "section" \
                                    and snode["tokens"] <= int(S["read_cap"]):
                                up.append(sec)
                            else:
                                up.append(r)
                        if up != ids:
                            log(f"read {', '.join(ids)}: passages widened to their sections {', '.join(x for x in up if x not in ids)}")
                        ids = list(dict.fromkeys(up))
                    calls.append({"name": "read", "args": {"ids": ids}})
                    # already in the evidence: say so plainly (a bare size looked like a cut-off read and was re-read)
                    owned = {e["ref"]: e["id"] for e in led + new}
                    owned.update({x: e["id"] for e in led + new for x in e.get("inline_assets") or []})
                    again = [i for i in ids if store.resolve(i) in owned]
                    if again:
                        rereads += len(again)
                        log("read " + ", ".join(again) + ": already in the evidence as "
                            + ", ".join(owned[store.resolve(i)] for i in again) + " (complete, shown above); nothing new")
                        if S.get("reread_hint", False) and len(again) == len(ids):
                            hint = unread_elsewhere({(store.get(store.resolve(i)) or {}).get("doc_id") for i in again} - {None},
                                                    led + new)
                            if hint:
                                log("not read yet in those papers: " + hint)
                        ids = [i for i in ids if i not in again]
                        if not ids:
                            continue
                    k0 = len(new)
                    rn, items = gt.read(ids, room=budget - used, cap=int(S["read_cap"]), focus=state["question"],
                                        window=int(state["budget"].get("summary_window", 12000)))
                    for it in items:
                        add(it)
                    failed = failed or any("unknown id" in x for x in rn)
                    log(f"read {', '.join(ids)}: {'; '.join(rn)}" + (f" -> {', '.join(e['id'] for e in new[k0:])}" if new[k0:] else ""))
                elif tool == "outline" and ids:
                    calls.append({"name": "outline", "args": {"id": ids[0], "depth": act.get("depth", 2)}})
                    v = gt.outline(ids[0], max(1, min(int(act.get("depth") or 2), 3)), read=have)
                    views.append(v)
                    log(f"outline {ids[0]} -> {v.count(chr(10)) + 1} lines (shown next round)")
                elif tool == "neighbors" and ids and (store.get(store.resolve(ids[0])) or {}).get("kind") != "passage":
                    kind = (store.get(store.resolve(ids[0])) or {}).get("kind", "unknown id")
                    log(f"neighbors {ids[0]}: skipped, it is a {kind}; neighbors needs a passage id (read or outline a section)")
                elif tool == "neighbors" and ids:
                    calls.append({"name": "neighbors", "args": {"id": ids[0], "edges": act.get("edges")}})
                    note, found = gt.neighbors(ids[0], act.get("edges"), exclude=set(state["seen"]) | have,
                                               query=state["question"])
                    leads += [x for x in found if x["ref"] not in {y["ref"] for y in leads}]
                    log(f"neighbors {ids[0]} {','.join(act.get('edges') or ['next'])}: {note}")
        if mode != "hits" and S.get("read_more_guard", True) and not state.get("guarded") and hint_docs:
            # once per run: a named paper that still has no evidence after this round gets its best-ranked unread
            # section read (on qwen the earlier, broader guard added sections that only diluted the evidence)
            looking = any(a["tool"] == "outline" for a in an.get("actions", []))   # it reads from the outline next round
            have_docs = {e.get("doc_id") for e in led + new}
            bare_docs = [d for d in hint_docs if d not in have_docs]
            if bare_docs and not looking and state.get("hits"):
                got = {e["ref"] for e in led + new} | _read_refs(led + new)
                picks = []
                for d in bare_docs:
                    for h in state["hits"]:           # hits are in rank order
                        if h["doc_id"] != d or h["kind"] == "paper" or h["ref"] in got:
                            continue
                        sec = store.up.get(h["ref"])
                        snode = store.get(sec) if sec else None
                        picks.append(sec if snode and snode["kind"] == "section" and snode["tokens"] <= int(S["read_cap"])
                                     else h["ref"])
                        break
                picks = list(dict.fromkeys(picks))
                if picks:
                    guarded = True
                    k0 = len(new)
                    rn, items = gt.read(picks, room=budget - used, cap=int(S["read_cap"]),
                                        focus=state["question"], window=int(state["budget"].get("summary_window", 12000)))
                    for it in items:
                        add(it)
                    log(f"guard (once): no evidence yet from {', '.join(short_name(corpus, d) for d in bare_docs)}; "
                        f"read {', '.join(picks)}" + (f" -> {', '.join(e['id'] for e in new[k0:])}" if new[k0:] else ""))
        done = an["done"]
        queries, recheck = state["queries"], False
        snippet_checked = False
        if mode != "hits":
            got = {e["ref"] for e in led + new} | _read_refs(led + new)

            def force_read(picks: list[str], why: str) -> None:
                k0 = len(new)
                rn, items = gt.read(picks, room=budget - used, cap=int(S["read_cap"]), focus=state["question"],
                                    window=int(state["budget"].get("summary_window", 12000)))
                for it in items:
                    add(it)
                calls.append({"name": "read", "args": {"ids": picks}, "by": why})
                log(f"{why}: read {', '.join(picks)}" + (f" -> {', '.join(e['id'] for e in new[k0:])}" if new[k0:] else ""))

            # snippets are leads: values that cite no read evidence are marked, and a 'done' on them is sent back once
            so = snippet_only(an.get("found", [])) if S.get("snippets_are_leads", False) else []
            if S.get("abstracts_overview", False):
                ab_only = abstract_only(an.get("found", []), led + new)
                if ab_only:
                    log("from an abstract only (an overview; the section that reports it is not read yet): "
                        + "; ".join(f["asked"] for f in ab_only))
                so = so + [f for f in ab_only if f not in so]
            if so:
                log("seen in snippets only, not read yet (leads, not evidence): " + "; ".join(f["asked"] for f in so))
            if so and done and not state.get("snippet_checked") and state["rounds"] < rounds_cap:
                picks = best_unread_sections(state["hits"], [re.sub(r"\[?E\d+\]?", " ", f"{f['value']}")
                                                             for f in so], got, store,
                                             int(S["read_cap"]), n=4, papers=hint_docs)
                if picks:
                    force_read(picks, "not done yet - those values come from snippets; opening their sections")
                    done, snippet_checked = False, True
            # read before searching again: after searches in a row that read nothing, this round reads instead
            reads_now = any(a["tool"] == "read" for a in an.get("actions", [])) or bool(new)
            if (S.get("read_before_search", False) and queries and not reads_now
                    and state.get("dry", 0) + 1 >= int(S.get("dry_searches", 2)) and state["rounds"] < rounds_cap):
                empty_ = [f.get("asked", "") for f in an.get("found", []) if not str(f.get("value", "")).strip()]
                cands = state["hits"]
                if S.get("read_first_history", False):  # also hits shown in earlier rounds and not read
                    now = {x["ref"] for x in cands}
                    cands = cands + [x for x in state.get("pool", []) if x["ref"] not in now]
                picks = best_unread_sections(cands, list(an.get("missing", [])) + empty_, got, store,
                                             int(S["read_cap"]), n=3, papers=hint_docs,
                                             extra_text=section_tables_text if S.get("table_markers", False) else None)
                if picks:
                    force_read(picks, f"{state.get('dry', 0) + 1} searches in a row read nothing; the search waits, "
                                      f"reading the sections whose snippets bear on what is missing")
                    queries = []
        dry = (state.get("dry", 0) + 1) if (queries and not new) else 0
        if done and S.get("stop_on_done", False):
            # v3: no recheck round; the open items are named in the log for the answer (checked in code, no model call)
            open_ = unconfirmed(an.get("found", []), led + new)
            if open_:
                log(f"done; not backed by read evidence (say so in the answer): {'; '.join(open_)}")
        if (done and not S.get("stop_on_done", False) and not state["rechecked"] and state["rounds"] < rounds_cap
                and not state.get("missing_papers")
                and not _OVERVIEW.search(state["question"]) and used <= 0.95 * budget):
            open_ = unconfirmed(an.get("found", []), led + new)
            if open_ or not an.get("found"):
                names = " ".join(short_name(corpus, d) for d in hint_docs[:2])
                asked = {x.lower().strip() for x in state["asked"]}
                extra = [f"{names} {to_keyphrases(x)}".strip() for x in open_[:3]]
                queries = queries + [{"text": t, "scope": []} for t in extra if t.lower() not in asked]
                queries = list({q["text"]: q for q in queries}.values())[:3]
                if queries:
                    recheck, done = True, False
                    log(f"recheck: not confirmed yet: {'; '.join(open_) or 'nothing listed as found'}")
        if S.get("missing_scoped", False) and not done and mode != "hits" and state["rounds"] < rounds_cap:
            # v3: a missing item that names a library paper becomes a search inside that paper, with the item's words
            asked_l = {x.lower().strip() for x in state["asked"]} | {q["text"].lower().strip() for q in queries}
            extra_q = []
            def _clean(t: str) -> str:            # no part labels like '(c)', no dangling words left by the id
                t = re.sub(r"^\(?[a-z0-9]\)\s*", "", t.strip(), flags=re.I)
                t = re.sub(r"\b(in|of|from|for|the|by|at|on|and)\s*$", "", t.strip(), flags=re.I)
                return re.sub(r"\s+", " ", t).strip(" ,;:-")

            def _near(t: str) -> bool:            # (nearly) the same words as a search already run or queued
                w = _words(t)
                return any(w and len(w & _words(x)) >= 0.7 * len(w) for x in asked_l)
            for m in (an.get("missing") or [])[:4]:
                docs_m, rest_m = papers_in_text(str(m))
                rest_m = _clean(rest_m)
                if docs_m and len(rest_m.split()) >= 1 and not _near(rest_m) and len(extra_q) < 2:
                    extra_q.append({"text": rest_m, "scope": docs_m[:1]})
                    asked_l.add(rest_m.lower())
            if extra_q:
                queries = list(queries) + extra_q
                log("searching inside the named papers for what is missing: "
                    + "; ".join(f"'{q['text']}' in {q['scope'][0]}" for q in extra_q))
        gone = state.get("missing_papers") and not hint_docs
        # modes sections/tools: a round that read something and did not say done gets another analyse turn, so the
        # agent can judge what it read (before, reads alone ended the run after one round)
        # a round whose reads failed (unknown ids) also gets another turn: the run log shows the error and valid ids
        progressed = mode != "hits" and (bool(new) or failed) and not done
        # nothing new, but the model did not say done and still lists empty values: one more turn (once per run),
        # with a note, instead of ending the run under it
        empty = [f.get("asked", "") for f in an.get("found", []) if not str(f.get("value", "")).strip()]
        nudged = False
        if (mode != "hits" and not progressed and not done and not state.get("nudged") and not (leads or queries or views)
                and (empty or not an.get("found"))
                and state["rounds"] < rounds_cap):
            nudged = progressed = True
            log("you have not said done; still empty: " + ("; ".join(empty) if empty else "every value")
                + (f" ({rereads} read(s) were of evidence you already have, complete above)" if rereads else "")
                + ". Fill the values from the evidence above, read something new, or say done.")
        ending = (state["rounds"] >= rounds_cap or gone or used > 0.95 * budget or (done and not leads)
                  or not (leads or queries or views or progressed))
        if ending:
            visual = visual_kinds(state["question"], p.get("needs_image", False))
            all_ev = led + new
            if visual and not any(e["kind"] == "asset" for e in all_ev):
                found = box.search([state["question"]], papers=hint_docs, strict=bool(hint_docs), k=0, n_assets=1,
                                   n_papers=0, asset_kinds=visual)
                if found and add(box.read(found[0])):
                    log("guard: added the best matching figure/table")
            if not (led + new) and not state.get("missing_papers"):
                for h in sorted((x for x in state["hits"] if x["kind"] == "chunk"), key=lambda x: -x["score"])[:3]:
                    add(box.read(h))
                log("guard: nothing was kept, added the 3 best passages")
        outlined = list(state.get("outlined") or [])
        if S.get("read_outline", False) and new and not ending:
            for d in dict.fromkeys(e.get("doc_id") for e in new if e.get("doc_id")):
                if d not in outlined and d in corpus.documents:
                    views.append(paper_outline(d, have))
                    outlined.append(d)
        if S.get("cite_leads", False) and new and not ending:
            line = cited_in_library(new, {e.get("doc_id") for e in led + new})
            if line:
                log(line)
        hits, nh = _number(state, leads if not ending else [])
        if progressed and not ending and not queries:
            # carry the best unread hits of this round into the next analyse turn (ids kept), not all of them
            got = {e["ref"] for e in led + new} | _read_refs(led + new)
            rest = [h for h in state["hits"] if h["ref"] not in got and h["ref"] not in {x["ref"] for x in hits}]
            hits = hits + sorted(rest, key=lambda h: -h.get("score", 0))[: int(S.get("carry_hits", 30))]
        log_tools("tools", state["rounds"], f"# tools - round {state['rounds']}\n\n## calls\n\n```json\n"
                  f"{json.dumps(calls, indent=1)}\n```\n\n## notes (run log lines)\n\n" + "".join(f"- {x}\n" for x in notes)
                  + "\n## evidence added (complete text)\n\n"
                  + "".join(f"### {e['id']} = {e['ref']} ({e['kind']}, {e['tokens']} tok)\n{e.get('breadcrumb')}\n\n````text\n"
                            f"{e['text']}\n````\n" for e in new)
                  + "".join(f"\n## outline returned (complete)\n\n````text\n{v}\n````\n" for v in views)
                  + (f"\n## new leads ({len(leads)})\n\n" + "".join(f"- {x['ref']} ({x.get('kind')}, {x.get('tokens')} tok)\n"
                                                                      for x in leads) if leads else "")
                  + ("\n## over budget\n\n" + "".join(f"- {x}\n" for x in over) if over else ""))
        out = {"hits": hits, "n_hits": nh, "seen": state["seen"] + [x["ref"] for x in hits], "expansions": n_exp,
               "ledger_tokens": used, "finish": ending, "queries": [] if done else queries, "views": views,
               "rechecked": state["rechecked"] or recheck, "notebook": nb, "outlined": outlined, "guarded": state.get("guarded", False) or guarded,
               "nudged": state.get("nudged", False) or nudged, "dry": dry,
               "snippet_checked": state.get("snippet_checked", False) or snippet_checked,
               "trace": [{"node": "explore", "added": [e["id"] for e in new], "notes": notes, "tool_calls": calls,
                          "over_budget": over, "tokens_used": used}]}
        if new:
            out["ledger"] = new
        return out

    def route(state: V2State) -> str:
        if state["finish"] or quick.requested():
            return "composer"
        return "search" if state["queries"] else "analyse"

    # ------------------------------------------------------------ composer (as v1)
    def extract_facts(led: list[dict], question: str) -> tuple[str, dict]:
        """Map step: one call per paper lists every fact in that paper's evidence that bears on the question, with its
        evidence ids. Calls run in parallel (the server has several slots). Returns the fact list as text and stats."""
        by_doc: dict[str, list[dict]] = {}
        for e in led:
            by_doc.setdefault(e.get("doc_id") or "?", []).append(e)
        role = SystemMessage(R["extract"])

        def one(d, items):
            msg = (f"Question: {question}\n\nEvidence from one paper ({short_name(corpus, d) if d in corpus.documents else d}):\n"
                   f"{_ledger_view(items, full=True)}")
            try:
                out = scall(llm, FactList, [role, HumanMessage(msg)], f"extract {d}")
                ok = {e["id"] for e in items}
                return d, [f for f in out.facts if set(f.ids) & ok], None
            except Exception as ex:  # noqa: BLE001 - the composer still has the evidence itself
                return d, [], f"{type(ex).__name__}: {str(ex)[:100]}"

        with ThreadPoolExecutor(max_workers=int(S.get("parallel", 4))) as pool:
            res = list(pool.map(lambda kv: one(*kv), by_doc.items()))
        lines, stats = [], {"papers": len(res), "facts": 0, "errors": []}
        for d, facts, err in res:
            if err:
                stats["errors"].append(f"{d}: {err}")
            if not facts:
                continue
            lines.append(f"PAPER {corpus.documents[d]['title'] if d in corpus.documents else d}")
            lines += [f"- {f.fact} {''.join(f'[{i}]' for i in f.ids)}" for f in facts]
            stats["facts"] += len(facts)
        return "\n".join(lines), stats

    def quick_evidence(state: V2State, led: list[dict]) -> list[dict]:
        """For an early answer: the best hits of the first search, read in full, ranked, at most `quick_paper_tokens`
        per paper and `quick_tokens` in all, besides what was read already."""
        have = {e["ref"] for e in led} | _read_refs(led)
        room, per = int(S.get("quick_tokens", 10000)), int(S.get("quick_paper_tokens", 4000))
        picks, used, by_doc = [], 0, {}
        for h in state.get("first_hits") or []:
            t = int(h.get("tokens") or 0)
            if h["ref"] in have or h.get("kind") == "paper" or used + t > room or by_doc.get(h["doc_id"], 0) + t > per:
                continue
            picks.append(h["ref"])
            used += t
            by_doc[h["doc_id"]] = by_doc.get(h["doc_id"], 0) + t
        if not picks:
            return []
        _, items = gt.read(picks, room=room, cap=int(S["read_cap"]), focus=state["question"],
                           window=int(state["budget"].get("summary_window", 12000)))
        n, new = _last_id(led), []
        for it in items:
            if it["ref"] in have:
                continue
            have.add(it["ref"])
            n += 1
            new.append({**it, "id": f"E{n}"})
        return new

    def composer(state: V2State):
        led = state.get("ledger", [])
        note = f"\n\nNot in the collection: {', '.join(state['missing_papers'])}." if state.get("missing_papers") else ""
        quick_new: list[dict] = []
        quick_info: dict = {}
        if quick.requested():
            quick_new = quick_evidence(state, led)
            led = led + quick_new
            quick_info = {"rounds": state.get("rounds", 0), "searches": len(state.get("asked") or []),
                          "added": len(quick_new), "evidence": len(led)}
            note += ("\n\nThis is a quick answer: the evidence above comes from a quick search, not a full reading of the "
                     "papers. Answer from it, and say plainly which parts of the question it does not cover instead of guessing.")
        facts_view, fact_stats = "", {}
        if S.get("composer_mode") == "extract" and led:
            facts_view, fact_stats = extract_facts(led, state["question"])
        lead_in = (f"Facts already extracted from the evidence, per paper (use every one that answers the question; each "
                   f"keeps its [E#]):\n{facts_view}\n\n") if facts_view else ""
        led_ids = {e["id"] for e in led}
        notes = [x for x in state.get("notes", []) if set(re.findall(r"E\d+", x)) & led_ids] if S.get("answer_repair") else []
        if notes:
            lead_in += ("Notes taken while reading (each with its evidence id; use every one that answers the question, "
                        "checked against the evidence below):\n" + "\n".join(f"- {x}" for x in notes) + "\n\n")
        if S.get("answer_checklist", False) and not quick.requested():
            # v3: the parts asked and what the last reading found for each, so no found value is left out of the answer
            fl = [f for f in ((state.get("analysis") or {}).get("found") or []) if isinstance(f, dict) and f.get("asked")]
            miss_ = [str(m) for m in ((state.get("analysis") or {}).get("missing") or [])]
            if fl or miss_:
                lead_in += ("Checklist - the parts of the question and what the reading found for each (answer every part, "
                            "in order, from the evidence below; for a part with no value, say it was not found in the "
                            "papers read):\n" + "\n".join(f"- {f['asked']}: {str(f.get('value') or '(nothing found)')[:300]}"
                                                         for f in fl)
                            + "".join(f"\n- {m}: (nothing found)" for m in miss_[:6]) + "\n\n")
        text0 = {"type": "text", "text": f"{lead_in}Evidence:\n{_ledger_view(led, full=True)}\n\nQuestion: {state['question']}{note}"}
        paths = [Path(image_root or _asset_root()) / e["doc_id"] / e["image_path"] for e in led if e.get("image_path")]
        if S.get("flag_table_images", False):     # badly parsed tables inside read sections bring their images too
            paths += [Path(image_root or _asset_root()) / e["doc_id"] / r for e in led for r in (e.get("flag_images") or [])]
            paths = list(dict.fromkeys(paths))
        paths = [x for x in paths if x.exists()]
        # the answer prompt must fit the served context: images first give way, then the last evidence items
        img_tok = int(S.get("image_tokens", 2000))
        paths = paths[: max(0, int(S.get("image_reserve", 8000)) // img_tok)]
        comp_sys_text = f"{COMPOSER_ROLE}\n\nCommandments (always follow):\n{_commandments_text(cmds)}"
        cut = 0

        def est_of(items, n_img):
            return ntok(comp_sys_text) + ntok(lead_in) + ntok(_ledger_view(items, full=True)) + ntok(state["question"]) + 200 \
                + int(n_img * img_tok / factor)

        out_cap = int(S["composer_max_tokens"])
        while paths and not fits(est_of(led, len(paths)), out_cap):
            paths = paths[:-1]
        while len(led) > 1 and not fits(est_of(led, 0), out_cap):
            led, cut = led[:-1], cut + 1
        if cut:
            text0 = {"type": "text", "text": f"{lead_in}Evidence:\n{_ledger_view(led, full=True)}\n\nQuestion: {state['question']}{note}"}
        comp_est = est_of(led, len(paths))
        # images: full size first; a request the server drops is retried with images downscaled, then without them
        stages = [("full", None), ("downscaled", int(S.get("image_retry_px", 768))), ("none", 0)] if paths else [("none", 0)]
        img_log: list[dict] = []
        cont_log: dict = {}
        state_ = {"stage": 0}

        def content_for(px):
            if px == 0:
                return [text0]
            return [text0] + [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _image_b64(x, px)}}
                              for x in paths]

        _content = content_for(stages[0][1])
        valid = {e["id"] for e in led}
        comp_sys = SystemMessage(f"{COMPOSER_ROLE}\n\nCommandments (always follow):\n{_commandments_text(cmds)}")

        def call(msg):
            while True:
                name, px = stages[state_["stage"]]
                body = content_for(px) if not msg else [{**content_for(px)[0], "text": content_for(px)[0]["text"] + msg}] + content_for(px)[1:]
                tps = S.get("prefill_tps", 150)
                if px == 0:
                    model = _timed(composer_llm, real(comp_est), S["llm_timeout"], tps)
                else:
                    model = _timed(composer_llm, real(comp_est), S.get("image_timeout", 150), tps)
                    if "max_retries" in getattr(type(model), "model_fields", {}):
                        model = model.model_copy(update={"max_retries": 0})
                t0 = time.time()
                try:
                    try:
                        ai = scall(model, None, [comp_sys, HumanMessage(content=body)], f"answer ({name})", est=comp_est,
                                   images=[str(x) for x in paths] if paths and name != "none" else None)
                    except StreamStop as st:
                        if "thinking repeats" in st.reason and not st.text.strip() and not state_.get("relooped"):
                            # the thinking looped before any answer: once more, thinking less
                            state_["relooped"] = True
                            img_log.append({"images": name, "seconds": round(time.time() - t0, 1), "ok": False,
                                            "error": "thinking looped; retried with reasoning effort low"})
                            ai = scall(model, None, [comp_sys, HumanMessage(content=body)], f"answer ({name}, retry)",
                                       est=comp_est, images=[str(x) for x in paths] if paths and name != "none" else None,
                                       extra_over={**(extra or {}), "reasoning_effort": "low"})
                        elif "repeats" not in st.reason or not st.text.strip():
                            raise
                        else:
                            ai = AIMessage(content=st.text)      # keep what came before the loop
                    img_log.append({"images": name, "seconds": round(time.time() - t0, 1), "ok": True})
                    if S.get("answer_continue", False) and (getattr(ai, "response_metadata", None) or {}).get("finish") == "length":
                        ai = continue_answer(ai, body, model, name)
                    return ai
                except Exception as ex:  # noqa: BLE001 - timeouts and dropped requests: degrade the images
                    img_log.append({"images": name, "seconds": round(time.time() - t0, 1), "ok": False,
                                    "error": f"{type(ex).__name__}: {str(ex)[:120]}"})
                    if state_["stage"] + 1 >= len(stages):
                        raise
                    state_["stage"] += 1

        def continue_answer(ai, body, model, name):
            """The answer ran out of output room (thinking used it up). One more call, on its own and with little
            thinking, carries on from the last full sentence; it does not rely on the server honouring a thinking cap."""
            t = ai.content if isinstance(ai.content, str) else ""
            m = list(re.finditer(r"[.!?\]](?=\s)|\n\n", t + " "))
            kept = t[: m[-1].end()].rstrip() if m else ""
            ask = ("\n\nYour answer so far was cut off here (it is kept; do not repeat it):\n<<<\n" + kept + "\n>>>\n\n"
                   "Continue the answer from exactly that point: finish the part it was writing, then answer every part of "
                   "the question it has not reached yet, with the [E#] of each claim. Write only the continuation."
                   if kept else "\n\nWrite the answer now, directly and without long deliberation.")
            body2 = [{**body[0], "text": body[0]["text"] + ask}] + body[1:]
            cont_log.update({"finish": "length", "chars_kept": len(kept), "chars_cut": len(t) - len(kept)})
            try:
                ai2 = scall(model, None, [comp_sys, HumanMessage(content=body2)], f"continue answer ({name})", est=comp_est,
                            images=[str(x) for x in paths] if paths and name != "none" else None,
                            extra_over={**{k: v for k, v in (extra or {}).items() if k != "reasoning_max_tokens"},
                                        "reasoning_effort": "low"})
            except Exception as ex:  # noqa: BLE001 - the cut answer stands
                cont_log.update({"continued": False, "error": f"{type(ex).__name__}: {str(ex)[:120]}"})
                return ai
            t2 = (ai2.content if isinstance(ai2.content, str) else "").strip()
            fin2 = (getattr(ai2, "response_metadata", None) or {}).get("finish")
            cont_log.update({"continued": bool(t2), "chars_added": len(t2), "finish_after": fin2})
            if not t2:
                return ai
            return AIMessage(content=(kept + "\n\n" + t2) if kept else t2,
                             response_metadata={**(getattr(ai2, "response_metadata", None) or {}), "finish": fin2})

        def write(extra: str = "") -> tuple[str, set[str]]:
            ai = call(extra)
            t = ai.content if isinstance(ai.content, str) else json.dumps(ai.content)
            t = re.sub(r"\[(E\d+(?:\s*[,;]\s*E\d+)+)\]", lambda m: "".join(f"[{x}]" for x in re.findall(r"E\d+", m[1])), t)
            t = _bracket_citations(t)
            return t, set(re.findall(r"\[(E\d+)\]", t))

        text, cited = write()
        answer_end = dict(cont_log)
        repair = {}
        if notes and S.get("answer_repair"):
            miss = missing_notes([x for x in notes if set(re.findall(r"E\d+", x)) & valid], text)[: int(S.get("repair_max_items", 12))]
            repair = {"missing_before": len(miss)}
            if miss:
                draft = text
                try:
                    t2, c2 = write("\n\nYour draft answer:\n" + draft + "\n\nThese notes state values the draft does not "
                                   "give:\n" + "\n".join(f"- {x}" for x in miss) + "\n\nWrite the complete answer again: "
                                   "keep everything in the draft, and add each of these notes that answers the question, "
                                   "with its [E#]. Leave out a note that does not bear on the question. No preamble.")
                    ok = len(t2) >= 0.8 * len(draft) and bool(c2 & valid)
                    repair.update({"repaired": ok, "missing_after": len(missing_notes(miss, t2)),
                                   "chars_before": len(draft), "chars_after": len(t2)})
                    if ok:
                        text, cited = t2, c2
                except Exception as ex:  # noqa: BLE001 - the draft stands when the repair call fails
                    repair.update({"repaired": False, "error": f"{type(ex).__name__}: {str(ex)[:120]}"})
        retried = bool(valid) and not cited & valid
        if retried:
            text, cited = write("\n\nYour answer MUST cite its evidence: put the id in square brackets after every claim, "
                                f"for example [{led[0]['id']}]. Allowed ids: {', '.join(e['id'] for e in led)}.")
        uncited = bool(valid) and not cited & valid
        bad = sorted(cited - valid)
        for b in bad:
            text = re.sub(rf"[ \t]*\[{b}\]", "", text)
        text = strip_trailing_citations(text) if not uncited else text.rstrip() + "\n\n(Uncited: no claim above names its source.)"
        if S.get("not_found_wording", False) and not state.get("missing_papers"):
            # v3: what was not found in the papers read is not evidence that the library lacks it
            # only where the sentence names a paper that IS in the library (id or known name); a claim about a paper
            # the library lacks stays as written
            def _fix(sent: str) -> str:
                if not _NOT_IN_COLLECTION.search(sent) or not papers_in_text(sent)[0]:
                    return sent
                return _NOT_IN_COLLECTION.sub(lambda m: {"is ": "was ", "are ": "were "}.get(m.group(0)[:4].lower(), "")
                                              + "not found in the papers I read", sent)
            text = "".join(_fix(x) for x in re.split(r"(?<=[.;\n])", text))
        extra_q = {"ledger": quick_new, "quick": quick_info} if quick_info else {}
        return {**extra_q, "answer": text, "uncited": uncited, "citations": sorted(cited & valid, key=lambda x: int(x[1:])),
                "trace": [{"node": "composer", "cited": sorted(cited & valid), "removed_unknown": bad,
                           "retried_for_citations": retried, "uncited": uncited,
                           "images": len(paths) if stages[state_["stage"]][1] != 0 else 0,
                           "image_stage": stages[state_["stage"]][0], "image_attempts": img_log, "facts": fact_stats,
                           "notes": len(notes), "repair": repair, "cut_off": answer_end,
                           "prompt_tokens_est": comp_est, "prompt_tokens_real_est": real(comp_est), "evidence_cut_to_fit": cut,
                           "context_tokens": state.get("ledger_tokens", 0),
                           "notebook": notebook_text(state.get("notebook", []), 10**6) if S["notebook"] else ""}]}

    def skip_if_quick(name, fn):
        """Answer now: no further analysing or exploring (also when the request stops a call midway)."""
        def run(state: V2State):
            if quick.requested():
                return {"finish": True, "trace": [{"node": name, "skipped": quick.REASON}]}
            try:
                return fn(state)
            except StreamStop as st:
                if quick.requested() or st.reason == quick.REASON:
                    return {"finish": True, "trace": [{"node": name, "skipped": quick.REASON}]}
                raise
        return run

    analyse_q, explore_q = skip_if_quick("analyse", analyse), skip_if_quick("explore", explore)
    g = StateGraph(V2State)
    for name, fn in [("plan", plan), ("search", search), ("analyse", analyse_q), ("explore", explore_q), ("composer", composer)]:
        g.add_node("plan_step" if name == "plan" else name, fn)
    g.add_edge(START, "plan_step")
    g.add_edge("plan_step", "search")
    g.add_edge("search", "analyse")
    g.add_edge("analyse", "explore")
    g.add_conditional_edges("explore", route, {"analyse": "analyse", "search": "search", "composer": "composer"})
    g.add_edge("composer", END)
    graph = g.compile()
    graph.v2_settings = S
    return graph


def _asset_root() -> str:
    from sar.config import settings
    return settings.asset_root
