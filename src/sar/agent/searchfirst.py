"""Search-first research agent (LangGraph): vector search, analysis of the results, exploration from the hits.

    plan ──▶ search ──▶ analyse ──▶ explore ──┬──(new leads)──────▶ analyse
               ▲                              ├──(new queries)────▶ search
               └──────────────────────────────┘
                                              └──(done / caps hit)▶ composer ──▶ END

* plan      LLM: writes a few queries plus optional hints (papers, heading, years, section kinds).
* search    code: one hybrid search per query, fused; hints raise rank, they do not exclude (S3).
* analyse   LLM, one structured step: per hit keep / expand / drop, what is still missing, next queries or done.
* explore   code: reads kept hits into the evidence list, follows the expansions, runs summaries; capped by budget.
* composer  LLM (vision): answers from the evidence only, with [E#] citations and images.

Differences from sar.agent.graph (kept as the baseline): no outline/paper lookup before searching, 3 tools instead
of 10, and planner + researcher turns + critic collapse into one analyse step per round. Nothing in the loop needs
headings, section kinds or years to exist, so it still works when the parser got the layout wrong.
"""

from __future__ import annotations

import base64
import json
import operator
import re
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, create_model

from sar.agent.graph import (
    ROOT, _commandments_text, _last_id, _ledger_view, _merge_ledger, _structured, load_commandments,
    strip_trailing_citations,
)
from sar.agent.searchfirst_tools import EXPANSIONS, Toolbox
from sar.retrieval.index import Corpus
from sar.retrieval.ops import Summarizer
from sar.retrieval.workflow import analyse as read_question

KINDS = ["abstract", "intro", "related", "background", "method", "experiments", "results", "analysis", "discussion",
         "limitations", "conclusion", "appendix"]
_DEMAND = re.compile(r"\b(only|just|exclusively|solely|nothing but)\b|\b(?:from|in|published in|since|after|before)\s+(?:19|20)\d{2}\b",
                     re.I)
_OVERVIEW = re.compile(r"\b(summar\w+|overview|section[- ]by[- ]section|contributions?|tl;?dr|newcomer|main (?:points|ideas|findings))\b", re.I)
_VISUAL = re.compile(r"\b(figure|fig\.|diagram|illustrat\w*|plot|chart|table)\b", re.I)


# ---------------------------------------------------------------- structured outputs
class KeyphraseSearch(BaseModel):
    """One search: the keywords and keyphrases to look up together."""
    subject: str = Field(default="", description="the paper, method or thing this search is about, as named; empty if none")
    keyphrases: list[str] = Field(max_length=4, description="1-4 relevant keywords or keyphrases, 1-4 words each, as a paper would print "
                                              "them, e.g. 'patch size'. Take them from the question; add a synonym only when "
                                              "it means the same. No questions, no sentences, no related topics, no guessed answers")


class SearchPlan(BaseModel):
    """How to search for the answer."""
    searches: list[KeyphraseSearch] = Field(max_length=4, description="1-4 keyphrase searches; one per paper, method or part of the question")
    papers: list[str] = Field(default_factory=list, description="paper or model names the question mentions, as written")
    heading: str = Field(default="", description="optional hint: what the section holding the answer is probably called")
    kinds: list[str] = Field(default_factory=list, description=f"optional hint, from: {', '.join(KINDS)}")
    year_min: int | None = Field(default=None, description="optional hint, only if the question gives a year")
    year_max: int | None = Field(default=None, description="optional hint, only if the question gives a year")
    strict: bool = Field(default=False, description="true only if the question demands a filter, e.g. 'only 2024'")
    needs_image: bool = Field(default=False, description="true when a figure or table must be looked at")
    summarize: bool = Field(default=False, description="true when the question asks for an overview of a whole paper")
    direction: Literal["top_down", "bottom_up"] = Field(
        default="bottom_up", description="for overviews: top_down = section by section, bottom_up = main points")


class HitDecision(BaseModel):
    hit: str = Field(description="hit id, e.g. H3")
    action: Literal["keep", "expand", "drop"]
    how: Literal["", "neighbors", "parent", "section", "outline", "similar", "figure", "cited"] = Field(
        default="", description="only for expand: where to look from this hit")


class Found(BaseModel):
    asked: str = Field(description="one specific thing the question asks for, e.g. 'patch size'")
    value: str = Field(default="", description="the value exactly as the text states it; empty if no text states it")


class Analysis(BaseModel):
    """Reading of the search results."""
    found: list[Found] = Field(default_factory=list, description="every specific thing the question asks for (number, "
                               "name, setting, finding) with the value the text states")
    decisions: list[HitDecision] = Field(description="one entry per hit worth keeping or expanding; others are dropped")
    answered: list[str] = Field(default_factory=list, description="parts of the question the kept text answers, a few words each")
    missing: list[str] = Field(default_factory=list, description="parts of the question with no evidence yet, a few words each")
    next_searches: list[KeyphraseSearch] = Field(default_factory=list, max_length=3, description="0-3 new keyphrase searches for what is "
                                                 "missing, with other words than the searches already run")
    done: bool = Field(description="true when the kept evidence answers the question or more searching will not help")


def analysis_schema(hit_ids: list[str]) -> type[Analysis]:
    """Analysis whose `hit` can only be one of the ids on screen. Small models otherwise write '[H3] chunk, 349 tok'
    or an evidence id; servers that constrain output to the schema make that impossible."""
    if not hit_ids:
        return Analysis
    one = create_model("HitDecision", __base__=HitDecision, hit=(Literal[tuple(hit_ids)], Field(description="hit id")))
    return create_model("Analysis", __base__=Analysis, __doc__=Analysis.__doc__, decisions=(
        list[one], Field(description=Analysis.model_fields["decisions"].description)))


_FILLER = re.compile(
    r"\b(?:what|which|who|whom|whose|when|where|why|how|is|are|was|were|be|been|do|does|did|can|could|should|would|will|has|have|"
    r"had|the|a|an|of|in|on|to|for|from|by|with|as|at|and|or|that|this|these|those|it|its|their|there|used|uses|use|using|"
    r"describe[ds]?|explain(?:ed|s)?|summari[sz]e|compare|shown?|shows|list|give|tell|me|mention(?:ed|s)?|according|specific(?:ally)?|exact(?:ly)?|"
    r"paper|papers|authors?|many|much|kind|type)\b", re.I)


def to_keyphrases(text: str) -> str:
    """Reduce a question or instruction to its content words, in order: 'What patch size does ViT use?' -> 'patch size ViT'.
    Text that already is a keyphrase list passes unchanged apart from references such as H5 or [E2]."""
    t = " ".join(re.sub(r"\[?\b[HE]\d+\b\]?", " ", text).split())
    if not re.search(r"\?|^(?:what|which|who|when|where|why|how|is|are|does|do|did|can|describe|explain|summari[sz]e|compare|show|"
                     r"list|give|tell|in which)\b", t, re.I):
        return t
    return " ".join(re.sub(r"[?\"“”():;,]|['’]s\b", " ", _FILLER.sub(" ", t)).split())


def _stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z0-9]+", _FILLER.sub(" ", text.lower()))}


def search_text(s: dict, question: str = "") -> str:
    """One keyphrase search as query text: the subject, then its phrases, each once. With `question`, phrases that share
    no word with it are guesses or synonyms of the model: the first one is kept, the rest dropped."""
    subject = to_keyphrases(s.get("subject") or "")
    if question and not _stems(subject) & _stems(question):
        subject = ""
    out, known, extra = [subject] if subject else [], _stems(question) - _stems(subject), 0
    for k in (to_keyphrases(k) for k in (s.get("keyphrases") or [])):
        new = _stems(k) - _stems(" ".join(out))
        if not new:
            continue
        if question and not new & known:
            extra += 1
            if extra > 1:
                continue
        out.append(k)
    return " ".join(out) if len(out) > 1 or not subject else ""      # a name alone is not a search


def studied_by_others(question: str, name: str) -> bool:
    """True when the question is about work that tests, uses or evaluates `name`, not about its own paper:
    'tests whether X can ...', 'papers that use X', 'evaluations of X'. 'Datasets used to evaluate X' is about X."""
    n = r"(?:the\s+)?" + re.escape(name) + r"(?![\w-])"
    if re.search(n + r"\s+(?:paper|authors)\b", question, re.I):
        return False
    return bool(re.search(r"\btest(?:s|ed|ing)?\s+(?:whether|if|how(?:\s+well)?)\s+" + n, question, re.I)
                or re.search(r"\b(?:papers?|stud(?:y|ies)|works?|authors|researchers)\s+(?:that|which|who)\s+(?:\w+\s+){0,2}?"
                             r"(?:test|us|evaluat|appl|extend|examin|assess|benchmark|build)\w*\s+(?:on\s+)?" + n, question, re.I)
                or re.search(r"\b(?:evaluations?|assessments?|applications?|stud(?:y|ies)|tests?|critiques?)\s+of\s+" + n,
                             question, re.I))


def _flat(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "", re.sub(r"\\(?:mathrm|text|times)", " ", text.lower()).replace("×", "x"))


def unconfirmed(found: list[dict], evidence: list[dict]) -> list[str]:
    """Asked-for things that no evidence states, or that only one evidence item states (nothing confirms it)."""
    texts = [_flat(e["text"]) for e in evidence]
    out = []
    for f in found:
        v = _flat(f["value"])
        pat = re.compile(r"(?<![\d.])" * v[:1].isdigit() + re.escape(v) + r"(?!\.?\d)" * v[-1:].isdigit())
        if not v or sum(bool(pat.search(t)) for t in texts) < 2:
            out.append(f["asked"])
    return out


def visual_kinds(question: str, needs_image: bool) -> list[str] | None:
    """Asset kinds a figure/table question asks for; None when the question is not about one."""
    if not (needs_image or _VISUAL.search(question)):
        return None
    table, figure = re.search(r"\btables?\b", question, re.I), re.search(r"\b(figures?|fig\.|diagram|plot|chart)\b", question, re.I)
    return ["table"] if table and not figure else ["figure", "chart"] if figure and not table else ["figure", "chart", "table"]


class SFState(TypedDict, total=False):
    question: str
    budget: dict
    plan: dict
    hints: dict
    missing_papers: list[str]
    queries: list[str]                # to run in the next search
    asked: list[str]                  # every query already run
    hits: list[dict]                  # leads waiting for analysis
    seen: list[str]                   # refs already shown as hits
    n_hits: int
    ledger: Annotated[list[dict], _merge_ledger]
    ledger_tokens: int
    rounds: int
    expansions: int
    rechecked: bool                   # the one confirming search was already made
    uncited: bool                     # the answer has evidence but cites none of it
    analysis: dict
    finish: bool
    answer: str
    citations: list[str]
    trace: Annotated[list[dict], operator.add]


ROLE = {
    "plan": ("You start the search for an answer in a library of research papers from several fields. Pick the relevant "
             "keywords and keyphrases to search for and, only where the question suggests them, optional hints."),
    "analyse": ("You read search results for a question. For every hit decide keep (its text helps answer), expand "
                "(promising but incomplete: neighbors = text around it, section = its whole section, parent = the "
                "section above, similar = passages like it, figure = figures or tables it refers to, cited = papers it "
                "cites) or drop. A hit of kind 'paper' is a whole paper's card: keep it when the question is about "
                "which papers exist or what they propose. When the question asks which papers do something, keep the "
                "best hit of every paper that fits, not just one. Then say what is missing and give new keyphrase searches for it, or "
                "set done. List in `found` every specific thing the question asks for with the value the text states, "
                "or an empty value. Check that the value belongs to the main setup the question asks about, not to a side "
                "experiment (main results table, not a dev-set ablation). Set done only when every value is found.\n"
                "When the question names several papers or asks about several things, each one needs its own evidence: "
                "keep the best hit of every named paper, and list as missing, per paper, the specific facts it still "
                "lacks (e.g. 'GraphRAG limitations', 'DPR NQ top-20 test accuracy'). Each next search names that paper "
                "as subject and the fact as keyphrases, in the words the paper would print (limitations, ablation, "
                "Table, beta, training data) - never a rewording of the whole question. Prefer the passage that "
                "states the fact (a limitations or discussion section, a results table, implementation details) over "
                "an abstract or a passage that only mentions the topic."),
    "composer": ("You write the final answer for the user from the evidence only. Cite evidence as [E#] after each "
                 "claim. Use attached images when present; for tables, read the values from the image. If something is "
                 "missing or not in the collection, say so. Do not end with a list of bare citations.\n"
                 "Go through the question part by part and, when it names several papers, paper by paper. For each, "
                 "first find every evidence item that bears on it, then state every specific fact those items give - "
                 "numbers with their metric, dataset and setting, names, settings, findings - each with its [E#]. Use "
                 "all relevant evidence, not just the first item: an answer that leaves out a stated fact is wrong, "
                 "a long answer is fine. Say plainly which part or paper the evidence does not cover."),
}


def named_papers(corpus: Corpus, q: str) -> list[str]:
    """Every paper the question names by alias or title, longest names first (no 'the X paper' narrowing)."""
    if not hasattr(corpus, "_aliases"):
        read_question(corpus, q)
    ql, out = q.lower(), []
    for alias in sorted(corpus._aliases, key=len, reverse=True):
        pat = r"(?<![\w-])" + re.escape(alias) + r"(?![\w-])"
        if re.search(pat, ql):
            if corpus._aliases[alias] not in out:
                out.append(corpus._aliases[alias])
            ql = re.sub(pat, " ", ql)
    return out


def _read_refs(ledger: list[dict]) -> set[str]:
    """Chunk ids already read as passages. A summary's cites are not: it covers them in a few lines, so their own
    text must stay findable and readable later."""
    return {c for e in ledger if e.get("kind") != "summary" for c in (e.get("cites") or [])}


def short_name(corpus: Corpus, d: str) -> str:
    t = corpus.documents[d]["title"]
    return t.split(":")[0].strip() if ":" in t and len(t.split(":")[0].split()) <= 4 else " ".join(t.split()[:5])


def hits_view(hits: list[dict]) -> str:
    """Hits grouped by paper: one heading line per paper, then each hit with its place, size and snippet."""
    lines, last = [], None
    for h in hits:
        if h["doc_id"] != last:
            last = h["doc_id"]
            lines.append(f"\nPAPER {h['title']} (id {h['doc_id']}, year {h.get('year') or 'unknown'})")
        lines.append(f"[{h['id']}] {h['kind']}, {h['tokens']} tok | {h['breadcrumb'] or 'heading unknown'}\n    {h['snippet']}")
    return "\n".join(lines).strip() or "(no results)"


def build_searchfirst_graph(corpus: Corpus, llm, composer_llm=None, summarizer: Summarizer | None = None,
                            commandments: list[dict] | None = None, max_rounds: int = 3, max_expansions: int = 8,
                            k: int = 10, image_root: str | Path | None = None, enforce: dict | None = None):
    """max_rounds = analyse steps; max_expansions = expansions over the whole run. llm as in sar.agent.graph."""
    corpus = corpus.restrict(enforce) if enforce else corpus   # caller's access filter
    cmds = commandments or load_commandments(ROOT / "config/commandments_searchfirst.yaml")
    box = Toolbox(corpus, summarizer or Summarizer())
    composer_llm = composer_llm or llm

    def system(role: str) -> SystemMessage:
        return SystemMessage(f"{ROLE[role]}\n\nCommandments (always follow):\n{_commandments_text(cmds)}")

    def plan(state: SFState):
        q = state["question"]
        p: SearchPlan = _structured(llm, SearchPlan, [system("plan"), HumanMessage(f"Question: {q}")])
        # names -> paper ids by alias, used as a hint only; names that resolve to nothing are reported, not guessed
        an = read_question(corpus, q)
        docs = list(an.doc_ids)
        if not _VISUAL.search(q):                    # "the X paper" narrows only figure/table questions; others keep every name
            docs += [d for d in named_papers(corpus, q) if d not in docs]
        for name in p.papers:
            for d in read_question(corpus, name).doc_ids:
                if d not in docs and name.lower() in q.lower():
                    docs.append(d)
        aliases = {d: [n for n in (corpus._aliases or {}) if corpus._aliases[n] == d] for d in docs}
        # only the wording of the question marks a paper as studied by others: the model's reading demoted the very
        # papers a question was about (7 of 12 multi-section cases), so it is not asked any more
        studied = [d for d in docs if any(studied_by_others(q, n) for n in aliases[d])]
        docs = [d for d in docs if d not in studied]
        strict = bool(p.strict and _DEMAND.search(q))
        explicit_year = bool(re.search(r"\b(?:19|20)\d{2}\b", q))
        hints = {"papers": docs[:5], "heading": p.heading.strip(), "kinds": [x for x in p.kinds if x in KINDS],
                 "year_min": p.year_min if explicit_year else None, "year_max": p.year_max if explicit_year else None,
                 "strict": strict, "studied": studied}
        queries = list(dict.fromkeys([q] + [x for x in (search_text(s.model_dump(), q) for s in p.searches) if x]))[:5]
        return {"plan": p.model_dump(), "hints": hints, "missing_papers": list(an.unknown_papers), "queries": queries,
                "asked": [], "hits": [], "seen": [], "n_hits": 0, "rounds": 0, "expansions": 0, "rechecked": False, "ledger_tokens": 0,
                "trace": [{"node": "plan", "queries": queries, "hints": hints, "missing_papers": an.unknown_papers}]}

    def _number(state: SFState, leads: list[dict]) -> tuple[list[dict], int]:
        n, out = state.get("n_hits", 0), []
        for h in leads:
            n += 1
            out.append({**h, "id": f"H{n}"})
        return out, n

    def search(state: SFState):
        h, qs = state["hints"], state["queries"]
        visual = visual_kinds(state["question"], state["plan"].get("needs_image", False))
        survey = not h["papers"] and not h["studied"]
        have = _read_refs(state.get("ledger", []))
        leads = box.search(qs, heading=h["heading"], papers=h["papers"], year_min=h["year_min"], year_max=h["year_max"],
                           kinds=h["kinds"], strict=h["strict"], k=k, n_assets=4 if visual else 1,
                           n_papers=5 if survey else 0, asset_kinds=visual, studied=h["studied"], exclude=set(state["seen"]) | have)
        waiting = state.get("hits", [])            # leads found by the last exploration are judged together with these
        leads = [x for x in leads if x["ref"] not in {w["ref"] for w in waiting}]
        hits, n = _number(state, leads)
        hits = waiting + hits
        return {"hits": hits, "n_hits": n, "seen": list(dict.fromkeys(state["seen"] + [x["ref"] for x in hits])),
                "asked": state["asked"] + qs, "queries": [],
                "trace": [{"node": "search", "queries": qs, "hints": h, "hits": [x["ref"] for x in hits]}]}

    def analyse(state: SFState):
        led = state.get("ledger", [])
        left = state["budget"]["context_tokens"] - state.get("ledger_tokens", 0)
        note = ""
        if state.get("missing_papers"):
            note = (f"\n\nNot in the collection (checked): {', '.join(state['missing_papers'])}. If the question is only "
                    "about that paper, drop everything and set done.")
        msg = (f"Question: {state['question']}\n\nEvidence so far:\n{_ledger_view(led, max_chars=250)}\n\n"
               f"New hits, grouped by paper:\n{hits_view(state['hits'])}\n\nQueries already run: "
               f"{'; '.join(state['asked'])}\nRound {state['rounds'] + 1} of {max_rounds}. Evidence budget left: {left} tokens.{note}")
        a: Analysis = _structured(llm, analysis_schema([h["id"] for h in state["hits"]]), [system("analyse"), HumanMessage(msg)])
        asked = {x.lower().strip() for x in state["asked"]}
        nxt = list(dict.fromkeys(search_text(s.model_dump()) for s in a.next_searches))
        nxt = [x for x in nxt if x and x.lower() not in asked][:3]
        if not nxt and a.missing and not a.done:                 # something is missing but no search was given: look for that
            nxt = [x for x in (to_keyphrases(m) for m in a.missing) if x and x.lower() not in asked][:3]
        out = a.model_dump()
        # S7: a question about several named papers is not done while one of them has no evidence at all
        named, by_id = state["hints"]["papers"], {h["id"]: h for h in state["hits"]}
        bare = []
        if len(named) >= 2 and state["rounds"] + 1 < max_rounds:
            got = {e.get("doc_id") for e in led} | {by_id[d.hit.strip("[] ")]["doc_id"] for d in a.decisions
                                                     if d.action != "drop" and d.hit.strip("[] ") in by_id}
            bare = [d for d in named if d not in got]
            topic = " ".join(to_keyphrases(m) for m in a.missing[:2]) or to_keyphrases(state["question"])
            extra = [f"{short_name(corpus, d)} {topic}".strip() for d in bare]
            nxt = list(dict.fromkeys([x for x in extra if x.lower() not in asked] + nxt))[:3]
            if bare and nxt:
                out["done"] = False
        return {"analysis": out, "queries": nxt, "rounds": state["rounds"] + 1,
                "trace": [{"node": "analyse", **out, "next_queries": nxt, "papers_without_evidence": bare}]}

    def explore(state: SFState):
        budget, used = state["budget"]["context_tokens"], state.get("ledger_tokens", 0)
        led = state.get("ledger", [])
        have = _read_refs(led) | {e["ref"] for e in led}
        by_id = {h["id"]: h for h in state["hits"]}
        n, new, leads, notes, calls, over = _last_id(led), [], [], [], [], []
        n_exp = state["expansions"]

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
            if item["kind"] != "summary":          # a summary covers the paper but does not replace its passages
                have.update(item["cites"] if item["kind"] in ("chunk", "section") else [])
            return True

        p, hint_docs = state["plan"], state["hints"]["papers"]
        if state["rounds"] == 1 and p.get("summarize") and _OVERVIEW.search(state["question"]) and hint_docs:
            for d in hint_docs[:2]:
                item = box.summarize(d, direction=p["direction"], focus=state["question"],
                                     window=int(state["budget"].get("summary_window", 12000)), room=budget - used)
                calls.append({"name": "summarize", "args": {"doc_id": d, "direction": p["direction"]}})
                if item:
                    add(item)
                    notes.append(f"summarised {d}: {item['summary_stats']['calls']} call(s)")
        decisions = [d for d in state["analysis"]["decisions"] if d["hit"].strip("[] ") in by_id and d["action"] != "drop"]
        whole = ("section", "parent")              # these already contain the hit: read them first, the hit only if needed
        for d in decisions:
            if d["action"] == "keep" or d["how"] not in whole or n_exp >= max_expansions:
                add(box.read(by_id[d["hit"].strip("[] ")]))
        for d in decisions:
            if d["action"] != "expand" or n_exp >= max_expansions:
                continue
            h, how = by_id[d["hit"].strip("[] ")], d["how"] if d["how"] in EXPANSIONS else "neighbors"
            n_exp += 1
            calls.append({"name": "expand", "args": {"hit": h["ref"], "how": how}})
            note, items, found = box.expand(h, how, budget - used, state["question"], set(state["seen"]) | have)
            for it in items + ([box.read(h)] if how in whole else []):
                add(it)
            leads += [x for x in found if x["ref"] not in {y["ref"] for y in leads}]
            notes.append(f"{h['id']} {how}: {note}")
        done = state["analysis"]["done"]
        queries, recheck = state["queries"], False
        if (done and not state["rechecked"] and state["rounds"] < max_rounds and not state.get("missing_papers")
                and not _OVERVIEW.search(state["question"]) and used <= 0.95 * budget):
            # S8: the model says done. Accept it only if the asked-for values are in the evidence twice; otherwise
            # search once more for exactly those things. Happens at most once per question.
            open_ = unconfirmed(state["analysis"].get("found", []), led + new)
            if open_ or not state["analysis"].get("found"):
                names = " ".join(corpus.documents[d]["title"].split(":")[0] for d in hint_docs[:2])
                asked = {x.lower().strip() for x in state["asked"]}
                queries = list(dict.fromkeys(queries + [f"{names} {to_keyphrases(x)}".strip() for x in open_[:3]]))
                queries = [x for x in queries if x.lower().strip() not in asked][:3]
                if queries:
                    recheck, done = True, False
                    notes.append(f"recheck: not confirmed yet: {'; '.join(open_) or 'nothing listed as found'}")
        gone = state.get("missing_papers") and not hint_docs      # the only paper asked about is not here (S9)
        ending = (state["rounds"] >= max_rounds or gone or used > 0.95 * budget or (done and not leads)
                  or not (leads or queries))
        if ending:
            # guards: a figure question needs its image; an empty list gets the best hits unless the paper is missing
            visual = visual_kinds(state["question"], p.get("needs_image", False))
            all_ev = led + new
            if visual and not any(e["kind"] == "asset" for e in all_ev):
                found = box.search([state["question"]], papers=hint_docs, strict=bool(hint_docs), k=0, n_assets=1, n_papers=0, asset_kinds=visual)
                if found and add(box.read(found[0])):
                    notes.append("guard: added the best matching figure/table")
            if not (led + new) and not state.get("missing_papers"):
                for h in sorted((x for x in state["hits"] if x["kind"] == "chunk"), key=lambda x: -x["score"])[:3]:
                    add(box.read(h))
                notes.append("guard: nothing was kept, added the 3 best passages")
        hits, nh = _number(state, leads if not ending else [])
        out = {"hits": hits, "n_hits": nh, "seen": state["seen"] + [x["ref"] for x in hits], "expansions": n_exp,
               "ledger_tokens": used, "finish": ending, "queries": [] if done else queries,
               "rechecked": state["rechecked"] or recheck,
               "trace": [{"node": "explore", "added": [e["id"] for e in new], "notes": notes, "tool_calls": calls,
                          "over_budget": over, "tokens_used": used}]}
        if new:
            out["ledger"] = new
        return out

    def route(state: SFState) -> str:
        if state["finish"]:
            return "composer"
        return "search" if state["queries"] else "analyse"

    def composer(state: SFState):
        led = state.get("ledger", [])
        note = f"\n\nNot in the collection: {', '.join(state['missing_papers'])}." if state.get("missing_papers") else ""
        content = [{"type": "text", "text": f"Evidence:\n{_ledger_view(led, full=True)}\n\nQuestion: {state['question']}{note}"}]
        for e in led:
            p = Path(image_root or _asset_root()) / e["doc_id"] / e["image_path"] if e.get("image_path") else None
            if p and p.exists():
                content.append({"type": "image_url", "image_url": {
                    "url": "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()}})
        valid = {e["id"] for e in led}

        def write(extra: str = "") -> tuple[str, set[str]]:
            msg = content if not extra else [{**content[0], "text": content[0]["text"] + extra}] + content[1:]
            ai = composer_llm.invoke([system("composer"), HumanMessage(content=msg)])
            t = ai.content if isinstance(ai.content, str) else json.dumps(ai.content)
            t = re.sub(r"\[(E\d+(?:\s*[,;]\s*E\d+)+)\]", lambda m: "".join(f"[{x}]" for x in re.findall(r"E\d+", m[1])), t)
            return t, set(re.findall(r"\[(E\d+)\]", t))

        text, cited = write()
        retried = bool(valid) and not cited & valid
        if retried:                                  # S1: evidence exists but nothing is cited: ask once more
            text, cited = write("\n\nYour answer MUST cite its evidence: put the id in square brackets after every claim, "
                                f"for example [{led[0]['id']}]. Allowed ids: {', '.join(e['id'] for e in led)}.")
        uncited = bool(valid) and not cited & valid
        bad = sorted(cited - valid)
        for b in bad:                                # S1
            text = re.sub(rf"[ \t]*\[{b}\]", "", text)
        text = strip_trailing_citations(text) if not uncited else text.rstrip() + "\n\n(Uncited: no claim above names its source.)"
        return {"answer": text, "uncited": uncited, "citations": sorted(cited & valid, key=lambda x: int(x[1:])),
                "trace": [{"node": "composer", "cited": sorted(cited & valid), "removed_unknown": bad,
                           "retried_for_citations": retried, "uncited": uncited, "images": sum(c["type"] == "image_url" for c in content),
                           "context_tokens": state.get("ledger_tokens", 0)}]}

    g = StateGraph(SFState)
    for name, fn in [("plan", plan), ("search", search), ("analyse", analyse), ("explore", explore), ("composer", composer)]:
        g.add_node("plan_step" if name == "plan" else name, fn)      # "plan" is already a state key
    g.add_edge(START, "plan_step")
    g.add_edge("plan_step", "search")
    g.add_edge("search", "analyse")
    g.add_edge("analyse", "explore")
    g.add_conditional_edges("explore", route, {"analyse": "analyse", "search": "search", "composer": "composer"})
    g.add_edge("composer", END)
    return g.compile()


def _asset_root() -> str:
    from sar.config import settings
    return settings.asset_root
