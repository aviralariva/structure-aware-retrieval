"""LLM-orchestrated research workflow (LangGraph), guided by commandments.

    planner ──▶ researcher ──(tool calls)──▶ tools ──▶ ledger ──┐
                    ▲   │                                       │
                    │   └──(no more calls / limits hit)──▶ critic
                    └──────────── not sufficient ◀────────────┘ │
                                                     sufficient ▼
                                                            composer ──▶ END

* planner     LLM: reads the question, writes sub-questions, names target papers, picks a strategy
              (lookup / locate / explain / summarize / compare / visual / survey) and an image need.
* researcher  LLM with the retrieval tools (sar.agent.tools). Decides what to search, read, summarise.
* tools       executes tool calls.
* ledger      code: stores fetched text as evidence E1, E2, ... and replaces tool output in the
              conversation with a one-line stub, so the researcher's context stays small.
* critic      LLM: checks each sub-question against the ledger, says what is missing, which evidence
              to drop, and whether to continue.
* composer    LLM (vision): writes the answer from the ledger only, with [E#] citations and images.

Commandments (config/commandments.yaml) are in every node's system prompt. The ones marked
`enforced: code` are also enforced here: budget (C3, C9), research limits (C7), citation check (C1).
"""

from __future__ import annotations

import base64
import json
import operator
import re
from pathlib import Path
from typing import Annotated, Literal, TypedDict

import yaml
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from sar.agent.tools import asset_evidence, doc_alias_map, evidence_builder, make_tools
from sar.retrieval.index import Corpus
from sar.retrieval.ops import Summarizer, search_assets, search_chunks
from sar.retrieval.spec import Mix, Scope
from sar.retrieval.workflow import _load_aliases, analyse

ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------- structured outputs
class Plan(BaseModel):
    """The planner's reading of the question."""
    strategy: Literal["lookup", "locate", "explain", "summarize", "compare", "visual", "survey"] = Field(
        description="lookup=fact/number; locate=a named part of a paper; explain=how/why; summarize=overview of a "
                    "paper or section; compare=several papers/methods; visual=figure or table; survey=across the library")
    sub_questions: list[str] = Field(description="1-4 sub-questions that together answer the question")
    target_papers: list[str] = Field(default_factory=list, description="paper names or aliases mentioned, as written")
    needs_image: bool = Field(default=False, description="true when a figure or table must be looked at")
    notes: str = Field(default="", description="anything the researcher should know: section kinds, years, direction")


class Critique(BaseModel):
    """The critic's check of the evidence against the plan."""
    covered: dict[str, list[str]] = Field(default_factory=dict,
                                          description="sub-question -> evidence ids that answer it")
    missing: list[str] = Field(default_factory=list, description="sub-questions or facts with no evidence yet")
    drop: list[str] = Field(default_factory=list, description="evidence ids that are irrelevant (free their budget)")
    sufficient: bool = Field(description="true when every sub-question is covered, or more research will not help")
    next_step: str = Field(default="", description="concrete instruction for the researcher if not sufficient")


# ---------------------------------------------------------------- state
def _merge_ledger(old: list[dict], new: list[dict]) -> list[dict]:
    if new and new[0].get("_replace"):
        return [x for x in new[1:]]
    return old + new


class ResearchState(TypedDict, total=False):
    question: str
    budget: dict
    plan: dict
    messages: Annotated[list[AnyMessage], add_messages]
    ledger: Annotated[list[dict], _merge_ledger]
    ledger_tokens: int
    rounds: int
    tool_calls: int
    critique: dict
    scope: dict            # code-resolved papers: {"docs": [...], "missing": [...], "topic": str}
    verified: bool         # the verify pass ran
    answer: str
    citations: list[str]
    trace: Annotated[list[dict], operator.add]


# ---------------------------------------------------------------- prompts
def load_commandments(path: str | Path | None = None) -> list[dict]:
    p = Path(path or ROOT / "config/commandments.yaml")
    return yaml.safe_load(open(p))["commandments"]


def _commandments_text(cmds: list[dict]) -> str:
    return "\n".join(f"{c['id']} {c['name']}: {' '.join(str(c['rule']).split())}" for c in cmds)


ROLE = {
    "planner": "You plan research over a library of research papers. Read the question and return a plan.",
    "researcher": ("You are the researcher. Use the tools to collect evidence for every sub-question. Search tools "
                   "return leads (ids, snippets, sizes); evidence tools (get_chunks, get_section, get_neighbors, "
                   "summarize, get_figure) store text in the ledger as E-ids. Call several tools at once when they "
                   "are independent. When you have enough, reply with a short note and no tool calls."),
    "critic": ("You are the critic. Check the ledger against the plan's sub-questions. Map each sub-question to the "
               "evidence ids that answer it, list what is missing, drop irrelevant evidence, and decide whether the "
               "evidence is sufficient. Be strict but stop when more research will not help. When the question asks "
               "for specific numbers, names, sizes or settings, a sub-question is covered only if the evidence states "
               "them explicitly. If a paper the question names is not in the collection, that is the answer: mark "
               "it sufficient instead of asking for more research."),
    "composer": ("You write the final answer for the user from the ledger only. Cite evidence as [E#] after each "
                 "claim. Use attached images when present; for tables, read the values from the image. If something "
                 "is missing or not in the collection, say so. Do not end with a list of bare citations."),
}


def _system(role: str, cmds: list[dict]) -> SystemMessage:
    return SystemMessage(f"{ROLE[role]}\n\nCommandments (always follow):\n{_commandments_text(cmds)}")


def _ledger_view(ledger: list[dict], full: bool = False, max_chars: int = 400) -> str:
    if not ledger:
        return "(empty)"
    lines = []
    for e in ledger:
        body = e["text"] if full else (" ".join(e["text"].split())[:max_chars] + ("…" if len(e["text"]) > max_chars else ""))
        img = " [image attached]" if e.get("image_path") else ""
        paper = f"paper {e.get('doc_id', '?')}" + (f" aka {', '.join(e['aliases'])}" if e.get("aliases") else "")
        lines.append(f"[{e['id']}] ({e['kind']}, {e['tokens']} tok; {paper}) {e['breadcrumb']}{img}\n{body}")
    return "\n\n".join(lines)


def _structured(llm, schema, messages):
    return llm.with_structured_output(schema).invoke(messages)


_TRAILING_CITES = re.compile(r"(?:\n[ \t]*(?:(?:Sources|References|Evidence|Citations)\s*:?)?[ \t]*"
                             r"(?:\[E\d+\][ \t,;]*)+[ \t]*)+\s*$", re.I)
_VISUAL = re.compile(r"\b(figure|fig\.|diagram|illustrat\w*|plot|chart|table)\b", re.I)


def _last_id(ledger: list[dict]) -> int:
    """Highest E-number in use (ids stay unique after the critic drops evidence)."""
    return max([int(e["id"][1:]) for e in ledger if str(e.get("id", "")).startswith("E")] or [0])


def strip_trailing_citations(text: str) -> str:
    """Remove a block of lines at the end that hold only [E#] citations (the claims already carry them)."""
    return _TRAILING_CITES.sub("", text).rstrip()


# ---------------------------------------------------------------- graph
def build_graph(corpus: Corpus, llm, composer_llm=None, summarizer: Summarizer | None = None,
                commandments: list[dict] | None = None, max_rounds: int = 3, max_tool_calls: int = 16,
                image_root: str | Path | None = None, preload: bool = True, verify: bool = True, enforce: dict | None = None):
    """llm: a LangChain chat model with tool calling and structured output (ChatOpenAI against vLLM serving
    Qwen3-VL works). composer_llm defaults to llm. summarizer defaults to an LLM summariser on llm.
    preload: the scope node resolves named papers in code and gives the researcher their outlines (and the
    abstract as evidence for single-paper questions). verify: one code-driven pass before the first critique
    that searches the target papers for the question's specifics and fetches a figure/table when one is asked for."""
    corpus = corpus.restrict(enforce) if enforce else corpus   # caller's access filter
    cmds = commandments or load_commandments()
    ev = evidence_builder(corpus)
    aliases = _load_aliases(corpus)
    doc_aliases = doc_alias_map(corpus)
    mix = Mix()
    tools = make_tools(corpus, summarizer or Summarizer())
    researcher_llm = llm.bind_tools(tools)
    composer_llm = composer_llm or llm
    tool_node = ToolNode(tools, handle_tool_errors=True)   # a tool bug becomes a message, not a crash

    def planner(state: ResearchState):
        msgs = [_system("planner", cmds), HumanMessage(f"Question: {state['question']}")]
        plan: Plan = _structured(llm, Plan, msgs)
        kick = HumanMessage(
            f"Question: {state['question']}\n\nPlan ({plan.strategy}):\n" +
            "\n".join(f"- {q}" for q in plan.sub_questions) +
            (f"\nTarget papers: {', '.join(plan.target_papers)}" if plan.target_papers else "") +
            (f"\nNeeds image: yes" if plan.needs_image else "") + (f"\nNotes: {plan.notes}" if plan.notes else "") +
            f"\n\nContext budget for evidence: {state['budget']['context_tokens']} tokens.")
        return {"plan": plan.model_dump(), "messages": [kick], "rounds": 0, "tool_calls": 0, "ledger_tokens": 0,
                "verified": not verify,
                "trace": [{"node": "planner", **plan.model_dump()}]}

    def _resolve_name(name: str) -> str | None:
        n = re.sub(r"\bpaper\b", " ", name.lower().replace("-", " ")).strip()
        for cand in (n, n.replace(" ", "-"), n.replace(" ", "")):
            if cand in aliases:
                return aliases[cand]
        for a, d in sorted(aliases.items(), key=lambda kv: -len(kv[0])):
            if len(a) > 2 and re.search(r"(?<![\w-])" + re.escape(a) + r"(?![\w-])", n):
                return d
        return None

    def scope(state: ResearchState):
        """Code, not LLM: resolve the papers the question names, preload their outlines (and, for single-paper
        questions, the abstract as evidence), and record named papers that are not in the collection."""
        q, plan = state["question"], state["plan"]
        an = analyse(corpus, q)
        docs = list(an.doc_ids)
        for t in plan.get("target_papers", []):
            d = _resolve_name(t)
            if d and d not in docs:
                docs.append(d)
        missing = list(an.unknown_papers)
        if not docs:
            missing += [t for t in plan.get("target_papers", []) if not _resolve_name(t) and t not in missing]
        docs = docs[:4]
        lines = []
        for d in docs:
            doc = corpus.documents[d]
            secs = sorted([x for (dd, _), x in corpus.sections.items() if dd == d and x["depth"] <= 2
                           and x["section_id"] != "s_front"], key=lambda x: x["order"])[:45]
            lines.append(f"Paper {d}: {doc['title']} ({doc.get('year')}; aka {', '.join(doc_aliases.get(d, [])) or '-'}); "
                         f"{doc['total_tokens']} tokens. Outline (section_id | heading | kind | n_tokens):")
            lines += [f"  {x['section_id']} | {x['heading_raw']} | {x['kind']} | {x['n_tokens']}" for x in secs]
        new, used = [], state.get("ledger_tokens", 0)
        if len(docs) <= 2 and plan.get("strategy") not in ("survey",):
            for d in docs:
                cs = corpus.section_chunks.get((d, "s_abstract"), [])
                text = "\n\n".join(c["text"] for c in cs)
                if text and used + len(text) // 3 < state["budget"]["context_tokens"] // 3:
                    item = ev("section", f"{d}/s_abstract", d, f"{corpus.documents[d]['title']} > Abstract", text,
                              [c["chunk_id"] for c in cs])
                    new.append({**item, "id": f"E{_last_id(state.get('ledger', [])) + len(new) + 1}"})
                    used += item["tokens"]
        msg = []
        if lines:
            msg.append("[scope] Papers resolved by code (no need to call list_papers/get_outline for them):\n"
                       + "\n".join(lines))
        if new:
            msg.append("[scope] Preloaded as evidence: " + "; ".join(f"{e['id']}={e['breadcrumb']}" for e in new))
        if missing:
            msg.append(f"[scope] Not in the collection: {', '.join(missing)}. Say so; do not answer from memory.")
        if not docs and not missing:
            msg.append("[scope] No specific paper named: search the library.")
        out = {"scope": {"docs": docs, "missing": missing, "topic": an.topic},
               "trace": [{"node": "scope", "docs": docs, "missing": missing, "preloaded": [e["id"] for e in new]}]}
        if new:
            out["ledger"], out["ledger_tokens"] = new, used
        if msg:
            out["messages"] = [HumanMessage("\n\n".join(msg))]
        return out

    def verify_pass(state: ResearchState):
        """Code, not LLM, once before the first critique: search the target papers for the question's specifics
        (numbers, names) and fetch a figure/table when the question asks about one (C5)."""
        if state.get("verified"):
            return {}
        sc = state.get("scope") or {}
        led = state.get("ledger", [])
        docs = sc.get("docs") or sorted({e["doc_id"] for e in led})[:2]
        plan = state["plan"]
        budget = state["budget"]["context_tokens"]
        used = state.get("ledger_tokens", 0)
        have = {c for e in led for c in (e.get("cites") or [])} | {e["ref"] for e in led}
        new, notes = [], []
        n = _last_id(led)
        if docs and plan.get("strategy") not in ("survey", "summarize"):
            topic = (sc.get("topic") or state["question"]).strip()
            hits = search_chunks(corpus, topic, Scope(doc_ids=docs, exclude_chunk_ids=have), mix, k=4)
            for h in hits[:2]:
                c = corpus.chunk_by_id[h.chunk_id]
                if used + c["n_tokens"] > budget:
                    break
                n += 1
                new.append({**ev("chunk", c["chunk_id"], c["doc_id"], c["breadcrumb_text"], c["text"],
                                 [c["chunk_id"]]), "id": f"E{n}"})
                used += c["n_tokens"]
            if new:
                notes.append(f"verify: added {len(new)} passage(s) matching the question's specifics")
        wants_visual = plan.get("needs_image") or plan.get("strategy") == "visual" or _VISUAL.search(state["question"])
        if wants_visual and not any(e["kind"] == "asset" for e in led):
            kinds = ["table"] if re.search(r"\btable\b", state["question"], re.I) else ["figure", "chart"]
            topic = (sc.get("topic") or state["question"]).strip()
            found = search_assets(corpus, topic, Scope(doc_ids=docs or None, asset_kinds=kinds), mix, k=1)
            if found:
                _, item = asset_evidence(corpus, ev, found[0][0])
                if used + item["tokens"] <= budget:
                    n += 1
                    new.append({**item, "id": f"E{n}"})
                    used += item["tokens"]
                    notes.append(f"verify: fetched {item['breadcrumb']} with image")
        out = {"verified": True, "trace": [{"node": "verify", "added": [e["id"] for e in new], "notes": notes}]}
        if new:
            out["ledger"], out["ledger_tokens"] = new, used
        return out

    def researcher(state: ResearchState):
        msgs = [_system("researcher", cmds)] + state["messages"]
        ai: AIMessage = researcher_llm.invoke(msgs)
        calls = [{"name": c["name"], "args": c.get("args", {})} for c in (ai.tool_calls or [])]
        return {"messages": [ai], "trace": [{"node": "researcher", "round": state.get("rounds", 0),
                                             "tool_calls": calls, "note": ai.content or ""}]}

    def route_after_researcher(state: ResearchState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None) and state.get("tool_calls", 0) < max_tool_calls:
            return "tools"
        return "critic"

    def ledger(state: ResearchState):
        """Store tool artifacts as evidence; replace bulky tool output with stubs (C9 context hygiene)."""
        n = _last_id(state.get("ledger", []))
        new, updates, used = [], [], state.get("ledger_tokens", 0)
        msgs = state["messages"]
        tail = []
        for m in reversed(msgs):
            if isinstance(m, ToolMessage):
                tail.append(m)
            else:
                break
        budget = state["budget"]["context_tokens"]
        for m in reversed(tail):
            arts = m.artifact or []
            if arts:
                ids, over = [], []
                for a in arts:
                    # C9 enforced here too: parallel tool calls each see the same remaining budget,
                    # so drop anything that no longer fits once earlier calls of this batch are stored.
                    if used + a["tokens"] > budget:
                        over.append(f"{a['breadcrumb'][-70:]} ({a['tokens']} tok)")
                        continue
                    n += 1
                    a = {**a, "id": f"E{n}"}
                    new.append(a)
                    ids.append(f"{a['id']}={a['breadcrumb'][-70:]} ({a['tokens']} tok)")
                    used += a["tokens"]
                stub = f"{m.content}. Stored as evidence: " + ("; ".join(ids) or "none")
                if over:
                    stub += (f". NOT stored (C9, over budget {budget}): " + "; ".join(over) +
                             ". Use summarize or get_chunks for these.")
                updates.append(ToolMessage(content=stub, tool_call_id=m.tool_call_id, id=m.id, name=m.name))
        left = state["budget"]["context_tokens"] - used
        updates.append(HumanMessage(f"[ledger] {len(state.get('ledger', [])) + len(new)} evidence items, "
                                    f"{used} tokens used, {left} left."))
        return {"ledger": new, "ledger_tokens": used, "messages": updates,
                "tool_calls": state.get("tool_calls", 0) + len(tail),
                "trace": [{"node": "ledger", "added": [e["id"] for e in new], "tokens_used": used}]}

    def critic(state: ResearchState):
        plan = state["plan"]
        msgs = [_system("critic", cmds), HumanMessage(
            f"Question: {state['question']}\nSub-questions:\n" + "\n".join(f"- {q}" for q in plan["sub_questions"]) +
            f"\n\nLedger:\n{_ledger_view(state.get('ledger', []))}\n\nResearch round {state.get('rounds', 0) + 1} of {max_rounds}.")]
        missing_papers = (state.get("scope") or {}).get("missing") or []
        if missing_papers:
            msgs[-1] = HumanMessage(msgs[-1].content + f"\n\nNot in the collection (checked by code): "
                                    f"{', '.join(missing_papers)}.")
        cr: Critique = _structured(llm, Critique, msgs)
        if missing_papers and not (state.get("scope") or {}).get("docs") and not cr.sufficient:
            # a named paper that is not in the collection is the answer; more research cannot help (C8)
            cr = cr.model_copy(update={"sufficient": True, "next_step": "",
                                       "missing": cr.missing + [f"not in collection: {', '.join(missing_papers)}"]})
        rounds = state.get("rounds", 0) + 1
        keep = [e for e in state.get("ledger", []) if e["id"] not in set(cr.drop)]
        out = {"critique": cr.model_dump(), "rounds": rounds,
               "trace": [{"node": "critic", "sufficient": cr.sufficient, "missing": cr.missing, "dropped": cr.drop}]}
        if cr.drop:
            out["ledger"] = [{"_replace": True}] + keep
            out["ledger_tokens"] = sum(e["tokens"] for e in keep)
        if not cr.sufficient and rounds < max_rounds and state.get("tool_calls", 0) < max_tool_calls:
            out["messages"] = [HumanMessage(f"[critic] Missing: {'; '.join(cr.missing) or '-'}. Next: {cr.next_step}")]
        return out

    def route_after_critic(state: ResearchState) -> str:
        cr = state["critique"]
        if cr["sufficient"] or state["rounds"] >= max_rounds or state.get("tool_calls", 0) >= max_tool_calls:
            return "composer"
        return "researcher"

    def composer(state: ResearchState):
        led = state.get("ledger", [])
        missing_papers = (state.get("scope") or {}).get("missing") or []
        note = (f"\n\nNot in the collection: {', '.join(missing_papers)}." if missing_papers else "")
        content = [{"type": "text", "text": f"Evidence ledger:\n{_ledger_view(led, full=True)}\n\n"
                                            f"Question: {state['question']}{note}"}]
        for e in led:
            if e.get("image_path"):
                p = Path(image_root or _asset_root()) / e["doc_id"] / e["image_path"]
                if p.exists():
                    content.append({"type": "image_url", "image_url": {
                        "url": "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()}})
        ai = composer_llm.invoke([_system("composer", cmds), HumanMessage(content=content)])
        text = ai.content if isinstance(ai.content, str) else json.dumps(ai.content)
        valid = {e["id"] for e in led}
        cited = re.findall(r"\[(E\d+)\]", text)
        bad = sorted(set(cited) - valid)
        for b in bad:                                   # C1 enforced: remove citations to unknown evidence
            text = text.replace(f"[{b}]", "")
        text = strip_trailing_citations(text)
        return {"answer": text, "citations": sorted(set(cited) & valid, key=lambda x: int(x[1:])),
                "trace": [{"node": "composer", "cited": sorted(set(cited) & valid), "removed_unknown": bad,
                           "images": sum(1 for c in content if c["type"] == "image_url"),
                           "context_tokens": state.get("ledger_tokens", 0)}]}

    g = StateGraph(ResearchState)
    g.add_node("planner", planner)
    g.add_node("scope", scope if preload else (lambda state: {}))
    g.add_node("verify", verify_pass)
    g.add_node("researcher", researcher)
    g.add_node("tools", tool_node)
    g.add_node("ledger", ledger)
    g.add_node("critic", critic)
    g.add_node("composer", composer)
    g.add_edge(START, "planner")
    g.add_edge("planner", "scope")
    g.add_edge("scope", "researcher")
    g.add_conditional_edges("researcher", route_after_researcher, {"tools": "tools", "critic": "verify"})
    g.add_edge("verify", "critic")
    g.add_edge("tools", "ledger")
    g.add_edge("ledger", "researcher")
    g.add_conditional_edges("critic", route_after_critic, {"researcher": "researcher", "composer": "composer"})
    g.add_edge("composer", END)
    return g.compile()


def research(graph, question: str, context_tokens: int = 6000, summary_window: int = 12000, **config) -> dict:
    """Run the graph once. Returns the final state: answer, citations, ledger, plan, critique, trace."""
    return graph.invoke({"question": question, "budget": {"context_tokens": context_tokens,
                                                         "summary_window": summary_window}},
                        config={"recursion_limit": 60, **config})


def openai_llm(base_url: str | None = None, model: str | None = None, api_key: str | None = None, temperature=0.1):
    """ChatOpenAI against the configured OpenAI-compatible server (vLLM on the GPU box, LM Studio on the Mac)."""
    from langchain_openai import ChatOpenAI
    from sar.config import settings
    return ChatOpenAI(base_url=base_url or settings.llm_base_url, model=model or settings.llm_served_name,
                      api_key=api_key or settings.llm_api_key, temperature=temperature)


def _asset_root() -> str:
    from sar.config import settings
    return settings.asset_root
