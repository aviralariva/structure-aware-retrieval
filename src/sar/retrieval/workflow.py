"""Planner and runner: QuerySpec -> plan of operators -> Evidence.

    retrieve(corpus, question, **params) -> Evidence     # no LLM needed
    ask(corpus, question, **params)      -> Evidence     # + answer from the generator, when reachable

The planner reads the question once to fill in what the caller left open:
  * paper names / aliases  -> scope.doc_ids          ("the LoRA paper" -> 2106.09685)
  * years                  -> scope.year_min/max     ("from 2024")
  * named parts of a paper -> section-kind prior      ("limitations", "ablation", "datasets")
  * intent                 -> strategy, expansion mode, budget split
Every decision lands in Evidence.trace, so a run can be audited and evaluated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from sar.retrieval.index import Corpus, tokenize
from sar.retrieval.ops import (
    Item, Summarizer, diversify, expand, ntok, pack, rolling_summary, search_assets, search_chunks,
    search_documents, search_sections,
)
from sar.retrieval.spec import Budget, Expand, Intent, Mix, QuerySpec, Scope

# ---------------------------------------------------------------- question analysis
_INTENT_RULES = [
    (Intent.LOOKUP, r"^(how many|how much|what is the value|which datasets?)\b"),
    (Intent.VISUAL, r"\b(figure|fig\.|diagram|plot|chart|table)\b.*\b(show|describe|explain|read|from|in)\b|"
                    r"\b(show|describe|explain|read|from)\b.*\b(figure|fig\.|diagram|plot|chart|table)\b"),
    (Intent.COMPARE, r"\b(compare|comparison|contrast|differ|difference|versus|vs\.?)\b|how do .+ and .+ differ"),
    (Intent.VISUAL, r"\b(figure|fig\.|diagram|plot|chart|table|illustrat\w*|show me)\b"),
    (Intent.SURVEY, r"\b(which papers|what papers|in the collection|across the (papers|library|collection)|list (the|all) papers)\b"),
    (Intent.SUMMARIZE, r"\b(summar\w+|overview|section[- ]by[- ]section|main contributions?|tl;?dr|for a newcomer)\b"),
    (Intent.LOCATE, r"\b(limitations?|ablations?|related work|future work|broader impact|ethic\w*|acknowledg\w*|appendix|hyperparameters?)\b"),
    (Intent.EXPLAIN, r"^(how|why)\b|\b(explain|intuition|mechanism|works?|connect|relate[sd]?|relationship)\b"),
]
_KIND_HINTS = [
    (r"limitation", ["limitations", "conclusion", "discussion", "ethics"]),
    (r"ablation|analysis", ["analysis", "results"]),
    (r"dataset|benchmark|evaluat|setup|hyperparameter|train", ["experiments", "results"]),
    (r"result|accuracy|score|outperform|perform", ["results", "experiments"]),
    (r"related work|prior work", ["related"]),
    (r"architecture|method|approach|objective|loss|how does|propos", ["method"]),
    (r"contribution|core idea|propose", ["abstract", "intro", "conclusion"]),
    (r"future work|conclude", ["conclusion"]),
]


@dataclass
class Analysis:
    intent: Intent
    doc_ids: list[str]
    unknown_papers: list[str]
    year_min: int | None
    year_max: int | None
    kind_prior: list[str]
    topic: str                     # question with paper names removed (what to search for)
    direction: str                 # for summaries


def _load_aliases(corpus: Corpus, catalog_path: str = "data/papers.yaml") -> dict[str, str]:
    al: dict[str, str] = {}
    p = Path(catalog_path)
    if p.exists():
        for e in yaml.safe_load(open(p))["papers"]:
            if e["arxiv"] in corpus.documents:
                for a in e.get("aliases", []):
                    al[a.lower()] = e["arxiv"]
    for d, doc in corpus.documents.items():
        al.setdefault(doc["title"].lower(), d)
        head = doc["title"].split(":")[0].strip()
        if ":" in doc["title"] and len(head.split()) <= 3:
            al.setdefault(head.lower(), d)
    return al


def analyse(corpus: Corpus, q: str) -> Analysis:
    if not hasattr(corpus, "_aliases"):
        corpus._aliases = _load_aliases(corpus)
    ql = q.lower()
    doc_ids, topic = [], q
    for alias in sorted(corpus._aliases, key=len, reverse=True):
        pat = r"(?<![\w-])" + re.escape(alias) + r"(?![\w-])"
        if re.search(pat, ql):
            d = corpus._aliases[alias]
            if d not in doc_ids:
                doc_ids.append(d)
            ql = re.sub(pat, " ", ql)
            topic = re.sub(pat, " ", topic, flags=re.I)
    anchored = []
    for alias, d in sorted(corpus._aliases.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"(?<![\w-])" + re.escape(alias) + r"(?![\w-])\s+paper", q, re.I) and d not in anchored:
            anchored.append(d)
    unknown = []
    for m in re.finditer(r"\b(?:the\s+)?([A-Z][\w\-]+(?:\s+\d+\w*)?)\s+paper\b", q):
        name = m.group(1)
        if name.lower() not in corpus._aliases and name.lower() not in {"this", "the", "which", "each"}:
            unknown.append(name)
    ymin = ymax = None
    m = re.search(r"\b(?:from|in|published in)\s+((?:19|20)\d{2})\b", q)
    if m:
        ymin = ymax = int(m.group(1))
    m = re.search(r"\b(?:after|since)\s+((?:19|20)\d{2})\b", q)
    if m:
        ymin = int(m.group(1)) + (1 if "after" in m.group(0) else 0)
    m = re.search(r"\bbefore\s+((?:19|20)\d{2})\b", q)
    if m:
        ymax = int(m.group(1)) - 1
    intent = Intent.LOOKUP
    for it, pat in _INTENT_RULES:
        if re.search(pat, q, re.I):
            intent = it
            break
    if intent == Intent.COMPARE and len(doc_ids) < 2 and not re.search(r"\b(vs\.?|versus|and)\b", q, re.I):
        intent = Intent.EXPLAIN
    if intent == Intent.SURVEY and doc_ids:
        intent = Intent.COMPARE if len(doc_ids) > 1 else Intent.LOOKUP
    if intent == Intent.LOOKUP and (ymin or ymax) and not doc_ids:
        intent = Intent.SURVEY
    if anchored and intent in (Intent.VISUAL, Intent.LOOKUP, Intent.LOCATE, Intent.EXPLAIN, Intent.SUMMARIZE):
        doc_ids = anchored
    if intent == Intent.COMPARE and len(doc_ids) >= 2 and anchored and len(anchored) == 1 and \
            re.search(r"\b(table|figure)\b", q, re.I):
        doc_ids, intent = anchored, Intent.VISUAL
    kinds: list[str] = []
    for pat, ks in _KIND_HINTS:
        if re.search(pat, q, re.I):
            kinds += [k for k in ks if k not in kinds]
    sk = re.search(r"\b(?:in|only|looking at|from)\s+(?:the\s+)?(method|methods|results?|experiments?|related work|"
                   r"introduction|conclusions?|appendix|abstracts?)\s+sections?\b", q, re.I)
    section_kinds = None
    if sk:
        w = sk.group(1).lower().rstrip("s")
        section_kinds = {"method": ["method"], "result": ["results", "analysis"], "experiment": ["experiments"],
                         "related work": ["related"], "introduction": ["intro"], "conclusion": ["conclusion"],
                         "appendix": ["appendix"], "abstract": ["abstract"]}.get(w)
    direction = "top_down" if re.search(r"section[- ]by[- ]section|walk me through|in order|step by step", q, re.I) else "bottom_up"
    sk0 = re.search(r"\b(?:in|only|looking at|from)\s+(?:the\s+)?(?:method|methods|results?|experiments?|related work|"
                    r"introduction|conclusions?|appendix|abstracts?)\s+sections?\b", topic, re.I)
    if sk0:
        topic = topic.replace(sk0.group(0), " ")
    topic = re.sub(r"\b(the|paper|papers|only|which|what)\b", " ", topic, flags=re.I)
    if sk:
        topic = topic.replace(sk.group(0), " ")
    a = Analysis(intent, doc_ids, unknown, ymin, ymax, kinds, " ".join(topic.split()), direction)
    a.section_kinds = section_kinds
    return a


# ---------------------------------------------------------------- evidence
@dataclass
class Evidence:
    question: str
    intent: Intent
    scope: Scope
    items: list[Item] = field(default_factory=list)
    assets: list[dict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    answerable: bool = True
    answer: str | None = None

    @property
    def tokens(self) -> int:
        return sum(i.tokens for i in self.items)

    @property
    def doc_ids(self) -> list[str]:
        return list(dict.fromkeys(i.doc_id for i in self.items))

    def cited_chunks(self) -> list[str]:
        return list(dict.fromkeys(c for i in self.items for c in i.cites))

    def render(self, max_chars_per_item: int | None = None) -> str:
        """Context block for the generator, with numbered sources."""
        out, group = [], None
        for n, it in enumerate(self.items, 1):
            if it.group and it.group != group:
                out.append(f"## {it.group}")
                group = it.group
            body = it.text if not max_chars_per_item else it.text[:max_chars_per_item] + ("…" if len(it.text) > max_chars_per_item else "")
            tag = {"summary": "summary of", "section": "section", "chunk": "passage", "asset": "figure/table"}[it.kind]
            out.append(f"[{n}] ({tag}) {it.breadcrumb}\n{body}")
        for a in self.assets:
            out.append(f"[image] {a['asset_id']} {a.get('label') or ''}: {a.get('caption') or ''} -> {a.get('image_path')}")
        if self.notes:
            out.append("Notes: " + " ".join(self.notes))
        return "\n\n".join(out)

    def explain(self) -> str:
        lines = [f"intent={self.intent.value}  items={len(self.items)}  tokens={self.tokens}  answerable={self.answerable}"]
        for t in self.trace:
            lines.append("  - " + ", ".join(f"{k}={v}" for k, v in t.items()))
        return "\n".join(lines)


# ---------------------------------------------------------------- strategies
def _plan_defaults(intent: Intent) -> Expand:
    return {Intent.LOOKUP: Expand.NEIGHBORS, Intent.LOCATE: Expand.SECTION, Intent.EXPLAIN: Expand.AUTO_MERGE,
            Intent.SUMMARIZE: Expand.TREE, Intent.COMPARE: Expand.SECTION, Intent.VISUAL: Expand.NEIGHBORS,
            Intent.SURVEY: Expand.NONE}[intent]


_QUESTION_STOP = set("""author authors acknowledge describe summarise summarize summary give tell explain show
newcomer find findings main mention mentioned discuss discussed say says state stated imply implies please""".split())


def _terms(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in _QUESTION_STOP}


def _coverage(question_terms: set[str], items: list[Item]) -> tuple[float, set[str]]:
    if not question_terms:
        return 1.0, set()
    have = set()
    for it in items:
        have |= set(tokenize(it.text + " " + it.breadcrumb))
    missing = question_terms - have
    return 1 - len(missing) / len(question_terms), missing


def _search_expand_pack(corpus, ev, spec: QuerySpec, query: str, scope: Scope, mode: Expand, budget_tokens: int,
                        kinds, group=None, k=None) -> list[Item]:
    k = k or spec.budget.k
    hits = search_chunks(corpus, query, scope, spec.mix, k=k * 3, prefer_kinds=kinds)
    hits = diversify(corpus, hits, spec.diversity, k, spec.max_per_paper)
    items = expand(corpus, hits, mode, section_cap=budget_tokens // 2, group=group)
    packed, overflow = pack(items, budget_tokens)
    ev.trace.append({"step": "search+expand+pack", "group": group, "query": query[:60], "hits": len(hits),
                     "expand": mode.value, "items": len(packed), "overflow": len(overflow),
                     "tokens": sum(i.tokens for i in packed),
                     "top": hits[0].chunk_id if hits else None})
    return packed


def _summarize_targets(corpus, ev, spec, an, targets, summarizer, budget_tokens):
    per = max(400, budget_tokens // max(len(targets), 1))
    for d, sid in targets:
        summary, st = rolling_summary(corpus, d, sid, an.direction, focus=spec.question,
                                      window=spec.budget.summary_window, out_tokens=per, summarize=summarizer,
                                      points_of_reference=an.topic)
        cites = [c["chunk_id"] for c in (corpus.doc_chunks[d] if sid == "root" else corpus.subtree_chunks(d, sid))]
        title = corpus.documents[d]["title"]
        crumb = title if sid == "root" else f"{title} > {corpus.section(d, sid)['heading_raw']}"
        ev.items.append(Item("summary", f"{d}/{sid}", d, crumb, summary, ntok(summary), 1.0, (d, 0), cites))
        ev.trace.append({"step": "rolling_summary", "target": f"{d}/{sid}", **st, "out_tokens": ntok(summary),
                         "source_tokens": sum(corpus.chunk_by_id[c]["n_tokens"] for c in cites)})


def retrieve(corpus: Corpus, question: str, scope: Scope | None = None, intent: Intent | str = Intent.AUTO,
             budget: Budget | None = None, expand_mode: Expand | str | None = None, mix: Mix | None = None,
             diversity: float = 0.3, max_per_paper: int | None = None, summarizer: Summarizer | None = None) -> Evidence:
    spec = QuerySpec(question, scope or Scope(), Intent(intent), budget or Budget(),
                     Expand(expand_mode) if expand_mode else None, mix or Mix(), diversity, max_per_paper)
    return run(corpus, spec, summarizer or Summarizer())


def run(corpus: Corpus, spec: QuerySpec, summarizer: Summarizer) -> Evidence:
    an = analyse(corpus, spec.question)
    intent = an.intent if spec.intent == Intent.AUTO else spec.intent
    scope = replace(spec.scope)
    if an.doc_ids and not scope.doc_ids:
        scope.doc_ids = an.doc_ids
    if an.year_min and not scope.year_min:
        scope.year_min = an.year_min
    if an.year_max and not scope.year_max:
        scope.year_max = an.year_max
    if getattr(an, "section_kinds", None) and not scope.section_kinds:
        scope.section_kinds = an.section_kinds
    mode = spec.expand or _plan_defaults(intent)
    B = spec.budget.context_tokens
    ev = Evidence(spec.question, intent, scope)
    ev.trace.append({"step": "analyse", "intent": intent.value, "papers": an.doc_ids or "-",
                     "years": f"{scope.year_min}-{scope.year_max}" if scope.year_min or scope.year_max else "-",
                     "kind_prior": an.kind_prior or "-", "section_filter": scope.section_kinds or "-", "topic": an.topic[:60], "expand": mode.value})
    if an.unknown_papers and not an.doc_ids:
        ev.notes.append(f"Not in the collection: {', '.join(an.unknown_papers)}.")
        ev.answerable = False
    query = an.topic or spec.question

    if intent == Intent.SUMMARIZE and scope.doc_ids:
        targets = []
        for d in scope.doc_ids:
            names_part = bool(an.kind_prior) and re.search(r"\b(ablations?|limitations?|experiments?|related work|"
                                                            r"datasets?|training setup|evaluation setup)\b", spec.question, re.I)
            sub = replace(scope, doc_ids=[d], section_kinds=scope.section_kinds or (an.kind_prior if names_part else None))
            secs = search_sections(corpus, query, sub, spec.mix, k=1, prefer_kinds=an.kind_prior) \
                if (sub.section_kinds or scope.under_section) else []
            if secs:   # summarise the top-level part that contains the best section
                sec = corpus.section(d, secs[0][1])
                secs = [(d, sec["section_id"], secs[0][2])]
            targets.append((d, secs[0][1] if secs else "root"))
        total = sum(sum(c["n_tokens"] for c in (corpus.doc_chunks[d] if s == "root" else corpus.subtree_chunks(d, s)))
                    for d, s in targets)
        if total <= B:
            for d, s in targets:
                cs = corpus.doc_chunks[d] if s == "root" else corpus.subtree_chunks(d, s)
                crumb = corpus.documents[d]["title"] + ("" if s == "root" else " > " + corpus.section(d, s)["heading_raw"])
                ev.items.append(Item("section", f"{d}/{s}", d, crumb, "\n\n".join(c["text"] for c in cs),
                                     sum(c["n_tokens"] for c in cs), 1.0, (d, 0), [c["chunk_id"] for c in cs]))
            ev.trace.append({"step": "fits_budget", "tokens": total})
        else:
            _summarize_targets(corpus, ev, spec, an, targets, summarizer, B)

    elif intent == Intent.COMPARE:
        targets = scope.doc_ids or []
        if len(targets) < 2:   # compare concepts within scope: split on "vs/and"
            parts = [p.strip() for p in re.split(r"\bvs\.?\b|\bversus\b|\band\b|,", query) if len(p.strip()) > 2]
            for p in parts[:4]:
                ev.items += _search_expand_pack(corpus, ev, spec, p, scope, mode, B // max(len(parts[:4]), 1),
                                                an.kind_prior or ["method"], group=p)
        else:
            per = B // len(targets)
            for d in targets:
                ev.items += _search_expand_pack(corpus, ev, spec, query, replace(scope, doc_ids=[d]), mode, per,
                                                an.kind_prior or ["method"], group=corpus.documents[d]["title"], k=4)

    elif intent == Intent.SURVEY and scope.section_kinds:
        # "which papers ... in their method sections": best chunk per paper inside those sections
        hits = search_chunks(corpus, query, scope, spec.mix, k=60)
        best: dict[str, object] = {}
        for h in hits:
            d = corpus.chunk_by_id[h.chunk_id]["doc_id"]
            if d not in best:
                best[d] = h
        top = max((h.score for h in best.values()), default=0)
        keep = [h for h in best.values() if h.score >= 0.5 * top][:8]
        for h in keep:
            c = corpus.chunk_by_id[h.chunk_id]
            ev.items.append(Item("chunk", c["chunk_id"], c["doc_id"], c["breadcrumb_text"], c["text"], c["n_tokens"],
                                 h.score, (c["doc_id"], c["order"]), [c["chunk_id"]], group=c["title"]))
        ev.items, over = pack(ev.items, B)
        ev.trace.append({"step": "survey_in_sections", "kinds": scope.section_kinds, "papers_hit": len(best),
                         "kept": len(keep), "items": len(ev.items)})

    elif intent == Intent.SURVEY:
        docs = search_documents(corpus, query, scope, k=12)
        if scope.year_min or scope.year_max:   # metadata filter is exact: include every paper in range
            inr = [d for d, doc in corpus.documents.items()
                   if scope._year_ok(doc.get("year"))]
            ranked = [d for d, _ in docs if d in inr] + [d for d in inr if d not in {x for x, _ in docs}]
        else:
            ranked = [d for d, _ in docs]
        per = max(250, B // max(len(ranked), 1))
        for d in ranked:
            abstract = corpus.section_chunks.get((d, "s_abstract"))
            if abstract:
                c = abstract[0]
                ev.items.append(Item("chunk", c["chunk_id"], d, c["breadcrumb_text"], c["text"], c["n_tokens"], 1.0,
                                     (d, 0), [c["chunk_id"]], group=corpus.documents[d]["title"]))
            hits = search_chunks(corpus, query, replace(scope, doc_ids=[d]), spec.mix, k=1, prefer_kinds=an.kind_prior)
            if hits and (not abstract or hits[0].chunk_id != abstract[0]["chunk_id"]):
                c = corpus.chunk_by_id[hits[0].chunk_id]
                ev.items.append(Item("chunk", c["chunk_id"], d, c["breadcrumb_text"], c["text"], c["n_tokens"],
                                     hits[0].score, (d, c["order"]), [c["chunk_id"]], group=corpus.documents[d]["title"]))
        ev.items, over = pack(ev.items, B)
        ev.trace.append({"step": "survey", "papers": len(ranked), "per_paper_tokens": per, "items": len(ev.items),
                         "overflow": len(over)})

    elif intent == Intent.VISUAL:
        found = search_assets(corpus, query, scope, spec.mix, k=3)
        ev.trace.append({"step": "search_assets", "hits": [a for a, _ in found]})
        keep = found[:1] + [f for f in found[1:2] if found and f[1] >= 0.85 * found[0][1]]
        for aid, score in keep:
            a = corpus.asset_by_id[aid]
            ev.assets.append({k: a.get(k) for k in ("asset_id", "kind", "label", "caption", "image_path", "page_idx",
                                                     "bbox_full", "table_text", "table_flags")})
            placed = [c for c in corpus.doc_chunks[a["doc_id"]] if aid in c.get("asset_ids", [])]
            ctx = placed[:1] + [corpus.chunk_by_id[c] for c in a.get("mentioned_in", [])[:2] if c in corpus.chunk_by_id]
            text = f"{a.get('caption') or ''}\n" + (f"(table) {a['table_text'][:3000]}" if a.get("table_text") else "")
            ev.items.append(Item("asset", aid, a["doc_id"], f"{corpus.documents[a['doc_id']]['title']} > {a.get('label') or a['kind']}",
                                 text.strip(), ntok(text), score, (a["doc_id"], 0), [], image_path=a.get("image_path")))
            for c in ctx:
                ev.items.append(Item("chunk", c["chunk_id"], c["doc_id"], c["breadcrumb_text"], c["text"], c["n_tokens"],
                                     score * 0.8, (c["doc_id"], c["order"]), [c["chunk_id"]]))
            if "truncated" in (a.get("table_flags") or []):
                ev.notes.append(f"{a.get('label')}: table text is truncated; read the image.")
        ev.items, _ = pack(ev.items, B)

    else:   # LOOKUP, LOCATE, EXPLAIN (+ SUMMARIZE without a paper)
        if intent == Intent.LOCATE:
            secs = []
            if an.kind_prior and not scope.section_kinds:
                secs = search_sections(corpus, query, replace(scope, section_kinds=an.kind_prior), spec.mix, k=3,
                                       prefer_kinds=an.kind_prior)
            if not secs and an.kind_prior and scope.doc_ids:
                # the part is named but its words are absent: take sections of that kind directly
                cands = [s for (d, _), s in corpus.sections.items() if d in scope.doc_ids and s["kind"] in an.kind_prior
                         and corpus.section_chunks.get((d, s["section_id"]))]
                cands.sort(key=lambda s: (an.kind_prior.index(s["kind"]), s["order"]))
                secs = [(s["doc_id"], s["section_id"], 1.0) for s in cands[:3]]
                ev.trace.append({"step": "sections_by_kind", "kinds": an.kind_prior, "hits": len(secs)})
            if not secs:
                secs = search_sections(corpus, query, scope, spec.mix, k=3, prefer_kinds=an.kind_prior)
            ev.trace.append({"step": "search_sections", "hits": [f"{d}/{s}" for d, s, _ in secs]})
            from sar.retrieval.ops import _section_item
            items = []
            for d, s, sc in secs:
                it = _section_item(corpus, d, s, sc)
                items.append(it)
            ev.items, over = pack(items, B)
            if over and not ev.items:
                _summarize_targets(corpus, ev, spec, an, [(d, s) for d, s, _ in secs[:1]], summarizer, B)
        else:
            ev.items = _search_expand_pack(corpus, ev, spec, query, scope, mode, B, an.kind_prior)

        # follow-up passes: search for question terms the evidence does not cover yet
        terms = _terms(query)
        by_kind = any(t.get("step") == "sections_by_kind" and t.get("hits") for t in ev.trace)
        for p in range(2, (1 if by_kind else spec.budget.passes) + 1):
            cov, missing = _coverage(terms, ev.items)
            ev.trace.append({"step": f"coverage_check_{p - 1}", "coverage": round(cov, 2), "missing": sorted(missing)[:8]})
            if cov >= 0.8 or not missing or ev.tokens >= B * 0.95:
                break
            seen = set(ev.cited_chunks())
            follow = _search_expand_pack(corpus, ev, spec, " ".join(sorted(missing)) + " " + query,
                                         replace(scope, exclude_chunk_ids=seen), Expand.NEIGHBORS,
                                         B - ev.tokens, an.kind_prior, k=3)
            if not follow:
                break
            ev.items, _ = pack(ev.items + follow, B)

    # answerability: weak evidence when nothing matches the topic terms
    terms = _terms(query)
    cov, _ = _coverage(terms, ev.items)
    if ev.answerable and (not ev.items or (cov < 0.34 and not scope.doc_ids)):
        ev.answerable = False
        ev.notes.append("Evidence covers few of the question's terms; the answer may not be in the collection.")
    ev.trace.append({"step": "done", "items": len(ev.items), "tokens": ev.tokens, "coverage": round(cov, 2),
                     "papers": len(ev.doc_ids)})
    return ev


ANSWER_PROMPT = """You answer questions about research papers using only the numbered sources.
Cite sources as [n]. If the sources do not contain the answer, say so plainly.
When an image is attached, describe what it shows and use it."""


def ask(corpus: Corpus, question: str, llm=None, model: str | None = None, **params) -> Evidence:
    """retrieve() + generation. `llm` is an OpenAI-compatible client (vLLM / LM Studio / Ollama)."""
    summarizer = Summarizer(llm, model) if llm else None
    ev = retrieve(corpus, question, summarizer=summarizer, **params)
    if llm is None:
        return ev
    content = [{"type": "text", "text": f"Sources:\n{ev.render()}\n\nQuestion: {question}"}]
    import base64
    for a in ev.assets[:2]:
        from sar.config import settings
        p = Path(settings.asset_root) / a["doc_id"] / (a.get("image_path") or "")
        if a.get("image_path") and p.exists():
            b64 = base64.b64encode(p.read_bytes()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    r = llm.chat.completions.create(model=model, temperature=0.2,
                                    messages=[{"role": "system", "content": ANSWER_PROMPT},
                                              {"role": "user", "content": content}])
    ev.answer = r.choices[0].message.content
    return ev
