"""Write reports/v2_spec.md from the code: architecture and results (hand-written below), then signatures, schemas,
prompts, settings and user-message templates taken verbatim from the source files, so the spec cannot drift from the code.

python scripts/make_v2_spec.py
"""
from __future__ import annotations

import ast
import datetime
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src/sar"

ARCH = """\
```
question
  │
  ▼
plan ──────── LLM: SearchPlanV2 (why → 1-4 keyphrase searches + hints)          system: roles.plan + commandments
  │           code: named papers by alias, unknown papers → missing_papers;
  │           read_abstracts: the abstract of every named paper is read before the first analysis
  ▼
search ────── code: hybrid search (BM25 + vectors over text and breadcrumbs, RRF), k = 128 (a ceiling, lowered when the
  │           analyse prompt would not fit the 131,072-token context), 2 slots per named paper, already-seen hits skipped;
  │           number_tables: a question about numbers also gets up to 3 tables (number_tables_n)
  ▼
analyse ───── LLM (mode tools): Actions (why, found, missing, ≤8 actions: read | search | outline | neighbors | done)
  │           on a per-paper hit map (hits + linking ancestors); system: roles.analyse_actions + commandments;
  │           user message: run log (notebook), evidence so far, the map, searches already run, round and budget
  ▼
explore ───── code: carries out the actions with GraphTools. read = the whole node when it fits read_cap and the budget,
  │           else a rolling SUMMARY (true size stated); a passage read widens to its section (passage_reads_section).
  │           tables_in_reads: a read section names its tables/figures by id and includes a table's rows when they fit
  │           (table_rows_max_tokens per table, table_rows_item_max_tokens per item), otherwise names the table by id.
  │           read_before_search: after dry_searches searches with no read, the round reads instead of searching.
  │           reread_hint: a read of only already-held items lists the papers' unread tables and appendix sections.
  │           Guards: named paper without evidence → its own search; empty kept set → 3 best passages; one recheck.
  ▼
route ─────── finish → composer | new queries → search | else → analyse            (max_rounds analyse calls)
  │
  ▼
composer ──── composer_mode single: one LLM call on all evidence (images: full → 768 px → none on timeout);
              answer_continue: an answer cut off at the output cap keeps its text up to the last full sentence and gets
              one continuation call (low effort, "do not repeat it"); code: citation check (unknown ids removed).
```

Switched off by default (tested, no gain): notes (merged per-round fact notes), answer_repair, abstracts_overview.

Backends. Default: the local OpenAI-compatible server from .env (LLM_BASE_URL, e.g. LM Studio / Bionic at
localhost:1235 with thinkingmachines/inkling-2-mini) and the Ollama embedder. Optional: OpenRouter, switched on per
process by SAR_BACKEND=openrouter (`scripts/run_eval_v2.py --backend openrouter --provider inference-net/nvfp4
--max-usd 2`). It pins one provider with zero data retention, records the cost of every call in the run's cost.jsonl and
stops at the spending limit. The key is read only from OPENROUTER_API_KEY (environment or .env) and goes only to the
OpenRouter client, never to the local server, settings, logs or call records. reasoning.max_tokens is sent only when
answer_thinking_cap > 0; inference-net accepts but does not enforce it, so the default is 0 and reasoning_effort applies.

Graph store under the tools: `GraphStore` (algorithms over get/text/neighbors) with `TreeStore` (records: paper,
section `doc/sid`, passage `doc#sid#n`, figure/table `doc:tab2`; edges contains, next, refers_to, cites, similar).
Nothing in the records or breadcrumbs changes: table rows are rendered from the stored HTML at read time.
"""

RESULTS = """\
Hard set X10-X21 (88 points, 12 questions), OpenRouter Inkling (inference-net/nvfp4), 3 passes per setting where noted:

| setting | points per pass | mean | cost/pass |
|---|---|---|---|
| first OpenRouter passes | 67 / 73 / 68 | 69.3 | ≈ $0.10 |
| + read-first (abstracts first, read before re-search, snippets are leads) | 73 / 70 / 71 | 71.3 | ≈ $0.10 |
| + notes and answer repair (now off) | 70 / 70 / 72 | 70.7 | $0.10-0.12 |
| + tables in reads, number tables, re-read hint (notes off) | 72 | - | $0.12 |
| same code, Qwen3-VL-8B (Parasail) | 30 | - | $0.12 |

Held-out set Y01-Y15 (107 points, 15 questions, written from the papers, none of its papers gold elsewhere), the final
code (this spec), 3 passes: 96 / 98 / 98 as scored (mean 91%), hand-judged 103 / 100 / 103 (95%); old set judged the
same way 73/88 (83%). The held-out set is easier: 47% of its points are in an abstract or summary (old set 27%), and
its deeper points are also found more often (87-96% vs 73-76%). No answer was cut off; 30/33 table-only facts found
(by hand); 200 of 209 cited numbers are in the cited passage. Cost $0.13-0.14 per pass, ≈1.7M input and 195k output
tokens, ≈133 calls. Details: reports/eval/holdout_runs.md, reports/eval/cross_analysis.md.
"""

SIG_MODULES = ["agent/nodestore.py", "agent/graph_tools.py", "agent/searchfirst_v2.py", "agent/openrouter.py",
               "agent/streaming.py", "retrieval/ops.py"]
SCHEMAS = [("agent/searchfirst.py", ["KeyphraseSearch", "SearchPlan", "HitDecision", "Found", "Analysis"]),
           ("agent/searchfirst_v2.py", ["AnalysisHits", "hits_schema", "Fact", "FactList", "Action", "NOTES_FIELD",
                                        "actions_schema", "_WHY"])]
INNER = ["system", "plan", "read_abstracts", "_number", "unread_elsewhere", "search", "_map_view", "analyse",
         "composer"]
HELPERS = [("agent/graph.py", ["_ledger_view"]), ("agent/searchfirst.py", ["hits_view"]),
           ("agent/searchfirst_v2.py", ["notebook_text"]), ("agent/graph_tools.py", ["table_rows"])]


def src(rel: str) -> str:
    return (SRC / rel).read_text()


def segment(text: str, node: ast.AST) -> str:
    lines = text.splitlines()
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return "\n".join(lines[start - 1:node.end_lineno])


def signatures(rel: str) -> str:
    text = src(rel)
    tree = ast.parse(text)
    out = []

    def head(n) -> str:
        body0 = n.body[0]
        lines = text.splitlines()[n.lineno - 1:body0.lineno - 1]
        sig = "\n".join(lines).rstrip()
        doc = ast.get_docstring(n)
        return sig + (f'\n    """{doc}"""' if doc else "")

    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_"):
            out.append(head(n))
        elif isinstance(n, ast.ClassDef) and not n.name.startswith("_"):
            doc = ast.get_docstring(n)
            out.append(f"class {n.name}:" + (f'\n    """{doc}"""' if doc else ""))
            for m in n.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not m.name.startswith("_") or m.name == "_with_assets"):
                    out.append("    " + head(m).strip())
    return f"### src/sar/{rel}\n\n```python\n" + "\n".join(out) + "\n```\n"


def named(rel: str, names: list[str]) -> str:
    text = src(rel)
    tree = ast.parse(text)
    found = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names:
            found[n.name] = segment(text, n)
        elif isinstance(n, ast.Assign) and any(getattr(t, "id", None) in names for t in n.targets):
            found[n.targets[0].id] = segment(text, n)
    return "\n\n".join(found[x] for x in names if x in found)


def inner(rel: str, outer: str, names: list[str]) -> str:
    text = src(rel)
    tree = ast.parse(text)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == outer)
    found = {n.name: segment(text, n) for n in fn.body if isinstance(n, ast.FunctionDef)}
    return "\n\n".join(f"### {x}\n\n```python\n{found[x]}\n```" for x in names if x in found)


def main() -> None:
    today = datetime.date.today().isoformat()
    parts = [f"# Agent v2: architecture, signatures, schemas, prompts and results (generated from the code, {today})\n",
             "Generated by scripts/make_v2_spec.py; sections 2-6 are verbatim from the source files.\n",
             "## 1. Architecture\n", ARCH,
             "## 2. Signatures (public classes and functions, with docstrings)\n"]
    parts += [signatures(m) for m in SIG_MODULES]
    parts.append("## 3. Structured-output schemas (verbatim)\n")
    for rel, names in SCHEMAS:
        parts.append(f"### src/sar/{rel}\n\n```python\n{named(rel, names)}\n```\n")
    parts.append("## 4. System prompts and settings (verbatim)\n")
    parts.append(inner("agent/searchfirst_v2.py", "build_searchfirst_v2", ["system"]) + "\n")
    parts.append("### config/searchfirst_v2.yaml (settings with defaults, and the role prompts)\n\n```yaml\n"
                 + (ROOT / "config/searchfirst_v2.yaml").read_text() + "```\n")
    parts.append("### Composer role (src/sar/agent/searchfirst.py, ROLE)\n\n```python\n"
                 + named("agent/searchfirst.py", ["ROLE"]) + "\n```\n")
    parts.append("### config/commandments_searchfirst.yaml\n\n```yaml\n"
                 + (ROOT / "config/commandments_searchfirst.yaml").read_text() + "```\n")
    parts.append("### Rolling-summary prompt (src/sar/retrieval/ops.py)\n\n```python\n"
                 + named("retrieval/ops.py", ["SUMMARY_PROMPT"]) + "\n```\n")
    parts.append("## 5. Graph nodes and user-message templates (verbatim, src/sar/agent/searchfirst_v2.py)\n")
    parts.append(inner("agent/searchfirst_v2.py", "build_searchfirst_v2", INNER[1:]) + "\n")
    parts.append("### Helpers that format what the model sees\n")
    for rel, names in HELPERS:
        parts.append(f"```python\n# src/sar/{rel}\n{named(rel, names)}\n```\n")
    gt = src("agent/graph_tools.py")
    cls = next(n for n in ast.parse(gt).body if isinstance(n, ast.ClassDef) and n.name == "GraphTools")
    wa = next(m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "_with_assets")
    parts.append(f"```python\n# src/sar/agent/graph_tools.py (GraphTools)\n{segment(gt, wa)}\n```\n")
    parts.append("## 6. OpenRouter request shaping (src/sar/agent/openrouter.py, verbatim)\n\n```python\n"
                 + src("agent/openrouter.py") + "```\n")
    parts.append("## 7. Results\n\n" + RESULTS)
    (ROOT / "reports/v2_spec.md").write_text("\n".join(parts))
    print("wrote reports/v2_spec.md")


if __name__ == "__main__":
    main()
