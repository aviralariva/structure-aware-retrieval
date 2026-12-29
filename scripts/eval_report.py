"""Build summary.md and viewer.html for an eval run directory written by run_eval.py.

Usage: python scripts/eval_report.py reports/eval/<ts>
If <dir>/insights.md exists it is inserted into summary.md after the tables (hand-written analysis).
"""

import json
import pathlib
import statistics as st
import sys
from collections import Counter, defaultdict

ICON = {"pass": "✅ pass", "partial": "🟡 partial", "fail": "❌ fail", None: "– n/a"}


def load(d: pathlib.Path):
    res = {}
    for line in (d / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        res[r["id"]] = r                      # last line per id wins (resume / retry)
    full = {p.stem: json.loads(p.read_text()) for p in sorted((d / "cases").glob("*.json"))}
    return res, full


def fmt(x, nd=2):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "✓" if x else "✗"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(st.mean(xs), 2) if xs else None


def summary(d: pathlib.Path, res: dict, full: dict) -> str:
    order = [c["case"]["id"] for c in full.values()]
    rows = [res[i] for i in order if i in res]
    L = [f"# Eval run {d.name}", ""]
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
    L += [f"Cases: {len(rows)} · default budget {cfg.get('budget')} tokens (case max_context overrides) · "
          f"max rounds {cfg.get('rounds')} · summary window {cfg.get('window')} · per-case timeout {cfg.get('timeout')} s", ""]
    L += ["Scoring is deterministic and crude (see `src/sar/eval/score.py`): must_include items are fuzzy "
          "word/number matches, so a ✅ means the right vocabulary is present, not that the answer is correct.", ""]

    # ------------------------------------------------ headline table
    L += ["## Per case", "",
          "| case | type | verdict | must_incl | paper recall (cited / evidence) | section recall | citations ok | "
          "image ok | budget used | rounds | sent back | tool calls | LLM calls | prompt tok (sum / max) | out tok | s | error |",
          "|" + "---|" * 17]
    for r in rows:
        L.append("| " + " | ".join([
            r["id"], r.get("type", ""), ICON.get(r.get("verdict")), fmt(r.get("must_include_rate")),
            f"{fmt(r.get('paper_recall_cited'))} / {fmt(r.get('paper_recall_evidence'))}", fmt(r.get("section_recall")),
            fmt(r.get("citations_ok")), fmt(r.get("image_ok")),
            f"{r.get('max_ledger_tokens')}/{r.get('budget')}" + ("" if r.get("budget_ok", True) else " ⚠"),
            fmt(r.get("rounds")), fmt(r.get("critic_sent_back")), fmt(r.get("tool_calls")), fmt(r.get("llm_calls")),
            f"{r.get('input_tokens')} / {r.get('max_prompt_tokens')}", fmt(r.get("output_tokens")),
            fmt(r.get("seconds"), 0), (r.get("error") or "")[:60]]) + " |")

    cx = [r for r in rows if "point_recall" in r]           # multi-section cases (eval/cases_complex.yaml)
    if cx:
        L += ["", "## Multi-section cases", "",
              "points = share of must_include points in the answer; supported = found AND (gold section read OR the point is in "
              "the text the agent read); grounded = found AND its gold section read; "
              "gold sections = share read (via evidence incl. summaries / directly / cited); complete = every point "
              "supported.", "",
              "| case | points | supported | grounded | gold sections (evidence / direct / cited) | sections read (min) | complete |",
              "|---|---|---|---|---|---|---|"]
        for r in cx:
            L.append("| " + " | ".join([
                r["id"], fmt(r.get("point_recall")), fmt(r.get("points_supported")), fmt(r.get("points_grounded")),
                f"{fmt(r.get('gold_section_recall_evidence'))} / {fmt(r.get('gold_section_recall_direct'))} / "
                f"{fmt(r.get('gold_section_recall_cited'))}",
                f"{r.get('sections_read')} ({r.get('min_sections')})", "yes" if r.get("complete") else "no"]) + " |")
        L.append(f"| **mean** | {fmt(mean([r.get('point_recall') for r in cx]))} | "
                 f"{fmt(mean([r.get('points_supported') for r in cx]))} | "
                 f"{fmt(mean([r.get('points_grounded') for r in cx]))} | "
                 f"{fmt(mean([r.get('gold_section_recall_evidence') for r in cx]))} / "
                 f"{fmt(mean([r.get('gold_section_recall_direct') for r in cx]))} / "
                 f"{fmt(mean([r.get('gold_section_recall_cited') for r in cx]))} | "
                 f"{fmt(mean([r.get('sections_read') for r in cx]), 1)} | {sum(bool(r.get('complete')) for r in cx)}/{len(cx)} |")

    # ------------------------------------------------ aggregates
    def agg(rs):
        v = Counter(r.get("verdict") for r in rs)
        return [str(len(rs)), str(v.get("pass", 0)), str(v.get("partial", 0)), str(v.get("fail", 0)),
                str(v.get(None, 0)), fmt(mean([r.get("must_include_rate") for r in rs])),
                fmt(mean([r.get("paper_recall_cited") for r in rs])), fmt(mean([r.get("paper_recall_evidence") for r in rs])),
                fmt(mean([r.get("section_recall") for r in rs])),
                f"{sum(1 for r in rs if r.get('citations_ok'))}/{len(rs)}",
                fmt(mean([r.get("rounds") for r in rs]), 1), fmt(mean([r.get("tool_calls") for r in rs]), 1),
                fmt(mean([r.get("input_tokens") for r in rs]), 0), fmt(mean([r.get("seconds") for r in rs]), 0),
                fmt(max([r.get("seconds") or 0 for r in rs]), 0)]
    by_type = defaultdict(list)
    for r in rows:
        by_type[r.get("type")].append(r)
    L += ["", "## Aggregates", "",
          "| group | n | pass | partial | fail | n/a | must_incl | recall cited | recall evid | section recall | "
          "citations ok | rounds | tool calls | prompt tok | mean s | max s |", "|" + "---|" * 16]
    for t, rs in by_type.items():
        L.append(f"| {t} | " + " | ".join(agg(rs)) + " |")
    L.append("| **overall** | " + " | ".join(agg(rows)) + " |")

    # ------------------------------------------------ step-level
    node_s, node_llm_s, node_calls, node_in = Counter(), Counter(), Counter(), defaultdict(list)
    tool_n, tool_scoped, tool_total = Counter(), Counter(), Counter()
    turn_sizes = []
    for c in full.values():
        for s in c.get("steps", []):
            node_s[s["node"]] += s["seconds"]
            for call in s.get("llm_calls", []):
                node_llm_s[s["node"]] += call.get("seconds") or 0
                node_calls[s["node"]] += 1
                if call.get("input_tokens"):
                    node_in[s["node"]].append(call["input_tokens"])
            if s["node"] in ("researcher", "search", "explore"):
                tcs = s["data"]["tool_calls"]
                if tcs:
                    turn_sizes.append(len(tcs))
                for tc in tcs:
                    tool_n[tc["name"]] += 1
                    if tc["name"].startswith("search"):
                        tool_total[tc["name"]] += 1
                        if tc["args"].get("doc_ids") or tc["args"].get("papers"):
                            tool_scoped[tc["name"]] += 1
    tot = sum(node_s.values()) or 1
    L += ["", "## Where time goes (all cases)", "", "| node | wall s | share | LLM calls | LLM s | mean prompt tok | max prompt tok |",
          "|---|---|---|---|---|---|---|"]
    for n, sec in node_s.most_common():
        L.append(f"| {n} | {sec:.0f} | {100 * sec / tot:.0f}% | {node_calls[n]} | {node_llm_s[n]:.0f} | "
                 f"{fmt(mean(node_in[n]), 0)} | {max(node_in[n] or [0])} |")
    L += ["", "## Tool usage", "", "| tool | calls | search calls scoped with doc_ids |", "|---|---|---|"]
    for n, k in tool_n.most_common():
        L.append(f"| {n} | {k} | " + (f"{tool_scoped[n]}/{tool_total[n]}" if n in tool_total else "–") + " |")
    if turn_sizes:
        L += ["", f"Researcher turns with tool calls: {len(turn_sizes)}; calls per turn: mean {st.mean(turn_sizes):.2f}, "
                  f"single-call turns {sum(1 for x in turn_sizes if x == 1)} ({100 * sum(1 for x in turn_sizes if x == 1) / len(turn_sizes):.0f}%)."]

    # ------------------------------------------------ critic, refusals, budget, failures
    L += ["", "## Critic, refusals, budget", ""]
    L.append(f"- Critic passes: {sum(r.get('rounds') or 0 for r in rows)}; sent back to research: "
             f"{sum(r.get('critic_sent_back') or 0 for r in rows)} (in {sum(1 for r in rows if r.get('critic_sent_back'))} cases); "
             f"evidence dropped: {sum(len(r.get('evidence_dropped') or []) for r in rows)}")
    L.append(f"- C3 refusals (get_section too big): {sum(r.get('refusals_c3') or 0 for r in rows)}; "
             f"C9 not-stored (parallel overflow): {sum(r.get('over_budget_c9') or 0 for r in rows)}; "
             f"budget breaches: {sum(1 for r in rows if not r.get('budget_ok', True))}")
    L.append(f"- C1 citations removed (unknown E-ids): {sum(len(r.get('citations_removed') or []) for r in rows)}; "
             f"answers with no citation: {[r['id'] for r in rows if not r.get('n_citations')]}")
    L.append(f"- Cases that hit the round limit: {[r['id'] for r in rows if (r.get('rounds') or 0) >= (cfg.get('rounds') or 3)]}")
    L.append(f"- Errors: {[(r['id'], r.get('error')) for r in rows if r.get('error')] or 'none'}")
    L += ["", "### Critic 'missing' notes (verbatim, first 3 per case)", ""]
    for r in rows:
        for m in (r.get("critic_missing") or [])[:3]:
            L.append(f"- **{r['id']}**: {m[:300]}")
    L += ["", "### Missed must_include items", ""]
    for r in rows:
        miss = [i for i in r.get("must_include", []) if not i["hit"] and (not i["descriptive"] or i.get("how"))]
        bad_not = [m for m in r.get("must_not_include", []) if m["violated"]]
        if miss or bad_not:
            L.append(f"- **{r['id']}** ({r.get('verdict')}): " + "; ".join(
                f"`{i['item']}` (overlap {i['overlap']})" for i in miss) +
                ("; must_not violated: " + "; ".join(f"`{m['item']}` {m.get('numbers', '')}" for m in bad_not) if bad_not else ""))
    ins = d / "insights.md"
    if ins.exists():
        L += ["", ins.read_text()]
    L += ["", "## Answers", ""]
    for i in order:
        c = full[i]
        L += [f"### {i} — {c['case']['question']}", "", (c.get("final") or {}).get("answer") or f"(no answer) {c.get('error') or ''}", ""]
    return "\n".join(L)


VIEWER = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Eval viewer __NAME__</title>
<style>
body{margin:0;font:14px/1.45 -apple-system,system-ui,sans-serif;display:flex;height:100vh;color:#1d1d1f;background:#fafafa}
#side{width:260px;overflow:auto;border-right:1px solid #ddd;background:#fff}
#side div{padding:7px 12px;cursor:pointer;border-bottom:1px solid #f0f0f0}
#side div:hover{background:#f3f6fb} #side div.on{background:#e6eefc}
#main{flex:1;overflow:auto;padding:18px 26px}
.pass{color:#1a7f37}.partial{color:#9a6700}.fail{color:#cf222e}.na{color:#888}
details{background:#fff;border:1px solid #e3e3e3;border-radius:6px;margin:6px 0;padding:4px 10px}
summary{cursor:pointer;font-weight:600} summary .m{font-weight:400;color:#666;font-size:12px}
pre{white-space:pre-wrap;word-break:break-word;background:#f6f8fa;padding:8px;border-radius:4px;font-size:12px;max-height:500px;overflow:auto}
table{border-collapse:collapse;font-size:12px} td,th{border:1px solid #ddd;padding:3px 7px;text-align:left;vertical-align:top}
.tag{display:inline-block;background:#eef;border-radius:3px;padding:0 5px;margin:1px;font-size:12px}
.node-planner{border-left:4px solid #8250df}.node-researcher{border-left:4px solid #0969da}.node-tools{border-left:4px solid #bf8700}
.node-ledger{border-left:4px solid #57606a}.node-plan_step{border-left:4px solid #8250df}.node-search{border-left:4px solid #bf8700}.node-analyse{border-left:4px solid #0969da}.node-explore{border-left:4px solid #0a7d8c}.node-scope,.node-verify{border-left:4px solid #0a7d8c}.node-critic{border-left:4px solid #cf222e}.node-composer{border-left:4px solid #1a7f37}
h2{margin:6px 0} .ans{background:#fff;border:1px solid #ddd;padding:10px;border-radius:6px;white-space:pre-wrap}
</style></head><body><div id="side"></div><div id="main"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const esc=s=>String(s??'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const J=o=>esc(JSON.stringify(o,null,1));
const vcls=v=>v||'na';
function side(){const el=document.getElementById('side');el.innerHTML='<div style="font-weight:700">Cases ('+D.length+')</div>'+
 D.map((c,i)=>`<div data-i="${i}"><b>${c.case.id}</b> <span class="${vcls(c.scores.verdict)}">${c.scores.verdict||'n/a'}</span>
 <span style="color:#888;font-size:12px">${Math.round(c.seconds||0)}s · ${c.scores.tool_calls??'?'} tools</span><br>
 <span style="font-size:12px;color:#555">${esc(c.case.question.slice(0,70))}</span></div>`).join('');
 el.querySelectorAll('[data-i]').forEach(d=>d.onclick=()=>show(+d.dataset.i));}
function llm(s){return (s.llm_calls||[]).map(c=>`${c.seconds}s, ${c.input_tokens??'?'}→${c.output_tokens??'?'} tok`).join('; ')}
function stepBody(s){const d=s.data||{};switch(s.node){
 case 'planner':return `<pre>${J(d.plan)}</pre><details><summary>kickoff message</summary><pre>${esc(d.kickoff)}</pre></details>`;
 case 'researcher':return (d.reasoning?`<b>reasoning</b><pre>${esc(d.reasoning)}</pre>`:'')+(d.text?`<b>text</b><pre>${esc(d.text)}</pre>`:'')+
   (d.tool_calls||[]).map(t=>`<div><span class="tag">${esc(t.name)}</span> <code>${esc(JSON.stringify(t.args))}</code></div>`).join('');
 case 'tools':return (d.results||[]).map(r=>`<details><summary>${esc(r.name)} <span class="m">${r.refused?'REFUSED · ':''}${esc(String(r.content).slice(0,140))}</span></summary>
   <b>content</b><pre>${esc(r.content)}</pre>${(r.artifact||[]).map(a=>`<b>artifact ${esc(a.kind)} ${esc(a.ref)} (${a.tokens} tok)</b> <i>${esc(a.breadcrumb)}</i><pre>${esc(a.text)}</pre>`).join('')}</details>`).join('');
 case 'ledger':return `<div>ledger tokens ${d.ledger_tokens} · remaining ${d.budget_remaining} · tool calls so far ${d.tool_calls_total}</div>`+
   (d.added||[]).map(e=>`<div><span class="tag">${e.id}</span> ${esc(e.kind)} · ${e.tokens} tok · ${esc(e.doc_id)} · ${esc(e.breadcrumb)}${e.image_path?' 🖼':''}</div>`).join('')+
   (d.stubs&&d.stubs.length?`<details><summary>stubs shown to researcher</summary><pre>${esc(d.stubs.join('\n'))}</pre></details>`:'');
 case 'scope': case 'verify':return (d.message?`<pre>${esc(d.message)}</pre>`:'')+(d.notes||[]).map(n=>`<div>${esc(n)}</div>`).join('')+
   (d.added||[]).map(e=>`<details><summary><span class="tag">${e.id}</span> ${esc(e.kind)} · ${e.tokens} tok · ${esc(e.breadcrumb)}${e.image_path?' 🖼':''}</summary><pre>${esc(e.text)}</pre></details>`).join('')+(d.scope?`<pre>${J(d.scope)}</pre>`:'');
 case 'plan_step':return `<pre>${J({plan:d.plan,hints:d.hints,queries:d.queries,missing:d.missing_papers})}</pre>`;
 case 'search':return (d.tool_calls||[]).map(t=>`<pre>${J(t.args)}</pre>`).join('')+(d.hits||[]).map(h=>`<details><summary><span class="tag">${esc(h.id)}</span> ${esc(h.kind)} · ${esc(h.title)} · ${esc(h.breadcrumb||'heading unknown')} · ${h.score}</summary><pre>${esc(h.snippet)}</pre></details>`).join('');
 case 'analyse':return `<pre>${J(d.analysis)}</pre>`;
 case 'explore':return (d.notes||[]).map(n=>`<div>${esc(n)}</div>`).join('')+(d.tool_calls||[]).map(t=>`<div><span class="tag">${esc(t.name)}</span> <code>${esc(JSON.stringify(t.args))}</code></div>`).join('')+
   `<div>evidence tokens ${d.ledger_tokens} · remaining ${d.budget_remaining}${(d.over_budget||[]).length?' · did not fit: '+esc(d.over_budget.join('; ')):''}</div>`+
   (d.added||[]).map(e=>`<details><summary><span class="tag">${e.id}</span> ${esc(e.kind)} · ${e.tokens} tok · ${esc(e.breadcrumb)}${e.image_path?' 🖼':''}</summary><pre>${esc(e.text)}</pre></details>`).join('');
 case 'critic':return `<pre>${J(d.critique)}</pre>`+(d.feedback?`<b>feedback</b><pre>${esc(d.feedback)}</pre>`:'');
 case 'composer':return `<div>citations ${esc((d.citations||[]).join(', '))} · removed ${esc((d.removed_unknown||[]).join(', ')||'none')} · images ${d.images} · context ${d.context_tokens} tok</div><pre>${esc(d.answer)}</pre>`;
 default:return `<pre>${J(d)}</pre>`}}
function show(i){const c=D[i],s=c.scores;document.querySelectorAll('#side [data-i]').forEach(d=>d.classList.toggle('on',+d.dataset.i===i));
 const mi=(s.must_include||[]).map(x=>`<tr><td>${x.hit?'✅':(x.descriptive&&!x.how?'–':'❌')}</td><td>${esc(x.item)}</td><td>${x.overlap}</td><td>${esc(x.matched_alt)}</td></tr>`).join('');
 document.getElementById('main').innerHTML=`<h2>${c.case.id} · ${esc(c.case.type)} · <span class="${vcls(s.verdict)}">${s.verdict||'n/a'}</span></h2>
 <div style="font-size:16px;margin-bottom:8px">${esc(c.case.question)}</div>
 ${c.error?`<pre style="color:#cf222e">${esc(c.error)}</pre>`:''}
 <table><tr><th>seconds</th><th>rounds</th><th>tool calls</th><th>LLM calls</th><th>prompt tok</th><th>budget</th><th>paper recall cited/evid</th><th>section recall</th><th>citations</th><th>image</th></tr>
 <tr><td>${s.seconds}</td><td>${s.rounds}</td><td>${s.tool_calls} ${esc(JSON.stringify(s.tool_mix))}</td><td>${s.llm_calls}</td><td>${s.input_tokens} (max ${s.max_prompt_tokens})</td>
 <td>${s.max_ledger_tokens}/${s.budget}</td><td>${s.paper_recall_cited}/${s.paper_recall_evidence}</td><td>${s.section_recall}</td><td>${s.citations_ok?'ok':'✗'} ${esc((s.citations_removed||[]).join(','))}</td><td>${s.image_ok??'–'}</td></tr></table>
 <h3>Answer</h3><div class="ans">${esc((c.final||{}).answer||'(none)')}</div>
 <h3>must_include</h3><table><tr><th></th><th>item</th><th>overlap</th><th>best alternative</th></tr>${mi}</table>
 <div>gold docs ${esc((c.case.gold_docs||[]).join(', '))} · evidence docs ${esc((s.evidence_docs||[]).join(', '))} · cited docs ${esc((s.cited_docs||[]).join(', '))}</div>
 <h3>Steps (${(c.steps||[]).length})</h3>`+(c.steps||[]).map(st=>`<details class="node-${st.node}" ${st.node!=='tools'&&st.node!=='ledger'?'open':''}>
 <summary>${st.i}. ${st.node} <span class="m">t=${st.t_start}s · ${st.seconds}s ${llm(st)?'· LLM '+llm(st):''}</span></summary>${stepBody(st)}</details>`).join('');}
side();show(0);
</script></body></html>"""


def viewer(d: pathlib.Path, full: dict) -> str:
    data = json.dumps(list(full.values()), ensure_ascii=False, default=str).replace("</", "<\\/")
    return VIEWER.replace("__NAME__", d.name).replace("__DATA__", data)


def main():
    d = pathlib.Path(sys.argv[1])
    res, full = load(d)
    order_ids = [c["id"] for f in ("eval/cases.yaml", "eval/cases_complex.yaml") if pathlib.Path(f).exists()
                 for c in __import__("yaml").safe_load(open(f))["cases"]]
    full = {i: full[i] for i in order_ids if i in full}
    (d / "summary.md").write_text(summary(d, res, full))
    (d / "viewer.html").write_text(viewer(d, full))
    print(f"wrote {d / 'summary.md'} and {d / 'viewer.html'}")


if __name__ == "__main__":
    main()
