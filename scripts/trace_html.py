"""One self-contained HTML page with complete traces (inkling X16 check run and X10).

python scripts/trace_html.py  ->  reports/eval/inkling_traces_X16_X10.html
X16: from the per-call files (complete). X10: ran before per-call files; rebuilt from the saved case, live.log
(thinking and output of every streamed call) and Bionic's server log (summary calls; prompts there are truncated
by Bionic, so they are marked unavailable)."""
from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "src")
from sar.retrieval.index import Corpus  # noqa: E402

E = html.escape
corpus = Corpus.load("data/store/records")
BIONIC = Path.home() / ".lmstudio/apps/bionic/server-logs/2026-12/2026-12-23.1.log"


def block(label: str, text: str, open_: bool = False) -> str:
    return (f"<details{' open' if open_ else ''}><summary>{E(label)} <span class=n>({len(text):,} characters)</span>"
            f"</summary><pre>{E(text)}</pre></details>")


def points(case: dict, ev_cases: dict) -> str:
    rows = []
    gold = ev_cases[case["case"] if isinstance(case["case"], str) else case["case"]["id"]]["evidence"]
    for p, g in zip(case["scores"]["points"], gold):
        rows.append(f"<tr><td class={'ok' if p['found'] else 'miss'}>{'found' if p['found'] else 'missed'}</td>"
                    f"<td>{E(g.get('point', ''))}</td><td><code>{E(', '.join(g.get('chunk_ids') or []))}</code></td>"
                    f"<td>{E(g.get('quote', ''))}</td></tr>")
    return ("<table><tr><th></th><th>required point</th><th>gold passage</th><th>gold sentence</th></tr>"
            + "".join(rows) + "</table>")


def head(case: dict, title: str, note: str, ev_cases: dict) -> str:
    sc = case["scores"]
    got = sum(p["found"] for p in sc["points"])
    return (f"<h2>{E(title)}</h2><p class=q>{E(case['question'])}</p><p><b>{got}/{len(sc['points'])}</b> points · "
            f"{round(case['seconds'])} s · {case['final']['rounds']} rounds · evidence {case['final']['ledger_tokens']:,} tokens"
            f"</p><p class=note>{E(note)}</p>{points(case, ev_cases)}")


def sections(md: str) -> dict[str, str]:
    """Split a per-call file into its '## ' sections (the first chunk is the header list)."""
    parts = re.split(r"\n## ", md)
    out = {"_head": parts[0]}
    for p in parts[1:]:
        k, _, body = p.partition("\n")
        out[k.strip()] = body.strip()
    return out


def unfence(s: str) -> str:
    m = re.match(r"^`{3,4}(?:text|json)?\n(.*?)\n`{3,4}$", s.strip(), re.S)
    return m.group(1) if m else s


def summary_of_parsed(p: dict) -> str:
    out = []
    if p.get("why"):
        out.append(f"<p><b>why</b> {E(p['why'])}</p>")
    if p.get("found"):
        out.append("<p><b>found</b></p><ul>" + "".join(f"<li>{E(f.get('asked',''))}: {E(f.get('value','')) or '<i>(empty)</i>'}</li>"
                                               for f in p["found"]) + "</ul>")
    if p.get("missing"):
        out.append("<p><b>missing</b></p><ul>" + "".join(f"<li>{E(m)}</li>" for m in p["missing"]) + "</ul>")
    if p.get("actions"):
        out.append("<p><b>actions</b></p><ul>" + "".join(
            f"<li><code>{E(a['tool'])}</code> {E(', '.join(a.get('ids') or []))}"
            + (f" subject <i>{E(a['subject'])}</i> keyphrases {E(', '.join(a.get('keyphrases') or []))}" if a.get("subject") or a.get("keyphrases") else "")
            + (f" scope {E(', '.join(a['scope']))}" if a.get("scope") else "") + "</li>" for a in p["actions"]) + "</ul>")
    if p.get("searches"):
        out.append("<p><b>searches</b></p><ul>" + "".join(f"<li>{E(s.get('subject',''))}: {E(', '.join(s.get('keyphrases') or []))}</li>"
                                                  for s in p["searches"]) + "</ul>")
    return "".join(out)


def x16() -> str:
    d = Path("reports/eval/20261223-inkling-x16-check/calls/X16")
    case = json.load(open("reports/eval/20261223-inkling-x16-check/cases/X16.json"))
    out = [head(case, "X16 · inkling-2-mini · check run after the trace fixes",
                f"Complete: every model call and tool step from the per-call files in {d}.", EV)]
    for f in sorted(d.glob("*.md")):
        md = f.read_text()
        s = sections(md)
        title = md.split("\n", 1)[0].lstrip("# ").strip()
        short, blocks = [], []
        if "output (streamed)" in s:                     # a model call
            raw = unfence(s["output (streamed)"])
            think, _, ans = raw.partition("\n[answer]\n") if "[thinking]" in raw else ("", "", raw)
            think = think.replace("[thinking]\n", "", 1)
            res = s.get("result", "")
            short.append(f"<p class=meta>{E(' '.join(l.strip('- ') for l in res.splitlines() if l.strip()))}</p>")
            if think:
                short.append(f"<p><b>thinking</b> (start) <i>{E(think[:600])}{'…' if len(think) > 600 else ''}</i></p>")
            if "parsed" in s:
                try:
                    short.append(summary_of_parsed(json.loads(unfence(s["parsed"]))))
                except Exception:  # noqa: BLE001
                    pass
            elif ans:
                short.append(f"<p><b>reply</b></p><pre class=ans>{E(ans)}</pre>")
            for k, v in s.items():
                if k.endswith("message (") or k.startswith(("system message", "user message")):
                    blocks.append(block(k, unfence(v)))
            if "response format (JSON schema sent to the server)" in s:
                blocks.append(block("JSON schema", unfence(s["response format (JSON schema sent to the server)"])))
            if "full originals of shortened items (the model saw the shortened form above)" in s:
                blocks.append(block("full originals of every shortened snippet/digest in the prompt",
                                    s["full originals of shortened items (the model saw the shortened form above)"]))
            if think:
                blocks.append(block("thinking (complete)", think))
            blocks.append(block("raw reply (complete)", ans))
            blocks.append(block("call header and settings", s["_head"]))
        else:                                            # search / tools
            body = md.split("\n", 1)[1] if "\n" in md else md
            lines = [l for l in body.splitlines() if l.startswith("- ")][:14]
            short.append("<ul>" + "".join(f"<li>{E(l[2:])}</li>" for l in lines) + "</ul>")
            blocks.append(block("complete record (ranked hits with full passage text / tool results in full)", body))
        out.append(f"<section class=step><h3>{E(f.name)} · {E(title)}</h3>{''.join(short)}{''.join(blocks)}</section>")
    out.append(f"<section class=step><h3>final answer (verbatim)</h3><pre class=ans>{E(case['final']['answer'])}</pre></section>")
    return "".join(out)


def bionic_summaries(t0: str, t1: str) -> list[dict]:
    lines = BIONIC.read_text(errors="ignore").split("\n")
    out = []
    for i, l in enumerate(lines):
        m = re.match(r"\[(2026-12-23 [\d:]+)\]\[INFO\]\[thinkingmachines/inkling-2-mini\] Generated prediction: \{", l)
        if not m or not (t0 <= m[1] <= t1):
            continue
        j, body = i + 1, ["{"]
        while j < len(lines) and not lines[j].startswith("[2026"):
            body.append(lines[j]); j += 1
        try:
            b = json.loads("\n".join(body))
        except Exception:  # noqa: BLE001
            continue
        msg = b["choices"][0]["message"]
        out.append({"time": m[1], "usage": b.get("usage"), "content": msg.get("content") or "",
                    "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or ""})
    return out


def x10() -> str:
    case = json.load(open("reports/eval/20261223-inkling-smoke/cases/X10.json"))
    live = Path("reports/eval/live.log").read_text()
    i = live.index("===== 10:51:06 | X10 | plan")
    j = live.index("| X16 | plan | qwen3-vl", i)
    j = live.rindex("\n=====", i, j)
    calls = re.split(r"\n(?====== )", live[i:j].strip())
    out = [head(case, "X10 · inkling-2-mini · earlier run (before the last three fixes)",
                "Rebuilt: this run came before the per-call files. Prompts are UNAVAILABLE (not saved by us; Bionic's "
                "log truncates them). Complete here: each call's thinking and reply as streamed (live.log), every tool "
                "step and why (run log), each search's ranked hits with full passage text, all evidence read in full, "
                "and the 9 summary calls from Bionic's log - which all came back EMPTY (the bug fixed now).", EV)]
    nb = {e.get("round"): e for e in case["final"]["notebook"]}
    searches = [s for s in case["steps"] if s["node"] == "search"]
    si = 0
    for c in calls:
        hdr = c.split("\n", 1)[0]
        body = c.split("\n", 1)[1] if "\n" in c else ""
        m = re.search(r"\| X10 \| (.+?) \|", hdr)
        step = m.group(1) if m else hdr
        rnd = re.search(r"round (\d+)", step)
        think, _, ans = body.partition("\n[answer]\n")
        ans = re.sub(r"\n----- done:.*", "", ans, flags=re.S)
        done = re.search(r"----- done: (.*) -----", body)
        short = [f"<p class=meta>{E(done.group(1) if done else '')}</p>",
                 f"<p><b>thinking</b> (start) <i>{E(think.split(']', 1)[-1].strip()[:600])}…</i></p>"]
        try:
            short.append(summary_of_parsed(json.loads(re.search(r"\{.*\}", ans, re.S).group(0))))
        except Exception:  # noqa: BLE001
            short.append(f"<pre class=ans>{E(ans[:3000])}</pre>")
        blocks = [block("system and user prompt", "UNAVAILABLE for this run: not saved by us, and Bionic's server log "
                        "truncates long prompts ('<Truncated in logs>')."),
                  block("thinking (complete, from live.log)", think.split("]", 1)[-1].strip()),
                  block("raw reply (complete, from live.log)", ans.strip())]
        r = int(rnd.group(1)) if rnd else None
        e = nb.get(r) or {}
        calls_r = e.get("calls") or []
        if r and any(x.startswith("search") for x in calls_r) and si < len(searches):
            hs = searches[si]["data"]["hits"]
            si += 1
            full = "\n\n".join(f"{h['id']} = {h['ref']} (score {h.get('score')}, {h.get('tokens')} tok)\n"
                               f"{h.get('breadcrumb')}\nsnippet: {h.get('snippet')}\nfull text:\n"
                               + (corpus.chunk_by_id[h['ref']]['text'] if h['ref'] in corpus.chunk_by_id else '')
                               for h in hs)
            out.append(f"<section class=step tool><h3>search (round {r}) · {len(hs)} hits shown</h3>"
                       + "".join(f"<p><code>{E(x)}</code></p>" for x in calls_r if x.startswith("search"))
                       + block("ranked hits with full passage text (snippets as at that time)", full) + "</section>")
        out.append(f"<section class=step><h3>{E(step)}</h3>{''.join(short)}{''.join(blocks)}</section>")
        tools = [x for x in calls_r if not x.startswith(("search", "plan"))]
        if r and tools:
            out.append(f"<section class=step tool><h3>tools (round {r})</h3><ul>"
                       + "".join(f"<li>{E(x)}</li>" for x in tools) + "</ul></section>")
    summ = bionic_summaries("2026-12-23 10:51:00", "2026-12-23 11:09:00")
    summ = [s for s in summ if (s["usage"] or {}).get("completion_tokens_details", {}).get("reasoning_tokens", 0)
            and not s["content"].strip()]
    out.append("<section class=step><h3>summary calls (from Bionic's log): all empty</h3><p>Each summary call had a "
               "500-token cap; inkling spent it thinking and returned no text. Evidence E1 and E10 are therefore empty.</p>"
               + "".join(block(f"{s['time']} · {json.dumps(s['usage'])}", "REPLY: (empty)\n\nTHINKING:\n" + s["reasoning"])
                         for s in summ) + "</section>")
    out.append("<section class=step><h3>evidence read (complete)</h3>" + "".join(
        block(f"{e['id']} = {e['ref']} · {e['kind']} · {e['tokens']} tok" + (" · EMPTY" if not e["text"] else ""), e["text"] or "(empty)")
        for e in case["final"]["ledger"]) + "</section>")
    out.append(f"<section class=step><h3>final answer (verbatim)</h3><pre class=ans>{E(case['final']['answer'])}</pre></section>")
    return "".join(out)


import yaml  # noqa: E402

EV = {c["id"]: c for c in yaml.safe_load(open("eval/cases_complex.yaml"))["cases"]}
CSS = """:root{color-scheme:light dark;--bg:#fff;--fg:#1b1b1b;--mut:#666;--card:#f5f5f2;--line:#ddd;--ok:#1d7a3a;--miss:#b3261e}
@media (prefers-color-scheme:dark){:root{--bg:#161616;--fg:#e8e8e8;--mut:#9a9a9a;--card:#202020;--line:#333;--ok:#5fc27a;--miss:#ff8a80}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem}
h1{font-size:1.5rem}h2{margin-top:3rem;border-top:2px solid var(--line);padding-top:1rem}.q{font-size:1.05rem}
.note,.meta,.n{color:var(--mut)}.step{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:.6rem 1rem;margin:.8rem 0}
.step[tool]{border-left:4px solid var(--mut)}h3{margin:.2rem 0 .4rem;font-size:1rem}pre{white-space:pre-wrap;word-break:break-word;
font:12.5px/1.45 ui-monospace,Menlo,monospace;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:.6rem;max-height:none}
details{margin:.3rem 0}summary{cursor:pointer}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border:1px solid var(--line);
padding:.3rem .4rem;vertical-align:top;text-align:left}.ok{color:var(--ok);font-weight:600}.miss{color:var(--miss);font-weight:600}
.ans{font-family:system-ui,sans-serif;font-size:14px}code{font-size:12.5px}"""
page = (f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width'>"
        f"<title>inkling-2-mini traces: X16 and X10</title><style>{CSS}</style></head><body>"
        f"<h1>inkling-2-mini · complete traces · X16 and X10</h1><p class=note>Short view first in each step; the blocks "
        f"open to the complete text. Nothing is cut except where marked unavailable.</p>{x16()}{x10()}</body></html>")
out = Path("reports/eval/inkling_traces_X16_X10.html")
out.write_text(page)
print(out, f"{out.stat().st_size:,} bytes")
