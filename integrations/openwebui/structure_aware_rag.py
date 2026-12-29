"""
title: Structure-aware RAG
author: structure-aware-retrieval
version: 0.3.0
description: Answers questions from the research-paper library with the structure-aware agent (v2). Shows each round of the
  agent live (searches, what it found, what it read), cites sources, and shows figures and table images it used.
"""
# Open WebUI Pipe function. Paste this file into Admin Panel > Functions > + (New Function), save, and enable it.
# It calls the agent service (src/sar/serve/app.py) over HTTP; nothing heavy runs inside Open WebUI.
# Admin settings (Valves): service URL, token, public URL for links. Per-user setting (Controls > Valves): trace level.

from __future__ import annotations

import asyncio
import html
import json
import re
import time
from typing import Any, AsyncGenerator, Awaitable, Callable, Optional

import httpx
from pydantic import BaseModel, Field

Emitter = Optional[Callable[[dict], Awaitable[None]]]


class Pipe:
    class Valves(BaseModel):
        SERVICE_URL: str = Field(default="http://host.docker.internal:8100",
                                 description="The agent service as Open WebUI's server reaches it")
        PUBLIC_URL: str = Field(default="http://localhost:8100",
                                description="The agent service as your browser reaches it (trace page and figure links)")
        TOKEN: str = Field(default="", description="SAR_SERVE_TOKEN from the project's .env",
                           json_schema_extra={"input": {"type": "password"}})
        TIMEOUT_S: int = Field(default=1800, description="Longest a question may take, in seconds")
        SHOW_FIGURES: bool = Field(default=True, description="Show the figures and table images the answer used")
        MAX_FIGURES: int = Field(default=4, description="At most this many images under an answer")
        SHOW_ANSWER_NOW: bool = Field(default=True, description="Show the 'Answer now' button while the agent explores")

    class UserValves(BaseModel):
        trace: str = Field(default="detailed", description="short: status lines only; detailed: one block per round, "
                           "live; full: also the model's thinking and output as it is written",
                           json_schema_extra={"enum": ["short", "detailed", "full"]})
        mode: str = Field(default="full", description="full: the agent explores in rounds; quick: answer at once from "
                          "the first search (fast, less thorough)", json_schema_extra={"enum": ["full", "quick"]})
        answer_now_button: bool = Field(default=True, description="Show the 'Answer now' button while it explores")

    def __init__(self):
        self.name = "Structure-aware RAG"
        self.valves = self.Valves()

    # ------------------------------------------------------------------ entry point
    async def pipe(self, body: dict, __user__: Optional[dict] = None, __event_emitter__: Emitter = None,
                   __task__: Optional[Any] = None) -> AsyncGenerator[str, None]:
        question = _last_user_text(body.get("messages") or [])
        if __task__ is not None:                       # title, tags, follow-ups: never run the agent for these
            yield _task_fallback(str(getattr(__task__, "value", __task__)), question)
            return
        if not question:
            yield "Please ask a question."
            return
        level = "detailed"
        uv = (__user__ or {}).get("valves")
        if uv is not None:
            level = getattr(uv, "trace", None) or (uv.get("trace") if isinstance(uv, dict) else None) or "detailed"
        level = level if level in ("short", "detailed", "full") else "detailed"
        mode = _uv(uv, "mode", "full")
        mode = mode if mode in ("full", "quick") else "full"
        view = _View(level, emit=__event_emitter__)
        view.button_on = bool(self.valves.SHOW_ANSWER_NOW) and bool(_uv(uv, "answer_now_button", True)) and mode == "full"
        view._valves = self.valves
        await view.status("Starting", done=False)
        try:
            async for ev in self._events(question, level, mode):
                await view.event(ev, self.valves)
        except asyncio.CancelledError:                 # Stop pressed or chat closed: end the status, then stop
            await view.clear_button()
            await view.status("Stopped", done=True)
            raise
        except httpx.HTTPStatusError as ex:
            await view.fail(f"The agent service answered {ex.response.status_code}: {_short(ex.response.text, 200)}")
        except (httpx.ConnectError, httpx.ConnectTimeout):
            await view.fail(f"Cannot reach the agent service at {self.valves.SERVICE_URL}. Is it running?")
        except httpx.ReadTimeout:
            await view.fail("The agent service stopped sending updates.")
        except Exception as ex:  # noqa: BLE001 - always end with a message and a finished status
            await view.fail(f"{type(ex).__name__}: {_short(str(ex), 300)}")
        await view.clear_button()                      # no old button stays in the chat
        if view.answer is not None and self.valves.SHOW_FIGURES:
            view.add_figures(self.valves)
        await view.emit_sources(self.valves)
        yield view.final()
        await view.status(view.closing(), done=True)

    async def _events(self, question: str, level: str, mode: str = "full"):
        url = self.valves.SERVICE_URL.rstrip("/") + "/ask"
        headers = {"Authorization": f"Bearer {self.valves.TOKEN}"}
        timeout = httpx.Timeout(connect=10, read=float(self.valves.TIMEOUT_S), write=30, pool=10)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", url, json={"question": question, "level": level, "mode": mode},
                                     headers=headers) as r:
                if r.status_code >= 400:
                    await r.aread()
                    r.raise_for_status()
                async for line in r.aiter_lines():
                    if line.strip():
                        yield json.loads(line)
        # leaving the 'async with' (also when Open WebUI cancels this task) closes the connection,
        # and the service stops the run


# ---------------------------------------------------------------------- what the chat shows
class _View:
    """Builds the message: one collapsible block per round (live), then the answer, sources and figures."""

    def __init__(self, level: str, emit: Emitter):
        self.level, self.emit = level, emit
        self.rounds: dict[int, dict] = {}
        self.calls: list[dict] = []
        self.answer: Optional[str] = None
        self.sources: list[dict] = []
        self.done: dict = {}
        self.error = ""
        self.run = ""
        self.trace_path = ""
        self.image_base = ""
        self.figures: list[tuple[str, str]] = []
        self.last_push = 0.0
        self.t = 0.0
        self.queued = None
        self.later = None
        self.writing = False
        self.partial = ""
        self.button_on = False
        self.button_shown = False
        self.quick_asked = False
        self.mode = "full"
        self.finished = False

    # -- events
    async def event(self, ev: dict, valves) -> None:
        kind, rnd = ev.get("type"), ev.get("round")
        self.run = ev.get("run") or self.run
        self.t = ev.get("t") or self.t
        if kind == "queued":
            await self.status(f"Waiting: {ev.get('position', 1)} question(s) ahead")
        elif kind == "started":
            self.mode = ev.get("mode", "full")
            await self.status("Planning the searches" if self.mode != "quick" else "Quick answer: searching")
            if self.button_on and ev.get("answer_now") and self.mode != "quick":
                await self.show_button(self._public(ev["answer_now"]))
        elif kind == "quick_requested":
            self.quick_asked = True
            await self.status("Quick answer requested: answering from what was found so far")
        elif kind == "plan":
            papers = ", ".join(_short(p["title"], 40) for p in ev.get("papers") or [])
            self._line(0, "Plan", "searches: " + "; ".join(ev.get("searches") or []) + (f" · papers named: {papers}" if papers else ""))
            if ev.get("why"):
                self._line(0, "Plan", "why: " + ev["why"])
            await self.status("Planned: " + _short("; ".join(ev.get("searches") or []), 90))
        elif kind == "search":
            tops = ", ".join(f"{_short(p['title'], 30)} ({p['hits']})" for p in ev.get("top_papers") or [])
            q = " | ".join(ev.get("queries") or [])
            self._line(rnd, "search", f"search \"{q}\" → {ev.get('hits', 0)} hits; top papers: {tops}")
            await self.status(f"Round {rnd}: searching \"{_short(q, 70)}\" → {ev.get('hits', 0)} hits")
        elif kind == "read":
            for it in ev.get("items") or []:
                extra = ""
                if it.get("tables"):
                    extra += f" · tables: {', '.join(it['tables'])}"
                if it.get("bad_table_images"):
                    extra += f" · {len(it['bad_table_images'])} badly parsed table(s), image sent to the model"
                self._line(rnd, "read", f"read {it['id']}: {_short(it.get('paper', ''), 50)} › {_short(it.get('section', ''), 70)} "
                                        f"({it.get('tokens')} tok){extra}")
            names = ", ".join(_short(it.get("section", ""), 40) for it in (ev.get("items") or [])[:3])
            await self.status(f"Round {rnd}: reading {names}")
        elif kind == "analysis":
            r = self._round(rnd)
            r["why"] = ev.get("why", "")
            for f in ev.get("found") or []:
                self._line(rnd, "found", f"found: {f.get('asked', '')} = {f.get('value', '')}")
            if ev.get("missing"):
                self._line(rnd, "missing", "still missing: " + "; ".join(ev["missing"]))
            acts = [f"{a['tool']} {' '.join(a.get('ids') or [])} {a.get('search') or ''}".strip() for a in ev.get("actions") or []]
            if acts:
                self._line(rnd, "next", "next: " + "; ".join(acts))
            await self.status(f"Round {rnd}: {_short(ev.get('why', ''), 110)}")
        elif kind == "step":
            self._line(rnd, "step", ev.get("text", ""))
        elif kind == "call":
            self.calls.append({"step": ev.get("step", ""), "round": rnd, "thinking": "", "output": ""})
        elif kind in ("thinking", "output"):
            if not self.calls:
                self.calls.append({"step": ev.get("step", ""), "round": rnd, "thinking": "", "output": ""})
            self.calls[-1][kind] += ev.get("text", "")
        elif kind == "writing":
            if not self.writing:                # one status line, not one per progress event
                self.writing = True
                await self.clear_button()
                await self.status("Writing the answer")
            return
        elif kind == "answer_partial":
            self.partial = ev.get("text", "")           # the answer so far, streamed below the round blocks
        elif kind == "answer":
            self.answer = ev.get("text", "")
        elif kind == "sources":
            self.sources = ev.get("items") or []
        elif kind == "done":
            self.done = ev
            self.trace_path = ev.get("trace", "")
            self.image_base = ev.get("image_base", "")
        elif kind == "error":
            self.error = ev.get("message", "error")
            await self.clear_button()
            await self.status("Error: " + _short(self.error, 120), done=True)
        await self.push()

    def _round(self, rnd) -> dict:
        rnd = int(rnd or 0)
        return self.rounds.setdefault(rnd, {"lines": [], "why": ""})

    def _line(self, rnd, kind: str, text: str):
        self._round(rnd)["lines"].append(text)

    # -- output
    async def status(self, text: str, done: bool = False):
        if self.quick_asked and not done and not text.startswith("Quick answer"):
            text = "Quick answer requested · " + text        # the press stays visible until the answer is written
        if self.emit:
            await self.emit({"type": "status", "data": {"description": text, "done": done, "hidden": False}})

    async def push(self, force: bool = False):
        """Live view: the whole message so far (closed blocks render while it streams), at most ~3 times a second."""
        if not self.emit or (self.level == "short" and not self.partial):
            return
        now = time.time()
        if not force and now - self.last_push < 0.3:
            if self.later is None or self.later.done():      # send the skipped update a moment later
                self.later = asyncio.ensure_future(self._push_later(0.3 - (now - self.last_push)))
            return
        self.last_push = now
        await self.emit({"type": "replace", "data": {"content": self.render(live=True)}})

    async def _push_later(self, wait: float):
        await asyncio.sleep(max(0.05, wait))
        if not self.finished:
            await self.push(force=True)

    def render(self, live: bool) -> str:
        parts = []
        if self.level != "short":
            for rnd in sorted(self.rounds):
                r = self.rounds[rnd]
                title = "Plan" if rnd == 0 else f"Round {rnd}"
                if r.get("why"):
                    title += " · " + _short(r["why"], 90)
                body = "\n".join(f"- {_md(x)}" for x in r["lines"]) or "- …"
                parts.append(_details(title, body))
            if self.level == "full":
                for i, c in enumerate(self.calls, 1):
                    label = f"Model call {i}: {c['step']}" + (f" (round {c['round']})" if c.get("round") else "")
                    body = ""
                    if c["thinking"]:
                        body += "Thinking:\n\n" + _fence(_tail(c["thinking"], 6000)) + "\n\n"
                    if c["output"]:
                        body += "Output:\n\n" + _fence(_tail(c["output"], 6000))
                    parts.append(_details(label, body or "…"))
        if self.answer is not None:
            parts.append(self._answer_md())
        elif live and self.partial:
            parts.append(self.partial)
        elif live and self.level != "short":
            parts.append("*Working…*")
        if self.error:
            parts.append(f"**The agent stopped with an error:** {_md(self.error)}")
        return "\n\n".join(parts)

    def _answer_md(self) -> str:
        order = {s["id"]: i for i, s in enumerate(self.sources, 1)}
        text = re.sub(r"\[(E\d+)\]", lambda m: f"[{order[m.group(1)]}]" if m.group(1) in order else m.group(0),
                      self.answer or "")
        text = re.sub(r"\[(E\d+(?:\s*,\s*E\d+)+)\]",
                      lambda m: "".join(f"[{order[x.strip()]}]" for x in m.group(1).split(",") if x.strip() in order),
                      text)
        out = text
        if self.figures:
            out += "\n\n" + "\n\n".join(f"![{_md(cap)}]({url})" for cap, url in self.figures)
        foot = []
        if self.done:
            d = self.done
            if d.get("quick"):
                foot.append("quick answer (from the search, without further rounds)")
            foot.append(f"{d.get('seconds', '?')} s · {d.get('rounds', '?')} rounds · {d.get('evidence_tokens') or 0} evidence tokens"
                        + (f" · ${d['cost_usd']:.4f}" if d.get("cost_usd") else ""))
        if self.trace_path:
            foot.append(f"[full trace]({self._public(self.trace_path)})")
        if foot:
            out += "\n\n---\n" + " · ".join(foot)
        return out

    def add_figures(self, valves):
        self._valves = valves
        seen = set()
        for s in self.sources:
            for im in s.get("images") or []:
                key = f"{s.get('doc_id')}/{im}"
                if key in seen or len(self.figures) >= valves.MAX_FIGURES or not self.image_base:
                    continue
                seen.add(key)
                cap = f"{s.get('ref', '')} — {_short(s.get('paper', ''), 50)}"
                self.figures.append((cap, self._public(self.image_base + _q(key))))

    def _public(self, path: str) -> str:
        base = getattr(self, "_valves", None)
        base = base.PUBLIC_URL.rstrip("/") if base else "http://localhost:8100"
        return base + path

    async def emit_sources(self, valves):
        self._valves = valves
        if not self.emit:
            return
        for i, s in enumerate(self.sources, 1):
            name = f"{_short(s.get('paper', ''), 70)} › {_short(s.get('section', ''), 60)}"
            await self.emit({"type": "source", "data": {
                "source": {"id": s.get("ref") or s.get("id"), "name": name},
                "document": [s.get("text") or ""],
                "metadata": [{"source": name, "name": name, "ref": s.get("ref"), "evidence": s.get("id")}]}})

    async def show_button(self, url: str):
        if not self.emit:
            return
        self.button_shown = True
        await self.emit({"type": "embeds", "data": {"embeds": [_button_html(url)], "replace": True}})

    async def clear_button(self):
        if self.emit and self.button_shown:
            self.button_shown = False
            await self.emit({"type": "embeds", "data": {"embeds": [], "replace": True}})

    async def fail(self, msg: str):
        self.error = msg
        await self.clear_button()
        await self.status("Error: " + _short(msg, 120), done=True)

    def final(self) -> str:
        self.finished = True
        if self.later is not None and not self.later.done():
            self.later.cancel()
        return self.render(live=False)

    def closing(self) -> str:
        if self.error:
            return "Stopped with an error"
        d = self.done
        q = d.get("quick")
        if q:
            n = q.get("searches") or 1
            return f"Quick answer in {d.get('seconds', '?')} s, {n} search{'es' if n != 1 else ''}, {len(self.sources)} sources"
        return f"Done in {d.get('seconds', '?')} s, {d.get('rounds', '?')} rounds, {len(self.sources)} sources"


# ---------------------------------------------------------------------- helpers
def _uv(uv, name: str, default):
    if uv is None:
        return default
    v = getattr(uv, name, None)
    if v is None and isinstance(uv, dict):
        v = uv.get(name)
    return default if v is None else v


def _button_html(url: str) -> str:
    """The 'Answer now' button: a small page Open WebUI shows in a sandboxed frame above the message. It POSTs to
    this run's answer-now link (a per-run link; the service token never goes into the page)."""
    u = json.dumps(url).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return ("""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
html,body{margin:0;padding:0;background:transparent;font:13px/1.4 system-ui,-apple-system,sans-serif;color:#333}
.row{display:flex;align-items:center;gap:.6rem;padding:2px 0}
button{font:inherit;padding:.3rem .8rem;border-radius:999px;border:1px solid #ccc;background:#f6f6f6;color:#222;cursor:pointer}
button:hover{background:#ececec}button:disabled{opacity:.6;cursor:default}
#m{color:#777}
@media (prefers-color-scheme:dark){body{color:#ddd}button{background:#2a2a2a;border-color:#444;color:#eee}
button:hover{background:#333}#m{color:#999}}
</style></head><body><div class="row"><button id="b" title="Stop exploring and answer from what was found so far">"""
            """&#9193; Answer now</button><span id="m"></span></div><script>
const U=""" + u + """;const b=document.getElementById('b'),m=document.getElementById('m');
function h(){try{const r=document.querySelector('.row').getBoundingClientRect();parent.postMessage({type:'iframe:height',height:Math.ceil(r.bottom)+4},'*')}catch(e){}}
b.addEventListener('click',async()=>{b.disabled=true;b.textContent='Answering now\u2026';
try{const r=await fetch(U,{method:'POST'});const j=await r.json();m.textContent=j.message||'';
if(r.status>=400&&j.status!=='writing'&&j.status!=='finished'){b.disabled=false;b.textContent='\u23e9 Answer now'}}
catch(e){window.open(U,'_blank');m.textContent='Sent from a new tab.'}h()});
window.addEventListener('load',h);h();[150,500,1500,4000].forEach(t=>setTimeout(h,t));
</script></body></html>""")


def _last_user_text(messages: list) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            return (c or "").strip()
    return ""


def _task_fallback(task: str, prompt: str) -> str:
    # Open WebUI sends the task as one prompt that quotes the chat ("USER: ..."); take the user's words from it
    m = re.findall(r"^USER:\s*(.+)$", prompt or "", flags=re.M)
    question = m[-1] if m else ""
    if "title" in task:
        return json.dumps({"title": _short(question, 60) or "Research question"})
    if "tags" in task:
        return json.dumps({"tags": ["research"]})
    if "follow" in task:
        return json.dumps({"follow_ups": []})
    if "query" in task:
        return json.dumps({"queries": []})
    return ""


def _short(s: str, n: int) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _tail(s: str, n: int) -> str:
    return s if len(s) <= n else "… " + s[-n:]


def _md(s: str) -> str:
    """Paper text and model output shown as plain text: no HTML, no markdown links, emphasis or tables."""
    s = html.escape(" ".join(str(s or "").split()), quote=False)
    s = s.replace("[", "&#91;").replace("]", "&#93;").replace("$", "&#36;")   # a backslash before [ or $ starts math
    return re.sub(r"([\\`*_#|!<>~])", r"\\\1", s)


def _fence(s: str) -> str:
    n = max([3] + [len(m) + 1 for m in re.findall(r"`{3,}", s)])
    s = s.replace("</details>", "&lt;/details&gt;").replace("<details", "&lt;details")
    return "`" * n + "text\n" + s + "\n" + "`" * n


def _details(title: str, body: str) -> str:
    # the summary line is shown as plain text (entities are not decoded): drop markup characters instead
    title = " ".join(title.split()).replace("<", "‹").replace(">", "›").replace("&", "+")
    return f'<details>\n<summary>{title}</summary>\n\n{body}\n\n</details>'


def _q(s: str) -> str:
    from urllib.parse import quote
    return quote(s, safe="")
