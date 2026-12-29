"""HTTP service for the v2 agent, for Open WebUI (integrations/openwebui/structure_aware_rag.py) or any client.

Start (from the project folder):
    source .venv/bin/activate && uvicorn sar.serve.app:app --app-dir src --host 127.0.0.1 --port 8100

Settings (environment or .env):
    SAR_SERVE_TOKEN        bearer token every client sends (required; /health answers without it)
    SAR_SERVE_BACKEND      local (default: LLM_BASE_URL from .env, e.g. LM Studio) | openrouter
    SAR_SERVE_MODEL        model id (default thinkingmachines/inkling-2-mini)
    SAR_SERVE_MAX_USD      openrouter only: hard spending limit per question (default 0.50)
    SAR_SERVE_PROVIDER     openrouter only: provider pin (default inference-net/nvfp4)
    SAR_SERVE_RUNS         where runs are kept (default reports/serve-runs)

Endpoints:
    GET  /health                       {"ok": true}; with the token also busy/queue/backend/model
    POST /ask {"question", "level", "mode"}  NDJSON stream of events (see sar.serve.runner); level short|detailed|full;
                                       mode full (default) | quick (answer from the first search, no rounds).
                                       One question runs at a time; others wait and get 'queued' events with their
                                       position. A client that disconnects cancels its run (the worker restarts).
    POST /runs/{id}/answer-now?t=...   'Answer now': stop exploring and answer from what was found (per-run link;
                                       CORS open, the button lives in a sandboxed page)
    GET  /runs/{id}/trace?t=...        the run's complete trace as a page (per-run link, valid 24 h, no API token)
    GET  /runs/{id}/image?p=...&t=...  a figure or table image cited by that run (same per-run link)
"""
from __future__ import annotations

import asyncio
import html
import json
import multiprocessing as mp
import os
import queue as _queue
import secrets
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

ROOT = Path(__file__).resolve().parents[3]
LINK_HOURS = 24


def env_value(name: str, default: str = "") -> str:
    """From the environment, else from the project's .env (read here, never logged)."""
    if os.environ.get(name):
        return os.environ[name]
    p = ROOT / ".env"
    if p.exists():
        for line in p.read_text().splitlines():
            k, sep, v = line.partition("=")
            if sep and k.strip() == name:
                return v.strip().strip('"').strip("'")
    return default


# ------------------------------------------------------------------ worker (one question at a time)
def _worker_main(jobs, events, opts: dict, quick_ev=None):
    """Separate process: loads the corpus and graph once, then runs jobs one by one in its main thread (so the
    run's timeout alarm and the per-question environment work as in the eval runs)."""
    os.chdir(ROOT)
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    try:
        graph, corpus = _build(opts)
        events.put(("ready", None))
    except Exception as ex:  # noqa: BLE001
        events.put(("fatal", f"{type(ex).__name__}: {ex}"))
        return
    from sar.agent import quick
    quick.bind(quick_ev)
    quick.reset()
    while True:
        job = jobs.get()
        if job is None:
            return
        if job.get("mode") == "quick":
            quick.request()                          # quick mode: answer from the first search
        try:
            _run_job(graph, corpus, job, lambda ev: events.put(("event", {**ev, "_run": job["run"]})), opts)
        finally:
            quick.reset()                            # an 'answer now' press is for this question only
        events.put(("end", job["run"]))


def _build(opts: dict):
    if opts.get("fake"):
        from sar.serve.fake import fake_graph_and_corpus
        return fake_graph_and_corpus(float(opts.get("fake_delay", 0.2)))
    from sar.agent.graph import openai_llm
    from sar.agent.searchfirst_v2 import build_searchfirst_v2, load_v2
    from sar.retrieval.index import Corpus
    from sar.retrieval.ops import Summarizer
    settings = load_v2()[0]
    os.environ.setdefault("SAR_TABLE_INDEX", str(settings.get("table_index", "headers")))
    if opts["backend"] == "openrouter":
        from sar.agent import openrouter as orr
        key = orr.api_key()
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        os.environ["SAR_BACKEND"] = "openrouter"
        os.environ["SAR_OR_PROVIDER"] = opts["provider"]
        os.environ["SAR_MAX_USD"] = str(opts["max_usd"])
        llm = openai_llm(base_url=orr.BASE_URL, model=opts["model"], api_key=key)
    else:
        os.environ.pop("SAR_BACKEND", None)
        llm = openai_llm(model=opts["model"])
    corpus = Corpus.load(ROOT / "data/store/records", try_embedder=True)
    graph = build_searchfirst_v2(corpus, llm, summarizer=Summarizer(llm), settings=settings)
    return graph, corpus


def _run_job(graph, corpus, job: dict, put, opts: dict):
    from sar.serve.runner import run_question
    run_dir = Path(job["dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    os.environ["SAR_COST_FILE"] = str(run_dir / "cost.jsonl")      # the spending limit counts per question
    t0 = time.time()

    def emit(kind: str, **data):
        put({"type": kind, "t": round(time.time() - t0, 2), **data})

    final = run_question(graph, corpus, job["question"], emit, level=job["level"], run_dir=run_dir,
                         timeout_s=int(opts.get("timeout", 1800)))
    cost = prompt = output = None
    cf = run_dir / "cost.jsonl"
    if cf.exists():
        rows = [json.loads(x) for x in cf.read_text().splitlines() if x.strip()]
        cost = round(sum(r.get("cost") or 0 for r in rows), 5)
        prompt = sum(r.get("prompt_tokens") or 0 for r in rows)
        output = sum(r.get("output_tokens") or 0 for r in rows)
    emit("done", seconds=round(time.time() - t0, 1), rounds=final.get("rounds"),
         evidence_tokens=(sum(int(e.get("tokens") or 0) for e in final.get("ledger") or []) if final.get("quick")
                          else final.get("ledger_tokens")), prompt_tokens=prompt, output_tokens=output, cost_usd=cost,
         **({"quick": final["quick"]} if final.get("quick") else {}))


class ProcessWorker:
    def __init__(self, opts: dict):
        self.opts, self.proc, self.ready = opts, None, False
        self.ctx = mp.get_context("spawn")

    def start(self):
        self.jobs, self.events, self.quick = self.ctx.Queue(), self.ctx.Queue(), self.ctx.Event()
        self.proc = self.ctx.Process(target=_worker_main, args=(self.jobs, self.events, self.opts, self.quick),
                                     daemon=True)
        self.proc.start()
        self.ready = False

    def submit(self, job: dict):
        self.jobs.put(job)

    def answer_now(self):
        self.quick.set()

    def get(self, timeout: float):
        return self.events.get(timeout=timeout)

    def restart(self):
        if self.proc and self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(5)
        self.start()

    def alive(self) -> bool:
        return bool(self.proc and self.proc.is_alive())


class ThreadWorker(ProcessWorker):
    """Same interface in a thread (tests, fake graph). Cannot cancel a running question."""

    def start(self):
        self.jobs, self.events, self.quick = _queue.Queue(), _queue.Queue(), threading.Event()
        self.proc = threading.Thread(target=_worker_main, args=(self.jobs, self.events, self.opts, self.quick),
                                     daemon=True)
        self.proc.start()
        self.ready = False

    def restart(self):
        pass

    def alive(self) -> bool:
        return bool(self.proc and self.proc.is_alive())


# ------------------------------------------------------------------ app
def create_app(worker: ProcessWorker | None = None, token: str | None = None, runs_dir: Path | None = None) -> FastAPI:
    token = token if token is not None else env_value("SAR_SERVE_TOKEN")
    opts = {"backend": env_value("SAR_SERVE_BACKEND", "local"),
            "model": env_value("SAR_SERVE_MODEL", "thinkingmachines/inkling-2-mini"),
            "max_usd": float(env_value("SAR_SERVE_MAX_USD", "0.5")),
            "provider": env_value("SAR_SERVE_PROVIDER", "inferact-vllm/openrouter"),
            "timeout": int(env_value("SAR_SERVE_TIMEOUT", "1800"))}
    runs = Path(runs_dir or env_value("SAR_SERVE_RUNS", str(ROOT / "reports/serve-runs")))
    w = worker or ProcessWorker(opts)
    @asynccontextmanager
    async def lifespan(_app):
        if not w.alive():
            w.start()
        yield

    app = FastAPI(title="structure-aware retrieval agent", lifespan=lifespan)
    lock = asyncio.Lock()
    state = {"waiting": 0, "busy": False, "links": {}, "current": None, "queued": set(), "finished": set(),
             "writing": set(), "quick": set(), "quick_note": set()}

    def auth(request: Request):
        if not token:
            raise HTTPException(503, "SAR_SERVE_TOKEN is not set on the server")
        got = request.headers.get("authorization", "")
        if not secrets.compare_digest(got, f"Bearer {token}"):
            raise HTTPException(401, "missing or wrong bearer token")

    def link_ok(run: str, t: str) -> Path:
        info = state["links"].get(run)
        if not info:                                   # after a restart: the link file in the run folder
            f = runs / run / "link.json"
            info = json.loads(f.read_text()) if f.exists() else None
        if not info or not secrets.compare_digest(info["t"], t or "") or time.time() - info["at"] > LINK_HOURS * 3600:
            raise HTTPException(403, "link expired or wrong")
        return runs / run

    @app.get("/health")
    async def health(request: Request):
        out = {"ok": w.alive()}
        if token and secrets.compare_digest(request.headers.get("authorization", ""), f"Bearer {token}"):
            out.update(busy=state["busy"], queue=state["waiting"], backend=opts["backend"], model=opts["model"])
        return JSONResponse(out)

    async def _next(timeout: float):
        return await asyncio.get_running_loop().run_in_executor(None, _get, timeout)

    def _get(timeout):
        try:
            return w.get(timeout)
        except _queue.Empty:
            return None

    @app.post("/ask")
    async def ask(request: Request):
        auth(request)
        body = await request.json()
        q = str(body.get("question") or "").strip()
        if not q:
            raise HTTPException(400, "question is empty")
        level = body.get("level") if body.get("level") in ("short", "detailed", "full") else "detailed"
        mode = "quick" if body.get("mode") == "quick" else "full"
        run = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        rdir = runs / run
        rdir.mkdir(parents=True, exist_ok=True)
        link = {"t": secrets.token_urlsafe(18), "at": time.time()}
        state["links"][run] = link
        (rdir / "link.json").write_text(json.dumps(link))
        (rdir / "question.json").write_text(json.dumps({"question": q, "level": level, "mode": mode}, ensure_ascii=False))
        state["queued"].add(run)

        t_start = time.time()

        async def stream():
            seq = 0
            finished = False

            def line(ev: dict) -> bytes:
                nonlocal seq
                seq += 1
                ev = {"run": run, "seq": seq, **ev}
                with (rdir / "events.jsonl").open("a") as f:
                    f.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
                return (json.dumps(ev, ensure_ascii=False, default=str) + "\n").encode()

            state["waiting"] += 1
            try:
                pos = state["waiting"] - (0 if state["busy"] else 1)
                if lock.locked():
                    yield line({"type": "queued", "position": pos, "t": 0})
                async with lock:
                    state["waiting"] -= 1
                    state["busy"] = True
                    state["queued"].discard(run)
                    state["current"] = run
                    try:
                        if not w.alive():
                            w.restart()
                        job_mode = "quick" if (mode == "quick" or run in state["quick"]) else "full"
                        if job_mode == "quick":
                            state["quick"].add(run)
                        w.submit({"run": run, "question": q, "level": level, "dir": str(rdir), "mode": job_mode})
                        while True:
                            if await request.is_disconnected():
                                break
                            if run in state["quick_note"]:
                                state["quick_note"].discard(run)
                                yield line({"type": "quick_requested", "t": round(time.time() - t_start, 2)})
                            item = await _next(0.5)
                            if item is None:
                                if not w.alive():
                                    yield line({"type": "error", "message": "the worker stopped", "t": 0})
                                    finished = True
                                    break
                                continue
                            kind, ev = item
                            if kind == "ready":
                                continue
                            if (kind == "end" and ev != run) or (kind == "event" and ev.get("_run") != run):
                                continue                 # left over from a run whose client went away
                            if kind == "event":
                                ev = {k: v for k, v in ev.items() if k != "_run"}
                            if kind == "fatal":
                                yield line({"type": "error", "message": f"the worker could not start: {ev}", "t": 0})
                                finished = True
                                break
                            if kind == "end":
                                finished = True
                                break
                            if ev.get("type") == "started":
                                ev = {**ev, "mode": job_mode, "answer_now": f"/runs/{run}/answer-now?t={link['t']}"}
                            if ev.get("type") == "writing":
                                state["writing"].add(run)
                            if ev.get("type") == "done":
                                ev = {**ev, "trace": f"/runs/{run}/trace?t={link['t']}",
                                      "image_base": f"/runs/{run}/image?t={link['t']}&p="}
                                try:
                                    write_trace(rdir)
                                except Exception:  # noqa: BLE001 - the trace page is a convenience
                                    pass
                            yield line(ev)
                    finally:
                        state["busy"] = False
                        state["current"] = None
                        state["finished"].add(run)
                        state["writing"].discard(run)
                        if not finished:                 # client gone: stop the run, start a fresh worker
                            w.restart()
            except asyncio.CancelledError:
                raise
        return StreamingResponse(stream(), media_type="application/x-ndjson")

    CORS = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Methods": "POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type", "Cache-Control": "no-store"}

    @app.options("/runs/{run}/answer-now")
    async def answer_now_preflight(run: str):
        return JSONResponse({}, headers=CORS)

    @app.get("/runs/{run}/answer-now")
    async def answer_now_page(run: str, t: str = ""):
        """The same from a link (when the browser keeps the button's frame from reaching the service): a small page."""
        r = await answer_now(run, t)
        msg = html.escape(json.loads(r.body)["message"])
        return HTMLResponse(f"<!DOCTYPE html><meta charset='utf-8'><title>Answer now</title><body style='font:15px "
                            f"system-ui;margin:3rem;color:#333'><p>{msg}</p><p style='color:#888'>You can close this tab."
                            "</p><script>setTimeout(()=>window.close(),1500)</script>", status_code=r.status_code,
                            headers={"Cache-Control": "no-store"})

    @app.post("/runs/{run}/answer-now")
    async def answer_now(run: str, t: str = ""):
        """The 'Answer now' button (a page with origin null): only with this run's link, only while it explores."""
        def reply(code: int, status: str, msg: str):
            return JSONResponse({"status": status, "message": msg}, status_code=code, headers=CORS)
        try:
            link_ok(run, t)
        except HTTPException:
            return reply(403, "forbidden", "This link is wrong or has expired.")
        if run in state["finished"]:
            return reply(409, "finished", "This question is already answered.")
        if run in state["writing"]:
            return reply(409, "writing", "The answer is already being written.")
        if run in state["quick"]:
            return reply(200, "already", "Already answering from what was found so far.")
        if state["current"] == run:
            state["quick"].add(run)
            state["quick_note"].add(run)
            w.answer_now()
            return reply(200, "answering", "Answering now from what was found so far.")
        if run in state["queued"]:
            state["quick"].add(run)              # it will answer from its first search when its turn comes
            return reply(200, "answering", "It will answer from its first search when its turn comes.")
        return reply(404, "unknown", "No such question is running.")

    @app.get("/runs/{run}/trace")
    async def trace(run: str, t: str = ""):
        d = link_ok(run, t)
        p = d / "trace.html"
        if not p.exists():
            write_trace(d)
        return HTMLResponse(p.read_text())

    @app.get("/runs/{run}/image")
    async def image(run: str, p: str = "", t: str = ""):
        d = link_ok(run, t)
        allowed = set()
        ev = d / "events.jsonl"
        for x in (json.loads(l) for l in ev.read_text().splitlines()) if ev.exists() else []:
            if x.get("type") == "sources":
                allowed |= {f"{s['doc_id']}/{im}" for s in x.get("items", []) for im in s.get("images") or []}
        if p not in allowed:
            raise HTTPException(404, "not an image of this run")
        from sar.config import settings
        f = (ROOT / settings.asset_root / p).resolve()
        if not str(f).startswith(str((ROOT / settings.asset_root).resolve())) or not f.exists():
            raise HTTPException(404, "missing")
        return FileResponse(f)

    return app


def write_trace(d: Path) -> Path:
    """The run's trace page: the event timeline, then every model call and tool step in full (escaped)."""
    E = html.escape
    q = json.loads((d / "question.json").read_text()) if (d / "question.json").exists() else {}
    evs = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines()] if (d / "events.jsonl").exists() else []
    rows = []
    for e in evs:
        if e["type"] in ("thinking", "output", "writing"):
            continue
        body = {k: v for k, v in e.items() if k not in ("run", "seq", "t", "type", "round")}
        rows.append(f"<tr><td>{e.get('t', '')}</td><td>{E(str(e.get('round', '')))}</td><td>{E(e['type'])}</td>"
                    f"<td><pre>{E(json.dumps(body, ensure_ascii=False, indent=1)[:6000])}</pre></td></tr>")
    calls = []
    for f in sorted((d / "calls").glob("*.md")) if (d / "calls").exists() else []:
        txt = f.read_text(errors="ignore")
        calls.append(f"<details><summary>{E(f.name)} <span class=n>({len(txt):,} characters)</span></summary>"
                     f"<pre>{E(txt)}</pre></details>")
    css = ("body{font:14px/1.5 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem}"
           "pre{white-space:pre-wrap;word-break:break-word;font:12px/1.4 ui-monospace,Menlo,monospace;margin:0}"
           "table{border-collapse:collapse;width:100%}td{border:1px solid #ddd;padding:.3rem;vertical-align:top}"
           "details{margin:.3rem 0;border:1px solid #ddd;border-radius:6px;padding:.3rem .6rem}.n{color:#777}"
           "@media (prefers-color-scheme:dark){body{background:#161616;color:#e8e8e8}td,details{border-color:#333}}")
    page = (f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>Trace {E(d.name)}</title>"
            f"<style>{css}</style></head><body><h1>Trace {E(d.name)}</h1><p><b>Question:</b> {E(q.get('question', ''))}</p>"
            f"<h2>Timeline</h2><table><tr><th>s</th><th>round</th><th>event</th><th>details</th></tr>{''.join(rows)}</table>"
            f"<h2>Every model call and tool step (complete)</h2>{''.join(calls) or '<p>none recorded</p>'}</body></html>")
    out = d / "trace.html"
    out.write_text(page)
    return out


app = create_app() if os.environ.get("SAR_SERVE_NO_APP") != "1" else None
