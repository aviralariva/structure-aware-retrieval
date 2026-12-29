"""One question through the v2 agent, as a stream of typed events (the service's worker runs this).

Events are dicts: {"run", "seq", "t" (seconds since the run started), "type", "round"?, ...}. Types:
  started    question, level
  plan       searches (keyphrases), papers (named papers found), missing_papers
  search     queries, scopes, hits, new, top_papers
  read       items read this step: id, ref, title, section path, tokens, kind, tables inline, images of bad tables
  analysis   why, found [{asked, value}], missing, actions
  step       one line per tool step and rule in a round (reads with their results, guards, rechecks)
  call       a model call started (step, round)            - level full
  thinking   thinking text as it is generated (delta)      - level full
  output     model output as it is generated (delta)       - level full
  writing    the answer has started to be written (once per run)
  answer_partial  the whole answer written so far (every ~0.4 s while it is written; the final 'answer' replaces it)
  answer     final answer text (with [E#] citations)
  sources    cited evidence: id, ref, paper, section path, text, image (relative image path or null)
  done       seconds, rounds, evidence tokens, prompt/output tokens, cost
  error      message
The full record (every prompt and output) is written per call under <run_dir>/calls, as in the eval runs.
"""
from __future__ import annotations

import os
import re
import signal
import threading
import time
from pathlib import Path
from typing import Callable

LEVELS = ("short", "detailed", "full")


class _Timeout(Exception):
    pass


class LiveTap:
    """Replaces Live.write while a run is on: turns the streamed call log into call/thinking/output/writing events,
    and the answer as it is written into 'answer_partial' events (the whole answer so far, every `every` seconds).
    Pieces written before a call's '[answer]' marker are its thinking when the call has a thinking budget; they are
    never part of the answer. A new answer call (retry) starts the answer again; a 'continue answer' call keeps the
    cut-off answer up to its last full sentence, as the composer does, and adds the continuation."""

    _SENT = re.compile(r"[.!?\]](?=\s)|\n\n")

    def __init__(self, emit: Callable[..., None], full: bool, every: float = 0.4):
        self.emit, self.full, self.every = emit, full, every
        self.step, self.rnd, self.mode, self.buf, self.last, self.chars = "", None, "thinking", [], 0.0, 0
        self.wrote = False
        self.ans_base, self.ans_cur, self.ans_sent = "", [], ""

    def _answering(self) -> bool:
        return self.step.startswith(("answer", "continue answer"))

    def _partial(self, force: bool = False):
        text = self.ans_base + "".join(self.ans_cur)
        if text != self.ans_sent and (text.strip() or force):
            self.ans_sent = text
            self.emit("answer_partial", round=self.rnd, text=text)

    def flush(self):
        if self.buf and self.full:
            self.emit(self.mode, round=self.rnd, step=self.step, text="".join(self.buf))
        if self._answering():
            self._partial()
        self.buf = []
        self.last = time.time()

    def write(self, s: str):
        if s.startswith("\n\n===== ") and " =====" in s:
            self.flush()
            head = s.strip().strip("=").strip()
            parts = [p.strip() for p in head.split("|")]
            step = parts[2] if len(parts) > 2 else ""
            self.rnd = None
            if " round " in step:
                step, _, r = step.partition(" round ")
                self.rnd = int(r) if r.strip().isdigit() else None
            if step.startswith("continue answer"):
                t = "".join(self.ans_cur)
                m = list(self._SENT.finditer(t + " "))
                kept = t[: m[-1].end()].rstrip() if m else ""
                self.ans_base = (self.ans_base + kept + "\n\n") if kept else self.ans_base
                self.ans_cur = []
            elif step.startswith("answer"):
                self.ans_base, self.ans_cur = "", []          # a fresh (or retried) answer starts over
            # the header names a thinking budget when the call may think; text before '[answer]' is then thinking
            self.step, self.chars = step, 0
            self.mode = "thinking" if " thinking" in head else "output"
            if self.full:
                self.emit("call", round=self.rnd, step=self.step)
            return
        if s.startswith("[first token after") or s.startswith("\n----- "):
            if s.startswith("\n----- done") or s.startswith("\n----- STOPPED"):
                self.flush()
            return
        if s == "\n[answer]\n":
            self.flush()
            if self._answering() and self.mode == "output":
                self.ans_cur = []                              # what looked like answer was thinking
            self.mode = "output"
            return
        self.buf.append(s)
        if self.mode == "output" or not self.full:
            self.chars += len(s)
        if self._answering() and self.mode == "output":
            self.ans_cur.append(s)
            if not self.wrote:
                self.wrote = True                 # once per run: a continued (cut-off) answer adds no second one
                self.emit("writing", round=self.rnd, step=self.step)
        if time.time() - self.last > self.every:
            self.flush()


def _short_path(crumb: str) -> str:
    parts = [p.strip() for p in (crumb or "").split(">")]
    return " > ".join(parts[1:]) if len(parts) > 1 else (crumb or "")


def run_question(graph, corpus, question: str, emit: Callable[..., None], level: str = "detailed",
                 run_dir: Path | None = None, budget: int = 12000, window: int = 12000, timeout_s: int = 1800,
                 recursion_limit: int = 80) -> dict:
    """Run one question, emitting events as the graph moves; returns the final state (answer, ledger, ...)."""
    from sar.agent import streaming
    level = level if level in LEVELS else "detailed"
    if run_dir:
        os.environ["SAR_CALLS_DIR"] = str(Path(run_dir) / "calls")
    os.environ["SAR_CASE"] = Path(run_dir).name if run_dir else "serve"
    tap = LiveTap(emit, full=level == "full")
    real_write = streaming.Live.write
    streaming.Live.write = lambda self, s: tap.write(s)          # this process runs one question at a time
    use_alarm = timeout_s and threading.current_thread() is threading.main_thread()
    old = None
    if use_alarm:
        def _alarm(signum, frame):
            raise _Timeout(f"timeout after {timeout_s} s")
        old = signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(int(timeout_s))
    emit("started", question=question, level=level)
    final: dict = {}
    seen_led: set[str] = set()
    rnd = 0
    skipped = False
    try:
        inp = {"question": question, "budget": {"context_tokens": budget, "summary_window": window}}
        for mode, chunk in graph.stream(inp, config={"recursion_limit": recursion_limit},
                                        stream_mode=["updates", "values"]):
            if mode == "values":
                final = chunk
                continue
            for node, upd in chunk.items():
                upd = upd or {}
                if "rounds" in upd and isinstance(upd["rounds"], int):
                    rnd = upd["rounds"]
                if node == "plan_step":
                    p = upd.get("plan") or {}
                    papers = (upd.get("hints") or {}).get("papers") or []
                    emit("plan", round=0, searches=[", ".join(s.get("keyphrases") or []) for s in p.get("searches") or []],
                         papers=[{"id": d, "title": corpus.documents[d]["title"]} for d in papers if d in corpus.documents],
                         missing_papers=upd.get("missing_papers") or [], why=p.get("why", ""))
                elif node == "search":
                    tr = (upd.get("trace") or [{}])[0]
                    hits = upd.get("hits") or []
                    by: dict[str, int] = {}
                    for h in hits:
                        by[h["doc_id"]] = by.get(h["doc_id"], 0) + 1
                    top = sorted(by.items(), key=lambda kv: -kv[1])[:5]
                    emit("search", round=rnd + 1, queries=tr.get("queries") or [], scopes=tr.get("scopes") or [],
                         hits=len(hits), top_papers=[{"id": d, "title": corpus.documents[d]["title"], "hits": n}
                                                     for d, n in top if d in corpus.documents])
                elif node in ("analyse", "explore") and (any(t.get("skipped") for t in upd.get("trace") or [])
                                                        or "answer now requested" in str((upd.get("analysis") or {}).get("why", ""))):
                    if not skipped:
                        skipped = True
                        emit("step", round=rnd, text="answer now: no further rounds; answering from what was found")
                elif node == "analyse":
                    a = upd.get("analysis") or {}
                    emit("analysis", round=rnd, why=a.get("why", ""),
                         found=[{"asked": f.get("asked", ""), "value": f.get("value", "")} for f in a.get("found") or []],
                         missing=a.get("missing") or [],
                         actions=[{"tool": x.get("tool"), "ids": x.get("ids") or [],
                                   "search": ", ".join(x.get("keyphrases") or [])} for x in a.get("actions") or []],
                         images=[t.get("images") for t in upd.get("trace") or [] if t.get("images")])
                # evidence added by any node (search reads abstracts, explore reads sections)
                new = [e for e in upd.get("ledger") or [] if e.get("id") and e["id"] not in seen_led]
                if new:
                    seen_led.update(e["id"] for e in new)
                    emit("read", round=rnd if node != "search" else rnd + 1, items=[{
                        "id": e["id"], "ref": e.get("ref"), "kind": e.get("kind"), "tokens": e.get("tokens"),
                        "paper": (corpus.documents.get(e.get("doc_id")) or {}).get("title", ""),
                        "section": _short_path(e.get("breadcrumb", "")), "tables": e.get("inline_assets") or [],
                        "bad_table_images": e.get("flag_images") or []} for e in new])
                if node == "explore":
                    for t in upd.get("trace") or []:
                        for line in t.get("notes") or []:
                            emit("step", round=rnd, text=line)      # each tool step and rule (read, guard, recheck)
                        if t.get("over_budget"):
                            emit("step", round=rnd, text="left out (over budget): " + "; ".join(t["over_budget"][:5]))
        tap.flush()
        led = final.get("ledger") or []
        cited = set(final.get("citations") or [])
        answer = final.get("answer") or ""
        emit("answer", round=rnd, text=answer)
        emit("sources", items=[{
            "id": e["id"], "ref": e.get("ref"), "kind": e.get("kind"),
            "paper": (corpus.documents.get(e.get("doc_id")) or {}).get("title", ""),
            "doc_id": e.get("doc_id"), "section": _short_path(e.get("breadcrumb", "")), "text": e.get("text", ""),
            "images": ([e["image_path"]] if e.get("image_path") else []) + list(e.get("flag_images") or [])}
            for e in led if e["id"] in cited or not cited])
        return final
    except _Timeout as ex:
        emit("error", message=str(ex))
        return final
    except Exception as ex:  # noqa: BLE001 - reported to the client, the service keeps running
        emit("error", message=f"{type(ex).__name__}: {str(ex)[:500]}")
        return final
    finally:
        if use_alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
        streaming.Live.write = real_write
