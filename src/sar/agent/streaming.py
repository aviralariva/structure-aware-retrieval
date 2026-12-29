"""Streaming model calls with live output and stops (v2).

Every call streams; its tokens are written as they come to a live log (`tail -f reports/eval/live.log`), under a
header naming the time, question, step, round, model and prompt size. Three stops end a call and close the
connection, so the server stops generating too:
  - no first token within `first_s` (scaled by prompt length by the caller),
  - no new token for `gap_s` seconds,
  - the output repeating itself in a loop (digits ignored, so 's_u1, s_u2, s_u3 ...' counts as a loop).
Structured output is assembled and then parsed as before (same json_schema response format as LangChain sends).
"""
from __future__ import annotations

import json
import os
import queue
import re
import threading
import time
from pathlib import Path

from langchain_core.messages import AIMessage


class StreamStop(RuntimeError):
    """A call stopped by a stop rule; `.text` holds what came so far, `.reason` why."""

    def __init__(self, reason: str, text: str):
        super().__init__(f"{reason} after {len(text)} chars")
        self.reason, self.text = reason, text


_LOCK = threading.Lock()


def looping(text: str, window: int = 60, times: int = 12, span: int = 4000) -> bool:
    """True when the last `window` characters (digits ignored) occur `times` times within the last `span`."""
    if len(text) < window * times:
        return False
    t = re.sub(r"\d+", "#", text[-span:])
    return t.count(t[-window:]) >= times


def _openai_args(llm) -> dict | None:
    """Connection details of a LangChain ChatOpenAI model, or None for other models (tests use scripted ones)."""
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:  # pragma: no cover
        return None
    if not isinstance(llm, ChatOpenAI):
        return None
    key = llm.openai_api_key.get_secret_value() if llm.openai_api_key else "none"
    return {"base_url": llm.openai_api_base, "api_key": key, "model": llm.model_name,
            "temperature": llm.temperature, "max_tokens": llm.max_tokens}


def call_file(step: str, rnd: int | None = None, ext: str = "md") -> Path | None:
    """The next numbered file for this question's calls: <SAR_CALLS_DIR>/<nn>_<step>_r<round>.md (or None)."""
    d = os.environ.get("SAR_CALLS_DIR")
    if not d:
        return None
    d = Path(d)
    with _LOCK:
        d.mkdir(parents=True, exist_ok=True)
        n = len(list(d.glob("*.md"))) + 1
        name = re.sub(r"[^\w.-]+", "_", step).strip("_")
        p = d / (f"{n:02d}_{name}" + ("" if rnd is None else f"_r{rnd}") + f".{ext}")
        p.touch()
    return p


def append(p: Path | None, s: str) -> None:
    if p is None:
        return
    with _LOCK, p.open("a") as f:
        f.write(s)


def log_tools(step: str, rnd: int | None, text: str) -> Path | None:
    """A tool step's full record (arguments and everything returned) as its own numbered file."""
    p = call_file(step, rnd)
    append(p, text)
    return p


class Live:
    """Where a v2 run writes its live log, and the label of the current question."""

    def __init__(self, path: str | Path | None, full: str | Path | None = None):
        self.path = Path(path) if path else None
        self.full = Path(full) if full else None          # every prompt in full, then the output (nothing cut)

    def write_full(self, s: str) -> None:
        if not self.full:
            return
        with _LOCK:
            self.full.parent.mkdir(parents=True, exist_ok=True)
            with self.full.open("a") as f:
                f.write(s)

    def write(self, s: str) -> None:
        if not self.path:
            return
        with _LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(s)


def stream_call(llm, messages, *, schema=None, step: str = "", rnd: int | None = None, prompt_tokens: int = 0,
                first_s: float = 300, gap_s: float = 60, live: Live | None = None, think_tokens: int = 0,
                extra: dict | None = None, json_mode: str = "schema", originals: str = "",
                images: list[str] | None = None):
    """Run one call on a ChatOpenAI model as a stream. With `schema` (a pydantic model) returns the parsed object,
    else an AIMessage. Raises StreamStop when a stop rule ends it. Models that are not ChatOpenAI are called as
    before (no streaming). think_tokens: room for a reasoning model's thinking, added to the output cap so the
    thinking does not eat the answer's share; extra: more request fields (e.g. reasoning_effort). json_mode:
    'schema' constrains the output to the JSON schema on the server; 'prompt' gives the schema in the prompt and
    parses the reply (for models that think first: under a server-side schema inkling-2-mini skipped its thinking and
    wrote '...' as every value)."""
    from sar.agent import quick
    quickable = quick.stoppable(step)
    if quickable and quick.requested():
        raise StreamStop(quick.REASON, "")           # answer now: send no further exploring call
    args = _openai_args(llm)
    if args is None:
        return llm.with_structured_output(schema).invoke(messages) if schema else llm.invoke(messages)
    from langchain_openai.chat_models.base import _convert_message_to_dict
    from openai import OpenAI
    from openai.lib._pydantic import to_strict_json_schema

    live = live or Live(None)
    case = os.environ.get("SAR_CASE", "-")
    live.write(f"\n\n===== {time.strftime('%H:%M:%S')} | {case} | {step}" + (f" round {rnd}" if rnd is not None else "")
               + f" | {args['model']} | prompt ~{prompt_tokens} tok | cap {args['max_tokens']}"
               + (f" + {think_tokens} thinking" if think_tokens else "") + (f" | {extra}" if extra else "") + " =====\n")
    msgs = [_convert_message_to_dict(m) for m in messages]
    if schema is not None and json_mode == "prompt":
        note = ("\n\nReply with one JSON object only, no other text, that follows this JSON schema:\n"
                + json.dumps(to_strict_json_schema(schema), separators=(",", ":")))
        if msgs and msgs[0]["role"] == "system" and isinstance(msgs[0].get("content"), str):
            msgs[0] = {**msgs[0], "content": msgs[0]["content"] + note}
        else:
            msgs.insert(0, {"role": "system", "content": note.strip()})
    body = {"model": args["model"], "messages": msgs, "stream": True,
            "stream_options": {"include_usage": True}}
    if args["temperature"] is not None:
        body["temperature"] = args["temperature"]
    if args["max_tokens"]:
        body["max_tokens"] = int(args["max_tokens"]) + int(think_tokens or 0)
    body.update(extra or {})
    if schema is not None and json_mode == "schema":
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": schema.__name__, "schema": to_strict_json_schema(schema), "strict": True}}
    from sar.agent import openrouter as orr
    body = orr.shape(body)                              # OpenRouter: reasoning {effort}, pinned provider, usage cost
    orr.check()                                         # hard spending limit of the run
    head = (f"\n\n########## {time.strftime('%H:%M:%S')} | {case} | {step}" + (f" round {rnd}" if rnd is not None else "")
            + f" | {args['model']} ##########\n")
    parts = []
    for m in msgs:
        c = m.get("content")
        if isinstance(c, list):
            c = "\n".join(x.get("text", "") if x.get("type") == "text" else f"[{x.get('type')}: image attached]" for x in c)
        parts.append(f"--- {m['role']} ---\n{c}")
    live.write_full(head + "\n".join(parts) + "\n--- output ---\n")
    cf = call_file(step, rnd)
    settings = {k: v for k, v in body.items() if k not in ("messages", "response_format", "stream", "stream_options")}
    # (the API key is never part of body or settings: it only goes to the client below)
    append(cf, f"# {step}" + (f" - round {rnd}" if rnd is not None else "") + f" - {case}\n\n"
           f"- time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n- model: {args['model']} at {args['base_url']}\n"
           f"- request settings: `{json.dumps(settings)}`\n- json mode: {json_mode if schema is not None else 'text'}\n"
           f"- thinking room: {think_tokens}\n- prompt tokens (our estimate x factor): {prompt_tokens}\n"
           + (f"- images attached: {', '.join(map(str, images))}\n" if images else "")
           + "".join(f"\n## {m['role']} message ({len(c)} characters, complete)\n\n````text\n{c}\n````\n"
                     for m, c in zip(msgs, (p.split('\n', 1)[1] for p in parts)))
           + (f"\n## response format (JSON schema sent to the server)\n\n```json\n"
              f"{json.dumps(body['response_format'], indent=1)}\n```\n" if "response_format" in body else "")
           + (f"\n## full originals of shortened items (the model saw the shortened form above)\n\n{originals}\n"
              if originals else "")
           + "\n## output (streamed)\n\n````text\n")
    client = OpenAI(base_url=args["base_url"], api_key=args["api_key"], timeout=None, max_retries=0)
    q: queue.Queue = queue.Queue()
    holder: dict = {}

    def pump():
        attempt = 0
        while True:
            try:
                s = client.chat.completions.create(**body)
                break
            except Exception as ex:  # noqa: BLE001 - 429 / 5xx / network: back off and retry, else surface it
                wait = orr.retry_after(ex, attempt) if attempt < 5 else None
                if wait is None:
                    q.put(("error", ex))
                    return
                q.put(("retry", (attempt + 1, wait, f"{type(ex).__name__}: {str(ex)[:160]}")))
                time.sleep(wait)
                attempt += 1
        try:
            holder["stream"] = s
            for ch in s:
                q.put(("chunk", ch))
            q.put(("end", None))
        except Exception as ex:  # noqa: BLE001 - surfaced to the caller below
            q.put(("error", ex))

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    text, think, finish, usage, t0 = [], [], None, None, time.time()
    t_start, served = t0, {}
    first, last, checked = None, time.time(), 0

    def stop(reason: str):
        s = holder.get("stream")
        if s is not None:
            try:
                s.close()                       # closes the connection: the server stops generating
            except Exception:  # noqa: BLE001
                pass
        live.write(f"\n----- STOPPED: {reason} -----\n")
        append(cf, f"\n````\n\n## STOPPED: {reason} after {time.time() - t0:.1f} s\n")
        live.write_full(("[thinking]\n" + "".join(think) + "\n[answer]\n" if think else "") + "".join(text)
                        + f"\n--- STOPPED: {reason} ---\n")
        raise StreamStop(reason, "".join(text))

    while True:
        wait = first_s if first is None else gap_s
        timeout = max(1.0, wait - (time.time() - (t0 if first is None else last)))
        if not quickable:
            try:
                kind, x = q.get(timeout=timeout)
            except queue.Empty:
                stop(f"no first token in {first_s:.0f} s" if first is None else f"no token for {gap_s:.0f} s")
        else:                                       # same deadline, looked at twice a second for an answer-now request
            end = time.time() + timeout
            while True:
                try:
                    kind, x = q.get(timeout=max(0.01, min(end - time.time(), 0.5)))
                    break
                except queue.Empty:
                    if quick.requested():
                        stop(quick.REASON)
                    if time.time() >= end:
                        stop(f"no first token in {first_s:.0f} s" if first is None else f"no token for {gap_s:.0f} s")
        if quickable and quick.requested():
            stop(quick.REASON)
        if kind == "retry":
            n_try, wait, why = x
            live.write(f"\n----- retry {n_try} in {wait:.0f} s: {why} -----\n")
            append(cf, f"\n[retry {n_try} in {wait:.0f} s: {why}]\n")
            t0 = time.time() + wait                         # the first-token clock restarts after the wait
            continue
        if kind == "error":
            live.write(f"\n----- ERROR: {type(x).__name__}: {str(x)[:200]} -----\n")
            append(cf, f"\n````\n\n## ERROR: {type(x).__name__}: {x}\n")
            raise x
        if kind == "end":
            break
        ch = x
        if getattr(ch, "usage", None):
            usage = ch.usage
        extra_ch = getattr(ch, "model_extra", None) or {}
        if extra_ch.get("provider"):
            served["provider"] = extra_ch["provider"]
        if getattr(ch, "model", None):
            served["model"] = ch.model
        for c in ch.choices or []:
            d = c.delta
            piece = getattr(d, "content", None) or ""
            reason_piece = getattr(d, "reasoning_content", None) or (getattr(d, "model_extra", None) or {}).get(
                "reasoning_content") or (getattr(d, "model_extra", None) or {}).get("reasoning") or ""
            if piece or reason_piece:
                if first is None:
                    first = time.time()
                    live.write(f"[first token after {first - t0:.1f} s]\n")
                last = time.time()
            if reason_piece:
                if not think:
                    append(cf, "[thinking]\n")
                think.append(reason_piece)
                live.write(reason_piece)
                append(cf, reason_piece)
            if piece:
                if think and not text:
                    live.write("\n[answer]\n")
                    append(cf, "\n[answer]\n")
                text.append(piece)
                live.write(piece)
                append(cf, piece)
            if c.finish_reason:
                finish = c.finish_reason
        n = sum(len(p) for p in text) + sum(len(p) for p in think)
        if n - checked > 200:
            checked = n
            if looping("".join(text)):
                stop("the output repeats itself")
            if looping("".join(think)):
                stop("the thinking repeats itself")
    out = "".join(text)
    dt = time.time() - t_start
    cost = (getattr(usage, "model_extra", None) or {}).get("cost") if usage is not None else None
    if orr.active():
        orr.record({"case": case, "step": step, "round": rnd, "provider": served.get("provider"),
                    "model": served.get("model"), "prompt_tokens": getattr(usage, "prompt_tokens", None),
                    "output_tokens": getattr(usage, "completion_tokens", None), "cost": cost or 0})
    live.write_full((f"[thinking]\n{''.join(think)}\n[answer]\n" if think else "") + out
                    + f"\n--- finish {finish}, {getattr(usage, 'prompt_tokens', '?')} prompt + "
                    f"{getattr(usage, 'completion_tokens', '?')} output tok, {dt:.1f} s ---\n")
    live.write(f"\n----- done: finish {finish}, {getattr(usage, 'prompt_tokens', '?')} prompt + "
               f"{getattr(usage, 'completion_tokens', '?')} output tok, first token {((first or time.time()) - t0):.1f} s, "
               f"total {dt:.1f} s -----\n")
    meta = {"finish": finish, "seconds": round(dt, 1), "first_token_s": round((first or time.time()) - t0, 1),
            "prompt_tokens": getattr(usage, "prompt_tokens", None), "output_tokens": getattr(usage, "completion_tokens", None),
            "thinking_chars": sum(len(t) for t in think), "provider": served.get("provider"),
            "served_model": served.get("model"), "cost_usd": cost}
    append(cf, f"\n````\n\n## result\n\n- finish: {finish}\n- tokens: {meta['prompt_tokens']} prompt, "
               f"{meta['output_tokens']} output (thinking included), thinking {meta['thinking_chars']} characters\n"
               f"- first token after {meta['first_token_s']} s, total {meta['seconds']} s\n"
               + (f"- served by: {served.get('provider')} ({served.get('model')}), cost {cost} USD\n"
                  if orr.active() else ""))
    if schema is None:
        return AIMessage(content=out, response_metadata=meta)
    if finish == "length":
        raise StreamStop("output cap reached", out)
    try:
        obj = schema.model_validate_json(out)
    except Exception:
        m = re.search(r"\{.*\}", out, re.S)                 # some servers wrap the JSON in text or a fence
        if not m:
            append(cf, "\n## parse failed: no JSON in the output\n")
            raise StreamStop("no JSON in the output", out)
        obj = schema.model_validate(json.loads(m.group(0)))
    append(cf, f"\n## parsed\n\n```json\n{obj.model_dump_json(indent=1)}\n```\n")
    try:
        object.__setattr__(obj, "_stream_meta", meta)
    except Exception:  # noqa: BLE001
        pass
    return obj
