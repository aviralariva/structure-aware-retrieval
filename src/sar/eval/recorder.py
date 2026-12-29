"""Full-fidelity recording of one research-graph run.

Streams the compiled graph with stream_mode=["updates", "values"] so every node's update is seen *before* the
ledger node replaces tool output with stubs, and attaches a LangChain callback that logs every LLM call
(node, wall time, input/output tokens when the server reports usage). Nothing is truncated.

Output of run_recorded():
  steps   list of {i, node, t_start, t_end, seconds, llm_calls: [...], data: {...node-specific...}}
  final   the final graph state (serialised)
  llm_calls  every LLM call in order
  error   None, or the exception text (the steps up to the failure are kept)
"""

from __future__ import annotations

import signal
import threading
import time
import traceback
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage


# ---------------------------------------------------------------- serialisation
def ser_msg(m: BaseMessage) -> dict:
    d: dict[str, Any] = {"type": m.type, "content": m.content}
    if getattr(m, "name", None):
        d["name"] = m.name
    if getattr(m, "tool_calls", None):
        d["tool_calls"] = [{"name": c["name"], "args": c.get("args", {}), "id": c.get("id")} for c in m.tool_calls]
    if getattr(m, "tool_call_id", None):
        d["tool_call_id"] = m.tool_call_id
    if getattr(m, "artifact", None) is not None:
        d["artifact"] = ser(m.artifact)
    rc = (getattr(m, "additional_kwargs", None) or {}).get("reasoning_content")
    if rc:
        d["reasoning"] = rc
    um = getattr(m, "usage_metadata", None)
    if um:
        d["usage"] = {k: um.get(k) for k in ("input_tokens", "output_tokens", "total_tokens")}
    return d


def ser(x: Any) -> Any:
    if isinstance(x, BaseMessage):
        return ser_msg(x)
    if isinstance(x, dict):
        return {str(k): ser(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [ser(v) for v in x]
    if hasattr(x, "model_dump"):
        return ser(x.model_dump())
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


# ---------------------------------------------------------------- LLM call log
class LLMCallLog(BaseCallbackHandler):
    """Logs every chat-model call: graph node, start/end, seconds, token usage, errors."""

    def __init__(self, t0: float):
        self.t0, self.calls, self._open, self._lock = t0, [], {}, threading.Lock()

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kw):
        with self._lock:
            self._open[run_id] = {"node": (metadata or {}).get("langgraph_node"), "t_start": time.time() - self.t0,
                                  "n_messages": len(messages[0]) if messages else 0}

    def on_llm_end(self, response, *, run_id, **kw):
        u: dict = {}
        try:
            m = response.generations[0][0].message
            u = dict(getattr(m, "usage_metadata", None) or {})
        except Exception:
            pass
        if not u and response.llm_output:
            tu = response.llm_output.get("token_usage") or {}
            u = {"input_tokens": tu.get("prompt_tokens"), "output_tokens": tu.get("completion_tokens")}
        with self._lock:
            o = self._open.pop(run_id, {})
            t1 = time.time() - self.t0
            self.calls.append({**o, "t_end": t1, "seconds": round(t1 - o.get("t_start", t1), 2),
                               "input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens")})

    def on_llm_error(self, error, *, run_id, **kw):
        with self._lock:
            o = self._open.pop(run_id, {})
            t1 = time.time() - self.t0
            self.calls.append({**o, "t_end": t1, "seconds": round(t1 - o.get("t_start", t1), 2),
                               "error": f"{type(error).__name__}: {error}"})


# ---------------------------------------------------------------- node-specific views
def _node_data(node: str, upd: dict, budget: int) -> dict:
    """Readable per-node record; the raw update is kept too."""
    u = upd or {}
    msgs = [ser_msg(m) for m in u.get("messages", []) if isinstance(m, BaseMessage)]
    if node == "planner":
        return {"plan": ser(u.get("plan")), "kickoff": msgs[0]["content"] if msgs else ""}
    if node == "researcher":
        ai = msgs[0] if msgs else {}
        return {"text": ai.get("content", ""), "reasoning": ai.get("reasoning", ""),
                "tool_calls": ai.get("tool_calls", []), "usage": ai.get("usage")}
    if node == "tools":
        return {"results": [{"name": m.get("name"), "tool_call_id": m.get("tool_call_id"), "content": m["content"],
                             "artifact": m.get("artifact") or [],
                             "refused": isinstance(m["content"], str) and m["content"].startswith("REFUSED")}
                            for m in msgs]}
    added = [{k: e.get(k) for k in ("id", "kind", "ref", "doc_id", "aliases", "breadcrumb", "tokens",
                                     "image_path", "cites", "quality_flags", "summary_stats", "text")}
             for e in (u.get("ledger") or []) if not e.get("_replace")]
    if node in ("scope", "verify"):
        tr = (u.get("trace") or [{}])[-1]
        return {"added": added, "message": msgs[0]["content"] if msgs else "", "scope": ser(u.get("scope")),
                "notes": tr.get("notes", []), "ledger_tokens": u.get("ledger_tokens"),
                "budget_remaining": budget - int(u.get("ledger_tokens") or 0) if u.get("ledger_tokens") else None}
    if node == "ledger":
        added = [{k: v for k, v in e.items() if k != "text"} for e in added]
        stubs = [m["content"] for m in msgs if m["type"] == "tool"]
        return {"added": added, "stubs": stubs, "ledger_tokens": u.get("ledger_tokens"),
                "budget_remaining": budget - int(u.get("ledger_tokens") or 0),
                "over_budget": [s for s in stubs if "NOT stored (C9" in s],
                "tool_calls_total": u.get("tool_calls")}
    tr = (u.get("trace") or [{}])[-1]               # search-first agent: plan_step, search, analyse, explore
    if node == "plan_step":
        return {"plan": ser(u.get("plan")), "hints": ser(u.get("hints")), "queries": u.get("queries"),
                "missing_papers": u.get("missing_papers")}
    if node == "search":
        return {"tool_calls": [{"name": "search", "args": {"queries": tr.get("queries"), **(tr.get("hints") or {})}}],
                "hits": ser(u.get("hits"))}
    if node == "analyse":
        return {"critique": {"sufficient": bool((u.get("analysis") or {}).get("done")),
                             "missing": (u.get("analysis") or {}).get("missing", []), "drop": []},
                "analysis": ser(u.get("analysis")), "next_queries": u.get("queries")}
    if node == "explore":
        return {"tool_calls": tr.get("tool_calls", []), "added": added, "notes": tr.get("notes", []),
                "over_budget": tr.get("over_budget", []), "new_leads": ser(u.get("hits")),
                "ledger_tokens": u.get("ledger_tokens"), "budget_remaining": budget - int(u.get("ledger_tokens") or 0)}
    if node == "critic":
        return {"critique": ser(u.get("critique")), "rounds": u.get("rounds"),
                "feedback": msgs[0]["content"] if msgs else "",
                "ledger_tokens_after_drop": u.get("ledger_tokens")}
    if node == "composer":
        tr = (u.get("trace") or [{}])[-1]
        return {"answer": u.get("answer"), "citations": u.get("citations"),
                "removed_unknown": tr.get("removed_unknown", []), "images": tr.get("images", 0),
                "context_tokens": tr.get("context_tokens"),
                **{k: tr[k] for k in ("retried_for_citations", "uncited") if k in tr}}
    return {}


class _Timeout(Exception):
    pass


def run_recorded(graph, question: str, context_tokens: int = 6000, summary_window: int = 12000,
                 timeout_s: int = 600, recursion_limit: int = 60) -> dict:
    t0 = time.time()
    log = LLMCallLog(t0)
    steps: list[dict] = []
    final: dict = {}
    error = None
    inp = {"question": question, "budget": {"context_tokens": context_tokens, "summary_window": summary_window}}

    def _alarm(signum, frame):
        raise _Timeout(f"timeout after {timeout_s}s")

    old = signal.signal(signal.SIGALRM, _alarm) if timeout_s else None
    if timeout_s:
        signal.alarm(timeout_s)
    t_prev = t0
    try:
        for mode, chunk in graph.stream(inp, config={"recursion_limit": recursion_limit, "callbacks": [log]},
                                        stream_mode=["updates", "values"]):
            if mode == "values":
                final = chunk
                continue
            now = time.time()
            for node, upd in chunk.items():
                upd = upd or {}
                steps.append({"i": len(steps), "node": node, "t_start": round(t_prev - t0, 2),
                              "t_end": round(now - t0, 2), "seconds": round(now - t_prev, 2),
                              "data": _node_data(node, upd, context_tokens),
                              "trace": ser(upd.get("trace", []))})
            t_prev = now
    except Exception as e:  # noqa: BLE001 - recorded, not raised
        error = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=6)}"
    finally:
        if timeout_s:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)

    # attach each LLM call to the first step of its node that ended after the call
    used = set()
    for s in steps:
        s["llm_calls"] = []
    for ci, c in enumerate(log.calls):
        for s in steps:
            if s["node"] == c.get("node") and s["t_end"] + 0.05 >= c["t_end"] and s["t_start"] - 0.05 <= c["t_start"]:
                s["llm_calls"].append(c)
                used.add(ci)
                break
    return {"question": question, "budget": context_tokens, "summary_window": summary_window,
            "seconds": round(time.time() - t0, 2), "steps": steps, "llm_calls": log.calls,
            "unattached_llm_calls": [c for i, c in enumerate(log.calls) if i not in used],
            "final": {k: ser(v) for k, v in final.items() if k != "messages"},
            "messages": ser(final.get("messages", [])), "error": error}
