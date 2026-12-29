"""OpenRouter backend: request shaping, pinned provider, per-call cost record and a hard spending limit.

Switched on per process by SAR_BACKEND=openrouter (scripts/run_eval_v2.py --backend openrouter sets it). The key is
read from OPENROUTER_API_KEY (environment or .env) and is never written to any log; the local LLM_* settings and the
embedder (Ollama) are not touched, so the key never goes to a local server.

Environment (set by the runner):
  SAR_BACKEND=openrouter    shape requests for OpenRouter
  SAR_OR_PROVIDER           endpoint to pin, e.g. inference-net/nvfp4 (fallbacks off)
  SAR_COST_FILE             JSONL ledger shared by all workers of a run (one line per call)
  SAR_MAX_USD               hard spending limit of the run (default 2)
"""
from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path

BASE_URL = "https://openrouter.ai/api/v1"


class SpendingLimit(RuntimeError):
    """The run has spent its limit: no further paid requests."""


def active() -> bool:
    return os.environ.get("SAR_BACKEND", "") == "openrouter"


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        from sar.config import settings
        key = getattr(settings, "openrouter_api_key", "") or ""
    return key


def shape(body: dict) -> dict:
    """OpenRouter's request form: reasoning as {effort}, usage with cost, provider pinned, no data retention."""
    cap = body.get("reasoning_max_tokens")
    if not active():
        return {k: v for k, v in body.items() if k != "reasoning_max_tokens"}   # local servers: no such field
    b = dict(body)
    b.pop("reasoning_max_tokens", None)
    eff = b.pop("reasoning_effort", None)
    if cap:                                   # a thinking budget in tokens replaces the effort level (one or the other)
        b["reasoning"] = {**(b.get("reasoning") or {}), "max_tokens": int(cap)}
    elif eff:
        b["reasoning"] = {**(b.get("reasoning") or {}), "effort": eff}
    b["usage"] = {"include": True}
    prov = {"allow_fallbacks": False, "zdr": True, "data_collection": "deny", "require_parameters": True}
    pin = os.environ.get("SAR_OR_PROVIDER", "").strip()
    if pin:
        prov["order"] = [pin]
        prov["only"] = [pin]
    b["provider"] = prov
    # fields the openai SDK does not know go in extra_body (sent as part of the same JSON body)
    b["extra_body"] = {k: b.pop(k) for k in ("reasoning", "usage", "provider") if k in b}
    return b


def _ledger() -> Path | None:
    p = os.environ.get("SAR_COST_FILE", "")
    return Path(p) if p else None


def limit() -> float:
    try:
        return float(os.environ.get("SAR_MAX_USD", "2"))
    except ValueError:
        return 2.0


def spent() -> float:
    p = _ledger()
    if not p or not p.exists():
        return 0.0
    total = 0.0
    for line in p.read_text().splitlines():
        try:
            total += float(json.loads(line).get("cost") or 0)
        except (ValueError, json.JSONDecodeError):
            continue
    return total


def check() -> None:
    """Before each paid request: refuse once the run has reached its limit."""
    if active() and spent() >= limit():
        raise SpendingLimit(f"spending limit reached: {spent():.4f} of {limit():.2f} USD")


def record(entry: dict) -> None:
    """One ledger line per call (provider, model, tokens, cost); locked, so parallel workers can share the file."""
    p = _ledger()
    if not p:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps({"time": time.strftime("%H:%M:%S"), **entry}) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def retry_after(ex, attempt: int) -> float | None:
    """Seconds to wait before retrying a failed request, or None if it should not be retried (429, 5xx, network)."""
    from openai import APIConnectionError, APIStatusError, APITimeoutError
    if isinstance(ex, (APIConnectionError, APITimeoutError)):
        code = None
    elif isinstance(ex, APIStatusError):
        code = ex.status_code
        if code != 429 and code < 500:
            return None
    else:
        return None
    wait = min(60.0, 2.0 ** (attempt + 1))
    try:
        ra = ex.response.headers.get("retry-after") if getattr(ex, "response", None) is not None else None
        if ra:
            wait = max(wait, min(120.0, float(ra)))
    except (TypeError, ValueError, AttributeError):
        pass
    return wait
