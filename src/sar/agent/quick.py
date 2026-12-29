"""'Answer now': a request to stop exploring and answer from what the agent has (the service's button, or mode=quick).

One flag per process (the service's worker runs one question at a time; an eval run with --quick sets it for all its
questions). The service binds a multiprocessing Event so the parent process can set it while the worker runs.
When the flag is set:
  - a running plan / analyse / explore model call stops at once (the stream is closed, so the server stops too),
    and no new such call is sent; answer calls are never stopped by it,
  - the graph skips the remaining rounds and goes to the composer,
  - the composer adds the best hits of the first search to the evidence and says it is a quick answer.
"""
from __future__ import annotations

import os
import threading

REASON = "answer now requested"
_local = threading.Event()
_ext = None                       # an Event shared with another process (the service sets it)


def bind(ev) -> None:
    global _ext
    _ext = ev


def request() -> None:
    _local.set()
    if _ext is not None:
        _ext.set()


def reset() -> None:
    _local.clear()
    if _ext is not None:
        _ext.clear()


def requested() -> bool:
    return os.environ.get("SAR_QUICK") == "1" or _local.is_set() or (_ext is not None and _ext.is_set())


def stoppable(step: str) -> bool:
    """Calls the flag may stop: everything but writing the answer."""
    return not step.startswith(("answer", "continue answer"))
