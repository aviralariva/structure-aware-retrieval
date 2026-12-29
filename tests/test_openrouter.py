"""OpenRouter backend against a fake server: request shape, cost ledger, spending limit, retries, key never logged."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from sar.agent import openrouter as orr
from sar.agent.streaming import Live, stream_call

SEEN: dict = {}
KEY = "sk-or-test-SECRET-123"


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.setdefault("bodies", []).append(body)
        SEEN["auth"] = self.headers.get("Authorization")
        if SEEN.get("fail", 0) > 0:                      # the next N requests fail with this status
            SEEN["fail"] -= 1
            self.send_response(SEEN.get("status", 429))
            self.send_header("Content-Type", "application/json")
            self.send_header("Retry-After", "0")
            self.end_headers()
            self.wfile.write(b'{"error": {"message": "busy"}}')
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        ch = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "thinkingmachines/inkling-2-mini",
              "provider": "InferenceNet",
              "choices": [{"index": 0, "delta": {"reasoning": "thinking it over. "}, "finish_reason": None}]}
        self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
        ch["choices"][0]["delta"] = {"content": '{"why": "ok", "ids": ["a/s1"]}'}
        self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
        end = {**ch, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200, "cost": 0.000108}}
        self.wfile.write(f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode())
        self.wfile.flush()


@pytest.fixture(scope="module")
def server():
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}/v1"
    s.shutdown()


@pytest.fixture
def orenv(monkeypatch, tmp_path):
    monkeypatch.setenv("SAR_BACKEND", "openrouter")
    monkeypatch.setenv("SAR_OR_PROVIDER", "inference-net/nvfp4")
    monkeypatch.setenv("SAR_COST_FILE", str(tmp_path / "cost.jsonl"))
    monkeypatch.setenv("SAR_MAX_USD", "2")
    monkeypatch.setenv("SAR_CALLS_DIR", str(tmp_path / "calls"))
    monkeypatch.setattr(orr.time, "sleep", lambda s: None, raising=False)
    SEEN.clear()
    return tmp_path


class Out(BaseModel):
    why: str
    ids: list[str]


def _llm(url):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(base_url=url, api_key=KEY, model="thinkingmachines/inkling-2-mini", max_tokens=100, temperature=0)


def test_request_shape_cost_and_thinking(server, orenv):
    live = Live(orenv / "live.log", orenv / "full.log")
    o = stream_call(_llm(server), [HumanMessage("q")], schema=Out, step="analyse", rnd=1, live=live,
                    think_tokens=50, extra={"reasoning_effort": "medium"}, json_mode="prompt")
    assert o.ids == ["a/s1"]
    b = SEEN["bodies"][-1]                              # the JSON body as the server received it
    assert "reasoning_effort" not in b and b["reasoning"] == {"effort": "medium"}
    assert b["provider"]["order"] == ["inference-net/nvfp4"] and b["provider"]["allow_fallbacks"] is False
    assert b["provider"]["zdr"] is True and b["provider"]["data_collection"] == "deny"
    assert b["usage"] == {"include": True} and b["max_tokens"] == 150
    led = [json.loads(x) for x in (orenv / "cost.jsonl").read_text().splitlines()]
    assert led[0]["provider"] == "InferenceNet" and led[0]["cost"] == 0.000108 and led[0]["prompt_tokens"] == 1000
    assert abs(orr.spent() - 0.000108) < 1e-12
    calls = "".join(p.read_text() for p in (orenv / "calls").glob("*.md"))
    assert "thinking it over" in calls and "served by: InferenceNet" in calls   # the `reasoning` field is kept
    every_log = calls + (orenv / "live.log").read_text() + (orenv / "full.log").read_text()
    assert KEY not in every_log and SEEN["auth"] == f"Bearer {KEY}"            # the key goes only to the server


def test_spending_limit_stops_before_sending(server, orenv, monkeypatch):
    monkeypatch.setenv("SAR_MAX_USD", "0.0001")
    (orenv / "cost.jsonl").write_text(json.dumps({"cost": 0.0002}) + "\n")
    with pytest.raises(orr.SpendingLimit):
        stream_call(_llm(server), [HumanMessage("q")], schema=Out, json_mode="prompt")
    assert "bodies" not in SEEN                                                 # nothing was sent


def test_retries_429_and_5xx_then_succeeds(server, orenv, monkeypatch):
    import sar.agent.streaming as st
    monkeypatch.setattr(st.time, "sleep", lambda s: None)
    SEEN["fail"], SEEN["status"] = 2, 429
    o = stream_call(_llm(server), [HumanMessage("q")], schema=Out, json_mode="prompt", live=Live(orenv / "l.log"))
    assert o.why == "ok" and len(SEEN["bodies"]) == 3 and "retry 2" in (orenv / "l.log").read_text()
    SEEN.clear(); SEEN["fail"], SEEN["status"] = 1, 503
    assert stream_call(_llm(server), [HumanMessage("q")], schema=Out, json_mode="prompt").why == "ok"


def test_client_errors_are_not_retried(server, orenv, monkeypatch):
    import sar.agent.streaming as st
    from openai import BadRequestError
    monkeypatch.setattr(st.time, "sleep", lambda s: None)
    SEEN["fail"], SEEN["status"] = 1, 400
    with pytest.raises(BadRequestError):
        stream_call(_llm(server), [HumanMessage("q")], schema=Out, json_mode="prompt")
    assert len(SEEN["bodies"]) == 1


def test_local_backend_unchanged(server, monkeypatch, tmp_path):
    monkeypatch.delenv("SAR_BACKEND", raising=False)
    monkeypatch.setenv("SAR_CALLS_DIR", str(tmp_path / "calls"))
    SEEN.clear()
    stream_call(_llm(server), [HumanMessage("q")], schema=Out, json_mode="prompt", extra={"reasoning_effort": "low"})
    b = SEEN["bodies"][-1]
    assert b["reasoning_effort"] == "low" and "provider" not in b and "usage" not in b


def test_summary_goes_through_openrouter(server, orenv):
    from sar.retrieval.ops import Summarizer
    s = Summarizer(_llm(server))
    s.extra_tokens, s.extra_body = 300, {"reasoning_effort": "low"}
    out = s("some long text about cyclones. " * 30, "cyclones", "", 100)
    b = SEEN["bodies"][-1]
    assert out and b["provider"]["order"] == ["inference-net/nvfp4"] and b["reasoning"] == {"effort": "low"}
    assert b["max_tokens"] == 100 * 1.5 + 50 + 300
