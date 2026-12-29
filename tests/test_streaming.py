"""Streaming calls against a tiny fake OpenAI-compatible server: parse, live log, and the three stops."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from sar.agent.streaming import Live, StreamStop, looping, stream_call

PLAN = {}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        PLAN["body"] = body
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            time.sleep(PLAN.get("delay", 0))
            for i, piece in enumerate(PLAN["pieces"]):
                if i and PLAN.get("gap"):
                    time.sleep(PLAN["gap"])
                ch = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
                      "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode())
                self.wfile.flush()
            end = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
            self.wfile.write(f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode())
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            PLAN["closed"] = True


@pytest.fixture(scope="module")
def server():
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}/v1"
    s.shutdown()


class Out(BaseModel):
    why: str
    ids: list[str]


def _llm(url, cap=100):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(base_url=url, api_key="none", model="m", max_tokens=cap, temperature=0)


def test_parse_and_live_log(server, tmp_path):
    PLAN.clear(); PLAN["pieces"] = ['{"why": "ok", ', '"ids": ["a/s1"]}']
    live = Live(tmp_path / "live.log", tmp_path / "full.log")
    o = stream_call(_llm(server), [HumanMessage("q")], schema=Out, step="analyse", rnd=2, prompt_tokens=10, live=live,
                    think_tokens=50, extra={"reasoning_effort": "low"})
    assert o.ids == ["a/s1"]
    assert PLAN["body"]["stream"] and PLAN["body"]["max_tokens"] == 150 and PLAN["body"]["reasoning_effort"] == "low"
    assert PLAN["body"]["response_format"]["type"] == "json_schema"
    log = (tmp_path / "live.log").read_text()
    full = (tmp_path / "full.log").read_text()
    assert "--- user ---\nq" in full and '"ids": ["a/s1"]' in full and "finish stop" in full
    assert "analyse round 2 | m" in log and '"ids": ["a/s1"]' in log and "done: finish stop" in log


def test_stops_a_loop(server):
    PLAN.clear(); PLAN["pieces"] = ['{"why": "x", "ids": ['] + [f'"2202.11214/s_u{i}", ' for i in range(400)]
    with pytest.raises(StreamStop) as e:
        stream_call(_llm(server), [HumanMessage("q")], schema=Out)
    assert "repeats" in e.value.reason


def test_first_token_and_gap_timeouts(server):
    PLAN.clear(); PLAN["pieces"] = ['{"why": "x", "ids": []}']; PLAN["delay"] = 3
    with pytest.raises(StreamStop) as e:
        stream_call(_llm(server), [HumanMessage("q")], schema=Out, first_s=1)
    assert "no first token" in e.value.reason
    PLAN.clear(); PLAN["pieces"] = ['{"why": ', '"x", "ids": []}']; PLAN["gap"] = 3
    with pytest.raises(StreamStop) as e:
        stream_call(_llm(server), [HumanMessage("q")], schema=Out, gap_s=1)
    assert "no token for" in e.value.reason


def test_looping_detector():
    assert looping(", ".join(f'"p/s_u{i}"' for i in range(300)))
    assert not looping("FourCastNet forecasts cyclones at 0.25 degrees; GraphCast at 0.25 too. " * 4)


def test_prompt_json_mode(server):
    PLAN.clear(); PLAN["pieces"] = ['```json\n{"why": "ok", "ids": []}\n```']
    o = stream_call(_llm(server), [HumanMessage("q")], schema=Out, json_mode="prompt")
    assert o.why == "ok" and "response_format" not in PLAN["body"]
    assert "follows this JSON schema" in PLAN["body"]["messages"][0]["content"]


def test_call_file_keeps_everything(server, tmp_path, monkeypatch):
    monkeypatch.setenv("SAR_CALLS_DIR", str(tmp_path / "calls"))
    long = "".join(f"word{i} " for i in range(12000))                 # ~90k characters
    PLAN.clear(); PLAN["pieces"] = ['{"why": "ok", ', '"ids": ["a/s1"]}']
    stream_call(_llm(server), [HumanMessage(long)], schema=Out, step="analyse", rnd=3, originals="### hit H1\nfull text")
    files = sorted((tmp_path / "calls").glob("*.md"))
    assert [f.name for f in files] == ["01_analyse_r3.md"]
    t = files[0].read_text()
    sent = PLAN["body"]["messages"][-1]["content"]
    assert sent == long and long in t and f"({len(long)} characters, complete)" in t
    assert "full originals of shortened items" in t and '"ids": [\n  "a/s1"\n ]' in t and "finish: stop" in t


def test_summarizer_empty_reply_falls_back_and_gets_thinking_room():
    from langchain_core.messages import AIMessage as AI
    from sar.retrieval.ops import Summarizer

    class Empty:
        def __init__(self):
            self.kw = None

        def bind(self, **kw):
            self.kw = kw
            return self

        def invoke(self, msgs):
            return AI(content="")             # all of the cap went to thinking

    llm = Empty()
    s = Summarizer(llm)
    s.extra_tokens, s.extra_body = 4000, {"reasoning_effort": "medium"}
    text = "FourCastNet was retrained without strong cyclones. It then failed to forecast Category 5 storms. " * 20
    out = s(text, "retrained without cyclones", "", 100)
    assert out and "cyclones" in out
    assert llm.kw["max_tokens"] == 100 * 1.5 + 50 + 4000 and llm.kw["reasoning_effort"] == "medium"
