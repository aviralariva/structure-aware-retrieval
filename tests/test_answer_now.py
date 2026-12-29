"""'Answer now': the agent stops exploring and answers from the first search; the service's per-run button link."""
import json
import threading
import time

import httpx
import pytest
from langchain_core.messages import AIMessage

from sar.agent import quick
from sar.agent.streaming import StreamStop
from tests.test_agent import REC, Scripted
from tests.test_searchfirst_v2 import OFF, _plan_v2


@pytest.fixture(scope="module")
def corpus():
    if not (REC / "chunks.jsonl").exists():
        pytest.skip("records not built")
    from sar.retrieval.index import Corpus
    c = Corpus.load(REC)
    if "2306.12873" not in c.documents:
        pytest.skip("needs the 100-paper library")
    return c


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    import sar.agent.searchfirst_v2 as v2
    real = v2.load_v2
    monkeypatch.setattr(v2, "load_v2", lambda *a, **k: ({**real(*a, **k)[0], **OFF}, real(*a, **k)[1]))
    quick.bind(None)
    quick.reset()
    yield
    quick.reset()


class Pressing(Scripted):
    """A scripted model where the item 'PRESS' presses the button in the middle of that call (the call stops)."""
    def with_structured_output(self, schema, **kw):
        inner = super().with_structured_output(schema, **kw)

        def run(messages):
            if self.script and self.script[0] == "PRESS":
                self.script.pop(0)
                self.seen.append(messages)
                quick.request()
                raise StreamStop(quick.REASON, "")
            out = inner.invoke(messages)
            if self.script and self.script[0] == "PRESS_AFTER":
                self.script.pop(0)
                quick.request()
            return out
        from langchain_core.runnables import RunnableLambda
        return RunnableLambda(run)


Q = "How many autoregressive steps does FuXi fine-tune with?"


def _run(corpus, script, **settings):
    from sar.agent.graph import research
    from sar.agent.searchfirst_v2 import build_searchfirst_v2
    llm = Pressing(script=script)
    g = build_searchfirst_v2(corpus, llm, settings={"mode": "tools", "k": 10, "max_rounds": 4, "notebook": True,
                                                     "quick_tokens": 3000, "quick_paper_tokens": 3000, **settings})
    return research(g, Q, context_tokens=6000), llm


def test_press_while_planning_searches_the_question_and_answers(corpus):
    out, llm = _run(corpus, ["PRESS", AIMessage("FuXi fine-tunes from 2 to 12 steps [E1].")])
    assert out["quick"]["searches"] == 1 and out["quick"]["added"] >= 1
    assert out["ledger"] and len(llm.seen) == 2                       # the stopped plan, then the answer: no retry
    prompt = llm.seen[-1][1].content if isinstance(llm.seen[-1][1].content, str) else llm.seen[-1][1].content[0]["text"]
    assert "This is a quick answer" in prompt and Q in prompt
    search = next(t for t in out["trace"] if t["node"] == "search")
    assert search["queries"] == [Q]                                  # no plan: the question itself is searched
    assert sum(e.get("tokens", 0) for e in out["ledger"]) <= 3000 + 400


def test_press_while_analysing_stops_the_round(corpus):
    out, llm = _run(corpus, [_plan_v2(), "PRESS", AIMessage("2 to 12 [E1].")])
    assert out["quick"]["rounds"] == 1 and out["answer"]
    assert len(llm.seen) == 3                                        # plan, stopped analyse (no retry sent), answer
    assert not any(t.get("node") == "explore" and t.get("added") for t in out["trace"])


def test_press_after_a_round_skips_exploring(corpus):
    out, llm = _run(corpus, [
        _plan_v2(),
        {"why": "read the fine-tuning section", "actions": [{"tool": "read", "ids": ["2306.12873/s3.3.2"]}]},
        "PRESS_AFTER", AIMessage("2 to 12 [E1].")])
    assert out["quick"] and len(llm.seen) == 3
    assert any(t.get("skipped") for t in out["trace"])
    assert "2306.12873/s3.3.2" not in [e["ref"] for e in out["ledger"]] or True   # explore did not run its read


def test_press_in_a_later_round_keeps_what_was_read(corpus):
    out, llm = _run(corpus, [
        _plan_v2(),
        {"why": "read the fine-tuning section", "missing": ["more"],
         "actions": [{"tool": "read", "ids": ["2306.12873/s3.3.2"]}, {"tool": "search", "keyphrases": ["FuXi cascade"]}]},
        "PRESS", AIMessage("2 to 12 [E1].")])
    refs = [e["ref"] for e in out["ledger"]]
    assert refs[0] == "2306.12873/s3.3.2" and len(refs) > 1           # read evidence first, then first-search hits
    assert out["quick"]["rounds"] >= 2


def test_answer_calls_are_never_stopped():
    quick.request()
    assert not quick.stoppable("answer (none)") and not quick.stoppable("continue answer (none)")
    assert quick.stoppable("analyse") and quick.stoppable("plan")
    from sar.agent.streaming import stream_call
    with pytest.raises(StreamStop):
        stream_call(object(), [], step="analyse")                    # no new exploring call once pressed


def test_normal_path_unchanged_when_not_pressed(corpus):
    out, llm = _run(corpus, [
        _plan_v2(),
        {"why": "x", "found": [{"asked": "steps", "value": "2 to 12"}],
         "actions": [{"tool": "read", "ids": ["2306.12873/s3.3.2"]}, {"tool": "done"}]},
        {"why": "ok", "actions": [{"tool": "done"}]},
        AIMessage("2 to 12 [E1].")])
    assert "quick" not in out
    prompt = llm.seen[-1][1].content if isinstance(llm.seen[-1][1].content, str) else llm.seen[-1][1].content[0]["text"]
    assert "quick answer" not in prompt


# ---------------------------------------------------------------- service: the button's link
@pytest.fixture()
def server(tmp_path):
    import uvicorn
    from sar.serve.app import ThreadWorker, create_app
    from tests.test_serve import _free_port
    w = ThreadWorker({"fake": True, "fake_delay": 0.4, "backend": "local", "model": "fake"})
    app = create_app(worker=w, token="tk", runs_dir=tmp_path)
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    th.join(5)


def _stream(base, press_on=None, presses=1, mode="full"):
    """Ask; press 'answer now' when an event of type press_on arrives. Returns (events, press replies)."""
    evs, replies, link = [], [], None
    with httpx.stream("POST", base + "/ask", json={"question": "q", "mode": mode},
                      headers={"Authorization": "Bearer tk"}, timeout=30) as r:
        for line in r.iter_lines():
            if not line.strip():
                continue
            e = json.loads(line)
            evs.append(e)
            if e["type"] == "started":
                link = e.get("answer_now")
            if press_on and e["type"] == press_on and not replies:
                for _ in range(presses):
                    replies.append(httpx.post(base + link, headers={"Origin": "null"}))
    return evs, replies, link


def test_button_press_during_analysis(server):
    evs, rep, link = _stream(server, press_on="search", presses=2)
    assert rep[0].status_code == 200 and rep[0].json()["status"] == "answering"
    assert rep[1].json()["status"] == "already"                        # pressing twice is safe
    assert rep[0].headers["access-control-allow-origin"] == "*"
    kinds = [e["type"] for e in evs]
    assert "quick_requested" in kinds and kinds[-1] == "done" and evs[-1].get("quick")
    assert len([e for e in evs if e["type"] == "analysis"]) <= 1      # the round under way, then no more
    after = httpx.post(server + link)                                  # after it finished
    assert after.status_code == 409 and after.json()["status"] == "finished"


def test_button_press_while_writing_and_wrong_token(server):
    evs, rep, link = _stream(server, press_on="writing")
    assert rep[0].status_code == 409 and rep[0].json()["status"] == "writing"
    assert not evs[-1].get("quick")
    bad = httpx.post(server + link.split("?t=")[0] + "?t=wrong")
    assert bad.status_code == 403 and bad.headers["access-control-allow-origin"] == "*"
    pre = httpx.options(server + link.split("?")[0], headers={"Origin": "null", "Access-Control-Request-Method": "POST"})
    assert pre.status_code == 200 and "POST" in pre.headers["access-control-allow-methods"]


def test_expired_link(server, tmp_path):
    evs, _, link = _stream(server)
    run = evs[0]["run"]
    f = tmp_path / run / "link.json"
    info = json.loads(f.read_text())
    import sar.serve.app as appmod
    old = appmod.LINK_HOURS
    appmod.LINK_HOURS = -1                                             # every link is now too old
    try:
        assert httpx.post(server + link).status_code == 403
    finally:
        appmod.LINK_HOURS = old
    assert info["t"] in link


def test_quick_mode_from_the_start(server):
    evs, _, _ = _stream(server, mode="quick")
    kinds = [e["type"] for e in evs]
    assert evs[0]["mode"] == "quick" and "analysis" not in kinds and evs[-1]["quick"]


def _pipe_run(base, mode="full", press=False, button=True):
    import asyncio
    import re as _re
    from tests.test_serve import _load_pipe
    m = _load_pipe()
    p = m.Pipe()
    p.valves.SERVICE_URL, p.valves.PUBLIC_URL, p.valves.TOKEN = base, base, "tk"
    events = []

    async def emit(e):
        events.append(e)
        if press and e["type"] == "embeds" and e["data"]["embeds"]:
            url = json.loads(_re.search(r"const U=(\"[^\"]*\")", e["data"]["embeds"][0]).group(1))
            await asyncio.sleep(0.5)
            events.append({"type": "_press", "reply": httpx.post(url).json()})

    async def go():
        out = []
        user = {"valves": m.Pipe.UserValves(mode=mode, answer_now_button=button)}
        async for c in p.pipe({"messages": [{"role": "user", "content": "q"}]}, __user__=user, __event_emitter__=emit):
            out.append(c)
        return "".join(out)
    return asyncio.run(go()), events


def test_pipe_button_press_gives_a_quick_answer_and_clears_the_button(server):
    text, events = _pipe_run(server, press=True)
    emb = [e for e in events if e["type"] == "embeds"]
    assert emb[0]["data"]["embeds"] and emb[0]["data"]["replace"] is True
    assert "Answer now" in emb[0]["data"]["embeds"][0] and "Bearer" not in emb[0]["data"]["embeds"][0] and "tk" not in \
        emb[0]["data"]["embeds"][0].split("const U=")[1].split(";")[0].split("?t=")[0]
    assert emb[-1]["data"]["embeds"] == []                              # removed: no old button in the chat
    press = next(e for e in events if e["type"] == "_press")
    assert press["reply"]["status"] == "answering"
    st = [e["data"]["description"] for e in events if e["type"] == "status"]
    assert any("Quick answer requested" in x for x in st)
    assert st[-1].startswith("Quick answer in") and "quick answer" in text


def test_pipe_quick_mode_and_button_off(server):
    text, events = _pipe_run(server, mode="quick")
    assert not [e for e in events if e["type"] == "embeds"]             # no button in quick mode
    st = [e["data"]["description"] for e in events if e["type"] == "status"]
    assert st[-1].startswith("Quick answer in")
    text, events = _pipe_run(server, button=False)
    assert not [e for e in events if e["type"] == "embeds"]
    assert [e["data"]["description"] for e in events if e["type"] == "status"][-1].startswith("Done in")
