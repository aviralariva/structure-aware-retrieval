"""The agent service and the Open WebUI pipe, with a fake graph (no model, no corpus)."""
import asyncio
import importlib.util
import json
import pathlib
import socket
import threading
import time

import httpx
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    import uvicorn
    from sar.serve.app import ThreadWorker, create_app
    runs = tmp_path_factory.mktemp("runs")
    w = ThreadWorker({"fake": True, "fake_delay": 0.3, "backend": "local", "model": "fake"})
    app = create_app(worker=w, token="test-token", runs_dir=runs)
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", runs
    srv.should_exit = True
    th.join(5)


def _ask(base, level="detailed", token="test-token"):
    got = []
    with httpx.stream("POST", base + "/ask", json={"question": "what is the value?", "level": level},
                      headers={"Authorization": f"Bearer {token}"}, timeout=30) as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if line.strip():
                got.append((time.time(), json.loads(line)))
    return got


def test_runner_events_in_order():
    from sar.serve.fake import fake_graph_and_corpus
    from sar.serve.runner import run_question
    graph, corpus = fake_graph_and_corpus(0.0)
    evs = []
    run_question(graph, corpus, "q", lambda kind, **d: evs.append({"type": kind, **d}), level="full")
    kinds = [e["type"] for e in evs]
    for k in ("started", "plan", "search", "analysis", "read", "step", "call", "thinking", "output", "answer", "sources"):
        assert k in kinds, k
    assert kinds.index("plan") < kinds.index("search") < kinds.index("analysis") < kinds.index("answer") < kinds.index("sources")
    assert [e["round"] for e in evs if e["type"] == "analysis"] == [1, 2]
    assert sum(e["type"] == "writing" for e in evs) == 1                 # one per answer call, not per token
    assert next(e for e in evs if e["type"] == "thinking")["text"].startswith("thinking about")
    src = next(e for e in evs if e["type"] == "sources")["items"]
    assert src[0]["id"] == "E1" and src[0]["images"] == ["images/t1.jpg"] and src[0]["section"] == "2 Method"
    # detailed: no raw model text
    evs.clear()
    run_question(graph, corpus, "q", lambda kind, **d: evs.append({"type": kind, **d}), level="detailed")
    assert not {"call", "thinking", "output"} & {e["type"] for e in evs}


def test_auth_and_health(server):
    base, _ = server
    assert httpx.get(base + "/health").json()["ok"] is True
    assert "backend" not in httpx.get(base + "/health").json()                  # details only with the token
    r = httpx.post(base + "/ask", json={"question": "x"}, headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401
    r = httpx.post(base + "/ask", json={"question": "x"})
    assert r.status_code == 401


def test_events_stream_during_the_run(server):
    base, _ = server
    got = _ask(base)
    kinds = [e["type"] for _, e in got]
    assert kinds[0] == "started" and kinds[-1] == "done"
    t_first = next(t for t, e in got if e["type"] == "plan")
    t_done = got[-1][0]
    assert t_done - t_first > 1.0          # 6 steps x 0.3 s: the plan arrived well before the end, not all at once
    assert len({e["run"] for _, e in got}) == 1 and [e["seq"] for _, e in got] == list(range(1, len(got) + 1))


def test_trace_page_and_images_need_the_run_link(server):
    base, runs = server
    got = _ask(base)
    done = got[-1][1]
    run = done["run"]
    assert httpx.get(base + f"/runs/{run}/trace?t=wrong").status_code == 403
    page = httpx.get(base + done["trace"])
    assert page.status_code == 200 and "Trace" in page.text
    assert "<script>x</script>" not in page.text and "&lt;script&gt;" in page.text
    assert httpx.get(base + done["image_base"] + "other/images/x.jpg").status_code == 404   # only this run's images
    assert (runs / run / "events.jsonl").exists()


def _load_pipe():
    spec = importlib.util.spec_from_file_location("sar_pipe", ROOT / "integrations/openwebui/structure_aware_rag.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _run_pipe(pipe, body, level="detailed", task=None):
    events = []

    async def emit(e):
        events.append(e)

    async def go():
        out = []
        user = {"valves": pipe.UserValves(trace=level)}
        async for chunk in pipe.pipe(body, __user__=user, __event_emitter__=emit, __task__=task):
            out.append(chunk)
        return "".join(out)

    return asyncio.run(go()), events


def test_pipe_detailed(server):
    base, _ = server
    m = _load_pipe()
    p = m.Pipe()
    p.valves.SERVICE_URL, p.valves.TOKEN, p.valves.PUBLIC_URL = base, "test-token", "http://localhost:8100"
    text, events = _run_pipe(p, {"messages": [{"role": "user", "content": "what is the value?"}]})
    st = [e for e in events if e["type"] == "status"]
    assert st[-1]["data"]["done"] is True and "Done" in st[-1]["data"]["description"]
    assert any("Round 1" in e["data"]["description"] for e in st)
    live = [e for e in events if e["type"] == "replace"]
    assert any("<details>" in e["data"]["content"] and "Working" in e["data"]["content"] for e in live)  # rounds, live
    assert sum("Writing the answer" in e["data"]["description"] for e in st) <= 1
    assert any("Round 1" in e["data"]["content"] and "Round 2" not in e["data"]["content"] for e in live)  # no update lost
    assert text.count("<details>") == text.count("</details>") == 3           # plan + 2 rounds, closed
    assert "The value is 1 [1]." in text                                      # [E1] -> source 1
    assert "<script>" not in text and "Paper One" in text
    src = [e for e in events if e["type"] == "source"]
    assert len(src) == 1 and src[0]["data"]["document"][0].startswith("The value is 1")
    assert "http://localhost:8100/runs/" in text and "full trace" in text
    assert "host.docker.internal" not in text


def test_pipe_full_and_short(server):
    base, _ = server
    m = _load_pipe()
    p = m.Pipe()
    p.valves.SERVICE_URL, p.valves.TOKEN = base, "test-token"
    text, _ = _run_pipe(p, {"messages": [{"role": "user", "content": "q"}]}, level="full")
    assert "Model call" in text and "thinking about &lt;hits&gt;" not in text and "thinking about <hits>" in text
    text, events = _run_pipe(p, {"messages": [{"role": "user", "content": "q"}]}, level="short")
    assert "<details>" not in text
    assert all("<details>" not in e["data"]["content"] for e in events if e["type"] == "replace")  # answer only


def test_pipe_tasks_and_errors():
    m = _load_pipe()
    p = m.Pipe()
    p.valves.SERVICE_URL = "http://127.0.0.1:9"                               # nothing there
    prompt = "### Task: Generate a concise title\n<chat_history>\nUSER: Compare DPR and ColBERT\n</chat_history>"
    text, events = _run_pipe(p, {"messages": [{"role": "user", "content": prompt}]}, task="title_generation")
    assert json.loads(text) == {"title": "Compare DPR and ColBERT"} and not events
    text, events = _run_pipe(p, {"messages": [{"role": "user", "content": "q"}]})
    assert "Cannot reach the agent service" in text
    assert events[-1]["type"] == "status" and events[-1]["data"]["done"] is True


def test_disconnect_cancels_the_run(tmp_path):
    """A client that goes away stops its run: the worker process is replaced and the next question still works."""
    import uvicorn
    from sar.serve.app import ProcessWorker, create_app
    w = ProcessWorker({"fake": True, "fake_delay": 1.0, "backend": "local", "model": "fake"})
    app = create_app(worker=w, token="t", runs_dir=tmp_path)
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    try:
        for _ in range(200):
            if srv.started:
                break
            time.sleep(0.05)
        base = f"http://127.0.0.1:{port}"
        with httpx.stream("POST", base + "/ask", json={"question": "q"}, headers={"Authorization": "Bearer t"},
                          timeout=60) as r:
            for line in r.iter_lines():
                if json.loads(line)["type"] == "plan":
                    break
        pid = w.proc.pid
        for _ in range(100):
            if w.proc.pid != pid:
                break
            time.sleep(0.1)
        assert w.proc.pid != pid                              # the run was stopped and a fresh worker started
        got = _ask(base, token="t")
        assert got[-1][1]["type"] == "done"
    finally:
        srv.should_exit = True
        th.join(5)
        if w.proc and w.proc.is_alive():
            w.proc.terminate()


def test_one_writing_event_per_run_even_when_continued():
    from sar.serve.runner import LiveTap
    evs = []
    tap = LiveTap(lambda kind, **d: evs.append(kind), full=False, every=0.0)
    for step in ("answer", "answer_continue"):                 # a cut-off answer continued by a second call
        tap.write(f"\n\n===== 00:00:00 | c | {step} | m | prompt ~1 tok | cap 9 + 9 thinking =====\n")
        tap.write("think")
        tap.write("\n[answer]\n")
        for piece in ("The ", "value ", "is ", "1."):
            tap.write(piece)
    assert evs.count("writing") == 1


def test_answer_streams_and_continuation_joins():
    from sar.serve.runner import LiveTap
    evs = []
    tap = LiveTap(lambda kind, **d: evs.append((kind, d)), full=False, every=0.0)

    def call(step, think, pieces):
        tap.write(f"\n\n===== 00:00:00 | c | {step} | m | prompt ~1 tok | cap 9 + 9 thinking =====\n")
        tap.write(think)
        tap.write("\n[answer]\n")
        for p in pieces:
            tap.write(p)
        tap.write("\n----- done: finish length -----\n")

    call("answer (none)", "secret plan", ["Wrong start."])                     # a first try, then a retry
    call("answer (none, retry)", "more thinking", ["First part [E1]. ", "Second part is cut"])
    call("continue answer (none)", "brief", ["Second part, finished [E2]."])
    parts = [d["text"] for k, d in evs if k == "answer_partial"]
    assert parts[0] == "Wrong start."                                        # streamed while it was written
    assert parts[-1] == "First part [E1].\n\nSecond part, finished [E2]."   # cut text dropped, continuation joined
    assert not any("secret" in t or "thinking" in t or "brief" in t for t in parts)   # no reasoning in the answer
    assert [k for k, _ in evs].count("writing") == 1


def test_pipe_streams_answer_then_replaces_it(server):
    base, _ = server
    m = _load_pipe()
    p = m.Pipe()
    p.valves.SERVICE_URL, p.valves.TOKEN = base, "test-token"
    text, events = _run_pipe(p, {"messages": [{"role": "user", "content": "q"}]})
    live = [e["data"]["content"] for e in events if e["type"] == "replace"]
    assert any("The value is 1 [E1]" in c for c in live)                     # raw answer while it streams
    assert "The value is 1 [1]." in text and "[E1]" not in text              # final: citations as sources
    st = [e["data"]["description"] for e in events if e["type"] == "status"]
    assert st.count("Writing the answer") == 1 and st[-1].startswith("Done")
