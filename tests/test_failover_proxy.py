import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import failover_proxy as fp
import rotate as r


def sse_data(model, i):
    """One OpenAI-style streaming chunk with real content."""
    obj = {"model": model, "i": i, "choices": [{"index": 0, "delta": {"content": f"t{i}"}}]}
    return ("data: " + json.dumps(obj, separators=(",", ":")) + "\n\n").encode()


class Upstream:
    """Fake OpenRouter. behavior[model] = (status, body) | "stream" | ("sleep", secs)."""

    def __init__(self):
        self.behavior = {}
        self.calls = []
        self.stopped = threading.Event()
        up = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                up.calls.append(("GET", self.path, None))
                body = json.dumps({"data": [{"id": "vendor/a:free"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(n))
                model = payload["model"]
                up.calls.append(("POST", self.path, model, self.headers.get("Authorization")))
                b = up.behavior.get(model, (200, None))
                if isinstance(b, tuple) and b[0] == "sleep":
                    up.stopped.wait(b[1])
                    b = (200, None)
                if isinstance(b, tuple) and b[0] in ("keepalive", "stall"):
                    # ("keepalive", secs): SSE comments for secs, then data
                    # ("stall", secs, keepalive?): one data chunk, then silence (or comments) for secs
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()

                    def w(data):
                        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                        self.wfile.flush()
                    try:
                        if b[0] == "stall":
                            w(sse_data(model, 0))
                        end = time.time() + b[1]
                        while time.time() < end and not up.stopped.is_set():
                            if b[0] == "keepalive" or (len(b) > 2 and b[2]):
                                w(b": OPENROUTER PROCESSING\n\n")
                            up.stopped.wait(0.2)
                        for i in range(3):
                            w(sse_data(model, i))
                        self.wfile.write(b"0\r\n\r\n")
                    except OSError:
                        pass
                    return
                if isinstance(b, tuple) and b[0] == "events":
                    # ("events", [str chunk | float pause, ...]): raw SSE written as given
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    try:
                        for item in b[1]:
                            if isinstance(item, (int, float)):
                                up.stopped.wait(item)
                                continue
                            data = item.encode()
                            self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                            self.wfile.flush()
                        self.wfile.write(b"0\r\n\r\n")
                    except OSError:
                        pass
                    return
                if b == "stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for i in range(3):
                        chunk = sse_data(model, i)
                        self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    return
                status, body = b
                if body is None:
                    body = {"model": model, "choices": [{"message": {"content": "pong"}}]}
                raw = json.dumps(body).encode()
                try:  # the proxy may have given up on us already (TTFB)
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except OSError:
                    pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/api/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def posts(self):
        return [c[2] for c in self.calls if c[0] == "POST"]


@pytest.fixture
def env(qhome, monkeypatch, isolated_log):
    threads0 = threading.active_count()
    up = Upstream()
    monkeypatch.setattr(fp, "UPSTREAM", up.url)
    monkeypatch.setattr(fp, "TIMEOUT", 2)
    monkeypatch.setattr(fp, "TTFB", 2)
    monkeypatch.setattr(fp, "IDLE", 2)
    fp.cooldown.clear()
    r.atomic_write(r.SETTINGS, r.apply_model(json.loads(r.SETTINGS.read_text()), "vendor/a:free"))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), fp.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    yield up, base, qhome, isolated_log
    up.stopped.set()
    srv.shutdown()
    up.srv.shutdown()
    wait_for(lambda: threading.active_count() <= threads0 and fp.active == 0, timeout=5)


def post(base, model, stream=False):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": stream}).encode()
    req = urllib.request.Request(base + "/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer k"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def wait_for(pred, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.05)
    return pred()


def current(home):
    return json.loads((home / "settings.json").read_text())["model"]["name"]


def test_success_passthrough_no_failover(env):
    up, base, home, log = env
    status, body = post(base, "vendor/a:free")
    assert status == 200 and json.loads(body)["model"] == "vendor/a:free"
    assert up.posts() == ["vendor/a:free"]
    assert up.calls[0][1] == "/api/v1/chat/completions"  # /v1 prefix mapped onto upstream path
    assert up.calls[0][3] == "Bearer k"  # auth header forwarded


@pytest.mark.parametrize("code", [400, 403, 404, 429, 500, 502, 503])
def test_retryable_error_fails_over_to_next_model(env, code):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = (code, {"error": {"message": "upstream boom", "code": code}})
    status, body = post(base, "vendor/a:free")
    assert status == 200 and json.loads(body)["model"] == "vendor/b:free"
    assert up.posts() == ["vendor/a:free", "vendor/b:free"]
    assert fp.cooldown.get("vendor/a:free", 0) > time.time()
    assert wait_for(lambda: current(home) == "vendor/b:free")
    assert "[proxy] FAIL vendor/a:free 429" in log.read_text() if code == 429 else f"[proxy] FAIL vendor/a:free {code}" in log.read_text()


def test_skips_several_broken_models(env):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = (429, {"error": {"message": "rate"}})
    up.behavior["vendor/b:free"] = (503, {"error": {"message": "down"}})
    status, body = post(base, "vendor/a:free")
    assert json.loads(body)["model"] == "vendor/c:free"
    assert up.posts() == ["vendor/a:free", "vendor/b:free", "vendor/c:free"]


def test_all_models_fail_returns_last_error(env):
    up, base, home, log = env
    for m in ("vendor/a:free", "vendor/b:free", "vendor/c:free"):
        up.behavior[m] = (429, {"error": {"message": f"rate {m}"}})
    status, body = post(base, "vendor/a:free")
    assert status == 429 and "rate vendor/c:free" in body.decode()
    assert len(up.posts()) == 3
    assert current(home) == "vendor/a:free"


def test_daily_free_limit_is_fatal_no_retry(env):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = (429, {"error": {"message": "Rate limit exceeded: free-models-per-day"}})
    status, body = post(base, "vendor/a:free")
    assert status == 429 and "free-models-per-day" in body.decode()
    assert up.posts() == ["vendor/a:free"]
    assert "vendor/a:free" not in fp.cooldown


@pytest.mark.parametrize("code", [401, 402])
def test_auth_and_payment_errors_not_retried(env, code):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = (code, {"error": {"message": "nope"}})
    status, _ = post(base, "vendor/a:free")
    assert status == code and up.posts() == ["vendor/a:free"]


def test_timeout_fails_over(env):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = ("sleep", 3)
    status, body = post(base, "vendor/a:free")
    assert status == 200 and json.loads(body)["model"] == "vendor/b:free"


def test_cooled_down_model_tried_last(env):
    up, base, home, log = env
    fp.cooldown["vendor/a:free"] = time.time() + 600
    status, body = post(base, "vendor/a:free")
    assert json.loads(body)["model"] == "vendor/b:free"
    assert up.posts() == ["vendor/b:free"]


def test_cooldown_expires(env):
    up, base, home, log = env
    fp.cooldown["vendor/a:free"] = time.time() - 1
    post(base, "vendor/a:free")
    assert up.posts() == ["vendor/a:free"]


def test_unknown_model_not_preferred_over_list(env):
    """A model not in models.txt (e.g. one removed from the list that settings still
    point to) must not be preferred; the list is used top-down, unknown goes last."""
    up, base, home, log = env
    status, body = post(base, "other/x:free")
    assert json.loads(body)["model"] == "vendor/a:free"
    assert up.posts() == ["vendor/a:free"]
    assert fp.candidates("other/x:free") == ["vendor/a:free", "vendor/b:free", "vendor/c:free", "other/x:free"]


def test_unknown_model_used_as_last_resort(env):
    up, base, home, log = env
    for m in ("vendor/a:free", "vendor/b:free", "vendor/c:free"):
        up.behavior[m] = (429, {"error": {"message": "rate"}})
    status, body = post(base, "other/x:free")
    assert status == 200 and json.loads(body)["model"] == "other/x:free"
    assert up.posts() == ["vendor/a:free", "vendor/b:free", "vendor/c:free", "other/x:free"]


def test_streaming_passthrough_after_failover(env):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = (429, {"error": {"message": "rate"}})
    up.behavior["vendor/b:free"] = "stream"
    status, body = post(base, "vendor/a:free", stream=True)
    text = body.decode()
    assert status == 200
    assert text.count("data: ") == 3 and '"model":"vendor/b:free"' in text


def test_get_models_passthrough(env):
    up, base, home, log = env
    with urllib.request.urlopen(base + "/models", timeout=5) as resp:
        assert json.loads(resp.read())["data"][0]["id"] == "vendor/a:free"
    assert up.calls[-1][:2] == ("GET", "/api/v1/models")


def test_candidates_order_starts_from_top(qhome):
    fp.cooldown.clear()
    assert fp.candidates("vendor/b:free") == ["vendor/a:free", "vendor/b:free", "vendor/c:free"]
    assert fp.candidates("vendor/c:free") == ["vendor/a:free", "vendor/b:free", "vendor/c:free"]
    fp.cooldown["vendor/a:free"] = time.time() + 60
    assert fp.candidates("vendor/c:free") == ["vendor/b:free", "vendor/c:free", "vendor/a:free"]
    fp.cooldown.clear()


def test_candidates_ignore_non_openrouter_models(qhome, tmp_path, monkeypatch):
    p = tmp_path / "mixed.txt"
    p.write_text("qwen3.7-plus\nvendor/a:free\n")
    monkeypatch.setattr(r, "DEFAULT_MODELS", p)
    assert fp.candidates("vendor/a:free") == ["vendor/a:free"]


def test_prefers_top_model_even_if_client_asks_for_fallback(env):
    """Regression: client kept asking for a stuck fallback model and the proxy
    started from it, so it never went back to the better models."""
    up, base, home, log = env
    r.atomic_write(r.SETTINGS, r.apply_model(json.loads(r.SETTINGS.read_text()), "vendor/c:free"))
    status, body = post(base, "vendor/c:free")
    assert json.loads(body)["model"] == "vendor/a:free"
    assert up.posts() == ["vendor/a:free"]
    assert wait_for(lambda: current(home) == "vendor/a:free")


def test_switches_back_when_better_model_cooldown_expires(env):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = (429, {"error": {"message": "rate"}})
    post(base, "vendor/a:free")
    assert wait_for(lambda: current(home) == "vendor/b:free")
    up.behavior.pop("vendor/a:free")
    status, body = post(base, "vendor/b:free")          # a still cooling down
    assert json.loads(body)["model"] == "vendor/b:free"
    fp.cooldown["vendor/a:free"] = time.time() - 1      # cooldown over
    status, body = post(base, "vendor/b:free")
    assert json.loads(body)["model"] == "vendor/a:free"
    assert wait_for(lambda: current(home) == "vendor/a:free")
    assert "SWITCH settings -> vendor/a:free" in log.read_text()


def test_ttfb_keepalives_only_fail_over(env):
    """Headers + SSE keepalive comments but no real token within TTFB -> next model."""
    up, base, home, log = env
    fp.TTFB = 1
    up.behavior["vendor/a:free"] = ("keepalive", 4)
    up.behavior["vendor/b:free"] = "stream"
    t0 = time.time()
    status, body = post(base, "vendor/a:free", stream=True)
    assert status == 200 and '"model":"vendor/b:free"' in body.decode()
    assert "vendor/a:free" not in body.decode()
    assert time.time() - t0 < 3.5
    assert fp.cooldown.get("vendor/a:free", 0) > time.time()
    assert "[proxy] FAIL vendor/a:free ttfb>1s" in log.read_text()


def test_keepalives_then_data_within_ttfb_pass_through(env):
    up, base, home, log = env
    fp.TTFB = 3
    up.behavior["vendor/a:free"] = ("keepalive", 0.6)
    status, body = post(base, "vendor/a:free", stream=True)
    text = body.decode()
    assert status == 200 and text.count("data: ") == 3 and '"model":"vendor/a:free"' in text
    assert up.posts() == ["vendor/a:free"]


def test_no_headers_within_ttfb_fails_over_and_logs(env):
    up, base, home, log = env
    fp.TTFB = 1
    up.behavior["vendor/a:free"] = ("sleep", 2)
    status, body = post(base, "vendor/a:free")
    assert json.loads(body)["model"] == "vendor/b:free"
    assert "[proxy] FAIL vendor/a:free ttfb>1s" in log.read_text()


@pytest.mark.parametrize("keepalive", [False, True])
def test_mid_stream_stall_closes_client_stream_with_error(env, keepalive):
    up, base, home, log = env
    fp.IDLE = 1
    up.behavior["vendor/a:free"] = ("stall", 6, keepalive)
    t0 = time.time()
    status, body = post(base, "vendor/a:free", stream=True)
    text = body.decode()
    assert status == 200
    assert '"i":0' in text and "stalled mid-stream" in text   # first chunk, then error event
    assert time.time() - t0 < 4
    assert up.posts() == ["vendor/a:free"]                       # no transparent failover mid-stream
    assert fp.cooldown.get("vendor/a:free", 0) > time.time()
    assert "[proxy] STALL vendor/a:free idle>1s" in log.read_text()
    assert wait_for(lambda: fp.active == 0)                       # handler thread finished


def test_request_start_and_end_are_logged(env):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = (429, {"error": {"message": "rate"}})
    post(base, "vendor/b:free")
    assert wait_for(lambda: "END #" in log.read_text())
    lines = log.read_text().splitlines()
    req = [l for l in lines if "[proxy] REQ #" in l][-1]
    end = [l for l in lines if "[proxy] END #" in l][-1]
    assert "vendor/b:free msgs=1" in req and "KB stream=0" in req
    assert " 200 vendor/b:free " in end and "fails=1" in end and "ttfb=" in end
    assert all(len(l) < 300 for l in lines)


def test_failed_request_end_logged_with_status(env):
    up, base, home, log = env
    for m in ("vendor/a:free", "vendor/b:free", "vendor/c:free"):
        up.behavior[m] = (503, {"error": {"message": "down"}})
    post(base, "vendor/a:free")
    assert wait_for(lambda: "END #" in log.read_text())
    end = [l for l in log.read_text().splitlines() if "[proxy] END #" in l][-1]
    assert " 503 - " in end and "fails=3" in end
    assert wait_for(lambda: fp.active == 0)


def test_client_gone_stops_failover(env):
    """No stuck work for a client that already hung up: remaining models are not tried."""
    import socket
    up, base, home, log = env
    fp.TTFB = 1
    up.behavior["vendor/a:free"] = ("sleep", 1.5)
    port = int(base.split(":")[2].split("/")[0])
    body = json.dumps({"model": "vendor/a:free", "messages": []}).encode()
    s = socket.create_connection(("127.0.0.1", port))
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    time.sleep(0.3)
    s.close()
    assert wait_for(lambda: "END #" in log.read_text(), timeout=5)
    assert up.posts() == ["vendor/a:free"]
    assert "client-gone" in [l for l in log.read_text().splitlines() if "END #" in l][-1]
    assert wait_for(lambda: fp.active == 0)


def test_activity_detects_real_data_vs_keepalives():
    a = fp.Activity()
    assert a.feed(b": OPENROUTER PROC") is False
    assert a.feed(b"ESSING\n\n") is False
    assert a.feed(b"\n   \n") is False
    assert a.feed(b'data: {"x"') is True
    assert fp.Activity().feed(b'{"choices": []}') is True     # non-stream JSON body


# ---- errors reported inside an HTTP 200 answer ------------------------------

def ev(obj):
    return "data: " + json.dumps(obj, separators=(",", ":")) + "\n\n"


ROLE = ev({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
OVERLOADED = ev({"error": {"message": "Upstream error from Nvidia: Service temporarily overloaded", "code": 502}})


def test_in_stream_error_before_content_fails_over(env):
    """Regression: OpenRouter answered 200 and put the error into the SSE stream;
    the proxy forwarded it and qwen showed 'Service temporarily overloaded'."""
    up, base, home, log = env
    up.behavior["vendor/a:free"] = ("events", [": OPENROUTER PROCESSING\n\n", ROLE, OVERLOADED, "data: [DONE]\n\n"])
    up.behavior["vendor/b:free"] = "stream"
    status, body = post(base, "vendor/a:free", stream=True)
    text = body.decode()
    assert status == 200
    assert '"model":"vendor/b:free"' in text and "overloaded" not in text and "OPENROUTER" not in text
    assert up.posts() == ["vendor/a:free", "vendor/b:free"]
    assert fp.cooldown.get("vendor/a:free", 0) > time.time()
    assert "[proxy] FAIL vendor/a:free in-stream 502 Upstream error from Nvidia" in log.read_text()
    assert wait_for(lambda: current(home) == "vendor/b:free")


def test_keepalive_only_then_error_fails_over(env):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = ("events", [": OPENROUTER PROCESSING\n\n", 0.2,
                                               ": OPENROUTER PROCESSING\n\n", OVERLOADED])
    up.behavior["vendor/b:free"] = "stream"
    status, body = post(base, "vendor/a:free", stream=True)
    assert status == 200 and '"model":"vendor/b:free"' in body.decode()
    assert up.posts() == ["vendor/a:free", "vendor/b:free"]


def test_finish_reason_error_fails_over(env):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = ("events", [ROLE, ev({"choices": [{"index": 0, "delta": {}, "finish_reason": "error",
                                                                        "native_finish_reason": "error"}]})])
    up.behavior["vendor/b:free"] = "stream"
    status, body = post(base, "vendor/a:free", stream=True)
    assert '"model":"vendor/b:free"' in body.decode() and "finish_reason" not in body.decode()
    assert "[proxy] FAIL vendor/a:free in-stream" in log.read_text()


def test_stream_without_any_content_fails_over(env):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = ("events", [ROLE, ev({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
                                               ev({"choices": [], "usage": {"total_tokens": 5}}), "data: [DONE]\n\n"])
    up.behavior["vendor/b:free"] = "stream"
    status, body = post(base, "vendor/a:free", stream=True)
    assert '"model":"vendor/b:free"' in body.decode()
    assert "stream ended without content" in log.read_text()


def test_error_after_content_passed_through_and_cooled_down(env):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = ("events", [ROLE, ev({"model": "vendor/a:free", "choices": [
        {"index": 0, "delta": {"content": "Hel"}}]}), 0.1, OVERLOADED, "data: [DONE]\n\n"])
    status, body = post(base, "vendor/a:free", stream=True)
    text = body.decode()
    assert status == 200 and "Hel" in text and "temporarily overloaded" in text   # passed through
    assert up.posts() == ["vendor/a:free"]                                        # no failover possible
    assert fp.cooldown.get("vendor/a:free", 0) > time.time()
    assert "[proxy] MIDERR vendor/a:free 502" in log.read_text()
    assert wait_for(lambda: "miderr" in next(
        (line for line in reversed(log.read_text().splitlines()) if "END #" in line), ""
    ))


def test_reasoning_or_tool_call_delta_counts_as_content(env):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = ("events", [ROLE, ev({"choices": [{"index": 0, "delta": {"reasoning": "hmm"}}]}),
                                               OVERLOADED])
    status, body = post(base, "vendor/a:free", stream=True)
    assert "hmm" in body.decode() and up.posts() == ["vendor/a:free"]
    s = fp.StreamScan(sse=True)
    s.feed(ROLE.encode() + ev({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1"}]}}]}).encode())
    assert s.content and not s.error


def test_non_stream_200_with_error_body_fails_over(env):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = (200, {"error": {"message": "Provider returned error", "code": 429}})
    status, body = post(base, "vendor/a:free")
    assert status == 200 and json.loads(body)["model"] == "vendor/b:free"
    assert up.posts() == ["vendor/a:free", "vendor/b:free"]
    assert "[proxy] FAIL vendor/a:free in-200 429 Provider returned error" in log.read_text()


def test_non_stream_200_without_choices_fails_over(env):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = (200, {"id": "x", "choices": []})
    status, body = post(base, "vendor/a:free")
    assert json.loads(body)["model"] == "vendor/b:free"
    assert "response without choices" in log.read_text()


def test_in_stream_daily_limit_is_fatal(env):
    up, base, home, log = env
    up.behavior["vendor/a:free"] = ("events", [ev({"error": {"message": "Rate limit exceeded: free-models-per-day",
                                                             "code": 429}})])
    status, body = post(base, "vendor/a:free", stream=True)
    assert status == 429 and "free-models-per-day" in body.decode()
    assert up.posts() == ["vendor/a:free"] and "vendor/a:free" not in fp.cooldown
    assert "[proxy] FATAL vendor/a:free in-stream 429" in log.read_text()


def test_all_models_fail_in_stream_returns_last_error(env):
    up, base, home, log = env
    for m in ("vendor/a:free", "vendor/b:free", "vendor/c:free"):
        up.behavior[m] = ("events", [ROLE, ev({"error": {"message": f"overloaded {m}", "code": 503}})])
    status, body = post(base, "vendor/a:free", stream=True)
    assert status == 503
    err = json.loads(body)["error"]
    assert "overloaded vendor/c:free" in err["message"] and err["code"] == 503
    assert len(up.posts()) == 3


def test_ttfb_counts_until_first_real_content(env):
    """Role-only delta arrives at once, then only keepalives: that is no content -> TTFB."""
    up, base, home, log = env
    fp.TTFB = 1
    up.behavior["vendor/a:free"] = ("events", [ROLE] + [": OPENROUTER PROCESSING\n\n", 0.2] * 15)
    up.behavior["vendor/b:free"] = "stream"
    t0 = time.time()
    status, body = post(base, "vendor/a:free", stream=True)
    assert '"model":"vendor/b:free"' in body.decode() and time.time() - t0 < 3.5
    assert "[proxy] FAIL vendor/a:free ttfb>1s" in log.read_text()


def test_stream_scan_unit():
    s = fp.StreamScan(sse=True)
    s.feed(b": OPENROUTER PROCESSING\r\n\r\n" + ROLE.encode()[:10])
    assert not s.content and not s.error
    s.feed(ROLE.encode()[10:] + b'data: {"error":{"message":"boom","code":"502","metadata":{"raw":"nv down"}}}\n')
    assert not s.error            # event not complete yet
    s.feed(b"\n")
    assert s.error == ("boom (nv down)", "502") and not s.content
    s = fp.StreamScan(sse=True)
    s.feed(b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n')
    s.feed(b'data: {"error":{"message":"late"}}\n\n')
    assert s.content and s.error is None and s.mid_errors == [("late", None)]
    j = fp.StreamScan(sse=False)
    j.feed(b"\n  \n")
    assert not j.started
    j.feed(b'{"choices":[{"message":{"content":"ok"}}]}')
    j.finish()
    assert j.started and j.content and not j.error
    j = fp.StreamScan(sse=False)
    j.feed(b'{"data":[1]}')
    j.finish()
    assert j.error == ("response without choices", None)
    j = fp.StreamScan(sse=False, chat=False)   # e.g. /embeddings: no choices is fine
    j.feed(b'{"data":[1]}')
    j.finish()
    assert j.content
