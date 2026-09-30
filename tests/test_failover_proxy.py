import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import failover_proxy as fp
import rotate as r


class Upstream:
    """Fake OpenRouter. behavior[model] = (status, body) | "stream" | ("sleep", secs)."""

    def __init__(self):
        self.behavior = {}
        self.calls = []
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
                    time.sleep(b[1])
                    b = (200, None)
                if b == "stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for i in range(3):
                        chunk = f"data: {{\"model\":\"{model}\",\"i\":{i}}}\n\n".encode()
                        self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    return
                status, body = b
                if body is None:
                    body = {"model": model, "choices": [{"message": {"content": "pong"}}]}
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/api/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def posts(self):
        return [c[2] for c in self.calls if c[0] == "POST"]


@pytest.fixture
def env(qhome, monkeypatch):
    up = Upstream()
    monkeypatch.setattr(fp, "UPSTREAM", up.url)
    monkeypatch.setattr(fp, "TIMEOUT", 2)
    monkeypatch.setattr(fp, "LOG", qhome / "failover.log")
    fp.cooldown.clear()
    r.atomic_write(r.SETTINGS, r.apply_model(json.loads(r.SETTINGS.read_text()), "vendor/a:free"))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), fp.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    yield up, base, qhome
    srv.shutdown()
    up.srv.shutdown()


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
    up, base, home = env
    status, body = post(base, "vendor/a:free")
    assert status == 200 and json.loads(body)["model"] == "vendor/a:free"
    assert up.posts() == ["vendor/a:free"]
    assert up.calls[0][1] == "/api/v1/chat/completions"  # /v1 prefix mapped onto upstream path
    assert up.calls[0][3] == "Bearer k"  # auth header forwarded


@pytest.mark.parametrize("code", [400, 403, 404, 429, 500, 502, 503])
def test_retryable_error_fails_over_to_next_model(env, code):
    up, base, home = env
    up.behavior["vendor/a:free"] = (code, {"error": {"message": "upstream boom", "code": code}})
    status, body = post(base, "vendor/a:free")
    assert status == 200 and json.loads(body)["model"] == "vendor/b:free"
    assert up.posts() == ["vendor/a:free", "vendor/b:free"]
    assert fp.cooldown.get("vendor/a:free", 0) > time.time()
    assert wait_for(lambda: current(home) == "vendor/b:free")
    assert "FAIL vendor/a:free" in (home / "failover.log").read_text()


def test_skips_several_broken_models(env):
    up, base, home = env
    up.behavior["vendor/a:free"] = (429, {"error": {"message": "rate"}})
    up.behavior["vendor/b:free"] = (503, {"error": {"message": "down"}})
    status, body = post(base, "vendor/a:free")
    assert json.loads(body)["model"] == "vendor/c:free"
    assert up.posts() == ["vendor/a:free", "vendor/b:free", "vendor/c:free"]


def test_all_models_fail_returns_last_error(env):
    up, base, home = env
    for m in ("vendor/a:free", "vendor/b:free", "vendor/c:free"):
        up.behavior[m] = (429, {"error": {"message": f"rate {m}"}})
    status, body = post(base, "vendor/a:free")
    assert status == 429 and "rate vendor/c:free" in body.decode()
    assert len(up.posts()) == 3
    assert current(home) == "vendor/a:free"


def test_daily_free_limit_is_fatal_no_retry(env):
    up, base, home = env
    up.behavior["vendor/a:free"] = (429, {"error": {"message": "Rate limit exceeded: free-models-per-day"}})
    status, body = post(base, "vendor/a:free")
    assert status == 429 and "free-models-per-day" in body.decode()
    assert up.posts() == ["vendor/a:free"]
    assert "vendor/a:free" not in fp.cooldown


@pytest.mark.parametrize("code", [401, 402])
def test_auth_and_payment_errors_not_retried(env, code):
    up, base, home = env
    up.behavior["vendor/a:free"] = (code, {"error": {"message": "nope"}})
    status, _ = post(base, "vendor/a:free")
    assert status == code and up.posts() == ["vendor/a:free"]


def test_timeout_fails_over(env):
    up, base, home = env
    up.behavior["vendor/a:free"] = ("sleep", 3)
    status, body = post(base, "vendor/a:free")
    assert status == 200 and json.loads(body)["model"] == "vendor/b:free"


def test_cooled_down_model_tried_last(env):
    up, base, home = env
    fp.cooldown["vendor/a:free"] = time.time() + 600
    status, body = post(base, "vendor/a:free")
    assert json.loads(body)["model"] == "vendor/b:free"
    assert up.posts() == ["vendor/b:free"]


def test_cooldown_expires(env):
    up, base, home = env
    fp.cooldown["vendor/a:free"] = time.time() - 1
    post(base, "vendor/a:free")
    assert up.posts() == ["vendor/a:free"]


def test_unknown_model_tried_first_then_list(env):
    up, base, home = env
    up.behavior["other/x:free"] = (400, {"error": {"message": "bad"}})
    status, body = post(base, "other/x:free")
    assert json.loads(body)["model"] == "vendor/a:free"
    assert up.posts() == ["other/x:free", "vendor/a:free"]
    time.sleep(0.3)
    assert current(home) == "vendor/a:free"


def test_streaming_passthrough_after_failover(env):
    up, base, home = env
    up.behavior["vendor/a:free"] = (429, {"error": {"message": "rate"}})
    up.behavior["vendor/b:free"] = "stream"
    status, body = post(base, "vendor/a:free", stream=True)
    text = body.decode()
    assert status == 200
    assert text.count("data: ") == 3 and '"model":"vendor/b:free"' in text


def test_get_models_passthrough(env):
    up, base, home = env
    with urllib.request.urlopen(base + "/models", timeout=5) as resp:
        assert json.loads(resp.read())["data"][0]["id"] == "vendor/a:free"
    assert up.calls[-1][:2] == ("GET", "/api/v1/models")


def test_candidates_order(qhome):
    fp.cooldown.clear()
    assert fp.candidates("vendor/b:free") == ["vendor/b:free", "vendor/c:free", "vendor/a:free"]
    fp.cooldown["vendor/c:free"] = time.time() + 60
    assert fp.candidates("vendor/b:free") == ["vendor/b:free", "vendor/a:free", "vendor/c:free"]
    fp.cooldown.clear()


def test_candidates_ignore_non_openrouter_models(qhome, tmp_path, monkeypatch):
    p = tmp_path / "mixed.txt"
    p.write_text("qwen3.7-plus\nvendor/a:free\n")
    monkeypatch.setattr(r, "DEFAULT_MODELS", p)
    assert fp.candidates("vendor/a:free") == ["vendor/a:free"]


def test_log_rotates_and_stays_under_cap(tmp_path, monkeypatch):
    log = tmp_path / "failover.log"
    monkeypatch.setattr(fp, "LOG", log)
    monkeypatch.setattr(fp, "LOG_MAX_BYTES", 2000)
    monkeypatch.setattr(fp, "LOG_BACKUPS", 2)
    for i in range(500):
        fp.log(f"FAIL vendor/a:free 429 line {i} " + "x" * 40)
    files = sorted(tmp_path.glob("failover.log*"))
    assert [f.name for f in files] == ["failover.log", "failover.log.1", "failover.log.2"]
    assert all(f.stat().st_size <= 2000 for f in files)
    assert sum(f.stat().st_size for f in files) <= 3 * 2000
    assert "line 499" in log.read_text()


def test_default_log_cap_is_50mb():
    assert fp.LOG_MAX_BYTES * (fp.LOG_BACKUPS + 1) == 50 * 1024 * 1024
