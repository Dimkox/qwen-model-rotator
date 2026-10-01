#!/usr/bin/env python3
"""Local OpenAI-compatible proxy for OpenRouter with model failover.

Every chat request is tried on the models from models.txt in file order,
starting from the TOP (best model first) and skipping models on cooldown;
the model the client asked for does not change the order. On an API error
before the response starts (429/400/403/404/5xx, connect errors, or no
first byte within QWEN_ROT_TTFB seconds) the next model is tried and the
failed one is put on cooldown. The model that answered is written back to
settings.json, so settings return to a better model once its cooldown ends.

Once streaming has started a failover is no longer possible: if upstream
stalls for QWEN_ROT_IDLE seconds the client stream is closed with an error
event, and the model goes on cooldown.
"""
from __future__ import annotations

import itertools
import json
import os
import re
import select
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rotate as r  # noqa: E402
import rotlog  # noqa: E402

UPSTREAM = os.environ.get("QWEN_ROT_UPSTREAM", "https://openrouter.ai/api/v1")
PORT = int(os.environ.get("QWEN_ROT_PROXY_PORT", "18790"))
COOLDOWN = int(os.environ.get("QWEN_ROT_COOLDOWN", "600"))
TIMEOUT = int(os.environ.get("QWEN_ROT_TIMEOUT", "120"))  # GET / non-chat passthrough
TTFB = float(os.environ.get("QWEN_ROT_TTFB", "90"))  # headers + first real data, else next model
IDLE = float(os.environ.get("QWEN_ROT_IDLE", "120"))  # max gap between real data once streaming
RETRY_CODES = {400, 403, 404, 408, 409, 413, 422, 429, 500, 502, 503, 504, 520, 522, 524, 529}
FATAL_MARKERS = ("free-models-per-day", "insufficient credits", "Invalid API key", "No auth credentials")

lock = threading.Lock()
cooldown: dict[str, float] = {}
_ids = itertools.count(1)
active = 0  # requests in flight (visible in logs, checked by tests for stuck threads)


def log(msg: str) -> None:
    rotlog.log("proxy", msg, echo=sys.stderr.isatty())


def short(text: str, n: int = 160) -> str:
    return re.sub(r"\s+", " ", text)[:n]


def models() -> list[str]:
    return [m for m in r.load_models(r.DEFAULT_MODELS, False) if "/" in m]


def candidates(asked: str) -> list[str]:
    """models.txt order from the top; models on cooldown only as a last resort.

    The requested model does not move to the front: a client that keeps asking
    for a weak fallback model must not keep the proxy stuck on it. A requested
    model that is not in models.txt is tried only after the whole list."""
    order = models()
    if asked and asked not in order:
        order = order + [asked]
    now = time.time()
    fresh = [m for m in order if cooldown.get(m, 0) <= now]
    cooled = [m for m in order if cooldown.get(m, 0) > now]
    return fresh + cooled


def switch_to(model: str) -> None:
    try:
        with lock:
            ms = r.load_models(r.DEFAULT_MODELS, False)
            if model not in ms:
                return
            s = r.load_json(r.SETTINGS, {})
            if r.current_model(s) == model:
                return
            st = r.load_state(ms, s)
            r.rotate_to(s, ms, st, model)
        log(f"SWITCH settings -> {model}")
    except Exception as e:  # noqa: BLE001
        log(f"WARN switch failed: {e}")


class Activity:
    """Tells real data from keepalives (SSE ': comment' lines, blank lines,
    leading whitespace that OpenRouter sends while the model is still thinking)."""

    def __init__(self) -> None:
        self.carry = b""

    def feed(self, data: bytes) -> bool:
        lines = (self.carry + data).split(b"\n")
        self.carry = lines.pop()[-8192:]
        for line in lines:
            s = line.strip()
            if s and not s.startswith(b":"):
                return True
        tail = self.carry.strip()
        return bool(tail) and not tail.startswith(b":")


def _set_timeout(resp, secs: float) -> None:
    try:
        resp.fp.raw._sock.settimeout(max(0.05, secs))
    except Exception:  # noqa: BLE001 - keep the urlopen timeout then
        pass


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _headers(self, n: int | None) -> dict:
        h = {}
        for k, v in self.headers.items():
            if k.lower() in ("host", "content-length", "accept-encoding", "connection", "transfer-encoding"):
                continue
            h[k] = v
        h["Accept-Encoding"] = "identity"
        if n is not None:
            h["Content-Length"] = str(n)
        return h

    def _url(self) -> str:
        path = self.path
        if path.startswith("/v1"):
            path = path[3:]
        return UPSTREAM.rstrip("/") + path

    def _send_error_body(self, code: int, body: bytes, headers=None) -> None:
        self.send_response(code)
        ct = (headers or {}).get("Content-Type", "application/json") if headers else "application/json"
        self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _start_chunked(self, resp) -> None:
        self.send_response(resp.status)
        for k, v in resp.headers.items():
            if k.lower() in ("content-length", "transfer-encoding", "connection", "content-encoding"):
                continue
            self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _chunk(self, data: bytes) -> None:
        if data:
            self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

    def _end_chunked(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _stream(self, resp) -> None:
        self._start_chunked(resp)
        while True:
            chunk = resp.read1(65536)
            if not chunk:
                break
            self._chunk(chunk)
        self._end_chunked()

    def _client_gone(self) -> bool:
        try:
            ready, _, _ = select.select([self.connection], [], [], 0)
            if not ready:
                return False
            return self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def do_GET(self):
        req = urllib.request.Request(self._url(), headers=self._headers(None), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                self._stream(resp)
        except urllib.error.HTTPError as e:
            self._send_error_body(e.code, e.read())
        except Exception as e:  # noqa: BLE001
            self._send_error_body(502, json.dumps({"error": {"message": str(e)}}).encode())

    def do_POST(self):
        global active
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            payload = None
        if not isinstance(payload, dict) or "model" not in payload:
            return self._forward_raw(raw)
        rid = next(_ids)
        with lock:
            active += 1
        t0 = time.monotonic()
        res = {"status": 502, "model": "-", "fails": 0, "ttfb": None, "note": ""}
        try:
            msgs = payload.get("messages")
            log(f"REQ #{rid} {payload['model']} msgs={len(msgs) if isinstance(msgs, list) else '-'} "
                f"{len(raw) // 1024}KB stream={int(bool(payload.get('stream')))} active={active}")
            self._failover(rid, payload, res, t0)
        except (BrokenPipeError, ConnectionResetError):
            res["note"] += " client-gone"
        finally:
            with lock:
                active -= 1
            ttfb = f" ttfb={res['ttfb']:.1f}s" if res["ttfb"] is not None else ""
            log(f"END #{rid} {res['status']} {res['model']} {time.monotonic() - t0:.1f}s{ttfb} "
                f"fails={res['fails']}{res['note']}")

    def _failover(self, rid: int, payload: dict, res: dict, t0: float) -> None:
        asked = payload["model"]
        last_code, last_body = 502, b'{"error":{"message":"no model answered"}}'
        for model in candidates(asked):
            if res["fails"] and self._client_gone():
                res["note"] += " client-gone"
                return
            payload["model"] = model
            body = json.dumps(payload).encode()
            req = urllib.request.Request(self._url(), data=body, headers=self._headers(len(body)), method="POST")
            t_try = time.monotonic()
            try:
                resp = urllib.request.urlopen(req, timeout=TTFB)
            except urllib.error.HTTPError as e:
                last_code, last_body = e.code, e.read()
                text = last_body.decode("utf-8", "replace")
                if any(m.lower() in text.lower() for m in FATAL_MARKERS) or e.code in (401, 402):
                    log(f"FATAL {model} {e.code} {short(text, 200)} #{rid}")
                    res["note"] += " fatal"
                    break
                if e.code not in RETRY_CODES:
                    break
                cooldown[model] = time.time() + COOLDOWN
                res["fails"] += 1
                log(f"FAIL {model} {e.code} {short(text)} #{rid} -> next")
                continue
            except Exception as e:  # noqa: BLE001 (timeouts, connection errors)
                last_code = 504
                why = f"ttfb>{TTFB:g}s (no headers)" if "timed out" in str(e) else short(str(e), 120)
                last_body = json.dumps({"error": {"message": f"{model}: {why}"}}).encode()
                cooldown[model] = time.time() + COOLDOWN
                res["fails"] += 1
                log(f"FAIL {model} {why} #{rid} -> next")
                continue
            # headers are in; wait for the first real data (keepalives do not count)
            act, buf, eof, err = Activity(), [], False, None
            try:
                while True:
                    left = TTFB - (time.monotonic() - t_try)
                    if left <= 0:
                        err = f"ttfb>{TTFB:g}s"
                        break
                    _set_timeout(resp, left)
                    chunk = resp.read1(65536)
                    if not chunk:
                        eof = True
                        break
                    buf.append(chunk)
                    if act.feed(chunk):
                        break
                    if self._client_gone():
                        resp.close()
                        res["note"] += " client-gone"
                        return
            except Exception as e:  # noqa: BLE001
                err = f"ttfb>{TTFB:g}s" if isinstance(e, TimeoutError) else short(str(e) or type(e).__name__, 120)
            if err:
                resp.close()
                last_code = 504
                last_body = json.dumps({"error": {"message": f"{model}: {err}"}}).encode()
                cooldown[model] = time.time() + COOLDOWN
                res["fails"] += 1
                log(f"FAIL {model} {err} #{rid} -> next")
                continue
            cooldown.pop(model, None)
            res.update(status=resp.status, model=model, ttfb=time.monotonic() - t0)
            threading.Thread(target=switch_to, args=(model,), daemon=True).start()
            with resp:
                self._relay(rid, model, resp, buf, eof, act, res)
            return
        res["status"] = last_code
        self._send_error_body(last_code, last_body)

    def _relay(self, rid, model, resp, buf, eof, act, res) -> None:
        """Stream the answer; on an upstream stall end the stream with an error event."""
        sse = "event-stream" in (resp.headers.get("Content-Type") or "")
        self._start_chunked(resp)
        for chunk in buf:
            self._chunk(chunk)
        last_real = time.monotonic()
        problem = None
        while not eof:
            left = IDLE - (time.monotonic() - last_real)
            if left <= 0:
                problem = f"idle>{IDLE:g}s"
                break
            _set_timeout(resp, left)
            try:
                chunk = resp.read1(65536)
            except Exception as e:  # noqa: BLE001
                problem = f"idle>{IDLE:g}s" if isinstance(e, TimeoutError) else short(str(e) or type(e).__name__, 120)
                break
            if not chunk:
                break
            if act.feed(chunk):
                last_real = time.monotonic()
            self._chunk(chunk)
        if problem:
            cooldown[model] = time.time() + COOLDOWN
            res["note"] += f" stall({problem})"
            log(f"STALL {model} {problem} mid-stream #{rid}, closing client stream")
            if sse:
                err = {"error": {"message": f"qwen-rot proxy: {model} stalled mid-stream ({problem}); retry",
                                 "code": 504}}
                self._chunk(b"\n\ndata: " + json.dumps(err).encode() + b"\n\n")
        self._end_chunked()

    def _forward_raw(self, raw: bytes):
        req = urllib.request.Request(self._url(), data=raw, headers=self._headers(len(raw)), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                self._stream(resp)
        except urllib.error.HTTPError as e:
            self._send_error_body(e.code, e.read())
        except Exception as e:  # noqa: BLE001
            self._send_error_body(502, json.dumps({"error": {"message": str(e)}}).encode())


def main() -> int:
    r.set_paths(Path(os.path.expanduser(os.environ.get("QWEN_HOME", "~/.qwen"))))
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    srv.daemon_threads = True
    log(f"failover proxy on 127.0.0.1:{PORT} -> {UPSTREAM} ttfb={TTFB:g}s idle={IDLE:g}s")
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
