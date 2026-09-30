#!/usr/bin/env python3
"""Local OpenAI-compatible proxy for OpenRouter with model failover.

On an API error before the response starts streaming (429/400/403/404/5xx,
timeouts), the request is retried on the next model from models.txt, the
failed model is put on cooldown, and the rotator state/settings are switched
to the model that worked.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from logging.handlers import RotatingFileHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rotate as r  # noqa: E402

UPSTREAM = os.environ.get("QWEN_ROT_UPSTREAM", "https://openrouter.ai/api/v1")
PORT = int(os.environ.get("QWEN_ROT_PROXY_PORT", "18790"))
COOLDOWN = int(os.environ.get("QWEN_ROT_COOLDOWN", "600"))
TIMEOUT = int(os.environ.get("QWEN_ROT_TIMEOUT", "120"))
RETRY_CODES = {400, 403, 404, 408, 409, 413, 422, 429, 500, 502, 503, 504, 520, 522, 524, 529}
FATAL_MARKERS = ("free-models-per-day", "insufficient credits", "Invalid API key", "No auth credentials")
LOG = Path(os.environ.get("QWEN_ROT_PROXY_LOG", str(Path.home() / ".qwen" / "rotator" / "failover.log")))

# failover.log rotates: 10 MB x (1 + 4 backups) = 50 MB max
LOG_MAX_BYTES = int(os.environ.get("QWEN_ROT_LOG_MAX_BYTES", str(10 * 1024 * 1024)))
LOG_BACKUPS = int(os.environ.get("QWEN_ROT_LOG_BACKUPS", "4"))

lock = threading.Lock()
cooldown: dict[str, float] = {}
_logger: logging.Logger | None = None
_logger_key: tuple | None = None


def _get_logger() -> logging.Logger:
    global _logger, _logger_key
    key = (str(LOG), LOG_MAX_BYTES, LOG_BACKUPS)
    if _logger is None or _logger_key != key:
        lg = logging.getLogger("qwen-rot-proxy")
        for h in list(lg.handlers):
            lg.removeHandler(h)
            h.close()
        Path(LOG).parent.mkdir(parents=True, exist_ok=True)
        h = RotatingFileHandler(LOG, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        lg.addHandler(h)
        lg.setLevel(logging.INFO)
        lg.propagate = False
        _logger, _logger_key = lg, key
    return _logger


def log(msg: str) -> None:
    if sys.stderr.isatty():  # under systemd nothing goes to the journal
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", file=sys.stderr, flush=True)
    try:
        _get_logger().info(msg)
    except OSError:
        pass


def models() -> list[str]:
    return [m for m in r.load_models(r.DEFAULT_MODELS, False) if "/" in m]


def candidates(first: str) -> list[str]:
    ms = models()
    if first in ms:
        i = ms.index(first)
        order = ms[i:] + ms[:i]
    else:
        order = [first] + ms
    now = time.time()
    fresh = [m for m in order if cooldown.get(m, 0) <= now]
    cooled = [m for m in order if cooldown.get(m, 0) > now]
    return fresh + cooled  # cooled ones only as last resort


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

    def _stream(self, resp) -> None:
        self.send_response(resp.status)
        for k, v in resp.headers.items():
            if k.lower() in ("content-length", "transfer-encoding", "connection", "content-encoding"):
                continue
            self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        while True:
            chunk = resp.read1(65536)
            if not chunk:
                break
            self.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
            self.wfile.flush()
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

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
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            payload = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            payload = None
        if not isinstance(payload, dict) or "model" not in payload:
            return self._forward_raw(raw)
        first = payload["model"]
        last_code, last_body = 502, b'{"error":{"message":"no model answered"}}'
        tried = 0
        for model in candidates(first):
            tried += 1
            payload["model"] = model
            body = json.dumps(payload).encode()
            req = urllib.request.Request(self._url(), data=body, headers=self._headers(len(body)), method="POST")
            try:
                resp = urllib.request.urlopen(req, timeout=TIMEOUT)
            except urllib.error.HTTPError as e:
                last_code, last_body = e.code, e.read()
                text = last_body.decode("utf-8", "replace")
                if any(m.lower() in text.lower() for m in FATAL_MARKERS) or e.code in (401, 402):
                    log(f"FATAL {model} {e.code} {text[:200]}")
                    break
                if e.code not in RETRY_CODES:
                    break
                cooldown[model] = time.time() + COOLDOWN
                log(f"FAIL {model} {e.code} {text[:200]} -> next")
                continue
            except Exception as e:  # noqa: BLE001 (timeouts, connection errors)
                last_code = 504
                last_body = json.dumps({"error": {"message": f"{model}: {e}"}}).encode()
                cooldown[model] = time.time() + COOLDOWN
                log(f"FAIL {model} {e} -> next")
                continue
            with resp:
                cooldown.pop(model, None)
                if model != first:
                    log(f"OK {model} (after {tried - 1} failed, asked {first})")
                    threading.Thread(target=switch_to, args=(model,), daemon=True).start()
                try:
                    self._stream(resp)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            return
        self._send_error_body(last_code, last_body)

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
    log(f"failover proxy on 127.0.0.1:{PORT} -> {UPSTREAM}")
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
