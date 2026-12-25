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
event; an in-stream error is passed through. Either way the model goes on
cooldown.
"""
from __future__ import annotations

import contextvars
import http.client
import itertools
import json
import os
import queue
import re
import select
import socket
import stat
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
from sync_free_models import canonical_free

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
FACTORY_FREE_MODELS: tuple[str, ...] | None = None
FACTORY_PACKET_SELECTOR = False
FACTORY_NATIVE_EXACT = False
_FACTORY_PACKET_NOMINAL = "recursive/flint-v1.1:free"
FACTORY_HTTPS_PROXY: str | None = None
_FACTORY_APPROVED_PROXY = "http://127.0.0.1:11080"
_FACTORY_ROUTES = frozenset({"/chat/completions", "/v1/chat/completions"})
_FACTORY_REQUEST_LIMIT = 4 * 1024 * 1024
_FACTORY_DEFAULT_TOTAL_SECONDS = 540.0
_FACTORY_TOTAL_SECONDS = _FACTORY_DEFAULT_TOTAL_SECONDS
_FACTORY_DEADLINE = contextvars.ContextVar("factory_deadline", default=None)
_FACTORY_RESOLVER_SLOT = threading.BoundedSemaphore(1)


class _Deadline:
    # Timer interrupts internal HTTP framing reads that socket timeout alone cannot bound.
    def __init__(self, seconds, client_gone=None):
        self.client_gone = client_gone
        self.end = time.monotonic() + seconds
        self.lock = threading.Lock()
        self.sock = None
        self.expired = False
        self.upstream_connected = False
        self.timer = threading.Timer(seconds, self.abort)
        self.timer.daemon = True

    def __enter__(self):
        self.timer.start()
        self.token = _FACTORY_DEADLINE.set(self)
        return self

    def __exit__(self, *_args):
        self.timer.cancel()
        with self.lock:
            self.sock = None
        _FACTORY_DEADLINE.reset(self.token)

    def remaining(self, cap=float("inf")):
        left = self.end - time.monotonic()
        if self.expired or left <= 0:
            raise TimeoutError("factory_deadline_exceeded")
        return min(cap, left)

    def check_client(self):
        if self.client_gone is not None and self.client_gone():
            raise ConnectionResetError("client-gone")

    def track(self, sock):
        with self.lock:
            self.sock = sock
            try:
                self.remaining()
            except TimeoutError:
                self._shutdown()
                raise

    def _shutdown(self):
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def abort(self):
        with self.lock:
            self.expired = True
            self._shutdown()


def _factory_total_seconds(body_bytes: int) -> float:
    """One bounded total budget based on the exact admitted request size."""
    return min(_FACTORY_TOTAL_SECONDS, 300 + 120 * ((max(1, body_bytes) - 1) // 16384))


def _remaining(cap=float("inf")):
    deadline = _FACTORY_DEADLINE.get()
    return deadline.remaining(cap) if deadline is not None else cap


def _resolve(host, port, deadline):
    # getaddrinfo cannot be cancelled. A bounded wait releases the handler;
    # the daemon resolver can never dispatch a request.
    result = queue.Queue(maxsize=1)
    deadline.check_client()
    if not _FACTORY_RESOLVER_SLOT.acquire(timeout=deadline.remaining()):
        raise TimeoutError("factory_deadline_exceeded")

    def lookup():
        try:
            result.put(socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))
        except OSError as exc:
            result.put(exc)
        finally:
            _FACTORY_RESOLVER_SLOT.release()

    try:
        deadline.remaining()
        deadline.check_client()
        threading.Thread(target=lookup, daemon=True).start()
    except BaseException:
        _FACTORY_RESOLVER_SLOT.release()
        raise
    try:
        addresses = result.get(timeout=deadline.remaining())
    except queue.Empty as exc:
        raise TimeoutError("factory_deadline_exceeded") from exc
    if isinstance(addresses, OSError):
        raise addresses
    return addresses


class _DeadlineHTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        deadline = _FACTORY_DEADLINE.get()
        error = OSError("no upstream address")
        for family, socktype, proto, _, address in _resolve(self.host, self.port, deadline):
            deadline.check_client()
            sock = socket.socket(family, socktype, proto)
            try:
                deadline.track(sock)
                sock.settimeout(deadline.remaining(self.timeout))
                sock.connect(address)
                self.sock = sock
                break
            except OSError as exc:
                error = exc
                sock.close()
        else:
            raise error
        try:
            if self._tunnel_host:
                self.sock.settimeout(deadline.remaining(self.timeout))
                self._tunnel()
            host = self._tunnel_host or self.host
            self.sock = self._context.wrap_socket(self.sock, server_hostname=host,
                                                  do_handshake_on_connect=False)
            deadline.track(self.sock)
            self.sock.settimeout(deadline.remaining(self.timeout))
            self.sock.do_handshake()
            deadline.upstream_connected = True
            deadline.check_client()
            self.sock.settimeout(deadline.remaining(self.timeout))
        except BaseException:
            self.close()
            raise


class _DeadlineHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_DeadlineHTTPSConnection, req, context=self._context)



def load_factory_free_snapshot(path: Path) -> tuple[str, ...]:
    if path.anchor != "/" or ".." in path.parts or not path.name:
        raise ValueError("Factory snapshot requires an absolute normalized path")
    directories = []
    try:
        euid = os.geteuid()
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        directories.append(os.open("/", directory_flags))
        for index, component in enumerate(path.parent.parts[1:]):
            directories.append(os.open(component, directory_flags, dir_fd=directories[-1]))
            info = os.fstat(directories[-1])
            sticky_root = info.st_uid == 0 and bool(info.st_mode & stat.S_ISVTX)
            immediate = index == len(path.parent.parts) - 2
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid not in (0, euid)
                    or (info.st_mode & 0o022 and (immediate or not sticky_root))):
                raise ValueError("Factory snapshot ancestry is not trusted")
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directories[-1])
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid not in (0, os.geteuid())
                    or stat.S_IMODE(info.st_mode) & 0o077 or info.st_nlink != 1):
                raise ValueError("Factory snapshot is not a private regular file")
            raw = stream.read(65_537)
    except (OSError, AttributeError) as exc:
        raise ValueError("Factory snapshot unavailable") from exc
    finally:
        for directory in reversed(directories):
            os.close(directory)
    if len(raw) > 65_536:
        raise ValueError("Factory snapshot too large")
    try:
        names = tuple(raw.decode("ascii").splitlines())
    except UnicodeError as exc:
        raise ValueError("Factory snapshot encoding invalid") from exc
    if not 1 <= len(names) <= 128 or any(not canonical_free(name) for name in names) or len(set(names)) != len(names):
        raise ValueError("Factory snapshot requires unique canonical :free model IDs")
    return names


def _factory_requested_model(asked: object) -> bool:
    """The one opt-in logical selector does not alter the qualified upstream list."""
    return (FACTORY_FREE_MODELS is not None and canonical_free(asked)
            and (asked in FACTORY_FREE_MODELS or
                 (FACTORY_PACKET_SELECTOR and asked == _FACTORY_PACKET_NOMINAL)))


# This is a versioned wire contract, not an arbitrary structured-output
# capability. Keep native exact mode isolated from the packet selector.
_NATIVE_POSITIONAL_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "getzilla_positional_edits", "strict": True,
        "schema": {"type": "object", "properties": {"edits": {"type": "array", "items": {
            "type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"},
                "end_line": {"type": "integer"}, "new": {"type": "string"}},
            "required": ["path", "start_line", "end_line", "new"], "additionalProperties": False,
        }}}, "required": ["edits"], "additionalProperties": False},
    },
}


def _exact_native_position_format(payload):
    asked = payload["model"]
    return (FACTORY_NATIVE_EXACT and asked in FACTORY_FREE_MODELS
            and not (FACTORY_PACKET_SELECTOR and asked == _FACTORY_PACKET_NOMINAL)
            and payload.get("stream", False) is False
            and json.dumps(payload["response_format"], sort_keys=True, separators=(",", ":"), allow_nan=False)
            == json.dumps(_NATIVE_POSITIONAL_FORMAT, sort_keys=True, separators=(",", ":"), allow_nan=False))


def _factory_payload(raw: bytes) -> dict:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    def reject_constant(_value):
        raise ValueError("invalid JSON value")

    payload = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=reject_constant)
    # This dedicated Factory text-chat profile starts with the landing slot.
    # Alternate model arrays, routing overrides, plugins and tools are not in
    # this closed profile and must never reach OpenRouter.
    if (type(payload) is not dict or set(payload) - {"model", "stream", "messages", "max_tokens", "response_format"}
            or not _factory_requested_model(payload.get("model"))
            or type(payload.get("stream", False)) is not bool):
        raise ValueError("Factory profile rejected")
    if "response_format" in payload and not _exact_native_position_format(payload):
        raise ValueError("Factory response format rejected")
    messages = payload.get("messages")
    if (not isinstance(messages, list) or not messages
            or any(type(message) is not dict or set(message) != {"role", "content"}
                   or message["role"] not in ("system", "user", "assistant")
                   or not isinstance(message["content"], str) for message in messages)):
        raise ValueError("Factory messages rejected")
    if "max_tokens" in payload and (type(payload["max_tokens"]) is not int or payload["max_tokens"] <= 0):
        raise ValueError("Factory max_tokens rejected")
    return payload


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _factory_proxy_mapping(configured):
    if configured is None:
        return {}
    if configured != _FACTORY_APPROVED_PROXY:
        raise ValueError("Factory HTTPS proxy is not the approved loopback route")
    # urllib's ProxyHandler consults NO_PROXY even for an explicit mapping.
    # An explicit route must fail closed rather than silently connect directly.
    if urllib.request.proxy_bypass("openrouter.ai"):
        raise ValueError("Factory explicit HTTPS proxy would be bypassed")
    return {"https": configured}


def _open_upstream(req, *, timeout):
    if FACTORY_FREE_MODELS is not None:
        if req.get_method() != "POST" or req.full_url != "https://openrouter.ai/api/v1/chat/completions":
            raise ValueError("Factory upstream route rejected")
        # Preserve existing authorization, but never follow a strict inference
        # request to another URL or inherit an unrelated proxy environment.
        proxies = _factory_proxy_mapping(FACTORY_HTTPS_PROXY)
        handlers = [urllib.request.ProxyHandler(proxies), _NoRedirect()]
        if _FACTORY_DEADLINE.get() is not None:
            handlers.append(_DeadlineHTTPSHandler())
        return urllib.request.build_opener(*handlers).open(req, timeout=_remaining(timeout))
    return urllib.request.urlopen(req, timeout=timeout)


def log(msg: str) -> None:
    rotlog.log("proxy", msg, echo=sys.stderr.isatty())


def short(text: str, n: int = 160) -> str:
    return re.sub(r"\s+", " ", text)[:n]


def models() -> list[str]:
    if FACTORY_FREE_MODELS is not None:
        return list(FACTORY_FREE_MODELS)
    return [m for m in r.load_models(r.DEFAULT_MODELS, False) if "/" in m]


def candidates(asked: str) -> list[str]:
    """models.txt order from the top; models on cooldown only as a last resort.

    The requested model does not move to the front: a client that keeps asking
    for a weak fallback model must not keep the proxy stuck on it. A requested
    model that is not in models.txt is tried only after the whole list."""
    order = models()
    if FACTORY_FREE_MODELS is not None:
        if not _factory_requested_model(asked):
            return []
        # Native qualification binds the observed model to one exact granted ID.
        # The separately enabled packet nominal selector retains its ordered failover.
        if FACTORY_NATIVE_EXACT and not (FACTORY_PACKET_SELECTOR and asked == _FACTORY_PACKET_NOMINAL):
            return [asked]
    elif asked and asked not in order:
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


CONTENT_KEYS = ("content", "reasoning", "reasoning_content", "reasoning_details", "tool_calls",
                "function_call", "refusal")


class StreamScan:
    """Looks inside the upstream answer before anything is sent to the client.

    OpenRouter often answers HTTP 200 and then reports the real failure inside
    the body: an SSE `data: {"error": ...}` event, a choice with
    finish_reason "error", a stream that ends without any content, or (non
    streaming) a 200 JSON body with `error` / without `choices`. Until the
    first event with real content (delta content / reasoning / tool_calls)
    arrives, such a failure is still retryable on the next model.
    Keepalive comments and role-only deltas are not content."""

    def __init__(self, sse: bool, chat: bool = True) -> None:
        self.sse, self.chat = sse, chat
        self.buf = b""
        self.content = False
        self.started = False  # non-SSE: body bytes (not just whitespace) began
        self.error: tuple[str, object] | None = None  # failure before any content
        self.mid_errors: list[tuple[str, object]] = []  # failures after content

    def feed(self, data: bytes) -> None:
        if not self.sse:
            self.buf += data
            self.started = self.started or bool(data.strip())
            return
        self.buf = (self.buf + data).replace(b"\r\n", b"\n")
        while b"\n\n" in self.buf and not self.error:
            ev, self.buf = self.buf.split(b"\n\n", 1)
            self._event(ev)
        if len(self.buf) > 4 << 20:  # no event boundary in 4 MB: not SSE we understand
            self.content, self.buf = True, b""

    def finish(self) -> None:
        """Upstream closed the body."""
        if self.sse:
            if self.buf.strip() and not self.error:
                self._event(self.buf)
            self.buf = b""
            if not self.content and not self.error:
                self.error = ("stream ended without content", None)
            return
        body = self.buf.strip()
        if not body:
            self.error = ("empty response body", None)
            return
        try:
            obj = json.loads(body)
        except ValueError:
            self.content = True  # not JSON: pass it on unchanged
            return
        err = self.error_of(obj)
        if err:
            self.error = err
        elif self.chat and isinstance(obj, dict) and not obj.get("choices"):
            self.error = ("response without choices", None)
        else:
            self.content = True

    def _event(self, ev: bytes) -> None:
        datas = [ln[5:].strip() for ln in ev.split(b"\n") if ln.startswith(b"data:")]
        if not datas:
            return  # keepalive comment / event: line only
        data = b"\n".join(datas).strip()
        if data == b"[DONE]":
            if not self.content and not self.error:
                self.error = ("stream ended without content", None)
            return
        try:
            obj = json.loads(data)
        except ValueError:
            self.content = True  # unknown payload: do not block it
            return
        err = self.error_of(obj)
        if err:
            if self.content:
                self.mid_errors.append(err)
            elif not self.error:
                self.error = err
            return
        if not self.content and self.has_content(obj):
            self.content = True

    @staticmethod
    def error_of(obj) -> tuple[str, object] | None:
        if not isinstance(obj, dict):
            return None
        e = obj.get("error")
        if e:
            if isinstance(e, dict):
                msg = str(e.get("message") or json.dumps(e))
                meta = e.get("metadata")
                raw = meta.get("raw") if isinstance(meta, dict) else None
                if isinstance(raw, str) and raw and raw not in msg:
                    msg += f" ({raw})"
                return msg, e.get("code")
            return str(e), None
        for ch in obj.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            fr, nfr = ch.get("finish_reason"), ch.get("native_finish_reason")
            if fr == "error" or "error" in str(nfr or "").lower():
                ce = ch.get("error")
                if isinstance(ce, dict):
                    return str(ce.get("message") or ce), ce.get("code")
                return str(ce or f"finish_reason={fr} native={nfr}"), None
        return None

    @staticmethod
    def has_content(obj) -> bool:
        if not isinstance(obj, dict):
            return True
        for ch in obj.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            if ch.get("text"):
                return True
            d = ch.get("delta") or ch.get("message")
            if isinstance(d, dict) and any(d.get(k) for k in CONTENT_KEYS):
                return True
        return False


def _code_int(code) -> int | None:
    try:
        return int(code)
    except (TypeError, ValueError):
        return None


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
        if FACTORY_FREE_MODELS is not None:
            h = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
            authorization = self.headers.get("Authorization")
            if authorization is not None:
                h["Authorization"] = authorization
            if n is not None:
                h["Content-Length"] = str(n)
            return h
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
        deadline = _FACTORY_DEADLINE.get()
        if deadline is not None:
            self.connection.settimeout(deadline.remaining(IDLE))
            self._factory_response_started = True
        self.send_response(code)
        ct = (headers or {}).get("Content-Type", "application/json") if headers else "application/json"
        self.send_header("Content-Type", ct)
        self.send_header("Content-Length", str(len(body)))
        if deadline is not None:
            self.connection.settimeout(deadline.remaining(IDLE))
        self.end_headers()
        if deadline is not None:
            self.connection.settimeout(deadline.remaining(IDLE))
        self.wfile.write(body)

    def _start_chunked(self, resp) -> None:
        if _FACTORY_DEADLINE.get() is not None:
            self.connection.settimeout(_remaining(IDLE))
            self._factory_response_started = True
        self.send_response(resp.status)
        for k, v in resp.headers.items():
            if k.lower() in ("content-length", "transfer-encoding", "connection", "content-encoding"):
                continue
            if FACTORY_FREE_MODELS is not None and k.lower() in ("date", "server"):
                continue
            self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _chunk(self, data: bytes) -> None:
        if data:
            if _FACTORY_DEADLINE.get() is not None:
                self.connection.settimeout(_remaining(IDLE))
            self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

    def _end_chunked(self) -> None:
        if _FACTORY_DEADLINE.get() is not None:
            self.connection.settimeout(_remaining(IDLE))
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

    def _factory_refuse(self):
        self.close_connection = True
        self._send_error_body(400, b'{"error":{"code":"factory_free_profile_rejected"}}')

    def do_GET(self):
        if FACTORY_FREE_MODELS is not None:
            return self._factory_refuse()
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
        if FACTORY_FREE_MODELS is not None:
            # BaseHTTPRequestHandler normalizes a leading double slash in self.path.
            # Bind to the original parsed request target as well.
            request_parts = self.requestline.split()
            if (len(request_parts) != 3 or request_parts[1] not in _FACTORY_ROUTES
                    or self.path != request_parts[1]):
                return self._factory_refuse()
            lengths = self.headers.get_all("Content-Length") or []
            if (len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,8}", lengths[0])
                    or not 1 <= (n := int(lengths[0])) <= _FACTORY_REQUEST_LIMIT
                    or self.headers.get_all("Transfer-Encoding")):
                return self._factory_refuse()
            raw = self.rfile.read(n)
            if len(raw) != n:
                return self._factory_refuse()
            try:
                payload = _factory_payload(raw)
            except (ValueError, RecursionError):
                return self._factory_refuse()
        else:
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
            if FACTORY_FREE_MODELS is None:
                self._failover(rid, payload, res, t0)
            else:
                self._factory_response_started = False
                original_timeout = self.connection.gettimeout()
                try:
                    with _Deadline(_factory_total_seconds(len(raw)), self._client_gone):
                        self._failover(rid, payload, res, t0)
                except TimeoutError:
                    res["note"] += " factory_deadline_exceeded"
                    self.close_connection = True
                    if not self._factory_response_started:
                        # Only an unstarted response gets a short local error
                        # reserve, bounded across headers and body as well.
                        res["status"] = 504
                        try:
                            with _Deadline(0.1):
                                self._send_error_body(504, b'{"error":{"code":"factory_deadline_exceeded"}}')
                        except TimeoutError:
                            res["note"] += " local-504-timeout"
                finally:
                    try:
                        self.connection.settimeout(original_timeout)
                    except OSError:
                        self.close_connection = True
        except (BrokenPipeError, ConnectionResetError):
            res["note"] += " client-gone"
        finally:
            with lock:
                active -= 1
            ttfb = f" ttfb={res['ttfb']:.1f}s" if res["ttfb"] is not None else ""
            log(f"END #{rid} {res['status']} {res['model']} {time.monotonic() - t0:.1f}s{ttfb} "
                f"fails={res['fails']}{res['note']}")

    def _remaining_for_model(self, model, rid, res, *, headers_received=False):
        try:
            _remaining()
        except TimeoutError:
            deadline = _FACTORY_DEADLINE.get()
            if (deadline is not None and (deadline.upstream_connected or headers_received)
                    and not self._client_gone()):
                cooldown[model] = time.time() + COOLDOWN
                res["fails"] += 1
                log(f"FAIL {model} factory deadline after upstream connection #{rid}")
            raise

    def _failover(self, rid: int, payload: dict, res: dict, t0: float) -> None:
        asked = payload["model"]
        last_code, last_body = 502, b'{"error":{"message":"no model answered"}}'
        for model in candidates(asked):
            if (res["fails"] or FACTORY_FREE_MODELS is not None) and self._client_gone():
                res["note"] += " client-gone"
                return
            # A strict non-streaming model may need the whole remaining
            # generation budget before headers or the first body byte.
            # Ordinary Qwen and strict streaming retain the TTFB cap.
            ttfb = _remaining() if FACTORY_FREE_MODELS is not None and not payload.get("stream") else TTFB
            timeout = _remaining(ttfb)
            payload["model"] = model
            body = json.dumps(payload).encode()
            req = urllib.request.Request(self._url(), data=body, headers=self._headers(len(body)), method="POST")
            t_try = time.monotonic()
            deadline = _FACTORY_DEADLINE.get()
            if deadline is not None:
                deadline.upstream_connected = False
            try:
                resp = _open_upstream(req, timeout=timeout)
            except urllib.error.HTTPError as e:
                if FACTORY_FREE_MODELS is not None:
                    with e:
                        try:
                            _set_timeout(e.fp, _remaining(ttfb))
                            last_body = e.read()
                        except (OSError, http.client.HTTPException):
                            if e.code in RETRY_CODES:
                                self._remaining_for_model(model, rid, res, headers_received=True)
                            else:
                                _remaining()
                            raise
                        if e.code in RETRY_CODES:
                            self._remaining_for_model(model, rid, res, headers_received=True)
                        else:
                            _remaining()
                    last_code = e.code
                else:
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
                if FACTORY_FREE_MODELS is not None:
                    # DNS/connect or client loss is not a model failure; a
                    # silent established upstream is, even at the total deadline.
                    if self._client_gone():
                        res["note"] += " client-gone"
                        return
                    self._remaining_for_model(model, rid, res)
                last_code = 504
                why = f"ttfb>{ttfb:g}s (no headers)" if "timed out" in str(e) else short(str(e), 120)
                last_body = json.dumps({"error": {"message": f"{model}: {why}"}}).encode()
                cooldown[model] = time.time() + COOLDOWN
                res["fails"] += 1
                log(f"FAIL {model} {why} #{rid} -> next")
                continue
            # headers are in; wait for the first real content (keepalives, role-only
            # deltas do not count) and look for errors reported inside a 200 body
            try:
                self._remaining_for_model(model, rid, res, headers_received=True)
            except TimeoutError:
                resp.close()
                raise
            ct = (resp.headers.get("Content-Type") or "").lower()
            sse = "event-stream" in ct or (bool(payload.get("stream")) and "json" not in ct)
            scan = StreamScan(sse, chat="completions" in self.path)
            buf, eof, err = [], False, None
            try:
                while not (scan.content or scan.error):
                    if scan.started:  # non-stream body is arriving: generation is done
                        left = IDLE
                    else:
                        left = ttfb - (time.monotonic() - t_try)
                        if left <= 0:
                            err = f"ttfb>{ttfb:g}s"
                            break
                    _set_timeout(resp, _remaining(left))
                    chunk = resp.read1(65536)
                    _remaining()
                    if not chunk:
                        eof = True
                        scan.finish()
                        break
                    buf.append(chunk)
                    scan.feed(chunk)
                    if self._client_gone():
                        resp.close()
                        res["note"] += " client-gone"
                        return
            except Exception as e:  # noqa: BLE001
                err = f"ttfb>{ttfb:g}s" if isinstance(e, TimeoutError) else short(str(e) or type(e).__name__, 120)
            try:
                self._remaining_for_model(model, rid, res, headers_received=True)
            except TimeoutError:
                resp.close()
                raise
            if not err and scan.error:
                resp.close()
                msg, code = scan.error
                ic = _code_int(code)
                last_code = ic if ic and 400 <= ic <= 599 else 502
                last_body = json.dumps({"error": {"message": f"{model}: {msg}", "code": code}}).encode()
                where = "in-stream" if scan.sse else "in-200"
                if ic in (401, 402) or any(m.lower() in msg.lower() for m in FATAL_MARKERS):
                    log(f"FATAL {model} {where} {code} {short(msg, 200)} #{rid}")
                    res["note"] += " fatal"
                    break
                cooldown[model] = time.time() + COOLDOWN
                res["fails"] += 1
                log(f"FAIL {model} {where} {code} {short(msg)} #{rid} -> next")
                continue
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
            if FACTORY_FREE_MODELS is None:
                threading.Thread(target=switch_to, args=(model,), daemon=True).start()
            with resp:
                self._relay(rid, model, resp, buf, eof, scan, res)
            return
        _remaining()
        res["status"] = last_code
        self._send_error_body(last_code, last_body)

    def _relay(self, rid, model, resp, buf, eof, scan, res) -> None:
        """Stream the answer. No failover is possible any more: an upstream stall
        ends the stream with an error event; an in-stream error is passed through.
        Both put the model on cooldown."""
        self._start_chunked(resp)
        for chunk in buf:
            self._chunk(chunk)
        act = Activity()
        last_real = time.monotonic()
        problem = None
        seen_errors = 0

        def mid_errors():
            nonlocal seen_errors
            for msg, code in scan.mid_errors[seen_errors:]:
                cooldown[model] = time.time() + COOLDOWN
                res["note"] += " miderr"
                log(f"MIDERR {model} {code} {short(msg)} after content #{rid}, passed through")
            seen_errors = len(scan.mid_errors)

        mid_errors()
        while not eof:
            left = IDLE - (time.monotonic() - last_real)
            if left <= 0:
                problem = f"idle>{IDLE:g}s"
                break
            try:
                _set_timeout(resp, _remaining(left))
                chunk = resp.read1(65536)
                _remaining()
            except Exception as e:  # noqa: BLE001
                problem = f"idle>{IDLE:g}s" if isinstance(e, TimeoutError) else short(str(e) or type(e).__name__, 120)
                break
            if not chunk:
                scan.finish()
                mid_errors()
                break
            if act.feed(chunk):
                last_real = time.monotonic()
            scan.feed(chunk)
            self._chunk(chunk)
            mid_errors()
        if problem:
            cooldown[model] = time.time() + COOLDOWN
            res["note"] += f" stall({problem})"
            log(f"STALL {model} {problem} mid-stream #{rid}, closing client stream")
            if scan.sse:
                err = {"error": {"message": f"qwen-rot proxy: {model} stalled mid-stream ({problem}); retry",
                                 "code": 504}}
                self._chunk(b"\n\ndata: " + json.dumps(err).encode() + b"\n\n")
        self._end_chunked()

    def _forward_raw(self, raw: bytes):
        if FACTORY_FREE_MODELS is not None:
            return self._factory_refuse()
        req = urllib.request.Request(self._url(), data=raw, headers=self._headers(len(raw)), method="POST")
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                self._stream(resp)
        except urllib.error.HTTPError as e:
            self._send_error_body(e.code, e.read())
        except Exception as e:  # noqa: BLE001
            self._send_error_body(502, json.dumps({"error": {"message": str(e)}}).encode())


def main() -> int:
    global FACTORY_FREE_MODELS, FACTORY_HTTPS_PROXY, FACTORY_PACKET_SELECTOR, FACTORY_NATIVE_EXACT
    global _FACTORY_TOTAL_SECONDS
    total = os.environ.get("QWEN_ROT_FACTORY_TOTAL_SECONDS")
    _FACTORY_TOTAL_SECONDS = _FACTORY_DEFAULT_TOTAL_SECONDS
    if total is not None:
        if ("QWEN_ROT_FACTORY_FREE_SNAPSHOT" not in os.environ
                or re.fullmatch(r"[0-9]{3}", total) is None
                or not 300 <= int(total) <= 540):
            print("Factory total deadline requires strict profile and 300..540 seconds", file=sys.stderr)
            return 1
        _FACTORY_TOTAL_SECONDS = float(total)
    exact = os.environ.get("QWEN_ROT_FACTORY_NATIVE_EXACT")
    if exact is not None and (exact != "1" or "QWEN_ROT_FACTORY_FREE_SNAPSHOT" not in os.environ):
        print("Factory native exact mode requires strict Factory profile", file=sys.stderr)
        return 1
    FACTORY_NATIVE_EXACT = exact == "1"
    selector = os.environ.get("QWEN_ROT_FACTORY_PACKET_SELECTOR")
    if selector is not None and (selector != "1" or "QWEN_ROT_FACTORY_FREE_SNAPSHOT" not in os.environ):
        print("Factory packet selector requires strict Factory profile", file=sys.stderr)
        return 1
    FACTORY_PACKET_SELECTOR = selector == "1"
    if "QWEN_ROT_FACTORY_FREE_SNAPSHOT" in os.environ:
        try:
            if UPSTREAM.rstrip("/") != "https://openrouter.ai/api/v1":
                raise ValueError("Factory profile requires the configured OpenRouter HTTPS endpoint")
            proxy = os.environ.get("QWEN_ROT_FACTORY_HTTPS_PROXY")
            _factory_proxy_mapping(proxy)
            FACTORY_FREE_MODELS = load_factory_free_snapshot(Path(os.environ["QWEN_ROT_FACTORY_FREE_SNAPSHOT"]))
            FACTORY_HTTPS_PROXY = proxy
        except ValueError as exc:
            print(f"Factory free profile refused: {exc}", file=sys.stderr)
            return 1
    r.set_paths(Path(os.path.expanduser(os.environ.get("QWEN_HOME", "~/.qwen"))))
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    srv.daemon_threads = True
    log(f"failover proxy on 127.0.0.1:{PORT} -> {UPSTREAM} ttfb={TTFB:g}s idle={IDLE:g}s")
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
