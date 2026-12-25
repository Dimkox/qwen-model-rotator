
"""Strict Factory rotator admission with fake upstream, no sockets or provider calls."""
import io
import json
import tempfile
import unittest
import urllib.error
from email.message import Message
from pathlib import Path
from unittest.mock import Mock, patch

import failover_proxy as fp
import sync_free_models as sync

MODELS = ("vendor/a:free", "vendor/b:free", "vendor/c:free")


def payload(model=MODELS[0], **extra):
    return {"model": model, "stream": False,
            "messages": [{"role": "user", "content": "synthetic input"}], **extra}


def make_handler(body=b"", path="/chat/completions"):
    handler = object.__new__(fp.H)
    handler.path = path
    handler.requestline = f"POST {path} HTTP/1.1"
    handler.headers = Message()
    handler.headers["Content-Length"] = str(len(body))
    handler.headers["Content-Type"] = "application/json"
    handler.rfile = io.BytesIO(body)
    handler.connection = Mock()
    handler.connection.gettimeout.return_value = None
    handler.responses = []
    handler._send_error_body = lambda code, body, headers=None: handler.responses.append((code, body))
    handler._client_gone = lambda: False
    handler._relay = lambda *args: handler.responses.append((200, b"success"))
    return handler


class FakeResponse:
    status = 200

    def __init__(self, model):
        self.headers = {"Content-Type": "application/json"}
        self.body = io.BytesIO(json.dumps({
            "model": model, "choices": [{"message": {"content": "answer"}}],
        }).encode())

    def read1(self, size):
        return self.body.read(size)

    def close(self):
        self.body.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class FactoryFreeProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.snapshot = self.root / "factory-free-models.txt"
        self.snapshot.write_text("\n".join(MODELS) + "\n")
        self.snapshot.chmod(0o600)
        self.calls = []
        self.addCleanup(patch.stopall)
        patch.object(fp, "log").start()
        patch.object(fp, "cooldown", {}).start()
        patch.object(fp, "UPSTREAM", "https://openrouter.ai/api/v1").start()
        patch.object(fp, "FACTORY_PACKET_SELECTOR", False).start()
        patch.object(fp, "FACTORY_NATIVE_EXACT", False).start()

    def configure(self):
        snapshot = fp.load_factory_free_snapshot(self.snapshot)
        patch.object(fp, "FACTORY_FREE_MODELS", snapshot).start()

    def post(self, value, path="/chat/completions"):
        body = value if isinstance(value, bytes) else json.dumps(value).encode()
        handler = make_handler(body, path)
        handler.do_POST()
        return handler

    def test_strict_snapshot_is_canonical_frozen_and_rejects_bad_file(self):
        self.assertTrue(hasattr(fp, "load_factory_free_snapshot"))
        self.configure()
        self.snapshot.write_text("vendor/paid\n")
        self.assertEqual(fp.candidates(MODELS[0]), list(MODELS))
        for bad in ("", "openrouter/free\n", "vendor/paid\n",
                    "vendor/a:free\nvendor/a:free\n", "vendor/a:x:free\n"):
            self.snapshot.write_text(bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                fp.load_factory_free_snapshot(self.snapshot)

    def test_snapshot_rejects_parent_symlink_and_writable_parent(self):
        real = self.root / "private"
        real.mkdir(mode=0o700)
        snapshot = real / "factory-free-models.txt"
        snapshot.write_text("\n".join(MODELS) + "\n")
        snapshot.chmod(0o600)
        alias = self.root / "alias"
        alias.symlink_to(real, target_is_directory=True)
        with self.assertRaises(ValueError):
            fp.load_factory_free_snapshot(alias / snapshot.name)
        real.chmod(0o777)
        with self.assertRaises(ValueError):
            fp.load_factory_free_snapshot(snapshot)

    def test_strict_post_rejects_out_of_list_and_raw_before_dispatch(self):
        self.configure()
        with patch.object(fp, "_open_upstream", side_effect=AssertionError("unexpected upstream")), \
                patch.object(fp.urllib.request, "urlopen", side_effect=AssertionError("unexpected raw upstream")):
            for body in (payload("vendor/paid"), payload("vendor/unknown:free"),
                         payload("openrouter/free"), b"broken json", b'{"messages":[]}',
                         b'{"model":"vendor/a:free","model":"vendor/paid","messages":[]}',
                         payload(models=["vendor/paid"]), payload(route="fallback"),
                         payload(plugins=[{"id": "web"}]), payload(model=[])):
                with self.subTest(body=body):
                    handler = self.post(body)
                    self.assertGreaterEqual(handler.responses[0][0], 400)

    def test_exact_packet_selector_opt_in_never_dispatches_unqualified_alias(self):
        nominal = "recursive/flint-v1.1:free"
        self.configure()
        with patch.object(fp, "_open_upstream", side_effect=AssertionError("unexpected upstream")):
            self.assertEqual(self.post(payload(nominal)).responses[0][0], 400)
        seen = []
        def fake_open(req, timeout):
            model = json.loads(req.data)["model"]
            seen.append(model)
            if len(seen) == 1:
                raise urllib.error.HTTPError(req.full_url, 429, "rate", {}, io.BytesIO(b"rate"))
            return FakeResponse(model)
        with patch.object(fp, "FACTORY_PACKET_SELECTOR", True, create=True), patch.object(fp, "_open_upstream", side_effect=fake_open):
            handler = self.post(payload(nominal))
            self.assertEqual(handler.responses, [(200, b"success")])
            self.assertEqual(seen, list(MODELS[:2]))
            self.assertNotIn(nominal, seen)
            self.assertEqual(self.post(payload("vendor/unqualified:free")).responses[0][0], 400)
            self.assertEqual(seen, list(MODELS[:2]))

    def test_native_exact_model_uses_only_requested_qualified_model(self):
        self.configure()
        nominal = fp._FACTORY_PACKET_NOMINAL
        seen = []

        def fail(req, timeout):
            seen.append(json.loads(req.data)["model"])
            raise urllib.error.HTTPError(req.full_url, 429, "rate", {}, io.BytesIO(b"rate"))

        with patch.object(fp, "FACTORY_NATIVE_EXACT", True, create=True), \
                patch.object(fp, "FACTORY_PACKET_SELECTOR", True), \
                patch.object(fp, "_open_upstream", side_effect=fail):
            self.assertEqual(self.post(payload(MODELS[-1])).responses[0][0], 429)
            self.assertEqual(seen, [MODELS[-1]])
            self.assertEqual(self.post(payload("vendor/unqualified:free")).responses[0][0], 400)
            self.assertEqual(seen, [MODELS[-1]])
            self.assertEqual(set(fp.candidates(nominal)), set(MODELS))

    def test_native_exact_success_does_not_replace_requested_model(self):
        self.configure()
        seen = []

        def fake_open(req, timeout):
            model = json.loads(req.data)["model"]
            seen.append(model)
            return FakeResponse(model)

        with patch.object(fp, "FACTORY_NATIVE_EXACT", True, create=True), \
                patch.object(fp, "_open_upstream", side_effect=fake_open):
            self.assertEqual(self.post(payload(MODELS[-1])).responses, [(200, b"success")])
            self.assertEqual(seen, [MODELS[-1]])

    def test_native_exact_positional_schema_is_the_only_new_admitted_shape(self):
        self.configure()
        schema = {"type": "json_schema", "json_schema": {"name": "getzilla_positional_edits",
            "strict": True, "schema": {"type": "object", "properties": {"edits": {"type": "array",
            "items": {"type": "object", "properties": {"path": {"type": "string"},
            "start_line": {"type": "integer"}, "end_line": {"type": "integer"},
            "new": {"type": "string"}}, "required": ["path", "start_line", "end_line", "new"],
            "additionalProperties": False}}}, "required": ["edits"], "additionalProperties": False}}}
        seen = []

        def fake_open(req, timeout):
            request = json.loads(req.data)
            seen.append(request)
            return FakeResponse(request["model"])

        with patch.object(fp, "FACTORY_NATIVE_EXACT", True), patch.object(fp, "FACTORY_PACKET_SELECTOR", True), \
                patch.object(fp, "_open_upstream", side_effect=fake_open):
            self.assertEqual(self.post(payload(MODELS[-1], response_format=schema)).responses, [(200, b"success")])
            self.assertEqual(seen, [payload(MODELS[-1], response_format=schema)])
            altered = json.loads(json.dumps(schema)); altered["json_schema"]["strict"] = 1
            for body in (payload(MODELS[-1], response_format=altered),
                         payload(MODELS[-1], response_format={"type": "json_object"}),
                         payload(MODELS[-1], response_format=schema, stream=True),
                         payload(fp._FACTORY_PACKET_NOMINAL, response_format=schema),
                         payload("vendor/unknown:free", response_format=schema)):
                with self.subTest(body=body):
                    self.assertEqual(self.post(body).responses[0][0], 400)
            self.assertEqual(len(seen), 1)
        with patch.object(fp, "FACTORY_NATIVE_EXACT", False), patch.object(fp, "_open_upstream",
                side_effect=AssertionError("unexpected upstream")):
            self.assertEqual(self.post(payload(MODELS[-1], response_format=schema)).responses[0][0], 400)

    def test_native_exact_startup_refuses_invalid_or_non_strict_mode(self):
        for env in ({"QWEN_ROT_FACTORY_NATIVE_EXACT": "1"},
                    {"QWEN_ROT_FACTORY_NATIVE_EXACT": "true", "QWEN_ROT_FACTORY_FREE_SNAPSHOT": str(self.snapshot)}):
            with self.subTest(env=env), patch.dict(fp.os.environ, env, clear=True), \
                    patch.object(fp, "ThreadingHTTPServer") as server, patch.object(fp.r, "set_paths"):
                self.assertEqual(fp.main(), 1)
                server.assert_not_called()

    def test_native_exact_startup_uses_strict_snapshot_and_preserves_packet_selector(self):
        env = {"QWEN_ROT_FACTORY_FREE_SNAPSHOT": str(self.snapshot),
               "QWEN_ROT_FACTORY_NATIVE_EXACT": "1", "QWEN_ROT_FACTORY_PACKET_SELECTOR": "1"}
        with patch.dict(fp.os.environ, env, clear=True), patch.object(fp, "ThreadingHTTPServer") as server, \
                patch.object(fp.r, "set_paths"), patch.object(fp, "FACTORY_FREE_MODELS", None), \
                patch.object(fp, "FACTORY_HTTPS_PROXY", None):
            self.assertEqual(fp.main(), 0)
            self.assertEqual(fp.candidates(MODELS[-1]), [MODELS[-1]])
            self.assertEqual(fp.candidates(fp._FACTORY_PACKET_NOMINAL), list(MODELS))
        server.return_value.serve_forever.assert_called_once_with()

    def test_strict_total_deadline_has_bounded_explicit_override(self):
        base = {"QWEN_ROT_FACTORY_FREE_SNAPSHOT": str(self.snapshot)}
        with patch.object(fp, "ThreadingHTTPServer") as server, patch.object(fp.r, "set_paths"), \
                patch.object(fp, "FACTORY_FREE_MODELS", None), patch.object(fp, "FACTORY_HTTPS_PROXY", None), \
                patch.object(fp, "_FACTORY_TOTAL_SECONDS", 60.0):
            with patch.dict(fp.os.environ, dict(base, QWEN_ROT_FACTORY_TOTAL_SECONDS="300"), clear=True):
                self.assertEqual(fp.main(), 0)
                self.assertEqual(fp._FACTORY_TOTAL_SECONDS, 300.0)
            for env in (base, dict(base, QWEN_ROT_FACTORY_TOTAL_SECONDS="540")):
                with patch.dict(fp.os.environ, env, clear=True):
                    self.assertEqual(fp.main(), 0)
                    self.assertEqual(fp._FACTORY_TOTAL_SECONDS, 540.0)
            server.reset_mock()
            for env in (
                    {"QWEN_ROT_FACTORY_TOTAL_SECONDS": "300"},
                    *(dict(base, QWEN_ROT_FACTORY_TOTAL_SECONDS=value)
                      for value in ("0", "180", "240", "299", "541", "inf", "300.0", " 300"))):
                with self.subTest(env=env), patch.dict(fp.os.environ, env, clear=True):
                    self.assertEqual(fp.main(), 1)
                    server.assert_not_called()

    def test_packet_selector_refuses_without_strict_snapshot(self):
        with patch.dict("os.environ", {"QWEN_ROT_FACTORY_PACKET_SELECTOR": "1"}, clear=True), patch.object(fp, "ThreadingHTTPServer") as server:
            self.assertEqual(fp.main(), 1)
            server.assert_not_called()

    def test_packet_selector_startup_refuses_invalid_mode_and_loads_exact_opt_in(self):
        base = {"QWEN_ROT_FACTORY_FREE_SNAPSHOT": str(self.snapshot)}
        with patch.object(fp, "ThreadingHTTPServer") as server:
            with patch.dict("os.environ", dict(base, QWEN_ROT_FACTORY_PACKET_SELECTOR="true"), clear=True):
                self.assertEqual(fp.main(), 1)
                server.assert_not_called()
            with patch.dict("os.environ", dict(base, QWEN_ROT_FACTORY_PACKET_SELECTOR="1"), clear=True), patch.object(fp.r, "set_paths"), patch.object(fp, "FACTORY_FREE_MODELS", None), patch.object(fp, "FACTORY_HTTPS_PROXY", None):
                self.assertEqual(fp.main(), 0)
                self.assertTrue(fp.FACTORY_PACKET_SELECTOR)
                self.assertEqual(fp.FACTORY_FREE_MODELS, MODELS)

    def test_strict_routes_refuse_get_and_nonchat_before_dispatch(self):
        self.configure()
        with patch.object(fp, "_open_upstream", side_effect=AssertionError("unexpected upstream")), \
                patch.object(fp.urllib.request, "urlopen", side_effect=AssertionError("unexpected raw upstream")):
            for path in ("/models", "/chat/completions?x=1", "/v1/embeddings"):
                self.assertGreaterEqual(self.post(payload(), path).responses[0][0], 400)
            handler = make_handler(path="/models")
            handler.do_GET()
            self.assertGreaterEqual(handler.responses[0][0], 400)

    def test_strict_parsed_request_rejects_noncanonical_target(self):
        self.configure()
        body = json.dumps(payload()).encode()
        with patch.object(fp, "_open_upstream", return_value=FakeResponse(MODELS[0])) as upstream:
            for target in ("//chat/completions", "///v1/chat/completions"):
                with self.subTest(target=target):
                    handler = make_handler(body)
                    header = f"Content-Length: {len(body)}\r\nContent-Type: application/json\r\n\r\n"
                    handler.raw_requestline = f"POST {target} HTTP/1.1\r\n".encode()
                    handler.rfile = io.BytesIO(header.encode() + body)
                    self.assertTrue(handler.parse_request())
                    handler.do_POST()
                    self.assertEqual(handler.responses[0][0], 400)
            upstream.assert_not_called()

    def test_strict_upstream_headers_are_only_required_fields(self):
        self.configure()
        body = json.dumps(payload()).encode()
        handler = make_handler(body)
        handler.headers.replace_header("Content-Type", "text/plain")
        handler.headers["Authorization"] = "Bearer synthetic"
        handler.headers["Cookie"] = "local=synthetic"
        handler.headers["Proxy-Authorization"] = "synthetic"
        handler.headers["X-Local-Only"] = "synthetic"
        with patch.object(fp, "_open_upstream", return_value=FakeResponse(MODELS[0])) as upstream:
            handler.do_POST()
        req = upstream.call_args.args[0]
        headers = {key.lower(): value for key, value in req.header_items()}
        self.assertEqual(headers, {
            "authorization": "Bearer synthetic", "content-type": "application/json",
            "accept-encoding": "identity", "content-length": str(len(req.data)),
        })

    def test_strict_chunked_response_has_single_generated_headers(self):
        self.configure()
        handler = make_handler()
        handler.request_version = "HTTP/1.1"
        handler.command = "POST"
        handler.wfile = io.BytesIO()
        response = FakeResponse(MODELS[0])
        response.headers.update({"Date": "Wed, 23 Dec 2026 20:00:00 GMT", "Server": "synthetic"})
        handler._start_chunked(response)
        raw_head = handler.wfile.getvalue().split(b"\r\n\r\n", 1)[0].lower()
        self.assertEqual(raw_head.count(b"\r\ndate:"), 1)
        self.assertEqual(raw_head.count(b"\r\nserver:"), 1)
        self.assertEqual(raw_head.count(b"\r\ntransfer-encoding: chunked"), 1)
        self.assertIn(b"\r\ncontent-type: application/json", raw_head)

    def test_strict_raw_forward_is_disabled_at_the_boundary(self):
        self.configure()
        handler = make_handler()
        with patch.object(fp.urllib.request, "urlopen", side_effect=AssertionError("unexpected upstream")) as upstream:
            handler._forward_raw(b"raw")
        upstream.assert_not_called()
        self.assertGreaterEqual(handler.responses[0][0], 400)

    def test_invalid_startup_profile_refuses_before_binding(self):
        self.snapshot.write_text("openrouter/free\n")
        with patch.dict(fp.os.environ, {"QWEN_ROT_FACTORY_FREE_SNAPSHOT": str(self.snapshot)}, clear=True), \
                patch.object(fp, "ThreadingHTTPServer") as server, \
                patch.object(fp.r, "set_paths") as qwen_paths, \
                patch.object(fp.sys, "stderr", io.StringIO()):
            self.assertEqual(fp.main(), 1)
        server.assert_not_called()
        qwen_paths.assert_not_called()

    def test_strict_startup_refuses_alternate_upstream_before_binding(self):
        for endpoint in ("https://example.invalid/api/v1", "http://openrouter.ai/api/v1",
                         "https://openrouter.ai/api/v2", "https://openrouter.ai.evil.invalid/api/v1"):
            with self.subTest(endpoint=endpoint), patch.object(fp, "UPSTREAM", endpoint), \
                    patch.dict(fp.os.environ, {"QWEN_ROT_FACTORY_FREE_SNAPSHOT": str(self.snapshot)}, clear=True), \
                    patch.object(fp, "ThreadingHTTPServer") as server, \
                    patch.object(fp.sys, "stderr", io.StringIO()):
                self.assertEqual(fp.main(), 1)
            server.assert_not_called()

    def test_legacy_malformed_post_still_uses_legacy_raw_forward(self):
        handler = make_handler(b"not-json")
        with patch.object(fp, "FACTORY_FREE_MODELS", None), patch.object(handler, "_forward_raw") as raw:
            handler.do_POST()
        raw.assert_called_once_with(b"not-json")

    def test_strict_direct_upstream_refuses_alternate_request_url(self):
        self.configure()
        request = fp.urllib.request.Request("https://example.invalid/chat/completions", data=b"{}")
        with patch.object(fp.urllib.request, "build_opener") as opener, self.assertRaises(ValueError):
            fp._open_upstream(request, timeout=1)
        opener.assert_not_called()

    def test_valid_strict_startup_loads_once(self):
        with patch.object(fp, "FACTORY_FREE_MODELS", None), \
                patch.dict(fp.os.environ, {"QWEN_ROT_FACTORY_FREE_SNAPSHOT": str(self.snapshot)}, clear=True), \
                patch.object(fp, "ThreadingHTTPServer") as server, \
                patch.object(fp.r, "set_paths"), \
                patch.object(fp, "load_factory_free_snapshot", wraps=fp.load_factory_free_snapshot) as loader:
            self.assertEqual(fp.main(), 0)
            self.snapshot.write_text("vendor/paid\n")
            self.assertEqual(fp.candidates(MODELS[0]), list(MODELS))
        loader.assert_called_once_with(self.snapshot)
        server.return_value.serve_forever.assert_called_once_with()

    def test_strict_explicit_route_uses_only_approved_loopback_proxy(self):
        self.assertTrue(hasattr(fp, "FACTORY_HTTPS_PROXY"))
        self.configure()
        req = fp.urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=b"{}")
        inherited = {"HTTPS_PROXY": "http://example.invalid:9999", "NO_PROXY": "127.0.0.1,localhost"}
        with patch.dict(fp.os.environ, inherited, clear=True), \
                patch.object(fp.urllib.request, "ProxyHandler") as handler, \
                patch.object(fp.urllib.request, "build_opener") as opener:
            for configured, expected in ((None, {}), ("http://127.0.0.1:11080", {"https": "http://127.0.0.1:11080"})):
                with self.subTest(configured=configured), patch.object(fp, "FACTORY_HTTPS_PROXY", configured):
                    fp._open_upstream(req, timeout=1)
                    handler.assert_called_with(expected)
                    opener.return_value.open.assert_called_with(req, timeout=1)

    def test_strict_proxy_startup_allows_exact_explicit_setting(self):
        env = {"QWEN_ROT_FACTORY_FREE_SNAPSHOT": str(self.snapshot),
               "QWEN_ROT_FACTORY_HTTPS_PROXY": "http://127.0.0.1:11080",
               "NO_PROXY": "127.0.0.1,localhost"}
        with patch.dict(fp.os.environ, env, clear=True), patch.object(fp, "FACTORY_FREE_MODELS", None), \
                patch.object(fp, "FACTORY_HTTPS_PROXY", None), \
                patch.object(fp, "ThreadingHTTPServer") as server, patch.object(fp.r, "set_paths"):
            self.assertEqual(fp.main(), 0)
            self.assertEqual(fp.FACTORY_HTTPS_PROXY, env["QWEN_ROT_FACTORY_HTTPS_PROXY"])
        server.assert_called_once()

    def test_strict_proxy_startup_rejects_noncanonical_or_bypassed_proxy(self):
        for proxy, no_proxy in (("http://127.0.0.1:11081", ""), ("https://127.0.0.1:11080", ""),
                                ("http://localhost:11080", ""), ("http://example.invalid:11080", ""),
                                ("http://127.0.0.1:11080/", ""), ("", ""),
                                ("http://127.0.0.1:11080", "*")):
            env = {"QWEN_ROT_FACTORY_FREE_SNAPSHOT": str(self.snapshot),
                   "QWEN_ROT_FACTORY_HTTPS_PROXY": proxy, "NO_PROXY": no_proxy}
            with self.subTest(proxy=proxy, no_proxy=no_proxy), patch.dict(fp.os.environ, env, clear=True), \
                    patch.object(fp, "ThreadingHTTPServer") as server, patch.object(fp.sys, "stderr", io.StringIO()):
                self.assertEqual(fp.main(), 1)
            server.assert_not_called()

    def test_explicit_proxy_cannot_silently_bypass_to_direct(self):
        self.configure()
        req = fp.urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=b"{}")
        with patch.object(fp, "FACTORY_HTTPS_PROXY", "http://127.0.0.1:11080"), \
                patch.dict(fp.os.environ, {"NO_PROXY": "openrouter.ai"}, clear=True), \
                patch.object(fp.urllib.request, "build_opener") as opener, self.assertRaises(ValueError):
            fp._open_upstream(req, timeout=1)
        opener.assert_not_called()

    def test_strict_no_redirect_and_legacy_upstream_behavior(self):
        self.assertIsNone(fp._NoRedirect().redirect_request(None, None, 302, "", {}, "https://example.invalid"))
        with patch.object(fp, "FACTORY_FREE_MODELS", None), \
                patch.object(fp.urllib.request, "urlopen", return_value="legacy") as open_legacy:
            self.assertEqual(fp._open_upstream("request", timeout=7), "legacy")
        open_legacy.assert_called_once_with("request", timeout=7)

    def test_strict_upstream_attempts_only_snapshot_and_no_settings_switch(self):
        self.configure()
        def fake_open(req, timeout):
            request = json.loads(req.data)
            self.calls.append(request["model"])
            self.assertEqual(req.full_url, "https://openrouter.ai/api/v1/chat/completions")
            if len(self.calls) == 1:
                raise urllib.error.HTTPError(req.full_url, 429, "rate", {}, io.BytesIO(b"rate"))
            return FakeResponse(request["model"])

        with patch.object(fp, "_open_upstream", side_effect=fake_open), \
                patch.object(fp, "switch_to") as switch:
            handler = self.post(payload(MODELS[-1]))
        switch.assert_not_called()
        self.assertEqual(self.calls, list(MODELS[:2]))
        self.assertEqual(handler.responses, [(200, b"success")])

    def test_legacy_qwen_candidates_still_allow_requested_fallback_and_live_list(self):
        with patch.object(fp, "FACTORY_FREE_MODELS", None), \
                patch.object(fp.r, "load_models", return_value=["vendor/a:free", "openrouter/free"]):
            self.assertEqual(fp.candidates("vendor/last"), ["vendor/a:free", "openrouter/free", "vendor/last"])

    def test_updater_generates_ordered_canonical_snapshot_from_qualified_list(self):
        (self.root / "models.txt").write_text("vendor/c:free\nopenrouter/free\nvendor/a:free\nvendor/paid\n")
        (self.root / "models-openrouter.txt").write_text("")
        (self.root / "models-deny.txt").write_text("")
        sync.sync(self.root, models=list(MODELS) + ["vendor/bad:x:free"], factory_free_snapshot=True)
        self.assertEqual(self.snapshot.read_text().splitlines(), [MODELS[2], MODELS[0], MODELS[1]])
        self.assertIn("openrouter/free", (self.root / "models.txt").read_text())
        self.assertIn("vendor/paid", (self.root / "models.txt").read_text())

    def test_default_update_does_not_change_factory_snapshot(self):
        (self.root / "models.txt").write_text("openrouter/free\n")
        before = self.snapshot.read_bytes()
        sync.sync(self.root, models=list(MODELS))
        self.assertIn("openrouter/free", (self.root / "models.txt").read_text())
        self.assertEqual(self.snapshot.read_bytes(), before)

    def test_snapshot_publish_failure_rolls_back_both_lists_and_snapshot(self):
        files = {
            self.root / "models.txt": b"vendor/a:free\nopenrouter/free\n",
            self.root / "models-openrouter.txt": b"vendor/b:free\n",
            self.snapshot: b"vendor/a:free\n",
        }
        for path, body in files.items():
            path.write_bytes(body)
        original = sync.atomic_text
        def fail_snapshot(path, content):
            if path == self.snapshot:
                raise OSError("synthetic staged snapshot write failure")
            original(path, content)
        with patch.object(sync, "atomic_text", side_effect=fail_snapshot), self.assertRaises(OSError):
            sync.sync(self.root, models=list(MODELS), factory_free_snapshot=True)
        for path, body in files.items():
            self.assertEqual(path.read_bytes(), body)

    def test_unqualified_snapshot_failure_preserves_all_existing_files(self):
        files = {
            self.root / "models.txt": b"vendor/a:free\nopenrouter/free\n",
            self.root / "models-openrouter.txt": b"vendor/b:free\n",
            self.snapshot: b"vendor/a:free\n",
        }
        for path, body in files.items():
            path.write_bytes(body)
        with self.assertRaises(ValueError):
            sync.sync(self.root, models=[MODELS[0], MODELS[1], "vendor/bad:x:free"], factory_free_snapshot=True)
        for path, body in files.items():
            self.assertEqual(path.read_bytes(), body)



if __name__ == "__main__":
    unittest.main()
