"""Factory strict end-to-end deadline regressions, without provider calls."""
import http.client
import io
import json
import socket
import threading
import time
import unittest
import urllib.error
from unittest.mock import patch

from test_factory_free_profile import MODELS, FakeResponse, make_handler, payload

import failover_proxy as fp


class FactoryDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.object(fp, "FACTORY_FREE_MODELS", MODELS).start()
        patch.object(fp, "_FACTORY_TOTAL_SECONDS", 60.0).start()
        patch.object(fp, "log").start()
        patch.object(fp, "cooldown", {}).start()
        self.now = 100.0
        self.clock = patch.object(fp.time, "monotonic", side_effect=lambda: self.now)
        self.clock.start()

    def post(self):
        handler = make_handler(json.dumps(payload()).encode())
        handler.do_POST()
        return handler

    def test_expired_first_attempt_does_not_dispatch_second(self):
        calls = []

        def upstream(req, timeout):
            calls.append(timeout)
            self.now += 61
            raise TimeoutError("slow upstream")

        with patch.object(fp, "_open_upstream", side_effect=upstream):
            handler = self.post()
        self.assertEqual(len(calls), 1)
        self.assertLessEqual(calls[0], 60)
        self.assertEqual(handler.responses[0][0], 504)
        self.assertIn(b"factory_deadline_exceeded", handler.responses[0][1])
        self.assertEqual(fp.cooldown, {}, "expired absolute deadline is not a provider failure")

    def test_connected_model_silent_until_deadline_cools_down_for_next_request(self):
        calls = []

        def upstream(req, **_kwargs):
            model = json.loads(req.data)["model"]
            calls.append(model)
            if model == MODELS[0]:
                fp._FACTORY_DEADLINE.get().upstream_connected = True
                self.now += 61
                raise TimeoutError("slow upstream")
            return FakeResponse(model)

        with patch.object(fp, "_open_upstream", side_effect=upstream):
            self.assertEqual(self.post().responses[0][0], 504)
            self.assertEqual(self.post().responses, [(200, b"success")])
        self.assertEqual(calls, [MODELS[0], MODELS[1]])

    def test_model_silent_after_headers_cools_down_for_next_request(self):
        calls = []
        slow = FakeResponse(MODELS[0])

        def read(_size):
            self.now += 61
            raise TimeoutError("body stalled")

        def upstream(req, **_kwargs):
            model = json.loads(req.data)["model"]
            calls.append(model)
            return slow if model == MODELS[0] else FakeResponse(model)

        with patch.object(slow, "read1", side_effect=read), patch.object(fp, "_open_upstream", side_effect=upstream):
            self.assertEqual(self.post().responses[0][0], 504)
            self.assertEqual(self.post().responses, [(200, b"success")])
        self.assertEqual(calls, [MODELS[0], MODELS[1]])

    def test_retryable_error_body_deadline_cools_model_for_next_request(self):
        calls = []
        test = self

        class SlowErrorBody(io.BytesIO):
            def read(self, *args):
                test.now += 61
                return super().read(*args)

        def upstream(req, **_kwargs):
            model = json.loads(req.data)["model"]
            calls.append(model)
            if model == MODELS[0]:
                raise urllib.error.HTTPError(req.full_url, 429, "slow error",
                                             {}, SlowErrorBody(b"retry"))
            return FakeResponse(model)

        with patch.object(fp, "_open_upstream", side_effect=upstream):
            self.assertEqual(self.post().responses[0][0], 504)
            self.assertEqual(self.post().responses, [(200, b"success")])
        self.assertEqual(calls, [MODELS[0], MODELS[1]])

    def test_error_body_deadline_after_client_loss_does_not_cool_model(self):
        handler = make_handler(json.dumps(payload()).encode())
        disconnected = False
        test = self

        class SlowErrorBody(io.BytesIO):
            def read(self, *args):
                nonlocal disconnected
                disconnected = True
                test.now += 61
                return super().read(*args)

        handler._client_gone = lambda: disconnected
        error = urllib.error.HTTPError("https://example.invalid", 429, "slow error",
                                       {}, SlowErrorBody(b"retry"))
        with patch.object(fp, "_open_upstream", side_effect=error):
            handler.do_POST()
        self.assertEqual(fp.cooldown, {})

    def test_strict_request_restores_original_client_socket_timeout(self):
        peer, connection = socket.socketpair()
        self.addCleanup(peer.close)
        self.addCleanup(connection.close)
        connection.settimeout(4.0)
        handler = make_handler(json.dumps(payload()).encode())
        handler.connection = connection

        def upstream(req, **_kwargs):
            self.now += 59.85
            return FakeResponse(json.loads(req.data)["model"])

        def relay(*_args):
            connection.settimeout(fp._remaining())
            handler.responses.append((200, b"success"))

        handler._relay = relay
        with patch.object(fp, "_open_upstream", side_effect=upstream):
            handler.do_POST()
        self.assertEqual(handler.responses, [(200, b"success")])
        self.assertEqual(connection.gettimeout(), 4.0)

    def test_client_loss_before_upstream_headers_does_not_cool_down_model(self):
        handler = make_handler(json.dumps(payload()).encode())
        disconnected = False

        def upstream(_req, **_kwargs):
            nonlocal disconnected
            disconnected = True
            raise ConnectionResetError("client-gone")

        handler._client_gone = lambda: disconnected
        with patch.object(fp, "_open_upstream", side_effect=upstream):
            handler.do_POST()
        self.assertEqual(fp.cooldown, {})
        self.assertEqual(handler.responses, [])

    def test_client_loss_after_connect_at_deadline_does_not_cool_down(self):
        handler = make_handler(json.dumps(payload()).encode())
        disconnected = False

        def upstream(_req, **_kwargs):
            nonlocal disconnected
            fp._FACTORY_DEADLINE.get().upstream_connected = True
            disconnected = True
            self.now += 61
            raise TimeoutError("slow upstream")

        handler._client_gone = lambda: disconnected
        with patch.object(fp, "_open_upstream", side_effect=upstream):
            handler.do_POST()
        self.assertEqual(fp.cooldown, {})
        self.assertEqual(handler.responses, [])

    def test_retry_uses_only_remaining_budget_and_success_keeps_answer(self):
        calls = []

        def upstream(req, timeout):
            calls.append(timeout)
            if len(calls) == 1:
                self.now += 45
                raise TimeoutError("attempt timeout")
            return FakeResponse(json.loads(req.data)["model"])

        with patch.object(fp, "_open_upstream", side_effect=upstream):
            handler = self.post()
        self.assertEqual(calls, [60, 15])
        self.assertEqual(handler.responses, [(200, b"success")])

    def test_slow_nonstream_drip_cannot_reset_total_budget(self):
        response = FakeResponse(MODELS[0])
        chunks = iter([b'{"model":"vendor/a:free",', b'"choices":[', b'{"message":', b'{"content":"ok"}}]}', b""])

        def read(_size):
            self.now += 16
            return next(chunks)

        with patch.object(response, "read1", side_effect=read), patch.object(fp, "_open_upstream", return_value=response) as upstream:
            handler = self.post()
        upstream.assert_called_once()
        self.assertEqual(handler.responses[0][0], 504)
        self.assertIn(b"factory_deadline_exceeded", handler.responses[0][1])
        self.assertTrue(response.body.closed)

    def test_gone_client_never_dispatches_even_first_attempt(self):
        handler = make_handler(json.dumps(payload()).encode())
        handler._client_gone = lambda: True
        with patch.object(fp, "_open_upstream") as upstream:
            handler.do_POST()
        upstream.assert_not_called()


class AdaptiveDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.object(fp, "FACTORY_FREE_MODELS", MODELS).start()
        patch.object(fp, "log").start()
        patch.object(fp, "cooldown", {}).start()
        patch.object(fp, "TTFB", 180).start()
        self.now = 100.0
        patch.object(fp.time, "monotonic", side_effect=lambda: self.now).start()

    def post(self, size=None, **extra):
        body = json.dumps(payload(**extra)).encode()
        if size is not None:
            body += b" " * (size - len(body))
        handler = make_handler(body)
        handler.do_POST()
        return handler

    def test_strict_budget_uses_exact_received_byte_boundaries(self):
        for size, expected in ((1024, 300), (16384, 300), (16385, 420), (32768, 420),
                               (32769, 540), (43 * 1024, 540), (1048576, 540)):
            with self.subTest(size=size):
                with patch.object(fp, "_open_upstream", return_value=FakeResponse(MODELS[0])) as upstream:
                    self.assertEqual(self.post(size).responses, [(200, b"success")])
                self.assertEqual(upstream.call_args.kwargs["timeout"], expected)

    def test_43k_connected_response_after_old_330s_boundary_succeeds(self):
        def upstream(_req, timeout):
            self.assertEqual(timeout, 540)
            self.now += 400
            return FakeResponse(MODELS[0])
        with patch.object(fp, "_open_upstream", side_effect=upstream):
            self.assertEqual(self.post(43 * 1024).responses, [(200, b"success")])

    def test_explicit_ceiling_bounds_large_requests(self):
        with patch.object(fp, "_FACTORY_TOTAL_SECONDS", 375), \
                patch.object(fp, "_open_upstream", return_value=FakeResponse(MODELS[0])) as upstream:
            self.assertEqual(self.post(1048576).responses, [(200, b"success")])
        self.assertEqual(upstream.call_args.kwargs["timeout"], 375)

    def test_nonstream_generation_after_old_ttfb_succeeds(self):
        response = FakeResponse(MODELS[0])
        calls = []

        def upstream(_req, timeout):
            calls.append(timeout)
            self.now += 200
            return response

        with patch.object(fp, "_open_upstream", side_effect=upstream):
            self.assertEqual(self.post().responses, [(200, b"success")])
        self.assertEqual(calls, [300])

    def test_nonstream_retry_has_only_remaining_budget(self):
        calls = []

        def upstream(req, timeout):
            calls.append(timeout)
            if len(calls) == 1:
                self.now += 200
                raise TimeoutError("synthetic upstream failure")
            return FakeResponse(json.loads(req.data)["model"])

        with patch.object(fp, "_open_upstream", side_effect=upstream):
            self.assertEqual(self.post().responses, [(200, b"success")])
        self.assertEqual(calls, [300, 100])

    def test_legacy_and_strict_streaming_keep_ttfb_cap(self):
        for strict, stream in ((False, False), (True, True)):
            with self.subTest(strict=strict, stream=stream), \
                    patch.object(fp, "FACTORY_FREE_MODELS", MODELS if strict else None), \
                    patch.object(fp, "candidates", return_value=[MODELS[0]]), \
                    patch.object(fp, "switch_to"), \
                    patch.object(fp, "_open_upstream", return_value=FakeResponse(MODELS[0])) as upstream:
                self.assertEqual(self.post(stream=stream).responses, [(200, b"success")])
                self.assertEqual(upstream.call_args.kwargs["timeout"], 180)


class SocketDeadlineTests(unittest.TestCase):
    def test_slow_client_error_body_releases_handler_without_second_status(self):
        client, server = socket.socketpair()
        self.addCleanup(client.close)
        self.addCleanup(server.close)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        body = json.dumps(payload()).encode()
        request = (f"POST /chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                   f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode() + body
        error = urllib.error.HTTPError("https://example.invalid", 401, "synthetic",
                                       {}, io.BytesIO(b"x" * 1048576))
        thread_errors = []

        def handle():
            try:
                fp.H(server, ("local", 0), object())
            finally:
                server.close()

        def capture_thread_error(args):
            thread_errors.append(args.exc_type.__name__)

        with patch.object(fp, "FACTORY_FREE_MODELS", MODELS), \
                patch.object(fp, "_FACTORY_TOTAL_SECONDS", 0.15), \
                patch.object(fp, "active", 0), patch.object(fp, "log"), \
                patch.object(threading, "excepthook", capture_thread_error), \
                patch.object(fp, "_open_upstream", side_effect=error):
            thread = threading.Thread(target=handle, daemon=True)
            thread.start()
            try:
                client.sendall(request)
                # The client does not read any response until after the budget.
                thread.join(0.6)
                self.assertFalse(thread.is_alive(), "blocked response exceeded Factory deadline")
                self.assertEqual(fp.active, 0)
                client.settimeout(0.3)
                received = bytearray()
                while True:
                    data = client.recv(65536)
                    if not data:
                        break
                    received += data
                self.assertTrue(received.startswith(b"HTTP/1.1 401"))
                self.assertEqual(received.count(b"HTTP/1.1 "), 1)
                self.assertEqual(thread_errors, [])
            finally:
                client.close()
                thread.join(1)

    def test_stalled_dns_does_not_accumulate_resolver_threads(self):
        entered = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def blocked(*_args, **_kwargs):
            entered.set()
            release.wait(2)
            finished.set()
            return []

        with patch.object(fp.socket, "getaddrinfo", side_effect=blocked) as dns:
            try:
                with fp._Deadline(0.1) as first, self.assertRaises(TimeoutError):
                    fp._resolve("openrouter.ai", 443, first)
                self.assertTrue(entered.is_set())
                with fp._Deadline(0.2) as second, self.assertRaisesRegex(TimeoutError, "factory_deadline_exceeded"):
                    fp._resolve("openrouter.ai", 443, second)
                dns.assert_called_once()
            finally:
                release.set()
                finished.wait(1)
        # Allow the resolver's finally block to release the slot.
        self.assertTrue(fp._FACTORY_RESOLVER_SLOT.acquire(timeout=1))
        fp._FACTORY_RESOLVER_SLOT.release()

    def test_concurrent_dns_waits_for_healthy_resolver_slot(self):
        entered = threading.Event()
        release = threading.Event()
        second_started = threading.Event()
        results = {}
        errors = {}

        def lookup(host, _port, **_kwargs):
            if host == "first.invalid":
                entered.set()
                if not release.wait(1):
                    raise OSError("test release timeout")
            return [host]

        def run(host, started=None):
            try:
                with fp._Deadline(1) as deadline:
                    if started is not None:
                        started.set()
                    results[host] = fp._resolve(host, 443, deadline)
            except (OSError, RuntimeError) as exc:
                errors[host] = type(exc).__name__

        with patch.object(fp.socket, "getaddrinfo", side_effect=lookup):
            first = threading.Thread(target=run, args=("first.invalid",), daemon=True)
            second = threading.Thread(target=run, args=("second.invalid", second_started), daemon=True)
            first.start()
            try:
                self.assertTrue(entered.wait(0.5))
                second.start()
                self.assertTrue(second_started.wait(0.5))
                second.join(0.05)
                self.assertTrue(second.is_alive(), "healthy DNS slot must not be refused")
            finally:
                release.set()
                first.join(1)
                second.join(1)
        self.assertEqual(errors, {})
        self.assertEqual(results, {"first.invalid": ["first.invalid"],
                                   "second.invalid": ["second.invalid"]})

    def test_connect_tunnel_header_drip_is_bounded(self):
        listener = socket.socket()
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        stop = threading.Event()
        observed = []

        def drip():
            try:
                peer, _ = listener.accept()
                with peer:
                    observed.append(peer.recv(4096))
                    peer.sendall(b"HTTP/1.1 200 OK\r\nX-Test: ")
                    while not stop.wait(0.02):
                        peer.sendall(b"x")
            except OSError:
                pass

        worker = threading.Thread(target=drip, daemon=True)
        worker.start()
        self.addCleanup(worker.join, 1)
        self.addCleanup(stop.set)
        conn = fp._DeadlineHTTPSConnection("127.0.0.1", listener.getsockname()[1], timeout=1)
        conn.set_tunnel("openrouter.ai", 443)
        self.addCleanup(conn.close)
        start = time.monotonic()
        with fp._Deadline(0.15), self.assertRaises((OSError, http.client.HTTPException)):
            conn.connect()
        self.assertLess(time.monotonic() - start, 0.8)
        self.assertTrue(observed[0].startswith(b"CONNECT openrouter.ai:443"))

    def test_absolute_watchdog_interrupts_slow_header_read(self):
        # The peer drips bytes within the per-read idle timeout; only the
        # whole-request watchdog can stop HTTPResponse.begin().
        peer, client = socket.socketpair()
        self.addCleanup(peer.close)
        self.addCleanup(client.close)
        client.settimeout(1)
        stop = threading.Event()

        def drip():
            try:
                peer.sendall(b"HTTP/1.1 200 OK\r\nX-Test: ")
                while not stop.wait(0.02):
                    peer.sendall(b"x")
            except OSError:
                pass

        worker = threading.Thread(target=drip, daemon=True)
        worker.start()
        self.addCleanup(worker.join, 1)
        self.addCleanup(stop.set)
        start = time.monotonic()
        with fp._Deadline(0.15) as deadline:
            deadline.track(client)
            response = http.client.HTTPResponse(client)
            self.addCleanup(response.close)
            try:
                response.begin()
            except (OSError, http.client.HTTPException):
                pass
            with self.assertRaises(TimeoutError):
                deadline.remaining()
        self.assertLess(time.monotonic() - start, 0.8)


if __name__ == "__main__":
    unittest.main()
