"""SSE stream semaphore cleanup on socket errors and UIState worker resilience."""
import contextlib
import http.client
import io
import json
import socket
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from serve.api.logs import stream_logs
from serve.util.logbuf import LogBuffer
from serve.util.ui_state import UIState, stream_state


class BrokenConn:
    def __init__(self, *, timeout=None, fail_get=False, fail_restore=False):
        self.timeout = timeout
        self.fail_get = fail_get
        self.fail_restore = fail_restore
        self.set_calls = []

    def gettimeout(self):
        if self.fail_get:
            raise OSError(9, "Bad file descriptor")
        return self.timeout

    def settimeout(self, value):
        self.set_calls.append(value)
        if self.fail_restore and len(self.set_calls) >= 2:
            raise OSError(9, "Socket closed")


class BrokenWriter:
    def __init__(self, *, fail_write=True):
        self.fail_write = fail_write
        self.chunks = []

    def write(self, data):
        if self.fail_write:
            raise BrokenPipeError("peer disconnected")
        self.chunks.append(data)

    def flush(self):
        pass


class FakeHandler:
    def __init__(self, path, conn, writer, log_stop=None):
        self.path = path
        self.connection = conn
        self.wfile = writer
        self.close_connection = False
        self.server = types.SimpleNamespace(log_stop=log_stop or threading.Event())
        self.json_responses = []
        self.sse_started = False

    def _json(self, status, body):
        self.json_responses.append((status, body))

    def _sse(self):
        self.sse_started = True


class FakeService:
    def __init__(self):
        self.status_lock = threading.Lock()
        self.status = {}
        self.live_reqs = {}
        self.loading = False
        self.requests_done = 0
        self.waiting = []
        self.engine = types.SimpleNamespace(asleep=False)

    def loaded(self):
        return True


class FakeRouter:
    def __init__(self, metrics_fn=None):
        self.cv = threading.Condition()
        self.current = FakeService()
        self.services = [self.current]
        self.queue = []
        self.swap = None
        self.registry = None
        self._metrics_fn = metrics_fn or (lambda svc, include_slots=False: {"ok": True, "slots": []})

    def shown(self):
        return self.current

    def metrics(self, svc, include_slots=False, combined=False):
        return self._metrics_fn(svc, include_slots=include_slots)


def assert_all_slots_available(tc, sem, limit=8):
    acquired = 0
    try:
        for _ in range(limit):
            tc.assertTrue(sem.acquire(blocking=False), f"leaked semaphore slot after {acquired} acquires")
            acquired += 1
        tc.assertFalse(sem.acquire(blocking=False))
    finally:
        for _ in range(acquired):
            sem.release()


class LogStreamSemaphore(unittest.TestCase):
    def test_releases_slot_when_gettimeout_raises_oserror(self):
        logs = LogBuffer()
        for _ in range(10):
            conn = BrokenConn(fail_get=True)
            handler = FakeHandler("/api/logs/stream", conn, BrokenWriter())
            stream_logs(handler, logs)
            self.assertEqual(handler.json_responses, [])
            self.assertEqual(conn.set_calls, [])
        assert_all_slots_available(self, logs.clients)

    def test_releases_slot_when_finally_settimeout_raises_oserror(self):
        logs = LogBuffer()
        for _ in range(10):
            conn = BrokenConn(timeout=12.0, fail_restore=True)
            handler = FakeHandler("/api/logs/stream", conn, BrokenWriter(fail_write=True))
            stream_logs(handler, logs)
            self.assertEqual(handler.json_responses, [])
            self.assertEqual(conn.set_calls, [5, 12.0])
        assert_all_slots_available(self, logs.clients)

    def test_restores_none_timeout_when_original_socket_was_blocking(self):
        logs = LogBuffer()
        conn = BrokenConn(timeout=None)
        handler = FakeHandler("/api/logs/stream", conn, BrokenWriter(fail_write=True))
        stream_logs(handler, logs)
        self.assertEqual(conn.set_calls, [5, None])
        assert_all_slots_available(self, logs.clients)


class StateStreamSemaphore(unittest.TestCase):
    def test_releases_slot_when_gettimeout_raises_oserror(self):
        state = UIState(FakeRouter())
        self.addCleanup(state.close)
        for _ in range(10):
            conn = BrokenConn(fail_get=True)
            handler = FakeHandler("/api/state/stream", conn, BrokenWriter())
            stream_state(handler, state)
            self.assertEqual(handler.json_responses, [])
            self.assertEqual(conn.set_calls, [])
            self.assertIsNone(state.worker)
        assert_all_slots_available(self, state.clients)

    def test_releases_slot_when_finally_settimeout_raises_oserror(self):
        state = UIState(FakeRouter())
        self.addCleanup(state.close)
        for _ in range(10):
            conn = BrokenConn(timeout=15.0, fail_restore=True)
            handler = FakeHandler("/api/state/stream", conn, BrokenWriter(fail_write=True))
            stream_state(handler, state)
            self.assertEqual(handler.json_responses, [])
            self.assertEqual(conn.set_calls, [5, 15.0])
        assert_all_slots_available(self, state.clients)

    def test_restores_none_timeout_when_original_socket_was_blocking(self):
        state = UIState(FakeRouter())
        self.addCleanup(state.close)
        conn = BrokenConn(timeout=None)
        handler = FakeHandler("/api/state/stream", conn, BrokenWriter(fail_write=True))
        stream_state(handler, state)
        self.assertEqual(conn.set_calls, [5, None])
        assert_all_slots_available(self, state.clients)


class UIStateWorkerResilience(unittest.TestCase):
    def wait_version(self, state, target, timeout=3.0):
        deadline = time.monotonic() + timeout
        with state.cv:
            while state.version < target:
                remaining = deadline - time.monotonic()
                self.assertGreater(remaining, 0, f"timed out waiting for version {target} (at {state.version})")
                state.cv.wait(remaining)
            return state.frame, state.version

    def test_worker_survives_transient_metrics_exception_and_deduplicates_warning(self):
        calls = 0

        def flaky_metrics(svc, include_slots=False):
            nonlocal calls
            calls += 1
            if calls <= 2:
                raise RuntimeError("transient metrics failure")
            return {"ok": True, "calls": calls, "slots": []}

        state = UIState(FakeRouter(metrics_fn=flaky_metrics))
        self.addCleanup(state.close)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            state.start()
            frame, version = self.wait_version(state, 1)
            state.close()

        self.assertGreaterEqual(version, 1)
        self.assertTrue(frame.startswith(b"event: state\ndata: "))
        payload = json.loads(frame.removeprefix(b"event: state\ndata: "))
        self.assertEqual(payload, {"ok": True, "calls": 3, "slots": []})
        warnings = [line for line in buf.getvalue().splitlines() if "UI state update failed" in line]
        self.assertEqual(warnings, ["[server] warning: UI state update failed (transient metrics failure)"])

    def test_worker_survives_transient_key_exception(self):
        state = UIState(FakeRouter())
        self.addCleanup(state.close)
        orig_key = state._key
        failed = False

        def flaky_key():
            nonlocal failed
            if not failed:
                failed = True
                raise RuntimeError("transient key error")
            return orig_key()

        state._key = flaky_key
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            state.start()
            frame, version = self.wait_version(state, 1)
            self.assertTrue(state.worker.is_alive())
            state.close()

        self.assertGreaterEqual(version, 1)
        self.assertEqual(json.loads(frame.removeprefix(b"event: state\ndata: ")), {"ok": True, "slots": []})
        self.assertIn("[server] warning: UI state update failed (transient key error)", buf.getvalue())

    def test_start_restarts_dead_worker_and_ignores_after_close(self):
        state = UIState(FakeRouter())
        self.addCleanup(state.close)

        dead = threading.Thread(target=lambda: None, daemon=True)
        dead.start()
        dead.join(timeout=2)
        self.assertFalse(dead.is_alive())

        state.worker = dead
        state.start()
        live = state.worker
        self.assertIsNot(live, dead)
        self.assertTrue(live.is_alive())
        frame, version = self.wait_version(state, 1)
        self.assertGreaterEqual(version, 1)
        self.assertEqual(json.loads(frame.removeprefix(b"event: state\ndata: ")), {"ok": True, "slots": []})

        state.start()
        self.assertIs(state.worker, live)

        state.close()
        self.assertFalse(live.is_alive())
        state.start()
        self.assertIs(state.worker, live)


class StreamErrorFlushTests(unittest.TestCase):
    def test_stream_error_flushes_for_all_apis(self):
        from serve.handler import make_handler
        from serve.router import Router

        class CountingWriter:
            def __init__(self):
                self.chunks = []
                self.flushes = 0

            def write(self, data):
                self.chunks.append(data)

            def flush(self):
                self.flushes += 1

        router = Router([], shared=FakeService())
        Handler = make_handler(router)
        for path, expected in (
            ("/v1/chat/completions", b"data: [DONE]\n\n"),
            ("/v1/messages", b"event: error\n"),
            ("/v1/responses", b"event: error\n"),
        ):
            with self.subTest(path=path):
                h = Handler.__new__(Handler)
                h.path = path
                h.wfile = CountingWriter()
                h._stream_error({"error": {"type": "server_error", "message": "RAM critical"}})
                self.assertEqual(h.wfile.flushes, 1)
                self.assertIn(b"RAM critical", b"".join(h.wfile.chunks))
                self.assertIn(expected, b"".join(h.wfile.chunks))


class Http11KeepAliveAndDrainTests(unittest.TestCase):
    TEMPLATE = Path(__file__).resolve().parents[1] / "chat_template.jinja"

    def _start_server(self, *, batch=4, api_key="", reply="t</think>\n\n1, 2, 3."):
        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.service import Service
        from serve.util.text import ByteTokenizer

        tok = ByteTokenizer()
        eng = MockEngine(tok, [reply], batch=batch, delay_s=0.0)
        svc = Service(eng, tok, ChatTemplate.from_file(self.TEMPLATE))
        svc.api_key = api_key
        httpd = serve(svc, port=0)
        accepts = [0]
        orig_get_request = httpd.get_request

        def counting_accept():
            accepts[0] += 1
            return orig_get_request()

        httpd.get_request = counting_accept
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return httpd, httpd.server_address[1], svc, accepts

    @staticmethod
    def _sse_text(raw: bytes) -> str:
        out = []
        for line in raw.decode("utf-8").splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            obj = json.loads(line[6:])
            if "error" in obj and obj.get("type") != "response.completed":
                raise AssertionError(f"unexpected SSE error event: {obj}")
            if "choices" in obj:
                out.append(obj["choices"][0].get("delta", {}).get("content") or "")
            elif obj.get("type") == "content_block_delta":
                out.append(obj.get("delta", {}).get("text") or "")
            elif obj.get("type") == "response.output_text.delta":
                out.append(obj.get("delta") or "")
        return "".join(out)

    def test_http11_non_streaming_requests_reuse_one_connection(self):
        _, port, svc, accepts = self._start_server()
        body = json.dumps({"model": svc.model, "messages": [{"role": "user", "content": "hi"}],
                           "max_completion_tokens": 16})
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            for method, path, payload in (
                ("GET", "/health", None),
                ("POST", "/v1/chat/completions", body),
                ("GET", "/v1/models", None),
                ("POST", "/v1/chat/completions", body),
            ):
                hdrs = {"Content-Type": "application/json"} if payload is not None else {}
                conn.request(method, path, body=payload, headers=hdrs)
                resp = conn.getresponse()
                raw = resp.read()
                self.assertEqual(resp.status, 200, (method, path, raw))
                self.assertEqual(resp.version, 11, (method, path))
                self.assertIsNotNone(json.loads(raw))
        finally:
            conn.close()
        self.assertEqual(accepts[0], 1)

    def test_http11_sse_streams_use_chunked_encoding_and_keep_connection_alive(self):
        _, port, svc, accepts = self._start_server()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            streams = (
                ("/v1/chat/completions",
                 {"model": svc.model, "messages": [{"role": "user", "content": "hi"}], "stream": True},
                 b"data: [DONE]\n\n"),
                ("/v1/messages",
                 {"model": svc.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64, "stream": True},
                 b"event: message_stop\n"),
                ("/v1/responses",
                 {"model": svc.model, "input": "hi", "stream": True},
                 b"event: response.completed\n"),
            )
            for path, payload, marker in streams:
                conn.request("POST", path, body=json.dumps(payload),
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                raw = resp.read()
                self.assertEqual(resp.status, 200, (path, raw))
                self.assertEqual(resp.version, 11, path)
                self.assertEqual((resp.getheader("Transfer-Encoding") or "").lower(), "chunked", path)
                self.assertIn(marker, raw, (path, raw))
                self.assertEqual(self._sse_text(raw), "1, 2, 3.", path)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.version, 11)
            self.assertEqual(json.loads(resp.read())["status"], "ok")
        finally:
            conn.close()
        self.assertEqual(accepts[0], 1)

    def test_http10_sse_stream_stays_close_delimited_without_chunked_encoding(self):
        _, port, svc, _ = self._start_server()
        body = json.dumps({"model": svc.model, "messages": [{"role": "user", "content": "hi"}],
                           "stream": True}).encode()
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(
                b"POST /v1/chat/completions HTTP/1.0\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Connection: keep-alive\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
            )
            raw = b""
            while chunk := s.recv(65536):
                raw += chunk
        head, _, rest = raw.partition(b"\r\n\r\n")
        head_lower = head.lower()
        self.assertNotIn(b"transfer-encoding: chunked", head_lower)
        self.assertIn(b"connection: close", head_lower)
        self.assertTrue(rest.startswith(b"data: "), rest[:80])
        self.assertIn(b"data: [DONE]\n\n", rest)

    def test_per_request_state_resets_between_keepalive_requests(self):
        _, port, svc, accepts = self._start_server()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            chat_body = json.dumps({"model": svc.model, "messages": [{"role": "user", "content": "hi"}]})
            conn.request("POST", "/v1/chat/completions", body=chat_body,
                         headers={"Content-Type": "application/json"})
            r1 = conn.getresponse()
            r1.read()
            self.assertEqual(r1.status, 200)
            mon_calls = []
            orig_json = svc.monitor.json
            svc.monitor.json = lambda code, obj: (mon_calls.append((code, obj)), orig_json(code, obj))
            conn.request("GET", "/health")
            r2 = conn.getresponse()
            r2.read()
            self.assertEqual(r2.status, 200)
            self.assertIsNone(r2.getheader("X-Request-Id"))
            self.assertEqual(mon_calls, [])
            conn.request("POST", "/v1/chat/completions", body=json.dumps({
                "model": svc.model, "messages": [{"role": "user", "content": "hi"}], "stream": True
            }), headers={"Content-Type": "application/json"})
            r3 = conn.getresponse()
            raw3 = r3.read()
            self.assertEqual(r3.status, 200)
            self.assertIn(b"data: [DONE]\n\n", raw3)
            self.assertEqual(self._sse_text(raw3), "1, 2, 3.")
            conn.request("POST", "/v1/chat/completions", body=chat_body,
                         headers={"Content-Type": "application/json"})
            r4 = conn.getresponse()
            data4 = json.loads(r4.read())
            self.assertEqual(r4.status, 200)
            self.assertEqual(data4["choices"][0]["message"]["content"], "1, 2, 3.")
        finally:
            conn.close()
        self.assertEqual(accepts[0], 1)

    def test_unsupported_method_sends_single_connection_close_and_closes(self):
        _, port, _, _ = self._start_server()
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(b"PUT /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n")
            raw = b""
            while chunk := s.recv(65536):
                raw += chunk
        head = raw.partition(b"\r\n\r\n")[0]
        self.assertTrue(head.startswith(b"HTTP/1.1 501"), head[:80])
        conn_headers = [ln for ln in head.split(b"\r\n")[1:] if ln.lower().startswith(b"connection:")]
        self.assertEqual([h.lower() for h in conn_headers], [b"connection: close"])

    def test_finish_half_closes_and_drains_peer_eof_before_closing(self):
        from serve import handler_body
        from serve.handler import make_handler
        from serve.router import Router

        events = []

        class FakeFile:
            def __init__(self, name):
                self.name = name
                self.closed = False

            def flush(self):
                events.append(f"{self.name}.flush")

            def close(self):
                events.append(f"{self.name}.close")
                self.closed = True

        class FakeSocket:
            def __init__(self, chunks):
                self.chunks = list(chunks)

            def shutdown(self, how):
                events.append(("shutdown", how))

            def settimeout(self, t):
                events.append(("settimeout", t > 0))

            def recv(self, n):
                events.append("recv")
                item = self.chunks.pop(0)
                if isinstance(item, BaseException):
                    raise item
                return item

        Handler = make_handler(Router([], shared=FakeService()))

        def run_finish(conn):
            h = Handler.__new__(Handler)
            h.wfile, h.rfile, h.connection = FakeFile("wfile"), FakeFile("rfile"), conn
            h.finish()
            self.assertTrue(h.wfile.closed and h.rfile.closed)

        run_finish(FakeSocket([b"leftover", b""]))
        self.assertEqual(
            events,
            ["wfile.flush", ("shutdown", socket.SHUT_WR), ("settimeout", True), "recv",
             ("settimeout", True), "recv", "wfile.close", "rfile.close"],
        )

        events.clear()
        with mock.patch.object(handler_body, "CLOSE_DRAIN_S", 0.05):
            run_finish(FakeSocket([TimeoutError("stalled")]))
        self.assertIn(("shutdown", socket.SHUT_WR), events)

        run_finish(BrokenConn())

        recv_sizes = []
        capped = types.SimpleNamespace(
            shutdown=lambda how: None, settimeout=lambda t: None,
            recv=lambda n: (recv_sizes.append(n), b"a" * n)[1],
        )
        with mock.patch.object(handler_body, "CLOSE_DRAIN_MAX", 5000):
            run_finish(capped)
        self.assertEqual(recv_sizes, [4096, 904])

        ticks, deadline_recvs = iter([0.0, 0.1, 0.25]), []
        slow = types.SimpleNamespace(
            shutdown=lambda how: None, settimeout=lambda t: None,
            recv=lambda n: (deadline_recvs.append(n), b"x")[1],
        )
        with mock.patch.object(handler_body, "CLOSE_DRAIN_S", 0.2), \
                mock.patch.object(handler_body.time, "monotonic", side_effect=ticks):
            run_finish(slow)
        self.assertEqual(len(deadline_recvs), 1)

    def test_refusal_response_survives_late_client_body_bytes(self):
        _, port, _, _ = self._start_server()
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(
                b"POST /v1/chat/completions HTTP/1.0\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Origin: http://evil.example.com\r\n"
                b"Content-Length: 100000\r\n\r\n"
            )
            head = b""
            while b"\r\n\r\n" not in head:
                part = s.recv(1)
                self.assertTrue(part, f"closed before headers: {head!r}")
                head += part
            s.sendall(b"x" * 1000)
            raw = head
            while chunk := s.recv(65536):
                raw += chunk
        self.assertTrue(raw.startswith(b"HTTP/1.1 403"), raw[:80])
        self.assertIn(b"connection: close", head.lower())
        self.assertIn(b"forbidden", raw)

    def test_connection_header_list_with_close_closes_socket(self):
        _, port, _, _ = self._start_server()
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive, close\r\n\r\n")
            raw = b""
            while chunk := s.recv(65536):
                raw += chunk
        head = raw.partition(b"\r\n\r\n")[0]
        self.assertTrue(head.startswith(b"HTTP/1.1 200"), head[:80])
        self.assertIn(b"connection: close", head.lower())

    def test_options_204_omits_content_length_and_reuses_connection(self):
        _, port, _, accepts = self._start_server()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("OPTIONS", "/v1/chat/completions")
            r1 = conn.getresponse()
            r1.read()
            self.assertEqual(r1.status, 204)
            self.assertIsNone(r1.getheader("Content-Length"))
            conn.request("GET", "/health")
            r2 = conn.getresponse()
            self.assertEqual(r2.status, 200)
            self.assertEqual(json.loads(r2.read())["status"], "ok")
        finally:
            conn.close()
        self.assertEqual(accepts[0], 1)

    def test_timeout_after_sse_headers_does_not_write_terminal_chunk(self):
        _, port, svc, _ = self._start_server()
        body = json.dumps({"model": svc.model, "messages": [{"role": "user", "content": "hi"}],
                           "stream": True}).encode()

        def stalling_chunks(*args, **kwargs):
            yield {"id": "c1", "choices": [{"index": 0, "delta": {"content": "part"}, "finish_reason": None}]}
            raise TimeoutError("stream stalled")

        with mock.patch("serve.handler_chat.openai_chunks", side_effect=stalling_chunks), \
                socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
            )
            raw = b""
            while chunk := s.recv(65536):
                raw += chunk
        body_out = raw.partition(b"\r\n\r\n")[2]
        self.assertIn(b'"part"', body_out)
        self.assertNotIn(b"0\r\n\r\n", body_out)

    def test_half_closed_streaming_client_still_receives_valid_terminal_chunk(self):
        _, port, svc, _ = self._start_server(reply="</think>\n\nhello world")
        body = json.dumps({"model": svc.model, "messages": [{"role": "user", "content": "hi"}],
                           "stream": True}).encode()
        orig_gen = svc.engine.generate
        ready = threading.Event()
        cancel_seen = []

        def pause_then_cancel(ids, max_new, sampling, cancel, *args, **kwargs):
            count = 0
            for item in orig_gen(ids, max_new, sampling, cancel, *args, **kwargs):
                yield item
                count += 1
                if count == 16:
                    ready.set()
                    cancel_seen.append(cancel.wait(5))
                    return

        with mock.patch.object(svc.engine, "generate", side_effect=pause_then_cancel), \
                socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
            )
            with contextlib.closing(http.client.HTTPResponse(s)) as resp:
                resp.begin()
                self.assertEqual(resp.status, 200)
                self.assertEqual((resp.getheader("Transfer-Encoding") or "").lower(), "chunked")
                self.assertTrue(ready.wait(timeout=5))
                s.shutdown(socket.SHUT_WR)
                raw = resp.read()
            self.assertEqual(s.recv(1), b"")
        self.assertEqual(cancel_seen, [True])
        self.assertIn("hello", self._sse_text(raw))
        self.assertIn(b"data: [DONE]\n\n", raw)

    def test_idle_keepalive_connection_rejects_requests_after_shutdown(self):
        httpd, port, _, _ = self._start_server()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/health")
            r1 = conn.getresponse()
            r1.read()
            self.assertEqual(r1.status, 200)
            httpd.shutdown()
            with self.assertRaises((http.client.RemoteDisconnected, ConnectionError)):
                conn.request("GET", "/health")
                conn.getresponse()
        finally:
            conn.close()

    def test_get_and_options_with_request_body_keep_connection_aligned(self):
        _, port, _, accepts = self._start_server()
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("GET", "/v1/chat/completions", body=b'{"unused":true}',
                         headers={"Content-Type": "application/json"})
            r1 = conn.getresponse()
            r1.read()
            self.assertEqual(r1.status, 405)
            conn.request("OPTIONS", "/v1/chat/completions", body=b"abc")
            r2 = conn.getresponse()
            r2.read()
            self.assertEqual(r2.status, 204)
            conn.request("GET", "/health")
            r3 = conn.getresponse()
            self.assertEqual(r3.status, 200)
            self.assertEqual(json.loads(r3.read())["status"], "ok")
        finally:
            conn.close()
        self.assertEqual(accepts[0], 1)

    def test_expect_100_continue_with_connection_close_keeps_interim_clean(self):
        _, port, svc, _ = self._start_server()
        body = json.dumps({"model": svc.model, "messages": [{"role": "user", "content": "hi"}]}).encode()
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Expect: 100-continue\r\n"
                b"Connection: close\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n"
            )
            interim = b""
            while b"\r\n\r\n" not in interim:
                part = s.recv(4096)
                self.assertTrue(part)
                interim += part
            self.assertEqual(interim, b"HTTP/1.1 100 Continue\r\n\r\n")
            s.sendall(body)
            raw = b""
            while chunk := s.recv(65536):
                raw += chunk
        head = raw.partition(b"\r\n\r\n")[0]
        self.assertTrue(head.startswith(b"HTTP/1.1 200"), head[:80])
        self.assertIn(b"connection: close", head.lower())

    def test_conflicting_content_length_and_unsupported_transfer_encoding_close_with_400(self):
        _, port, _, _ = self._start_server()
        huge_digits = b"9" * 5000
        cases = (
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            b"Content-Length: 2\r\nContent-Length: 10\r\n\r\n{}",
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            b"Content-Length: " + huge_digits + b"\r\n\r\n{}",
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            b"Transfer-Encoding: gzip\r\n\r\n{}",
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            b"Transfer-Encoding: \r\n\r\n{}",
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            b"Transfer-Encoding: gzip, chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nContent-Length: 10\r\n\r\n",
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: \r\n\r\n",
            b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: gzip\r\n\r\n",
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n+1\r\na\r\n0\r\n\r\n",
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n1\na\r\n0\r\n\r\n",
            b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
            b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n+1\r\na\r\n0\r\n\r\n",
            b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n1\na\r\n0\r\n\r\n",
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 10\r\n\r\nabc",
            b"OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 10\r\n\r\nabc",
            b"GET /health HTTP/1.1\r\n\r\n",
            b"HEAD /health HTTP/1.1\r\n\r\n",
            b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: 127.0.0.1\r\n\r\n",
        )
        for req in cases:
            with self.subTest(req=req[:80]), socket.create_connection(("127.0.0.1", port), timeout=10) as s:
                s.sendall(req)
                if req.endswith(b"abc"):
                    s.shutdown(socket.SHUT_WR)
                raw = b""
                while chunk := s.recv(65536):
                    raw += chunk
                head, _, body = raw.partition(b"\r\n\r\n")
                self.assertTrue(head.startswith(b"HTTP/1.1 400"), head[:80])
                self.assertIn(b"connection: close", head.lower())
                if req.startswith(b"HEAD "):
                    self.assertEqual(body, b"")

    def test_ambiguous_chunked_with_content_length_closes_after_reply(self):
        _, port, svc, _ = self._start_server()
        payload = json.dumps({"model": svc.model, "messages": [{"role": "user", "content": "hi"}]}).encode()
        chunked_body = f"{len(payload):x}\r\n".encode("ascii") + payload + b"\r\n0\r\n\r\n"
        for req in (
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            b"Transfer-Encoding: chunked\r\nContent-Length: 3\r\n\r\n" + chunked_body,
            b"POST /v1/chat/completions HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n"
            b"Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n" + chunked_body,
        ):
            with self.subTest(req=req[:60]), socket.create_connection(("127.0.0.1", port), timeout=10) as s:
                s.sendall(req)
                raw = b""
                while chunk := s.recv(65536):
                    raw += chunk
                head = raw.partition(b"\r\n\r\n")[0]
                self.assertTrue(head.startswith(b"HTTP/1.1 200"), head[:80])
                self.assertIn(b"connection: close", head.lower())

    def test_completions_stream_early_refusal_sends_connection_close(self):
        from serve import handler_body

        httpd, port, _, _ = self._start_server()
        body = b"not json\n" + b'{"prompt": "later"}\n'
        with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(
                b"POST /v1/completions/stream HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/x-ndjson\r\n"
                b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body
            )
            raw = b""
            while chunk := s.recv(65536):
                raw += chunk
        head = raw.partition(b"\r\n\r\n")[0]
        self.assertTrue(head.startswith(b"HTTP/1.1 400"), head[:80])
        self.assertIn(b"connection: close", head.lower())

        finish_done = threading.Event()
        finish_dt, captured = [], []
        orig_finish = httpd.RequestHandlerClass.finish

        def timed_finish(h):
            captured.append((h._feed_state[0], h.rfile))
            t0 = time.monotonic()
            try:
                orig_finish(h)
            finally:
                finish_dt.append(time.monotonic() - t0)
                finish_done.set()

        first = b'{"max_tokens": 16, "stop": ["ne"]}\n{"prompt_tokens": [65]}\n'
        chunk = f"{len(first):x}\r\n".encode("ascii") + first + b"\r\n"
        with mock.patch.object(httpd.RequestHandlerClass, "timeout", 3.0), \
                mock.patch.object(httpd.RequestHandlerClass, "finish", timed_finish), \
                mock.patch.object(handler_body, "CLOSE_DRAIN_S", 0.2), \
                socket.create_connection(("127.0.0.1", port), timeout=10) as s:
            s.sendall(
                b"POST /v1/completions/stream HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\n\r\n" + chunk
            )
            raw = b""
            while part := s.recv(65536):
                raw += part
            self.assertTrue(finish_done.wait(timeout=1.5), "finish blocked on active input-feed")
        feed_thread, rfile = captured[0]
        feed_thread.join(timeout=2.0)
        self.assertFalse(feed_thread.is_alive())
        self.assertTrue(rfile.closed)
        head = raw.partition(b"\r\n\r\n")[0]
        self.assertTrue(head.startswith(b"HTTP/1.1 400"), head[:80])
        self.assertIn(b"connection: close", head.lower())
        self.assertIn(b"string stops", raw)
        self.assertLess(finish_dt[0], 1.5)

    def test_header_disconnect_releases_primed_inference_for_all_sse_routes(self):
        from serve.prompt import primed
        from serve.tests.test_text_service import TextEngine

        httpd, port, svc, _ = self._start_server()
        svc.engine = TextEngine(svc.tok, "ok", max_context=4096)
        orig_run, orig_run_raw = svc.run, svc.run_raw
        routes = (
            ("/v1/chat/completions", "serve.handler_chat.primed", "application/json",
             json.dumps({"model": svc.model, "messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 8})),
            ("/v1/messages", "serve.handler_chat.primed", "application/json",
             json.dumps({"model": svc.model, "messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 8})),
            ("/v1/completions", "serve.handler_raw.primed", "application/json",
             json.dumps({"model": svc.model, "prompt": "hi", "stream": True, "max_tokens": 8})),
            ("/api/extra/generate/stream", "serve.handler_raw.primed", "application/json",
             json.dumps({"prompt": "hi", "max_length": 8})),
            ("/v1/completions/stream", None, "application/x-ndjson", '{"max_tokens": 8}\n{"prompt": "hi"}\n'),
        )
        for path, target, ctype, payload in routes:
            with self.subTest(path=path):
                busy_at_headers, retained = [], []

                def retain(fn):
                    def wrapped(*args, **kwargs):
                        it = fn(*args, **kwargs)
                        retained.append(it)
                        return it
                    return wrapped

                def fail_headers():
                    with svc.status_lock:
                        busy_at_headers.append(svc.status["busy"])
                    raise BrokenPipeError

                prime_ctx = mock.patch(target, wraps=primed) if target else contextlib.nullcontext()
                with prime_ctx as prime, \
                        mock.patch.object(svc, "run", side_effect=retain(orig_run)), \
                        mock.patch.object(svc, "run_raw", side_effect=retain(orig_run_raw)), \
                        mock.patch.object(httpd.RequestHandlerClass, "end_headers", side_effect=fail_headers), \
                        mock.patch.object(httpd, "handle_error") as err:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                    try:
                        with self.assertRaises((http.client.RemoteDisconnected, ConnectionError)):
                            conn.request("POST", path, payload, {"Content-Type": ctype})
                            conn.getresponse()
                    finally:
                        conn.close()
                for it in retained:
                    self.addCleanup(it.close)
                if prime is not None:
                    self.addCleanup(prime.call_args.args[0].close)
                self.assertEqual(len(retained), 1)
                self.assertEqual(busy_at_headers, [True])
                err.assert_not_called()
                with svc.status_lock:
                    self.assertFalse(svc.status["busy"])
                self.assertTrue(svc.fifo.acquire(blocking=False))
                svc.fifo.release()
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                try:
                    followup = json.dumps({"model": svc.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
                    conn.request("POST", "/v1/chat/completions", followup,
                                 {"Content-Type": "application/json", "Connection": "close"})
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    self.assertTrue(json.loads(resp.read())["choices"])
                finally:
                    conn.close()

    def test_infinite_streams_announce_connection_close_in_headers(self):
        httpd, port, _, _ = self._start_server()
        for path in ("/api/logs/stream", "/api/state/stream"):
            with self.subTest(path=path), socket.create_connection(("127.0.0.1", port), timeout=10) as s:
                s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode())
                head = b""
                while b"\r\n\r\n" not in head:
                    part = s.recv(4096)
                    self.assertTrue(part)
                    head += part
                head_lower = head.lower()
                self.assertTrue(head.startswith(b"HTTP/1.1 200"), head[:80])
                self.assertIn(b"transfer-encoding: chunked", head_lower)
                self.assertIn(b"connection: close", head_lower)
        httpd.log_stop.set()

    def test_concurrent_short_and_streaming_completions_finish_cleanly(self):
        _, port, svc, _ = self._start_server(batch=4)
        body = json.dumps({"model": svc.model, "messages": [{"role": "user", "content": "Count to 3."}],
                           "max_completion_tokens": 24})
        sbody = json.dumps({"model": svc.model, "messages": [{"role": "user", "content": "Count to 3."}],
                            "max_completion_tokens": 24, "stream": True})
        errors = []
        lock = threading.Lock()

        def lane_non_stream():
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
            try:
                for _ in range(25):
                    conn.request("POST", "/v1/chat/completions", body=body,
                                 headers={"Content-Type": "application/json"})
                    r = conn.getresponse()
                    data = r.read()
                    if r.status != 200 or r.version != 11 or not json.loads(data).get("choices"):
                        with lock:
                            errors.append(("non_stream", r.status, r.version))
            except Exception as e:
                with lock:
                    errors.append(("non_stream", repr(e)))
            finally:
                conn.close()

        def lane_stream():
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
            try:
                for _ in range(8):
                    conn.request("POST", "/v1/chat/completions", body=sbody,
                                 headers={"Content-Type": "application/json"})
                    r = conn.getresponse()
                    data = r.read()
                    if (r.status != 200 or r.version != 11 or b"data: [DONE]\n\n" not in data
                            or self._sse_text(data) != "1, 2, 3."):
                        with lock:
                            errors.append(("stream", r.status, r.version))
            except Exception as e:
                with lock:
                    errors.append(("stream", repr(e)))
            finally:
                conn.close()

        threads = ([threading.Thread(target=lane_non_stream, daemon=True) for _ in range(6)]
                   + [threading.Thread(target=lane_stream, daemon=True) for _ in range(5)])
        for t in threads:
            t.start()
        deadline = time.monotonic() + 30
        for t in threads:
            t.join(timeout=max(0.0, deadline - time.monotonic()))
        alive = [t for t in threads if t.is_alive()]
        self.assertEqual(alive, [])
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
