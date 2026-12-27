"""D41 regressions: reject non-object refresh request bodies with a JSON 400.

These tests are synthetic/handler-level contract checks; they stub
``service.refresh`` so no network access or refresh writes occur.
"""
import email.message
import http.client
import importlib
import io
import json
import os
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from . import service

OMIT = object()
REFRESH_PATH = "/api/v1/leagues/1/refresh"
OBJECT_ERROR = "Refresh request body must be a JSON object"
NON_OBJECT_BODIES = (b"[]", b"null", b'"x"', b"123", b"-4.5", b"true", b"false")
CLEAN_RETENTION_ENV = {"FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS": ""}


def tempdir():
    return TemporaryDirectory(prefix="d41-")


def parse_http_response(raw):
    head, separator, body = raw.partition(b"\r\n\r\n")
    if not separator:
        raise AssertionError("incomplete HTTP response")
    lines = head.split(b"\r\n")
    status = int(lines[0].split()[1])
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(b":")
        headers[name.decode("ascii").strip().lower()] = value.decode("ascii").strip()
    return status, headers, body


class RefreshRequestBodyTest(unittest.TestCase):
    def setUp(self):
        self.cli_main = importlib.import_module("fantasy_projections.__main__")
        self._tmp = tempdir()
        self.db_path = Path(self._tmp.name) / "api.db"
        db = service.connect(self.db_path)
        db.close()

    def tearDown(self):
        self._tmp.cleanup()

    def direct_handler(self, body=b"", *, host="127.0.0.1",
                       content_type="application/json", content_length=None,
                       extra_headers=None, command="POST", path=REFRESH_PATH):
        api_class = self.cli_main.handler(str(self.db_path))
        handler = api_class.__new__(api_class)
        headers = email.message.Message()
        if host is not None:
            headers["Host"] = host
        if content_type is not None:
            headers["Content-Type"] = content_type
        if content_length is None:
            content_length = len(body)
        if content_length is not OMIT:
            headers["Content-Length"] = str(content_length)
        for name, value in (extra_headers or {}).items():
            headers[name] = value
        handler.headers = headers
        handler.path = path
        handler.command = command
        handler.rfile = io.BytesIO(body)
        handler.wfile = io.BytesIO()
        handler.requestline = f"{command} {path} HTTP/1.1"
        handler.request_version = "HTTP/1.1"
        handler.client_address = ("127.0.0.1", 12345)
        handler.log_message = lambda *args, **kwargs: None
        return handler

    def call_direct(self, body=b"", **options):
        handler = self.direct_handler(body, **options)
        handler.run_api()
        raw = handler.wfile.getvalue()
        self.assertTrue(raw, "handler did not write an HTTP response")
        status, headers, payload = parse_http_response(raw)
        self.assertEqual(int(headers["content-length"]), len(payload))
        self.assertEqual(headers["content-type"], "application/json; charset=utf-8")
        self.assertEqual(headers["cache-control"], "no-store")
        return status, json.loads(payload.decode("utf-8"))

    def assert_error_envelope(self, status, headers, payload, expected_status,
                              expected_message=None):
        self.assertEqual(status, expected_status)
        self.assertEqual(headers["content-type"], "application/json; charset=utf-8")
        self.assertEqual(headers["cache-control"], "no-store")
        parsed = json.loads(payload)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(set(parsed), {"error"})
        self.assertIsInstance(parsed["error"], str)
        self.assertTrue(parsed["error"])
        if expected_message is not None:
            self.assertIn(expected_message, parsed["error"])
        return parsed

    def test_handle_api_rejects_non_object_bodies_with_value_error(self):
        with mock.patch.object(service, "connect") as connect_mock, \
                mock.patch.object(service, "refresh") as refresh_mock:
            for raw in NON_OBJECT_BODIES:
                with self.subTest(body=raw):
                    handler = self.direct_handler(raw)
                    with self.assertRaises(ValueError) as raised:
                        handler.handle_api()
                    self.assertIsNot(raised.exception, None)
                    self.assertNotIsInstance(raised.exception, AttributeError)
                    self.assertIn(OBJECT_ERROR, str(raised.exception))
                    self.assertEqual(handler.wfile.getvalue(), b"")
                    connect_mock.assert_not_called()
                    refresh_mock.assert_not_called()

    def test_direct_handler_rejects_non_object_bodies_with_json_400(self):
        with mock.patch.object(service, "connect") as connect_mock, \
                mock.patch.object(service, "refresh") as refresh_mock:
            for raw in NON_OBJECT_BODIES:
                with self.subTest(body=raw):
                    status, payload = self.call_direct(raw)
                    self.assertEqual(status, 400)
                    self.assertEqual(payload, {"error": OBJECT_ERROR})
                    connect_mock.assert_not_called()
                    refresh_mock.assert_not_called()

    def test_direct_handler_invalid_requests_return_json_error_envelopes(self):
        cases = [
            ("malformed_json", b"{", {}, 400, "Expecting property name"),
            ("empty_body", b"", {}, 400, "Invalid refresh body size"),
            ("missing_content_length", b"{}", {"content_length": OMIT}, 400,
             "Invalid refresh body size"),
            ("oversized_body", b"x" * 4097, {}, 400, "Invalid refresh body size"),
            ("oversized_declared_length", b"{}", {"content_length": 4097}, 400,
             "Invalid refresh body size"),
            ("wrong_content_type", b'{"username":"user"}',
             {"content_type": "text/plain"}, 403,
             "Use a local JSON client for refresh"),
            ("missing_content_type", b'{"username":"user"}',
             {"content_type": None}, 403,
             "Use a local JSON client for refresh"),
            ("origin_header", b'{"username":"user"}',
             {"extra_headers": {"Origin": "http://127.0.0.1"}}, 403,
             "Use a local JSON client for refresh"),
            ("missing_host", b'{"username":"user"}', {"host": None}, 403,
             "Use a loopback hostname"),
            ("wrong_host", b'{"username":"user"}', {"host": "example.com"}, 403,
             "Use a loopback hostname"),
            ("lookalike_host", b'{"username":"user"}',
             {"host": "localhost.example.com"}, 403,
             "Use a loopback hostname"),
            ("missing_username", b"{}", {}, 400,
             "A Sleeper username is required"),
            ("blank_username", b'{"username":""}', {}, 400,
             "A Sleeper username is required"),
            ("non_string_username", b'{"username":123}', {}, 400,
             "A Sleeper username is required"),
            ("long_username", json.dumps({"username": "u" * 65}).encode(), {}, 400,
             "A Sleeper username is required"),
            ("invalid_roster", b'{"username":"user","rosterId":"abc"}', {}, 400,
             "Invalid rosterId"),
            ("negative_retention", b'{"username":"user","retentionDays":-1}', {},
             400, "retentionDays"),
            ("boolean_retention", b'{"username":"user","retentionDays":true}', {},
             400, "retentionDays"),
            ("string_retention", b'{"username":"user","retentionDays":"14"}', {},
             400, "retentionDays"),
        ]
        with mock.patch.dict(os.environ, CLEAN_RETENTION_ENV), \
                mock.patch.object(service, "connect") as connect_mock, \
                mock.patch.object(service, "refresh") as refresh_mock:
            for name, body, options, expected_status, expected_message in cases:
                with self.subTest(case=name):
                    status, payload = self.call_direct(body, **options)
                    self.assertEqual(status, expected_status)
                    self.assertIsInstance(payload, dict)
                    self.assertEqual(set(payload), {"error"})
                    self.assertIn(expected_message, payload["error"])
                    connect_mock.assert_not_called()
                    refresh_mock.assert_not_called()

    def test_direct_handler_valid_object_reaches_stubbed_refresh(self):
        payloads = ({"league": "1", "published": True},
                    {"league": "1", "published": False})
        with mock.patch.dict(os.environ, CLEAN_RETENTION_ENV), \
                mock.patch.object(service, "refresh",
                                  side_effect=payloads) as refresh_mock:
            status, payload = self.call_direct(
                b'{"username":"user","rosterId":"7","retentionDays":0.5}',
                host="localhost:8000")
            self.assertEqual(status, 200)
            self.assertEqual(payload, payloads[0])

            status, payload = self.call_direct(b'{"username":"user"}')
            self.assertEqual(status, 200)
            self.assertEqual(payload, payloads[1])

            self.assertEqual(refresh_mock.call_count, 2)
            first_args, first_kwargs = refresh_mock.call_args_list[0]
            self.assertEqual(first_args[1:], ("1", "user"))
            self.assertIsNotNone(first_args[0])
            self.assertEqual(first_kwargs, {"roster": "7", "retention_days": 0.5})
            second_args, second_kwargs = refresh_mock.call_args_list[1]
            self.assertEqual(second_args[1:], ("1", "user"))
            self.assertEqual(second_kwargs, {"roster": None, "retention_days": None})

    def test_unexpected_attribute_error_is_not_masked(self):
        with mock.patch.object(service, "connect", return_value=mock.Mock()), \
                mock.patch.object(service, "refresh",
                                  side_effect=AttributeError("simulated handler bug")):
            handler = self.direct_handler(b'{"username":"user"}')
            with self.assertRaises(AttributeError) as raised:
                handler.run_api()
            self.assertIn("simulated handler bug", str(raised.exception))
            self.assertEqual(handler.wfile.getvalue(), b"")

    def http_request(self, connection, method, path, body=None, headers=None,
                     skip_host=False):
        if skip_host:
            connection.putrequest(method, path, skip_host=True,
                                  skip_accept_encoding=True)
            for name, value in (headers or {}).items():
                connection.putheader(name, value)
            if body is not None:
                connection.putheader("Content-Length", str(len(body)))
            connection.endheaders(body)
        else:
            connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        payload = response.read()
        response_headers = {name.lower(): value for name, value in response.getheaders()}
        return response.status, response_headers, payload

    def test_http_loopback_refresh_validation_keeps_server_usable(self):
        try:
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0), self.cli_main.handler(str(self.db_path)))
        except OSError as error:
            self.skipTest(f"loopback HTTP server unavailable: {error}")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = http.client.HTTPConnection(
            "127.0.0.1", server.server_port, timeout=5)
        payload = {"league": "1", "published": True}
        try:
            with mock.patch.dict(os.environ, CLEAN_RETENTION_ENV), \
                    mock.patch.object(service, "refresh",
                                      return_value=payload) as refresh_mock:
                for raw in NON_OBJECT_BODIES:
                    with self.subTest(body=raw):
                        status, headers, body = self.http_request(
                            connection, "POST", REFRESH_PATH, raw,
                            {"Content-Type": "application/json"})
                        parsed = self.assert_error_envelope(
                            status, headers, body, 400, OBJECT_ERROR)
                        self.assertEqual(parsed, {"error": OBJECT_ERROR})

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b"{",
                    {"Content-Type": "application/json"})
                self.assert_error_envelope(status, headers, body, 400,
                                           "Expecting property name")

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b"",
                    {"Content-Type": "application/json"})
                self.assert_error_envelope(status, headers, body, 400,
                                           "Invalid refresh body size")

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b"x" * 4097,
                    {"Content-Type": "application/json"})
                self.assert_error_envelope(status, headers, body, 400,
                                           "Invalid refresh body size")

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b'{"username":"user"}',
                    {"Content-Type": "text/plain"})
                self.assert_error_envelope(status, headers, body, 403,
                                           "Use a local JSON client for refresh")

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b'{"username":"user"}',
                    {"Content-Type": "application/json",
                     "Origin": "http://127.0.0.1"})
                self.assert_error_envelope(status, headers, body, 403,
                                           "Use a local JSON client for refresh")

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b'{"username":"user"}',
                    {"Content-Type": "application/json", "Host": "example.com"})
                self.assert_error_envelope(status, headers, body, 403,
                                           "Use a loopback hostname")

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b'{"username":"user"}',
                    {"Content-Type": "application/json"}, skip_host=True)
                self.assert_error_envelope(status, headers, body, 403,
                                           "Use a loopback hostname")

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH, b"{}",
                    {"Content-Type": "application/json"})
                self.assert_error_envelope(status, headers, body, 400,
                                           "A Sleeper username is required")

                refresh_mock.assert_not_called()
                status, headers, body = self.http_request(
                    connection, "GET", "/api/health")
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body),
                                 {"status": "ok", "schemaVersion": 1})

                status, headers, body = self.http_request(
                    connection, "POST", REFRESH_PATH,
                    json.dumps({"username": "user", "rosterId": "7"}).encode(),
                    {"Content-Type": "application/json"})
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body), payload)
                self.assertEqual(refresh_mock.call_count, 1)
                args, kwargs = refresh_mock.call_args
                self.assertEqual(args[1:], ("1", "user"))
                self.assertEqual(kwargs, {"roster": "7", "retention_days": None})

                status, headers, body = self.http_request(
                    connection, "GET", "/api/health")
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(body),
                                 {"status": "ok", "schemaVersion": 1})
        finally:
            connection.close()
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
