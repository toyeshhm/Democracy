import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fastapi.testclient import TestClient

from perception import server
from perception.emit import Emitter

TOKEN = "test-token-perception"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class _TokenEnv(unittest.TestCase):
    def setUp(self) -> None:
        self._old_token = os.environ.get("API_TOKEN")
        os.environ["API_TOKEN"] = TOKEN
        self.client = TestClient(server.app)

    def tearDown(self) -> None:
        server._cameras.shutdown()
        if self._old_token is None:
            os.environ.pop("API_TOKEN", None)
        else:
            os.environ["API_TOKEN"] = self._old_token


class AuthTest(_TokenEnv):
    def test_every_route_but_health_needs_the_token(self) -> None:
        for method, path in [
            ("POST", "/detect"), ("POST", "/detect_video"), ("POST", "/track"),
            ("POST", "/live/start"), ("POST", "/live/stop"), ("GET", "/live/status"),
            ("GET", "/cameras"), ("POST", "/cameras"), ("DELETE", "/cameras/x"),
            ("GET", "/cameras/x/latest.jpg"), ("GET", "/cameras/x/stream.mjpg"),
            ("GET", "/discover"), ("POST", "/discover/resolve"),
            ("GET", "/snapshots/a.jpg"), ("POST", "/sign"), ("GET", "/openapi.json"),
        ]:
            res = self.client.request(method, path)
            self.assertEqual(res.status_code, 401, f"{method} {path}")
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_dashboard_origin_passes_preflight_by_default(self) -> None:
        res = self.client.options(
            "/cameras",
            headers={"Origin": "http://localhost:5173",
                     "Access-Control-Request-Method": "GET"},
        )
        self.assertEqual(res.status_code, 200)

    def test_emitter_sends_the_token(self) -> None:
        seen: list[str | None] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                seen.append(self.headers.get("Authorization"))
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(202)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        emitter = Emitter(automation_url=f"http://127.0.0.1:{httpd.server_port}")
        event = {"event_id": "e1", "event_type": "spill", "confidence": 0.9,
                 "timestamp": "2026-01-01T00:00:00Z", "location": "a"}
        self.assertTrue(emitter.emit(event))
        emitter.close()
        self.assertEqual(seen, [f"Bearer {TOKEN}"])


class SignedUrlTest(_TokenEnv):
    def setUp(self) -> None:
        super().setUp()
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self._old_dir, server._cfg.snapshot_dir = server._cfg.snapshot_dir, self._dir.name
        Path(self._dir.name, "a.jpg").write_bytes(b"jpeg-bytes")

    def tearDown(self) -> None:
        server._cfg.snapshot_dir = self._old_dir
        super().tearDown()

    def _sign(self, path: str) -> str:
        res = self.client.post("/sign", json={"path": path}, headers=AUTH)
        self.assertEqual(res.status_code, 200, res.text)
        return str(res.json()["path"])

    def test_signed_url_loads_without_a_header(self) -> None:
        res = self.client.get(self._sign("/snapshots/a.jpg"))
        self.assertEqual((res.status_code, res.content), (200, b"jpeg-bytes"))

    def test_signature_is_bound_to_path_expiry_and_method(self) -> None:
        signed = self._sign("/snapshots/a.jpg")
        query = signed.split("?", 1)[1]
        self.assertEqual(self.client.get(f"/snapshots/b.jpg?{query}").status_code, 401)
        self.assertEqual(self.client.get(signed + "0").status_code, 401)
        self.assertEqual(self.client.delete(signed).status_code, 401)
        self.assertEqual(
            self.client.get("/snapshots/a.jpg?exp=1&sig=00").status_code, 401
        )
        os.environ["API_TOKEN"] = "rotated"
        self.assertEqual(self.client.get(signed).status_code, 401)

    def test_only_images_and_streams_can_be_signed(self) -> None:
        for path in ("/cameras", "/discover", "/snapshots/../.env"):
            res = self.client.post("/sign", json={"path": path}, headers=AUTH)
            self.assertEqual(res.status_code, 422, path)


if __name__ == "__main__":
    unittest.main()
