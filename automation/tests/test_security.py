import os
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient

AUTOMATION_DIR = os.path.dirname(os.path.dirname(__file__))
if AUTOMATION_DIR not in sys.path:
    sys.path.insert(0, AUTOMATION_DIR)

import storage
from main import app

TOKEN = "test-token-automation"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ORIGIN = "http://localhost:5173"


class AuthTest(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self._old_db, storage.DB_PATH = storage.DB_PATH, os.path.join(self._dir.name, "t.db")
        self._old_token = os.environ.get("API_TOKEN")
        os.environ["API_TOKEN"] = TOKEN
        storage.init()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        storage.DB_PATH = self._old_db
        if self._old_token is None:
            os.environ.pop("API_TOKEN", None)
        else:
            os.environ["API_TOKEN"] = self._old_token
        self._dir.cleanup()

    def test_every_route_but_health_needs_the_token(self) -> None:
        for method, path in [
            ("GET", "/events"), ("POST", "/events"), ("GET", "/workflows"),
            ("POST", "/workflows"), ("GET", "/runs"), ("GET", "/inventory"),
            ("PUT", "/inventory/a"), ("GET", "/status"), ("POST", "/generate_workflow"),
            ("POST", "/integrations/composio/slack/connect"), ("GET", "/openapi.json"),
        ]:
            for headers in ({}, {"Authorization": "Bearer wrong"}):
                res = self.client.request(method, path, json={}, headers=headers)
                self.assertEqual(res.status_code, 401, f"{method} {path} {headers}")
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.get("/events", headers=AUTH).status_code, 200)

    def test_fails_closed_without_a_server_token(self) -> None:
        os.environ.pop("API_TOKEN")
        res = self.client.get("/events", headers={"Authorization": "Bearer "})
        self.assertEqual(res.status_code, 401)
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_dashboard_origin_passes_preflight_by_default(self) -> None:
        res = self.client.options(
            "/events",
            headers={"Origin": ORIGIN, "Access-Control-Request-Method": "GET",
                     "Access-Control-Request-Headers": "authorization"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.headers["access-control-allow-origin"], ORIGIN)
        denied = self.client.get("/events", headers={"Origin": ORIGIN})
        self.assertEqual(denied.headers["access-control-allow-origin"], ORIGIN)


if __name__ == "__main__":
    unittest.main()
