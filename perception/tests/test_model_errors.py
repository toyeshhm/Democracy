"""A failed or cut-off model call must show as an error, never as "nothing found"."""
import json
import os
import threading
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from fastapi.testclient import TestClient

from perception import server
from perception.capture import CameraState, CameraWorker
from perception.config import Config
from perception.emit import Emitter
from perception.sampler import Frame
from perception.vlm import VLMDetector


class ModelErrorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.finish = "length"
        test = self

        class Model(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                choice = {"finish_reason": test.finish, "message": {"content": "[]"}}
                body = json.dumps({"choices": [choice]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Model)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.cfg = replace(
            Config.from_env(), base_url=f"http://127.0.0.1:{httpd.server_port}", api_key="test")
        self.frame = Frame(
            0, np.zeros((64, 64, 3), np.uint8), datetime.now(timezone.utc), "", "f.jpg")

    def test_a_cut_off_answer_shows_on_the_camera_until_one_works(self) -> None:
        detector = VLMDetector(self.cfg)
        for events in ([], ["spill"]):
            self.finish = "length"
            state = CameraState(
                id="c", name="c", source="rtsp://192.0.2.1/s", zone="z", fps=1.0,
                events=events, mock=False)
            worker = CameraWorker(state, self.cfg, self.cfg.automation_url)
            emitter = Emitter(automation_url="http://127.0.0.1:1")
            self.addCleanup(emitter.close)
            worker._process(detector, emitter, self.frame)
            self.assertIn("ran out of tokens", str(worker.state.to_dict()["error"]))
            self.finish = "stop"
            worker._process(detector, emitter, self.frame)
            self.assertIsNone(worker.state.to_dict()["error"])

    def test_a_camera_asked_only_for_falls_is_refused(self) -> None:
        old = os.environ.get("API_TOKEN")
        os.environ["API_TOKEN"] = "test-token-falls"
        self.addCleanup(
            lambda: os.environ.pop("API_TOKEN", None) if old is None
            else os.environ.__setitem__("API_TOKEN", old)
        )
        res = TestClient(server.app).post(
            "/cameras", headers={"Authorization": "Bearer test-token-falls"},
            json={"name": "c", "zone": "z", "source": "rtsp://192.168.1.5/s", "mock": True,
                  "events": ["person_on_ground", "fallen_person"]})
        self.assertEqual(res.status_code, 422, res.text)
        self.assertIn("falls", res.text)


if __name__ == "__main__":
    unittest.main()
