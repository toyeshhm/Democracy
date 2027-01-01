"""What opening a camera writes to the server log, and where it is allowed to go."""
import contextlib
import http.server
import io
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from perception import pipeline, sampler
from perception.config import Config

ROOT = Path(__file__).resolve().parents[2]


class StartupLogTest(unittest.TestCase):
    def test_pipeline_never_logs_or_raises_the_camera_password(self) -> None:
        args = SimpleNamespace(
            source="rtsp://admin:hunter2@127.0.0.1:1/s", zone="z", events="", fps=1.0,
            min_confidence=0.5, cooldown=0.0, traffic_window=30.0, limit=None,
            max_seconds=None, dump=None, automation_url="http://127.0.0.1:1",
            no_save=True, mock=True, should_stop=None,
        )
        log = io.StringIO()
        with contextlib.redirect_stderr(log), contextlib.redirect_stdout(log):
            with self.assertRaises(RuntimeError) as raised:
                pipeline.run(Config.from_env(), args)
        self.assertIn("source=rtsp://***@127.0.0.1:1/s", log.getvalue())
        self.assertNotIn("hunter2", log.getvalue() + str(raised.exception))

    def test_a_failed_open_does_not_print_the_camera_password(self) -> None:
        # OpenCV writes from C++, past sys.stderr, so read a child's real stderr.
        code = (
            "from perception.sampler import open_source\n"
            "for url in ('rtsp://admin:hunter2@127.0.0.1:1/s?password=hunter2',"
            " 'http://admin:hunter2@127.0.0.1:1/s'):\n"
            "    assert not open_source(url)[0].isOpened()\n"
        )
        done = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn("hunter2", done.stdout + done.stderr)


class RedirectTest(unittest.TestCase):
    def setUp(self) -> None:
        ok, encoded = cv2.imencode(".jpg", np.zeros((64, 64, 3), np.uint8))
        assert ok
        self.hits: list[str] = []
        hits, jpeg = self.hits, encoded.tobytes()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                hits.append(self.path)
                if self.path == "/camera.jpg":
                    self.send_response(302)
                    self.send_header("Location", "/internal.jpg")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_a_camera_url_that_answers_directly_opens(self) -> None:
        cap, _ = sampler.open_source(f"{self.base}/still.jpg")
        self.addCleanup(cap.release)
        self.assertTrue(cap.read()[0])

    def test_a_redirect_is_not_followed(self) -> None:
        cap, _ = sampler.open_source(f"{self.base}/camera.jpg")
        self.addCleanup(cap.release)
        self.assertFalse(cap.isOpened())
        self.assertNotIn("/internal.jpg", self.hits)


if __name__ == "__main__":
    unittest.main()
