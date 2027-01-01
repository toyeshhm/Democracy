import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from perception import snapshot_server

ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LoopbackTest(unittest.TestCase):
    def test_server_entrypoint_binds_loopback(self) -> None:
        env = {**os.environ, "PERCEPTION_PORT": str(_free_port()), "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(
            [sys.executable, "-m", "perception.server"], cwd=ROOT, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        timer = threading.Timer(30, proc.kill)
        timer.start()
        try:
            assert proc.stdout is not None
            line = next((l for l in proc.stdout if "Uvicorn running on" in l), "")
        finally:
            timer.cancel()
            proc.kill()
            proc.communicate()
        self.assertIn("http://127.0.0.1:", line)

    def test_compose_publishes_on_loopback_only(self) -> None:
        compose = (ROOT / "docker-compose.yml").read_text()
        published = re.findall(r'ports: \["([^"]+)"\]', compose)
        self.assertEqual(len(published), compose.count("ports:"))
        for port in published:
            self.assertTrue(port.startswith("127.0.0.1:"), port)

    def test_camera_gateway_listens_on_loopback(self) -> None:
        config = (ROOT / "deploy/edge/go2rtc.yaml").read_text()
        listens = re.findall(r'listen: "([^"]*)"', config)
        self.assertEqual(len(listens), 3)
        for listen in listens:
            self.assertTrue(listen.startswith("127.0.0.1:"), listen)


class SnapshotServerTest(unittest.TestCase):
    def test_serves_snapshot_images_and_nothing_else(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            Path(root, "snapshots").mkdir()
            Path(root, "snapshots", "a.jpg").write_bytes(b"jpeg")
            Path(root, ".env").write_text("SECRET=1")
            Path(root, "secret.jpg").write_bytes(b"no")
            server = snapshot_server.make_server(0, root)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                self.assertEqual(server.server_address[0], "127.0.0.1")
                base = f"http://127.0.0.1:{server.server_address[1]}"
                with urllib.request.urlopen(f"{base}/snapshots/a.jpg?t=1") as res:
                    self.assertEqual(res.read(), b"jpeg")
                    self.assertIsNone(res.headers["Access-Control-Allow-Origin"])
                for path in ("/.env", "/", "/snapshots/", "/secret.jpg",
                             "/snapshots/../secret.jpg", "/snapshots/%2e%2e/.env"):
                    for method in ("GET", "HEAD"):
                        with self.assertRaises(urllib.error.HTTPError, msg=path) as ctx:
                            urllib.request.urlopen(urllib.request.Request(base + path, method=method))
                        self.assertEqual(ctx.exception.code, 404)
                        ctx.exception.close()
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
