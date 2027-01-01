import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from perception import gateway, onvif, server
from perception.source_policy import source_error

AUTH = {"Authorization": "Bearer test-token-uploads"}


def _clip(path: Path, fourcc: str) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 5.0, (64, 64))
    for _ in range(5):
        writer.write(np.zeros((64, 64, 3), np.uint8))
    writer.release()
    return path.read_bytes()


class VideoUploadTest(unittest.TestCase):
    def setUp(self) -> None:
        old = os.environ.get("API_TOKEN")
        os.environ["API_TOKEN"] = "test-token-uploads"
        self.addCleanup(
            lambda: os.environ.pop("API_TOKEN", None) if old is None
            else os.environ.__setitem__("API_TOKEN", old)
        )
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        self.client = TestClient(server.app)

    def _upload(self, name: str, body: bytes):
        return self.client.post(
            "/detect_video", files={"file": (name, body)},
            data={"zone": "z", "mock": "true"}, headers=AUTH,
        )

    def test_a_playlist_cannot_read_other_files(self) -> None:
        secret = self.dir / "secret.ts"
        _clip(self.dir / "secret.mp4", "mp4v")
        secret.write_bytes((self.dir / "secret.mp4").read_bytes())
        playlist = f"#EXTM3U\n#EXT-X-TARGETDURATION:1\n#EXTINF:1,\n{secret}\n#EXT-X-ENDLIST\n"
        bodies = {
            "hls": playlist,
            "concat": f"ffconcat version 1.0\nfile '{secret}'\n",
            "sdp": "v=0\nc=IN IP4 192.0.2.1\nm=video 5000 RTP/AVP 96\n",
            "dash": "<?xml version='1.0'?><MPD profiles='urn:mpeg:dash:profile:full:2011'/>",
            # A container's magic bytes alone do not make a container.
            "mkv magic": "\x1a\x45\xdf\xa3\n" + playlist,
            "mp4 magic": "AAAAftyp\n" + playlist,
        }
        for kind, body in bodies.items():
            for name in ("x.m3u8", "x.mp4"):
                res = self._upload(name, body.encode("latin-1"))
                self.assertEqual(res.status_code, 400, f"{kind} {name}: {res.text}")
                self.assertIn("MP4, MOV, WebM, MKV or AVI", res.text, kind)

    def test_real_containers_are_recognised_whatever_they_are_called(self) -> None:
        for suffix, fourcc in ((".mp4", "mp4v"), (".mov", "mp4v"), (".avi", "MJPG"),
                               (".mkv", "MJPG"), (".webm", "VP80")):
            body = _clip(self.dir / f"clip{suffix}", fourcc)
            self.assertTrue(server._is_video(body), suffix)

    def test_a_video_whose_model_calls_all_fail_is_an_error(self) -> None:
        class Broken:
            def detect(self, image: np.ndarray, event: str) -> None:
                raise RuntimeError("401 Unauthorized")

            discover = detect

        body = _clip(self.dir / "clip.mp4", "mp4v")
        with patch.object(server, "_detector", return_value=(Broken(), False)), patch.object(
            server, "_object_detector_ready", return_value=True
        ), patch.object(server, "_detect_semantic_objects", return_value=[]):
            for events in ("", "spill"):
                res = self.client.post(
                    "/detect_video", files={"file": ("x.mp4", body)},
                    data={"zone": "z", "events": events, "fps": "5"}, headers=AUTH)
                self.assertEqual(res.status_code, 502, res.text)

    def test_an_oversized_upload_is_refused(self) -> None:
        old = server._MAX_VIDEO_BYTES, server._MAX_IMAGE_BYTES
        server._MAX_VIDEO_BYTES = server._MAX_IMAGE_BYTES = 1000
        try:
            for path in ("/detect_video", "/detect", "/track"):
                res = self.client.post(
                    path, files={"file": ("x", b"0" * 1001)}, data={"zone": "z"}, headers=AUTH)
                self.assertEqual(res.status_code, 413, f"{path}: {res.text}")
        finally:
            server._MAX_VIDEO_BYTES, server._MAX_IMAGE_BYTES = old


class CameraAddressTest(unittest.TestCase):
    def test_hidden_addresses_and_characters_are_refused(self) -> None:
        for source in (
            "rtsp://192.168.1.5/s#transport=http://127.0.0.1/",
            "rtsp://192.168.1.5/s\x00", "rtsp://192.168.1.5/s\x7f",
            "http://[2002:7f00:1::]/s",  # 6to4 for 127.0.0.1
            "http://[2002:a9fe:a9fe::]/s",  # 6to4 for 169.254.169.254
            "http://[2001:0:a9fe:a9fe::]/s",  # Teredo through 169.254.169.254
            "http://[64:ff9b::a9fe:a9fe]/s",  # NAT64 for 169.254.169.254
        ):
            self.assertIsNotNone(source_error(source), repr(source))
        for source in ("rtsp://192.168.1.5/s", "http://[2002:808:808::]/s", "http://[fd12::5]/s"):
            self.assertIsNone(source_error(source), source)

    def test_a_password_with_a_quote_is_hidden(self) -> None:
        for quote in "'\"":
            hidden = gateway.redact(f"rtsp://admin:hun{quote}ter2@192.168.1.50/s")
            self.assertEqual(hidden, "rtsp://***@192.168.1.50/s")
            for url in (f"http://192.168.1.50/s?password=pa{quote}ss",
                        f"rtsp://192.168.1.50/user=a_password=pa{quote}ss_channel=1"):
                self.assertNotIn("ss", gateway.redact(url).replace("password", ""))

    def test_camera_login_and_scan_never_contact_this_machine(self) -> None:
        hits: list[str] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                hits.append(self.path)
                self.send_response(500)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                pass

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = f"http://127.0.0.1:{httpd.server_port}/onvif/device_service"
        self.assertIsNone(onvif._device_info(url))
        # A camera chooses the address of its own media service. urllib.parse and
        # requests read a backslash differently, so only the address sent to counts.
        port = httpd.server_port
        for address in (url, f"http://127.0.0.1:{port}\\@8.8.8.8/../api/restart"):
            with self.assertRaises(RuntimeError):
                onvif._CameraTransport().post(address, b"", {})
        self.assertEqual(hits, [])

    def test_a_huge_camera_error_is_hidden_quickly(self) -> None:
        for part in ("/user=", "://"):
            started = time.monotonic()
            gateway.redact(part * 20_000)
            self.assertLess(time.monotonic() - started, 1)
        cut = gateway.redact("failed " + "x" * 1970 + " rtsp://admin:hunter2" + "2" * 100 + "@192.168.1.50/s")
        self.assertNotIn("hunter", cut)

    def test_one_bad_address_does_not_hide_the_other_cameras(self) -> None:
        addresses = ["http://192.168.1.5:99999/x", "http://192.168.1.6/x"]
        services = [SimpleNamespace(getXAddrs=lambda a=a: [a]) for a in addresses]
        wsd = SimpleNamespace(start=lambda: None, stop=lambda: None,
                              searchServices=lambda **_: services)
        with patch.object(onvif, "_WSD_OK", True), patch.object(
            onvif, "ThreadedWSDiscovery", lambda: wsd, create=True
        ), patch.object(onvif, "QName", lambda *_: None), patch.object(
            onvif, "_device_info", return_value=None
        ):
            self.assertEqual([c["ip"] for c in onvif.discover()], ["192.168.1.6"])

    def test_an_odd_camera_reply_never_drops_the_address_check(self) -> None:
        made: list[object] = []

        def camera(*args: object, transport: object = None) -> None:
            made.append(transport)
            raise TypeError("the camera's reply was empty")

        with patch.object(onvif, "ONVIFCamera", camera):
            self.assertIsNone(onvif._device_info("http://192.168.1.5/onvif/device_service"))
        self.assertEqual([type(t) for t in made], [onvif._CameraTransport])


if __name__ == "__main__":
    unittest.main()
