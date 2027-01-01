import http.server
import json
import os
import tempfile
import threading
import unittest

from fastapi.testclient import TestClient

from perception import gateway, onvif, server
from perception.source_policy import source_error

AUTH = {"Authorization": "Bearer test-token-sources"}


class _Api(unittest.TestCase):
    def setUp(self) -> None:
        self._saved = {k: os.environ.get(k) for k in ("API_TOKEN", "ALLOW_LOCAL_SOURCES", "GO2RTC_URL")}
        os.environ["API_TOKEN"] = "test-token-sources"
        os.environ.pop("ALLOW_LOCAL_SOURCES", None)
        os.environ["GO2RTC_URL"] = "http://127.0.0.1:1"  # nothing listens here
        self.client = TestClient(server.app)
        self._dir = tempfile.TemporaryDirectory()
        self.file = os.path.join(self._dir.name, "clip.mp4")
        open(self.file, "wb").close()

    def tearDown(self) -> None:
        server._cameras.shutdown()
        server._live.stop_all()
        self._dir.cleanup()
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def _create(self, source: str, **extra: object):
        body = {"name": "c", "zone": "z", "source": source, "mock": True, **extra}
        return self.client.post("/cameras", json=body, headers=AUTH)


class SourcePolicyTest(_Api):
    def test_local_and_internal_sources_are_refused(self) -> None:
        for source in (
            self.file, "/etc/passwd", "file:///etc/passwd", "screen", "screen:0,0,100,100",
            "window:Safari", "exec:id", "ffmpeg:x",
            "http://127.0.0.1:8000/x", "rtsp://localhost/s", "rtsp://[::1]/s",
            "http://[::ffff:127.0.0.1]/s", "http://169.254.169.254/latest/meta-data",
            "rtsp://user:pw@127.0.0.1:554/s", "rtsp://192.168.1.5\\@127.0.0.1/s",
            "http://[fd00:ec2::254]/latest/meta-data", "http://100.100.100.200/latest/meta-data",
            "http://[::ffff:100.100.100.200]/s",
        ):
            for use_gateway in (None, True):
                res = self._create(source, use_gateway=use_gateway)
                self.assertEqual(res.status_code, 422, f"{source}: {res.text}")
            res = self.client.post("/live/start", json={"source": source}, headers=AUTH)
            self.assertEqual(res.status_code, 422, f"live {source}: {res.text}")
        self.assertEqual(self.client.get("/cameras", headers=AUTH).json(), [])

    def test_lan_cameras_and_device_indexes_are_allowed(self) -> None:
        # Device numbers are only checked, not created: that would open the real webcam.
        for source in ("0", "webcam"):
            self.assertIsNone(source_error(source))
        for source in ("rtsp://192.168.1.50:554/s", "http://10.0.0.7/video"):
            res = self._create(source)
            self.assertEqual(res.status_code, 201, f"{source}: {res.text}")
            server._cameras.shutdown()

    def test_local_sources_need_the_opt_in(self) -> None:
        os.environ["ALLOW_LOCAL_SOURCES"] = "1"
        self.assertEqual(self._create(self.file).status_code, 201)
        # The opt-in is for files and screens, not for internal network hosts.
        self.assertEqual(self._create("http://127.0.0.1/x").status_code, 422)

    def test_caller_cannot_choose_where_events_go(self) -> None:
        cam = self._create("rtsp://192.168.1.50/s", automation_url="http://127.0.0.1:9").json()
        worker = server._cameras._get(cam["id"])
        assert worker is not None
        self.assertEqual(worker.automation_url, server._cfg.automation_url)


class GatewayRoutingTest(_Api):
    def test_only_rtsp_is_handed_to_the_gateway(self) -> None:
        # go2rtc follows HTTP redirects, which would skip the address check.
        registered: list[str] = []

        class Gateway(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.end_headers()

            def do_PUT(self) -> None:
                registered.append(self.path)
                self.do_GET()

            def do_DELETE(self) -> None:
                self.do_GET()

            def log_message(self, format: str, *args: object) -> None:
                pass

        fake = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
        threading.Thread(target=fake.serve_forever, daemon=True).start()
        self.addCleanup(fake.server_close)
        self.addCleanup(fake.shutdown)
        os.environ["GO2RTC_URL"] = f"http://127.0.0.1:{fake.server_port}"

        http_cam = self._create("http://10.0.0.7/video", use_gateway=True).json()
        self.assertIsNone(http_cam["gateway_stream"])
        self.assertEqual(registered, [])
        rtsp_cam = self._create("rtsp://192.168.1.50/s", use_gateway=True).json()
        self.assertIsNotNone(rtsp_cam["gateway_stream"])
        self.assertEqual(len(registered), 1)


class RedactionTest(_Api):
    def test_vendor_credential_forms_are_hidden(self) -> None:
        for url in (
            "rtsp://h:554/user=admin_password=hun_ter2_channel=1_stream=0.sdp",
            "rtsp://h:554/user=admin_password=hunter2",
            "rtsp://h/x?pw=hunter2",
            "rtsp://h/x?loginuse=hunter2&loginpas=hunter2",
        ):
            hidden = gateway.redact(url)
            self.assertNotIn("ter2", hidden, url)
            self.assertNotIn("admin", hidden, url)
        self.assertEqual(
            gateway.redact("rtsp://h/user=admin_password=abc_channel=1"),
            "rtsp://h/user=***_password=***_channel=1",
        )

    def test_camera_passwords_never_come_back(self) -> None:
        for source in (
            "rtsp://admin:hunter2@192.168.1.50:554/s",
            "rtsp://admin:pa@hunter2@192.168.1.50/s",
            "http://192.168.1.50/video?user=admin&password=hunter2",
        ):
            created = self._create(source)
            self.assertEqual(created.status_code, 201, created.text)
            for res in (created, self.client.get("/cameras", headers=AUTH)):
                self.assertNotIn("hunter2", res.text)
            server._cameras.shutdown()

    def test_origin_of_a_gateway_camera_and_errors_are_redacted(self) -> None:
        state = server._cameras.create(
            name="c", source="rtsp://127.0.0.1:1/x", zone="z", mock=True,
            origin="rtsp://admin:hunter2@192.168.1.50/s",
        )
        self.assertEqual(state["origin"], "rtsp://***@192.168.1.50/s")
        worker = server._cameras._get(state["id"])
        assert worker is not None
        worker.state.set(error="could not open 'rtsp://admin:hunter2@192.168.1.50/s'")
        self.assertNotIn("hunter2", json.dumps(worker.state.to_dict()))
        self.assertEqual(gateway.redact("rtsp://a:hun/ter2@10.0.0.1/s"), "rtsp://***@10.0.0.1/s")


class OnvifHandleTest(_Api):
    def test_resolve_returns_a_handle_instead_of_the_password(self) -> None:
        handle = onvif.remember_stream("rtsp://admin:hunter2@192.168.1.50:554/s")
        self.assertNotIn("hunter2", handle)
        res = self._create(handle)
        self.assertEqual(res.status_code, 201, res.text)
        self.assertNotIn("hunter2", res.text)
        worker = server._cameras._get(res.json()["id"])
        assert worker is not None
        self.assertEqual(worker.state.source, "rtsp://admin:hunter2@192.168.1.50:554/s")

    def test_unknown_expired_and_unsafe_handles_are_refused(self) -> None:
        self.assertEqual(self._create("onvif-handle:nope").status_code, 422)
        expired = onvif.remember_stream("rtsp://192.168.1.50/s", ttl=-1)
        self.assertEqual(self._create(expired).status_code, 422)
        # A camera's answer is untrusted: it may point back at this machine.
        unsafe = onvif.remember_stream("rtsp://127.0.0.1/s")
        self.assertEqual(self._create(unsafe).status_code, 422)


if __name__ == "__main__":
    unittest.main()
