import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

AUTOMATION_DIR = os.path.dirname(os.path.dirname(__file__))
if AUTOMATION_DIR not in sys.path:
    sys.path.insert(0, AUTOMATION_DIR)

from steps import mcp_step


class McpTokenTest(unittest.TestCase):
    def setUp(self) -> None:
        seen: list[str | None] = []
        self.seen = seen

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                seen.append(self.headers.get("Authorization"))
                self.rfile.read(int(self.headers["Content-Length"]))
                body = json.dumps({"jsonrpc": "2.0", "id": "1", "result": {}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/mcp"
        self._saved = (mcp_step.DEFAULT_SERVER_URL, mcp_step.DEFAULT_TOKEN)
        mcp_step.DEFAULT_SERVER_URL = "http://127.0.0.1:1/mcp"
        mcp_step.DEFAULT_TOKEN = "env-secret"

    def tearDown(self) -> None:
        mcp_step.DEFAULT_SERVER_URL, mcp_step.DEFAULT_TOKEN = self._saved
        self.httpd.shutdown()
        self.httpd.server_close()

    def _run(self, **config: str) -> None:
        mcp_step.execute({"tool": "t", **config}, {})

    def test_env_token_is_not_sent_to_a_url_from_the_workflow(self) -> None:
        self._run(server_url=self.url)
        self.assertEqual(set(self.seen), {None})

    def test_env_token_goes_to_the_env_server(self) -> None:
        mcp_step.DEFAULT_SERVER_URL = self.url
        self._run()
        self._run(server_url=self.url)
        self.assertEqual(set(self.seen), {"Bearer env-secret"})

    def test_a_steps_own_token_goes_to_its_own_url(self) -> None:
        self._run(server_url=self.url, token="step-token")
        self.assertEqual(set(self.seen), {"Bearer step-token"})


if __name__ == "__main__":
    unittest.main()
