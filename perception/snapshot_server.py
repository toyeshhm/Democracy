"""Tiny static server for saved frames, for runs without perception.server.

    python -m perception.snapshot_server            # http://127.0.0.1:8001

perception.server already serves the same frames at /snapshots/ behind the API
token, and is the default. This one has no token, so it listens on this machine
only and serves nothing but snapshots/*.jpg under --dir (default: repo root).
Point SNAPSHOT_BASE_URL at it to use it.
"""
from __future__ import annotations

import argparse
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from typing import BinaryIO

_SNAPSHOT = re.compile(r"/snapshots/[A-Za-z0-9_-]+\.jpg(?:\?.*)?")


class _Handler(SimpleHTTPRequestHandler):
    def send_head(self) -> BytesIO | BinaryIO | None:  # behind both GET and HEAD
        if not _SNAPSHOT.fullmatch(self.path):
            self.send_error(404)
            return None
        return super().send_head()

    def log_message(self, format: str, *args: object) -> None:  # quieter logs
        pass


def make_server(port: int, directory: str) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), partial(_Handler, directory=directory))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="perception.snapshot_server")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--dir", default=".", help="directory holding snapshots/ (default: repo root)")
    args = p.parse_args(argv)

    server = make_server(args.port, args.dir)
    print(f"snapshot server: serving {args.dir!r}/snapshots on http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
