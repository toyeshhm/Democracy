"""Which camera sources a caller of the HTTP API may ask the server to open."""
from __future__ import annotations

import os
import re
from urllib.parse import urlsplit

from . import onvif

_DEVICE = re.compile(r"webcam|[0-9]{1,3}")
_NETWORK_PREFIXES = ("rtsp://", "http://", "https://")


def source_error(source: str) -> str | None:
    """Why `source` is refused, or None. Never quotes the source: it may hold a password.

    Files, screens and windows are this machine's own data, so they need
    ALLOW_LOCAL_SOURCES=1 in the server's environment. The CLI is not limited.
    """
    if _DEVICE.fullmatch(source):
        return None
    if source.lower().startswith(_NETWORK_PREFIXES):
        # Parsers disagree about these, and go2rtc reads options after a "#".
        if re.search(r"[\s\\#\x00-\x1f\x7f]", source):
            return "camera URL contains a space, backslash, # or control character"
        try:
            host = urlsplit(source).hostname or ""
            safe = onvif._is_safe_camera_host(host)
        except ValueError:
            safe = False
        return None if safe else "camera host is not a permitted address"
    if os.environ.get("ALLOW_LOCAL_SOURCES") == "1" and "://" not in source:
        return None
    return (
        "only rtsp://, http(s):// and device numbers are accepted; set "
        "ALLOW_LOCAL_SOURCES=1 on the server for files, screens and windows"
    )
