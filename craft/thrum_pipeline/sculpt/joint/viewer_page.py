"""Local viewer used to measure a generated character against its own pictures."""
from __future__ import annotations

import os


def beside() -> str:
    port = int(os.environ.get("THRUM_VIEWER_PORT", "5173"))
    if not 1 <= port <= 65535:
        raise ValueError(f"Bad THRUM_VIEWER_PORT {port}")
    return f"http://127.0.0.1:{port}/lab/beside.html"
