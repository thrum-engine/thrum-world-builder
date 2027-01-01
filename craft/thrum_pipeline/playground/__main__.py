"""CLI entry point: `.venv/bin/python -m thrum_pipeline.playground`."""

from __future__ import annotations

import argparse
import os
import subprocess as sp
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import uvicorn

HERE = Path(__file__).parent


def saved(folder: Path = HERE) -> dict[str, int]:
    return {str(p): p.stat().st_mtime_ns for p in folder.rglob("*.py")}


def sound() -> str:
    """What is wrong with the code as it is saved now, or nothing: a studio that cannot start again is worse than an old one."""
    got = sp.run([sys.executable, "-W", "ignore", "-c", "import thrum_pipeline.playground.server"], env={**os.environ, "THRUM_OFFLINE": "1"}, capture_output=True, text=True)
    return "" if got.returncode == 0 else (got.stderr.strip().splitlines() or ["it does not start"])[-1]


def watch(busy: Callable[[], bool], restart: Callable[[], None], *, seen: Callable[[], dict] = saved, wrong: Callable[[], str] = sound, pause: float = 1.5, hold: Callable[[bool], None] = lambda on: None, note: Callable[[str], None] = print) -> None:
    """Take up code that was changed, but never in the middle of a run: a restart would cut it off. Returns once it has restarted.
    `hold(True)`: nothing that nobody asked for should begin now, or the pause between two runs never comes."""
    now, waiting = seen(), False
    while True:
        time.sleep(pause)
        later = seen()
        if later != now:
            now, waiting = later, True  # look once more: whoever is saving may have more files to come
            hold(True)
        elif waiting and not busy():
            waiting = False
            if fault := wrong():
                hold(False)
                note(f"The code has changed but does not start, so the old one goes on: {fault}")
                continue
            return restart()


def main() -> None:
    ap = argparse.ArgumentParser(description="Launch the Thrum Character Creation Playground server.")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=5210, help="Bind port (default: 5210)")
    ap.add_argument("--reload", action="store_true", default=True, help="Start again when its code has changed, as soon as nothing is being drawn (default: on)")
    ap.add_argument("--no-reload", action="store_false", dest="reload", help="Keep running the code it was started with")
    args = ap.parse_args()
    os.environ["THRUM_STUDIO_PORT"] = str(args.port)  # each studio remembers which machine it draws on
    print(f"Thrum Character Playground -> http://{args.host}:{args.port} (takes up changed code between runs: {'yes' if args.reload else 'no'})", flush=True)
    from .server import app

    if args.reload:
        again = lambda: os.execv(sys.executable, [sys.executable, "-m", "thrum_pipeline.playground", *sys.argv[1:]])
        threading.Thread(target=watch, args=(app.state.busy, again), kwargs={"hold": app.state.hold}, daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
