"""The running page (npm run dev), opened without a window and drawn by the graphics card. Closed again whatever happens."""

from __future__ import annotations

import os
import signal
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

HOST = "http://127.0.0.1:5173"
CARD = ("--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--disable-background-timer-throttling")


@contextmanager
def opened(address: str, ready: str, size: tuple[int, int] = (900, 900), most: int = 240) -> Iterator:
    """`address` begins with a slash, `ready` is what is true in the page once it can be used, `most` the seconds after which all of it is given up."""
    from playwright.sync_api import sync_playwright

    most = round(most * float(os.environ.get("THRUM_PATIENCE", 1)))  # a build that nobody watches waits longer: beside other work the Mac may take three times as long

    def late(*_):
        raise TimeoutError(f"{address} took longer than {most} s")

    before = signal.signal(signal.SIGALRM, late)
    signal.alarm(most)
    try:
        with sync_playwright() as p:
            here = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)  # elsewhere the one playwright came with
            browser = p.chromium.launch(headless=True, executable_path=str(here) if here else None, args=list(CARD))
            try:
                page = browser.new_page(viewport={"width": size[0], "height": size[1]}, device_scale_factor=1)
                page.on("pageerror", lambda e: print(f"page: {e}"))
                page.goto(HOST + address, wait_until="domcontentloaded")
                page.wait_for_function(ready, timeout=1000 * most)
                yield page
            finally:
                signal.alarm(20)
                browser.close()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)
