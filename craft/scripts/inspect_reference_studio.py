"""Isolated browser check for the optional reference routes. No live ports or project data."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import runpy
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

os.environ["THRUM_OFFLINE"] = "1"

import uvicorn
from playwright.sync_api import sync_playwright

from thrum_pipeline.contract import ROOT
from thrum_pipeline.reference_studio import studio


def copy_launcher(root: Path, game: Path):
    """Run the actual launcher in a scratch directory. Intercept only the bind."""
    relative = Path("craft/thrum_pipeline/playground/__main__.py")
    target = root / relative
    target.parent.mkdir(parents=True)
    shutil.copyfile(ROOT.parent / relative, target)
    if '"--references"' not in target.read_text():
        subprocess.run(["git", "apply", "--no-index", str(ROOT / "docs/reference-studio-5210.patch")],
                       check=True, cwd=root)
    with patch.object(uvicorn, "run") as bind:
        with patch.object(sys, "argv", [str(target)]):
            runpy.run_path(str(target), run_name="__main__")
        bind.assert_called_once()
        assert bind.call_args.args[0] == "thrum_pipeline.playground.server:app"
        assert bind.call_args.kwargs["port"] == 5210
        bind.reset_mock()
        args = [str(target), "--references", str(root), "--reference-game", str(game)]
        with patch.object(sys, "argv", args):
            runpy.run_path(str(target), run_name="__main__")
        bind.assert_called_once()
        assert bind.call_args.kwargs == {"host": "127.0.0.1", "port": 5210}
        return bind.call_args.args[0]


def run(folder: Path, images: list[Path], channel: str | None, playback: bool):
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
        root = Path(tmp)
        game = root / "example"
        game.mkdir()
        app = copy_launcher(root, game) if playback else studio(root, game)
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_level="warning"))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            for _ in range(250):
                if server.started:
                    break
                time.sleep(.02)
            assert server.started, "Local review server failed to start"
            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel=channel, headless=True,
                                             args=["--disable-background-networking", "--disable-sync"])
                try:
                    page = browser.new_page(viewport={"width": 1360, "height": 850})
                    page.set_default_timeout(6000)
                    page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(url + "/")
                               else route.abort())
                    inspect(page, url, images, folder)
                finally:
                    browser.close()
            target = game / "world/refs/harbour/manifest.json"
            expected = root / "refs/harbour/manifest.json"
            assert expected.read_bytes() == target.read_bytes()
            data = json.loads(target.read_text())
            assert data["views"][0]["span_m"] == 10
            assert data["constraints"]["size_m"] == [6.4, 8, 5.6]
            for name, digest in data["files"].items():
                assert hashlib.sha256((target.parent / name).read_bytes()).hexdigest() == digest
            print(f"Verified {len(data['files'])} views · {hashlib.sha256(target.read_bytes()).hexdigest()}")
        finally:
            server.should_exit = True
            worker.join(timeout=5)


def inspect(page, url, images, folder):
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("dialog", lambda dialog: dialog.accept())

    def shot(name):
        page.screenshot(path=folder / f"{name}.png")

    try:
        page.goto(url + "/characters", wait_until="networkidle")
        page.locator('a[href="/references"]').click()
        page.locator("#templates button").first.wait_for()
        shot("library")
        page.locator("#templates button").filter(has_text="Building").click()
        page.fill("#name", "Harbour")
        page.fill("#purpose", "A shaded arcade leads from the quay to a working loft. Keep the entrance legible.")
        page.click("#start")
        page.locator("#browse").wait_for()
        page.set_input_files("#files", str(images[0]))
        page.locator("#span").wait_for()
        drop = page.evaluate_handle("""data => {
            const payload = new DataTransfer()
            const bytes = Uint8Array.from(atob(data), c => c.charCodeAt(0))
            payload.items.add(new File([bytes], "alternate.png", {type:"image/png"}))
            return payload
        }""", base64.b64encode(images[1].read_bytes()).decode())
        page.locator("#slots button").nth(1).dispatch_event("drop", {"dataTransfer": drop})
        page.wait_for_function("document.getElementById('count').textContent.startsWith('2 /')")
        page.fill("#label", "Blue shutters")
        page.select_option("#origin", "Kit preview")
        page.locator("#slots button").first.click()
        page.wait_for_function("document.getElementById('heading').textContent === 'Dressed building'")
        page.fill("#span", "10")
        page.fill("#label", "Warehouse approach")
        page.select_option("#origin", "Kit preview")
        page.click("#briefTab")
        for key, value in (("x", "6.4"), ("y", "8"), ("z", "5.6"), ("clearance", "1.35"),
                           ("placement", "Face the waterfront. Keep the arcade open.")):
            page.fill("#" + key, value)
        page.click("#save")
        page.wait_for_function("document.getElementById('status').textContent === 'Saved'")
        page.click("#message button")
        rail = page.locator(".reference-rail").bounding_box()
        assert rail["x"] + rail["width"] <= page.locator("#viewport").bounding_box()["x"]
        page.select_option("#comparison", "front")
        page.wait_for_load_state("networkidle")
        shot("wipe")
        page.click("#align")
        page.locator("#alignment").wait_for()
        bounds = page.locator("#surface").bounding_box()
        for u, v in [(.32,.68),(.68,.68),(.34,.66),(.66,.66)]:
            page.mouse.click(bounds["x"] + bounds["width"] * u, bounds["y"] + bounds["height"] * v)
        page.locator("#alignment").wait_for(state="hidden")
        page.select_option("#mode", "Blend")
        page.locator("#surface").focus()
        page.keyboard.down("Tab")
        shot("blink")
        page.keyboard.up("Tab")
        page.keyboard.press("Escape")
        page.click("#viewTab")
        page.hover("#surface")
        page.mouse.wheel(0, -1410)
        page.wait_for_function("parseFloat(document.getElementById('zoom').value) >= 14")
        shot("detail")
        page.click("#fit")
        page.click("#lock")
        page.locator("#export").wait_for()
        page.click("#export")
        page.get_by_text("Verified world/refs/harbour/manifest.json").wait_for()
        page.click("#message button")
        page.wait_for_load_state("networkidle")
        shot("locked")
        page.set_viewport_size({"width": 390, "height": 844})
        shot("phone")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert not errors, errors
    except Exception:
        shot("failure")
        print("Browser errors", errors)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs=2)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--channel", help="Use a locally installed Chromium channel such as chrome")
    parser.add_argument("--check-main", action="store_true", help="Also test the next-launch opt-in on a scratch copy")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out, args.images, args.channel, args.check_main)
