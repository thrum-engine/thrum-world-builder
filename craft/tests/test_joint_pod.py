"""What goes to a rented machine, and which one is asked. Nothing here is rented or sent."""

import os
import shutil
import subprocess as sp
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from thrum_pipeline.sculpt.joint import pod

HERE = Path(pod.__file__).parent


class Files(unittest.TestCase):
    def test_page_takes_the_people_asked_for_and_nobody_else(self):
        got = pod.page_files("somebody")
        self.assertIn("web/lab", got)
        self.assertIn("web/public/lab", got)
        self.assertEqual([f for f in got if f.startswith("web/public/actors/") and not f.endswith(".json")], ["web/public/actors/somebody"])

    def test_page_code_is_there(self):
        for f in pod.page_files():
            self.assertTrue((pod.ROOT / f).exists(), f)
        for f in ("pod_page.sh", "pod_draw.sh", "pod_browser.sh"):
            sp.run(["bash", "-n", HERE / f], check=True)


def tool(folder: Path, name: str, does: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(f"#!/bin/bash\n{does}\n")
    (folder / name).chmod(0o755)


class Drawing(unittest.TestCase):
    """What a new machine must do by itself so that its card draws the page as this Mac does."""

    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_browser_keeps_its_pages_on_the_card(self):
        tool(self.home / ".cache/ms-playwright/chromium-1/chrome-linux64", "chrome", 'printf "%s\\n" "$@"')
        got = sp.run(["bash", HERE / "pod_browser.sh", "--headless", "--use-angle=metal", "about:blank"], env={**os.environ, "HOME": str(self.home), "PAGE_PORT": "6000"}, capture_output=True, text=True, check=True).stdout.splitlines()
        for switch in ("--use-gl=angle", "--use-angle=vulkan", "--headless=new", "--host-resolver-rules=MAP 127.0.0.1:5173 127.0.0.1:6000", "about:blank"):
            self.assertIn(switch, got)
        self.assertNotIn("Vulkan", " ".join(got))  # as a feature it makes the browser drop every page off the card in its first seconds

    def test_command_draws_from_a_copy_of_its_own(self):
        craft, tools = self.home / "craft", self.home / "tools"
        for folder in ("thrum_pipeline/sculpt/joint", "node_modules", "web/lab", "web/public"):
            (craft / folder).mkdir(parents=True)
        shutil.copy(HERE / "pod_draw.sh", craft / "thrum_pipeline/sculpt/joint")
        page = craft / "web/lab/playground.html"
        page.write_text("as it was")
        (craft / "package.json").write_text("{}")
        (self.home / "Library/Caches/ms-playwright").mkdir(parents=True)
        for name, does in {"flock": "", "nvidia-smi": "echo 9000", "find": "", "node": 'exec python3 -m http.server "${@: -2:1}" --bind 127.0.0.1 --directory web'}.items():
            tool(tools, name, does)
        look = f'echo "changed by somebody" > {page}; curl -s http://127.0.0.1:$PAGE_PORT/lab/playground.html; exit 3'
        got = sp.run(["bash", craft / "thrum_pipeline/sculpt/joint/pod_draw.sh", "bash", "-c", look], env={**os.environ, "HOME": str(self.home), "PATH": f"{tools}:{os.environ['PATH']}"}, capture_output=True, text=True, timeout=60)
        self.assertEqual((got.stdout, got.returncode), ("as it was", 3), got.stderr)
        self.assertEqual(list((self.home / "pages").iterdir()), [])  # nothing of it is left

    def test_page_says_so_when_the_machine_cannot_draw(self):
        with mock.patch.multiple(pod, send=mock.DEFAULT, run=mock.Mock(return_value=0), steady=mock.Mock(return_value=1), fetch=mock.DEFAULT) as did:
            self.assertEqual(pod.page("somebody"), 1)
            self.assertIn("pod_draw.sh python thrum_pipeline/sculpt/joint/pod_look.py somebody ", pod.steady.call_args[0][0])
            did["fetch"].assert_not_called()


class State(unittest.TestCase):
    def test_each_machine_has_a_state_of_its_own(self):
        import importlib

        with mock.patch.dict(os.environ, {"THRUM_POD": "pod2"}):
            self.assertEqual(importlib.reload(pod).STATE.name, "pod2.json")
        with mock.patch.dict(os.environ):
            os.environ.pop("THRUM_POD", None)
            self.assertEqual(importlib.reload(pod).STATE.name, "pod.json")


if __name__ == "__main__":
    unittest.main()
