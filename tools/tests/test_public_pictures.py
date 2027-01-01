"""python3 -m unittest discover tools/tests"""
import base64
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

GUARD = Path(__file__).resolve().parents[1] / "public_pictures.py"
ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4


class Push(unittest.TestCase):
    """Real pushes, through the hook, to an empty repository beside it."""

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.work, self.far = Path(t.name) / "work", Path(t.name) / "far.git"
        self.run_("git", "init", "-q", "--bare", str(self.far), cwd=t.name)
        self.run_("git", "init", "-q", "-b", "main", str(self.work), cwd=t.name)
        self.run_("git", "remote", "add", "origin", str(self.far))
        hook = self.work / ".git/hooks/pre-push"
        hook.parent.mkdir(exist_ok=True)
        hook.write_text(f'#!/bin/sh\nexec python3 "{GUARD}" push "$@"\n')
        hook.chmod(0o755)
        self.commit("a.txt", b"words")
        self.assertEqual(self.push(), 0)

    def run_(self, *a, cwd=None):
        return subprocess.run(a, cwd=cwd or self.work, env=ENV, capture_output=True, text=True)

    def commit(self, name, data):
        (self.work / name).parent.mkdir(parents=True, exist_ok=True)
        (self.work / name).write_bytes(data)
        self.run_("git", "add", "-A")
        self.run_("git", "commit", "-qm", name)

    def push(self, branch="main"):
        got = self.run_("git", "push", "origin", branch)
        self.said = got.stderr
        return got.returncode

    def test_a_picture_stops_the_push(self):
        self.commit("look.png", PNG)
        self.assertNotEqual(self.push(), 0)
        self.assertIn("look.png is not approved", self.said)

    def test_also_when_a_later_commit_deletes_it(self):
        self.commit("look.png", PNG)
        self.run_("git", "rm", "-q", "look.png")
        self.run_("git", "commit", "-qm", "gone")
        self.assertNotEqual(self.push(), 0)

    def test_also_under_another_name_or_on_a_new_branch(self):
        self.run_("git", "checkout", "-qb", "side")
        self.commit("notes.txt", PNG)
        self.assertNotEqual(self.push("side"), 0)

    def test_a_picture_inside_a_page(self):
        self.commit("page.html", b'<img src="data:image/png;base64,' + base64.b64encode(PNG) + b'">')
        self.assertNotEqual(self.push(), 0)
        self.assertIn("picture inside", self.said)

    def test_a_large_file_pointer_counts_as_its_picture(self):
        self.commit("field", b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"a" * 64 + b"\nsize 12\n")
        self.assertNotEqual(self.push(), 0)

    def test_an_approved_picture_passes_and_a_changed_one_does_not(self):
        listed = {"files": {"look.png": {"sha256": hashlib.sha256(PNG).hexdigest(), "shows": "a tree in a field"}}}
        self.commit("public-pictures.json", json.dumps(listed).encode())
        self.commit("look.png", PNG)
        self.assertEqual(self.push(), 0, self.said)
        self.commit("look.png", PNG + b"another")
        self.assertNotEqual(self.push(), 0)

    def test_approving_needs_words(self):
        (self.work / "b.png").write_bytes(PNG)
        self.assertNotEqual(self.run_("python3", str(GUARD), "approve", "b.png", "--shows", "ok").returncode, 0)
        self.assertEqual(self.run_("python3", str(GUARD), "approve", "b.png", "--shows", "a tree in a field").returncode, 0)

    def test_deleting_a_branch_is_free(self):
        self.run_("git", "branch", "old")
        self.assertEqual(self.push("old"), 0, self.said)
        self.assertEqual(self.push(":old"), 0, self.said)


if __name__ == "__main__":
    unittest.main()
