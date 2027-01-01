"""The queue for heavy commands: they start in turn, their exit code comes through, and whoever died leaves no gap."""

import json
import os
import subprocess as sp
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from thrum_pipeline.sculpt.joint import turn

FILE = Path(turn.__file__)


class Queue(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.book = mock.patch.object(turn, "BOOK", Path(self.folder.name) / "deep/turns.json")
        self.book.start()

    def tearDown(self):
        self.book.stop()
        self.folder.cleanup()

    def test_the_dead_leave_the_list(self):
        child = sp.Popen([sys.executable, "-c", "pass"])
        child.wait()
        turn.book(lambda rows: rows.append({"pid": child.pid, "gb": 9, "asked": 0, "since": 1, "name": "gone", "command": ""}))
        self.assertEqual([], turn.book(list))

    def test_the_book_survives_a_change(self):
        turn.book(lambda rows: rows.append({"pid": os.getpid(), "gb": 1, "asked": 0, "since": 0, "name": "me", "command": ""}))
        self.assertEqual(["me"], [r["name"] for r in json.loads(turn.BOOK.read_text())])

    def row(self, name, gb, asked, since=0, first=False):
        return {"pid": hash(name), "name": name, "gb": gb, "asked": asked, "since": since, "first": first, "command": ""}

    def test_the_studio_goes_before_everybody(self):
        rows = [self.row("large", 16, 0, first=True), self.row("small", 2, 1), self.row(turn.STUDIO, 3, 90)]
        self.assertEqual(turn.STUDIO, turn.next_one(rows, 20, 100)["name"])

    def test_a_large_one_lets_small_ones_pass_for_a_while(self):
        rows = [self.row("runs", 8, 0, since=1), self.row("large", 16, 100), self.row("small", 2, 101)]
        self.assertEqual("small", turn.next_one(rows, 20, 100 + turn.PASS - 1)["name"])
        self.assertIsNone(turn.next_one(rows, 20, 100 + turn.PASS + 1))  # now the room is kept for it
        rows[0]["since"] = 0  # done
        self.assertEqual("runs", turn.next_one(rows, 30, 500)["name"])
        self.assertEqual("large", turn.next_one(rows[1:], 30, 500)["name"])

    def test_no_more_at_once_than_the_mac_carries(self):
        rows = [self.row(f"r{i}", 1, 0, since=1) for i in range(turn.MOST)]
        self.assertIsNone(turn.next_one([*rows, self.row("next", 1, 1)], 30, 100))
        self.assertIsNone(turn.next_one([rows[0], self.row(turn.STUDIO, 6, 1), self.row("small", 1, 2)], 7, 100))  # nobody passes the studio
        three = [self.row(f"fit {i}", 6, i, since=1) for i in range(3)]  # they asked for 18 GB and use much less
        self.assertEqual(turn.STUDIO, turn.next_one([*three, self.row(turn.STUDIO, 6, 9)], 12, 100)["name"])
        self.assertIsNone(turn.next_one([*three, self.row("other", 6, 9)], 12, 100))
        self.assertIsNone(turn.next_one([*three, self.row(turn.STUDIO, 6, 9)], 7, 100))  # the memory has to be there

    def test_exit_code_comes_through(self):
        self.assertEqual(7, sp.run([sys.executable, str(FILE), "--gb", "0.1", "--name", "test", "--", sys.executable, "-c", "raise SystemExit(7)"], stderr=sp.DEVNULL, env={**os.environ, "THRUM_TURNS": str(turn.BOOK)}).returncode)


if __name__ == "__main__":
    unittest.main()
