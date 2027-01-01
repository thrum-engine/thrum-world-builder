"""The proof must compare the exact requested takes, including on a second run."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from thrum_pipeline.sculpt.joint import filmed


class FilmedCheck(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.multiple(filmed, WEB=self.root, KEEP=self.root))
        self.actor = "demo"
        self.book = self.root / self.actor / "filmed.json"
        self.book.parent.mkdir()
        self.folder = self.root / "check" / self.actor
        self.folder.mkdir(parents=True)
        self.messages = []

    def write(self, book):
        self.book.write_text(json.dumps(book))

    def run_check(self):
        return filmed.check(self.actor, 1, self.messages.append)

    def test_no_talking_frames_cannot_pass(self):
        with patch.object(filmed, "shoot") as shoot:
            self.assertEqual(self.run_check(), 1)
            self.write({"head": {"frame": 1}})
            self.assertEqual(self.run_check(), 1)
            shoot.assert_not_called()
        with self.assertRaisesRegex(ValueError, "positive"):
            filmed.check(self.actor, 0)

    def test_missing_capture_cannot_reuse_old_output(self):
        self.write({"reply": {"say": "a"}})
        with patch.object(filmed, "shoot", return_value=[]), patch.object(filmed, "parts") as parts:
            self.assertEqual(self.run_check(), 1)
            parts.assert_not_called()

    def test_missing_masks_report_exact_frame(self):
        self.write({"first": {"say": "a"}, "second": {"say": "b"}})
        with self.assertRaisesRegex(ValueError, "1 of 1 pairs.*second"):
            filmed.judge(self.actor, self.folder, names=["second"])

    def test_check_selects_pairs_without_removing_nearby_files(self):
        self.write({"reply": {"say": "a"}, "rest": {}})
        note = self.folder / "eye_study.txt"
        note.write_text("unchanged")
        result = {key: {metric: 1.0} for key, metric, limit in filmed.LIMITS}
        result["black"] = {"film": 8, "ours": 9}
        with (patch.object(filmed, "shoot", return_value=["reply"]),
              patch.object(filmed, "parts") as parts,
              patch.object(filmed, "judge", return_value=result) as judge):
            self.assertEqual(self.run_check(), 0)
            self.assertEqual(parts.call_args.kwargs["names"], ["reply"])
            self.assertEqual(judge.call_args.kwargs["names"], ["reply"])
            self.assertEqual(note.read_text(), "unchanged")
            for key, metric in (("open", "same"), ("black", "ours"), ("outline", "apart")):
                with self.subTest(key=key):
                    save = result[key][metric]
                    result[key][metric] = float("nan")
                    self.assertEqual(self.run_check(), 1)
                    result[key][metric] = save
