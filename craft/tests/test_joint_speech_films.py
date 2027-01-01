"""Exercise the local part of the one-command reading of films. Never rent."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from thrum_pipeline.sculpt.joint.speech import aperture, films


class ReadFilms(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pictures = self.root / "pictures"
        self.folder = self.root / "measurements"
        self.clip = self.pictures / "a/a_say_hi.mp4"
        self.book = self.root / "web/public/lab/speech/a/speech.json"
        for p in [self.folder, self.clip.parent, self.book.parent]:
            p.mkdir(parents=True)
        self.clean, self.seen, self.target = aperture.files(self.clip, self.folder)
        self.write_old(self.clip)
        self.clean.touch()
        self.manifest()
        for key, value in [("P", self.pictures), ("F", self.folder), ("ROOT", self.root)]:
            p = patch.object(films, key, value)
            p.start()
            self.addCleanup(p.stop)
        self.run_child = self.enterContext(patch.object(films, "run", return_value=0))
        self.speech = self.enterContext(patch.object(films, "speech", return_value=0))

    def manifest(self, **face):
        self.book.write_text(json.dumps({"takes": [{"face": {"film": self.clip.stem, **face}}]}))

    def write_old(self, clip):
        clip.touch()
        os.utime(clip, (1000, 1000))

    def test_missing_legacy_labels_reuse_only_the_attached_film(self):
        spare = self.clip.with_name("a_say_hi_b.mp4")
        self.write_old(spare)
        aperture.files(spare, self.folder)[0].touch()
        self.assertEqual(films.films("a"), 0)
        self.run_child.assert_called_once()
        cmd = self.run_child.call_args.args
        self.assertIn("THRUM_OFFLINE=1", cmd)
        self.assertIn("--recover", cmd)
        self.assertEqual(cmd[-1], "pictures/a/a_say_hi.mp4")
        self.assertNotIn(str(spare.relative_to(self.root)), cmd)
        self.speech.assert_called_once_with("film", "a")

    def test_resume_between_capturing_and_packing(self):
        np.savez(self.target, values=np.zeros((3, aperture.COLUMNS)), version=aperture.VERSION)
        self.assertEqual(films.films("a"), 0)
        self.run_child.assert_not_called()
        self.speech.assert_called_once_with("film", "a")
        self.speech.reset_mock()
        self.manifest(mouth=[[1]])
        self.assertEqual(films.films("a"), 0)
        self.speech.assert_not_called()

    def test_measurement_failure_stops_before_packing(self):
        self.run_child.return_value = 5
        self.assertEqual(films.films("a"), 5)
        self.speech.assert_not_called()

    def test_repack_failure_reaches_the_caller(self):
        self.speech.return_value = 7
        self.assertEqual(films.films("a"), 7)

    def test_list_and_missing_selection_leave_the_page_untouched(self):
        self.assertEqual(films.films("a", look=True), 0)
        self.assertNotEqual(films.films("a", ["a_wrong"]), 0)
        self.run_child.assert_not_called()
        self.speech.assert_not_called()

    def test_person_without_footage_has_no_measurements(self):
        self.assertEqual(films.films("b"), 0)
        self.run_child.assert_not_called()
        self.speech.assert_not_called()
