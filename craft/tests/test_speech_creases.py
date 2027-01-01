"""An expression photograph and a speaking face can compress in different ways."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from thrum_pipeline.sculpt.joint.speech import creases


class FilmSelection(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.actor = "speaker-v3"
        self.stem = "paired_" + "a"*24
        self.face = dict(film=self.stem, mouth=True, capture=dict(
            views=2, detail=True, source="front", measurements="b"*64))
        self.book = dict(character="speaker", binding=dict(actor=self.actor, rest_sha256="e"*64),
                         takes=[dict(id="reply", face=self.face), dict(id="retimed", face=self.face)])
        self.cache = self.root / "recorded" / self.face["capture"]["measurements"]
        self.folder = self.cache / "capture" / "front"
        self.folder.mkdir(parents=True)
        self.panel = self.folder / (self.stem+".mov")
        self.panel.touch()
        self.clean = self.cache / (self.stem+"_clean.npz")
        np.savez(self.clean, capture="a"*64)

    def inputs(self):
        (self.root / "speech.json").write_text(json.dumps(self.book))
        with patch.object(creases.replay, "KEEP", self.root):
            return creases.sources(self.actor, self.root)

    def test_recorded_panel_and_track_stay_together_once(self):
        self.assertEqual(self.inputs(), {self.panel: self.clean})
        self.panel.unlink()
        (self.root / self.panel.name).touch()
        with self.assertRaisesRegex(ValueError, "original front panel"):
            self.inputs()

    def test_wrong_actor_or_replaced_solve_fails(self):
        self.actor = "speaker-v4"
        with self.assertRaisesRegex(ValueError, "binding"):
            self.inputs()
        self.actor = "speaker-v3"
        np.savez(self.clean, capture="c"*64)
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            self.inputs()

    def test_measured_lids_ignore_occluded_marks_and_avoid_blinks(self):
        p = np.zeros((10, 2, 7, 2, 2))
        p[..., 1, 1] = [9., 10., 9., 9., 10., 10., 12.]
        p[:, 1] *= 2.
        p[1, 0, :2] = np.nan
        p[2, 0] *= .2
        p[3, 1] = np.nan
        p[4, 1, :6] = np.nan
        gap = creases.open_lids(p)
        np.testing.assert_allclose(gap[:5], [1., 1., .2, 0., 0.])
        with self.assertRaises(ValueError):
            creases.open_lids(p[..., 0])

    def test_still_only_run_never_loads_a_previous_speaking_take(self):
        from thrum_pipeline.sculpt.joint import living

        with patch.object(living, "FOLDS", self.root):
            with self.assertRaises(FileNotFoundError):
                living.spoken_folds(self.actor, "speech")
            file = self.root / f"{self.actor}_films.npz"
            file.touch()
            self.assertIsNone(living.spoken_folds(self.actor, "photos"))
            self.assertEqual(living.spoken_folds(self.actor, "speech"), file)
            self.assertEqual(living.spoken_folds(self.actor, "available"), file)
