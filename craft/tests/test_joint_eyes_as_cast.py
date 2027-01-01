"""Lids, creases and brows taken from the picture somebody was cast with."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

from thrum_pipeline.sculpt.joint import brow_hairs as B
from thrum_pipeline.sculpt.joint import eyelids as L
from thrum_pipeline.sculpt.joint import settle_face as F


def socket(upper_mm: float, lower_mm: float, bad: float = 0.0) -> SimpleNamespace:
    t, R = np.linspace(0, 1, L.TABLE), 12.5
    up, low = upper_mm / R * np.sin(np.pi * t), lower_mm / R * np.sin(np.pi * t)
    up[(t > 0.2) & (t < 0.3)] += bad / R  # a wet spot taken for the edge
    return SimpleNamespace(R=R, upper=up, lower=low, meet=low.copy())


class Lids(unittest.TestCase):
    def test_eyes_open_as_far_as_in_the_casting_picture_and_corners_stay(self) -> None:
        eyes, seen = [socket(4.0, -4.6), socket(3.9, -4.5)], [socket(4.3, -4.9, bad=1.5), socket(4.2, -4.8)]
        L.opened(eyes, seen, lambda *_: None)
        mid = L.TABLE // 2
        self.assertAlmostEqual(12.5 * eyes[0].upper[mid], 4.3, delta=0.06)
        self.assertAlmostEqual(12.5 * eyes[0].lower[mid], -4.9, delta=0.06)
        for e in eyes:
            self.assertAlmostEqual(float(e.upper[0]), 0, delta=1e-9)
            self.assertAlmostEqual(float(e.upper[-1]), 0, delta=1e-9)
            self.assertTrue((e.upper >= e.lower - 1e-12).all() and (e.meet >= e.lower - 1e-12).all() and (e.meet <= e.upper + 1e-12).all())

    def test_what_the_page_shows_less_is_added(self) -> None:
        plain, more = [socket(4.0, -4.6)], [socket(4.0, -4.6)]
        L.opened(plain, [socket(4.0, -4.6)], lambda *_: None)
        L.opened(more, [socket(4.0, -4.6)], lambda *_: None, {"upper": 0.3, "lower": -0.3})
        mid = L.TABLE // 2
        self.assertAlmostEqual(12.5 * (more[0].upper - plain[0].upper)[mid], 0.3, delta=0.01)
        self.assertAlmostEqual(12.5 * (more[0].lower - plain[0].lower)[mid], -0.3, delta=0.01)


class Brows(unittest.TestCase):
    def test_a_brow_reaches_to_the_tips_of_its_hairs_but_not_to_a_freckle(self) -> None:
        k, own = 8.0, np.ones((240, 480), np.float32)
        own[90:150, 80:400] = 0.4
        own[75:91, 200:203] = 0.5  # one hair that stands out of it
        own[60:66, 300:306] = 0.5  # a freckle above it
        here = np.zeros_like(own)
        here[95:145, 90:380] = 1
        w = B.extent(own, here, np.ones(own.shape, bool), k)
        self.assertGreater(float(w[100:140, 100:390].min()), 0.95)
        self.assertGreater(float(w[80:88, 201].min()), 0.5)
        self.assertEqual(float(w[63, 303]), 0.0)
        self.assertEqual(float(w[:40].max()), 0.0)

    def test_the_tint_of_her_own_strokes_also_says_how_dark_the_brow_is(self) -> None:
        with tempfile.TemporaryDirectory() as d, mock.patch.object(F, "WEB", Path(d)):
            home = Path(d) / "lab" / "eyes" / "somebody"
            home.mkdir(parents=True)
            Image.fromarray(np.full((20, 40, 3), 150, np.uint8)).save(home / "brows.png")
            for own, want in ((True, 1), (False, 0)):
                (home / "lashes.json").write_text(json.dumps({"stain": [0, 0, 1, 1], "stain_depth": [1.0, 1.0, 1.0], "brows": {"own_strokes": own}}))
                got = F.stained("somebody", np.array([[0.9, 0.9, 0.9], [0.6, 0.6, 0.6]]))
                (self.assertGreater if want else self.assertAlmostEqual)(got[0], 1.2 if want else 1.0)


class Creases(unittest.TestCase):
    def test_a_dark_line_in_the_photograph_asks_for_a_darker_crease(self) -> None:
        mm, points = 0.1, np.zeros((478, 2))
        points[159], points[386] = (150, 200), (450, 200)
        photo, ours = (np.full((300, 600, 3), 200, np.uint8) for _ in range(2))
        photo[148:152], ours[148:152] = 90, 170  # five millimetres above the lid
        got = F.creases({"laid": photo, "ours": ours, "points": points, "mm": mm})
        self.assertGreater(got["deep"][0], 1.0)
        self.assertLess(got["deep"][1], 0.5)
        self.assertAlmostEqual(got["off"], got["deep"][0] - got["deep"][1])


if __name__ == "__main__":
    unittest.main()
