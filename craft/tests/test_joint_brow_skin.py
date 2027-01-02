"""The skin under the brows: where it lies, and that it goes on from the skin round it."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from thrum_pipeline.sculpt.joint import brow_skin as B
from thrum_pipeline.sculpt.joint.skin_sheets import level

BOX = (0.2, 0.2, 0.14, 0.04)  # 140 by 40 mm


def strokes() -> np.ndarray:
    """Two brows of slanting strokes, 45 by 9 mm each, a hundred millimetres of skin between their outer ends, and one hair astray."""
    s = np.ones((400, 1400, 3), np.float32)
    for left in (200, 750):
        for x in range(left, left + 450, 12):
            cv2.line(s, (x, 220), (x + 40, 130), (0.3, 0.2, 0.15), 3)
    cv2.line(s, (40, 40), (60, 20), (0.3, 0.2, 0.15), 2)
    return s


class BrowSkin(unittest.TestCase):
    def test_one_outline_for_each_brow_and_none_for_a_single_hair(self) -> None:
        lie = B.outlines(strokes(), BOX)
        self.assertEqual(len(lie), 2)
        m = B.drawn(lie, 1000)
        self.assertEqual(m[217, 200 + 40], 1)
        self.assertEqual(m[217, 200 + 72], 0)  # between the two
        self.assertEqual(m[208, 200 + 40], 0)  # above them
        self.assertAlmostEqual(m.sum() / 1000, 2 * 0.45, delta=0.15)
        self.assertGreater(B.drawn(lie, 1000, 3.0).sum(), m.sum() + 500)

    def test_a_window_shows_the_same_outlines(self) -> None:
        lie = B.outlines(strokes(), BOX)
        part = cv2.resize(B.drawn(lie, 1600, 0, (0.1, 0.1, 0.4)).astype(np.float32), (400, 400), interpolation=cv2.INTER_AREA)
        self.assertLess(np.abs(part - B.drawn(lie, 1000)[100:500, 100:500]).mean(), 0.002)

    def test_skin_under_a_brow_goes_on_from_the_skin_round_it(self) -> None:
        y, x = np.mgrid[:300, :500].astype(np.float32)
        skin = np.dstack([100 + 0.05 * x, 60 + 0.1 * y])
        hole = np.zeros((300, 500), np.uint8)
        hole[120:180, 120:380] = 1
        v = skin.copy()
        v[130:170:9, 130:370:11] = 250  # dots that a brow has left
        out = B.filled(v, hole, 0.1)
        np.testing.assert_allclose(out, skin, atol=2.5)
        np.testing.assert_allclose(out[:100], skin[:100])

    def test_the_page_and_what_was_baked_are_cleaned_and_shine_is_left(self) -> None:
        lie = [[[0.30, 0.20], [0.34, 0.20], [0.34, 0.21], [0.30, 0.21]]]
        with tempfile.TemporaryDirectory() as folder:
            web = Path(folder)
            eyes, skin = web / "lab/eyes/x", web / "lab/skin/x"
            (skin / "baked").mkdir(parents=True)
            eyes.mkdir(parents=True)
            (eyes / "lashes.json").write_text(json.dumps({"brows": {"lie": lie}}))
            (skin / "skin.json").write_text(json.dumps({"pigment": "pigment.webp", "face": "face.webp", "face_window": [0.1, 0.1, 0.4]}))
            im = np.full((512, 512, 4), 90, np.uint8)
            for home in (skin, skin / "baked"):
                for name, at in (("pigment.webp", (105, 164)), ("face.webp", (134, 282))):
                    a = im.copy()
                    a[at[0] - 1 : at[0] + 1, at[1] - 2 : at[1] + 2] = 200
                    Image.fromarray(a).save(home / name, lossless=True, exact=True)
            with mock.patch.object(B, "WEB", web):
                B.cleaned("x", log=lambda *_: None)
            for home in (skin, skin / "baked"):
                self.assertLess(np.asarray(Image.open(home / "pigment.webp")).max(), 95)
                face = np.asarray(Image.open(home / "face.webp"))
                self.assertLess(face[..., :2].max(), 95)
                self.assertEqual(face[..., 3].max(), 200)


class Level(unittest.TestCase):
    def test_a_tilt_is_no_relief_and_a_pore_is(self) -> None:
        on = np.ones((200, 200), np.float32)
        d = np.full((200, 200, 3), 0.05, np.float32)
        d[100, 100] += 0.5
        out = level(d, on, 20.0)
        self.assertLess(np.abs(out[20, 20]).max(), 1e-3)
        self.assertGreater(out[100, 100].min(), 0.45)

    def test_what_is_hair_says_nothing_about_the_skin_beside_it(self) -> None:
        on = np.ones((200, 200), np.float32)
        on[:, :100] = 0
        d = np.where(on[..., None] > 0, 0.05, 3.0).astype(np.float32) * np.ones(3, np.float32)
        out = level(d, on, 20.0)
        self.assertLess(np.abs(out).max(), 1e-3)


if __name__ == "__main__":
    unittest.main()
