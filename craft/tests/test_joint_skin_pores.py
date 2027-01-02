"""Pores and fine lines taken from the picture somebody was cast with."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from thrum_pipeline.sculpt.joint import close_ups as C
from thrum_pipeline.sculpt.joint import skin_pores as P
from thrum_pipeline.sculpt.joint import skin_spots as S


class Pores(unittest.TestCase):
    def test_every_place_of_the_face_finds_the_pixel_that_shows_it(self) -> None:
        # A camera that sees a slanted, slightly bent piece of the layout.
        high, wide = 600, 700
        yy, xx = np.mgrid[:high, :wide].astype(np.float32)
        window = (0.0, 0.0, 1.0)
        at = np.dstack([0.2 + 0.0008 * xx + 0.00005 * yy, 0.2 + 0.0009 * yy - 0.00003 * xx + 2e-8 * xx**2])
        to, w = P.places(at, np.ones((high, wide), np.float32), window, 2048, small=512)
        y, x = np.nonzero(w > 0.99)
        place = np.column_stack([(x + 0.5) / 2048, (y + 0.5) / 2048])
        px = to[y, x]
        seen = np.column_stack([0.2 + 0.0008 * px[:, 0] + 0.00005 * px[:, 1], 0.2 + 0.0009 * px[:, 1] - 0.00003 * px[:, 0] + 2e-8 * px[:, 0] ** 2])
        self.assertGreater(len(px), 100_000)
        self.assertLess(np.quantile(np.abs(seen - place), 0.99), 0.0008)  # a pixel of that camera

    def test_light_that_changes_slowly_is_no_detail_and_a_pore_is(self) -> None:
        yy, xx = np.mgrid[:300, :300].astype(np.float32)
        mm, w = 0.13, np.ones((300, 300), np.float32)
        slope = 0.002 * xx
        pore = -0.2 * np.exp(-((xx - 150) ** 2 + (yy - 150) ** 2) * mm**2 / (2 * 0.15**2))
        self.assertLess(np.abs(P.detail(slope, w, mm)[40:-40, 40:-40]).max(), 0.004)
        self.assertLess(P.detail(slope + pore, w, mm)[150, 150], -0.1)

    def test_at_a_slant_fine_detail_is_no_stronger_than_hers(self) -> None:
        # The left half her picture looks at squarely, the right half at a slant, and there it is a third as strong as on the page.
        high, wide, rng = 400, 800, np.random.default_rng(4)
        yy, xx = np.mgrid[:high, :wide].astype(np.float32)
        at = np.dstack([0.1 + 0.001 * xx, 0.1 + 0.001 * yy])
        ours = rng.normal(0, 0.05, (high, wide)).astype(np.float32)
        hers = rng.normal(0, 0.05, (high, wide)).astype(np.float32) * np.where(xx < 400, 1.0, 1 / 3)
        got = {"fine": (hers, ours), "there": np.ones((high, wide), np.float32), "at": at, "sure": (xx < 400).astype(np.float32), "mm": 0.125}
        k, sure, own = P.strength(got, (0.0, 0.0, 1.0), 1024)
        out = P.quieter(k, sure, own, 1.2)
        inside = lambda x, y: out[round((0.1 + 0.001 * y) * 1024), round((0.1 + 0.001 * x) * 1024)]
        self.assertAlmostEqual(float(inside(600, 200)), 1 / 3, delta=0.06)
        self.assertAlmostEqual(float(inside(200, 200)), 1, delta=0.02)
        self.assertLess(float(out[round(0.3 * 1024), round(0.93 * 1024)]), 0.5)  # nobody sees that place: as strong as at the nearest one seen at a slant

    def test_what_is_written_is_read_again_and_stands_as_the_page_showed_it(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            folder = Path(home) / "lab/skin/her"
            folder.mkdir(parents=True)
            rng = np.random.default_rng(3)
            n = 64
            relief = np.dstack([rng.integers(100, 156, (n, n)), rng.integers(108, 148, (n, n)), rng.integers(65, 191, (n, n))]).astype(np.uint8)
            Image.fromarray(relief).save(folder / "relief.webp", lossless=True)
            about = {"face_relief": "relief.webp", "relief_range_mm": 0.24, "relief_in_two": True, "shade_range_mm": 0.12, "face_shade": 0.05, "face_window": [0.06, 0.08, 0.38]}
            (folder / "skin.json").write_text(json.dumps(about))

            class Few(C.Maps):
                def __init__(self, who: str) -> None:
                    self.home, self.about = C.WEB / "lab/skin" / who, json.loads((C.WEB / "lab/skin" / who / "skin.json").read_text())
                    self.relief, self.window = np.asarray(Image.open(self.home / "relief.webp")), tuple(self.about["face_window"])

            with mock.patch.object(C, "WEB", Path(home)), mock.patch.object(C, "Maps", Few):
                one = P.Relief("her", ["cast"])
                height, grey = one.height.copy(), one.grey.copy()
                self.assertAlmostEqual(float(grey[0, 0]), (float(relief[0, 0, 1]) - 128) / 127 * 0.12 * 100 * 0.006 * P.HEADS, places=5)  # as the heads show it, whatever was made of it since
                one.write()
                two = P.Relief("her", ["cast"])
            self.assertLess(np.abs(two.height - height).max(), 0.24 / 127 / 14)  # a sixteenth of a step, as the bake writes it
            self.assertLess(np.abs(two.grey - grey).max(), 1.01 * 100 * 0.12 * P.GREY / 127)
            self.assertEqual(json.loads((folder / "skin.json").read_text())["shade_soft_mm"], 0)


    def test_the_relief_of_the_heads_is_made_as_deep_as_hers_where_both_are_known(self) -> None:
        rng = np.random.default_rng(0)
        heads = rng.normal(0, 0.012, (300, 300)).astype(np.float32)
        hers = rng.normal(0, 0.006, heads.shape).astype(np.float32)
        seen, plain = np.ones_like(heads), np.ones_like(heads)
        seen[:, 200:], plain[:60] = 0, 0
        heads[:, 200:] *= 5  # nothing is known there
        hers[:60] *= 20  # the lips
        hers[150:153] += 0.2  # a crease
        self.assertAlmostEqual(P.as_deep(heads, hers, seen, plain), 0.5, delta=0.03)
        self.assertEqual(P.as_deep(hers, heads, seen, plain), 1.0)
        self.assertEqual(P.as_deep(heads, hers, np.zeros_like(seen), plain), 1.0)

    def test_a_freckle_is_no_pore(self) -> None:
        y, x = np.mgrid[:200, :200]
        dot = lambda a, b: np.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * 2.5**2))[..., None]
        light = 0.5 * np.exp(-0.2 * dot(60, 100) * np.array([P.RED, 0.67, 1.0]) - 0.2 * dot(140, 100))
        photo = np.rint(255 * np.where(light > 0.0031308, 1.055 * light ** (1 / 2.4) - 0.055, 12.92 * light)).astype(np.uint8)
        v = P.pores(photo, np.ones((200, 200), np.float32), 0.125)
        self.assertLess(v[100, 140], -0.08)
        self.assertLess(abs(v[100, 60]), 0.012)

    def test_a_second_run_starts_where_the_first_did(self) -> None:
        """What was laid on the sides in one run is no longer there when the next one begins."""
        rng = np.random.default_rng(3)
        made = rng.integers(100, 156, (64, 64, 3), np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            Image.fromarray(made).save(home / "relief.webp", lossless=True)
            about = {"relief_range_mm": 0.2, "relief_in_two": True, "shade_range_mm": 0.12, "face_shade": 0.013, "face_relief": "relief.webp"}
            (home / "skin.json").write_text(json.dumps(about))

            kind = C.Maps

            def maps(_):
                a = json.loads((home / "skin.json").read_text())
                m = kind.__new__(kind)
                m.home, m.window, m.about, m.relief = home, (0.0, 0.0, 0.4), a, np.asarray(Image.open(home / a["face_relief"]))
                return m

            with mock.patch.object(P.C, "Maps", maps):
                first = P.Relief("x", ["cast"], afresh=True)
                grey, height = first.grey.copy(), first.height.copy()
                first.grey, first.height = grey + 0.05, height + 0.01
                first.write()
                after, again = P.Relief("x", ["cast"]), P.Relief("x", ["cast"], afresh=True)
        self.assertGreater(float((after.grey - grey).mean()), 0.04)
        np.testing.assert_allclose(again.grey, grey, atol=1e-6)
        np.testing.assert_allclose(again.height, height, atol=1e-6)

    def test_her_skin_is_carried_on_as_strong_as_it_is_and_only_from_where_it_was_seen(self) -> None:
        n, texel = 900, 0.1
        v = np.random.default_rng(1).normal(0, 0.02, (n, n)).astype(np.float32)
        cover = np.zeros((n, n), np.float32)
        cover[:, :450] = 1
        v[:, 450:] = 7.0  # never to be used
        out = P.carried(v, cover, 1 - cover, texel)
        right = out[100:-100, 560:-100]
        self.assertAlmostEqual(float(right.std()), 0.02, delta=0.0015)
        self.assertLess(np.abs(right).max(), 0.2)
        local = np.array([right[i : i + 40, j : j + 40].std() for i in range(0, 680, 40) for j in range(0, 200, 40)])
        self.assertGreater(local.min(), 0.016)  # no weaker where two pieces meet


if __name__ == "__main__":
    unittest.main()
