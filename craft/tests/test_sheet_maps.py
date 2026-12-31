"""The checks on normals and depth: a true pair passes, and every way of spoiling it that we know of is caught."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from thrum_pipeline.playground.sheets.maps import check, onto, outline, skin, unit

FIELD = {"id": "left", "w": 360, "h": 450, "mm_per_px": 0.85}


def head(turn: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An egg with a nose and an eye socket, seen from `turn` degrees to its side: normals, depth in millimetres, outline."""
    h, w, mm = FIELD["h"], FIELD["w"], FIELD["mm_per_px"]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    X, Y = (x - w / 2) * mm, (h / 2 - y) * mm
    inside = 1 - (X / 80) ** 2 - (Y / 115) ** 2
    on = inside > 0
    z = 95 * np.sqrt(np.maximum(inside, 0))
    a = np.radians(turn)
    bump = lambda cx, cy, s, tall: tall * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * s * s))
    z = z + bump(60 * np.sin(a) + 12, -12, 11, 22) - bump(60 * np.sin(a) - 26, 14, 10, 8) + 0.25 * np.sin(X * 1.7) * np.sin(Y * 1.9)
    gy, gx = np.gradient(z)
    n = unit(np.dstack([-gx / mm, gy / mm, np.ones_like(z)]))
    n[~on] = 0
    return n.astype(np.float32), np.where(on, z - np.median(z[on]), np.nan).astype(np.float32), on


class SheetMapTests(unittest.TestCase):
    def setUp(self) -> None:
        self.n, self.z, self.on = head(30)

    def failing(self, n=None, z=None, mirror=2.0, agree=0.97, clay=True) -> set[str]:
        n, z = self.n if n is None else n, self.z if z is None else z
        return {c["id"] for c in check(FIELD, n, z, self.on, mirror, agree, *((self.n, self.on) if clay else ())) if not c["ok"]}

    def test_a_true_pair_passes(self) -> None:
        self.assertEqual(self.failing(), set())

    def test_every_check_is_there_and_says_what_it_means(self) -> None:
        said = check(FIELD, self.n, self.z, self.on, 2.0, 0.97, self.n, self.on)
        self.assertEqual([c["id"] for c in said], ["figure", "outline", "mirror", "depth", "clay", "fine"])
        self.assertTrue(all(c["field"] == "left" and len(c["meaning"]) > 20 for c in said))

    def test_mirrored_and_upside_down_normals_are_caught(self) -> None:
        self.assertIn("depth", self.failing(self.n * [-1, 1, 1]))
        self.assertIn("depth", self.failing(self.n * [1, -1, 1]))
        self.assertIn("clay", self.failing(self.n * [-1, 1, 1]))

    def test_a_tilted_map_is_caught(self) -> None:
        a = np.radians(45)
        turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]], np.float32)
        self.assertTrue(self.failing(self.n @ turn.T) & {"depth", "clay"})

    def test_an_inverted_depth_is_caught(self) -> None:
        self.assertIn("depth", self.failing(z=-self.z))

    def test_blank_and_noisy_maps_are_caught(self) -> None:
        flat = np.zeros_like(self.n)
        flat[..., 2] = 1
        self.assertIn("fine", self.failing(flat))
        noise = unit(self.n + np.random.RandomState(1).normal(0, 0.3, self.n.shape).astype(np.float32))
        self.assertIn("fine", self.failing(noise))

    def test_a_guess_and_a_dirty_outline_are_caught(self) -> None:
        self.assertEqual(self.failing(mirror=14.0), {"mirror"})
        self.assertEqual(self.failing(agree=0.7), {"outline"})

    def test_a_part_alone_is_known_by_its_colour_and_its_shadow_stays_out(self) -> None:
        rgb = np.full((300, 300, 3), 255, np.uint8)
        cv2.ellipse(rgb, (150, 210), (110, 14), 0, 0, 360, (120, 120, 122), -1)  # shadow on the ground
        cv2.ellipse(rgb, (150, 150), (100, 55), 0, 0, 360, (214, 168, 148), -1)
        cv2.circle(rgb, (100, 140), 9, (236, 232, 228), -1)  # a nail
        stands_out = rgb.min(2) < 245
        mine = skin(rgb, stands_out)
        self.assertTrue(mine[140, 100] and mine[150, 150])
        self.assertFalse(mine[219, 150])
        mask, agree = outline(stands_out, mine)
        self.assertLess(agree, 0.93)
        self.assertFalse(mask[222, 150])
        self.assertGreater(outline(mine, mine)[1], 0.99)

    def test_an_empty_field_is_caught(self) -> None:
        said = check(FIELD, self.n, self.z, np.zeros_like(self.on), 0.0)
        self.assertEqual([(c["id"], c["ok"]) for c in said], [("figure", False)])

    def test_the_outline_leaves_out_what_is_not_the_person(self) -> None:
        band = self.on.copy()
        band[200:230] = True
        kept, agree = outline(band, self.on)
        self.assertLess((kept & ~self.on).sum(), 0.15 * (band & ~self.on).sum())
        self.assertLess(agree, outline(self.on, self.on)[1])

    def test_the_clay_is_laid_onto_a_figure_of_another_size(self) -> None:
        small = cv2.resize(self.n, None, fx=0.8, fy=0.8), cv2.resize(self.on.astype(np.uint8), None, fx=0.8, fy=0.8) > 0
        n, on = onto(*(np.pad(a, ((30, 0), (10, 0), *([(0, 0)] if a.ndim == 3 else []))) for a in small), self.on)
        both = on & self.on
        self.assertGreater(both.sum(), 0.97 * self.on.sum())
        self.assertLess(np.degrees(np.median(np.arccos(np.clip((n[both] * self.n[both]).sum(1), -1, 1)))), 6)


if __name__ == "__main__":
    unittest.main()
