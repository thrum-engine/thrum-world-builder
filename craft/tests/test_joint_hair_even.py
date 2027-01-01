"""The check of hair against a photograph, on a made-up head: an oval face with a cap of striped hair before white ground."""

import unittest

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint import hair_even as h

HIGH, WIDE, MM = 700, 640, 0.5


def head(line: float = 60, rim: float = 1.0, stripes: float = 1.0, lean: float = 0.0, loose: int = 24) -> tuple:
    """line: mm from between the brows to the hair; rim: how dark the outer 8 mm are against the inside; stripes: their strength; lean: degrees they are turned; loose: single hairs
    that rise 7 mm off the outline and come back to it."""
    y, x = np.mgrid[0:HIGH, 0:WIDE].astype(np.float32)
    cx, cy = WIDE / 2, 330
    a, b = (x - cx) * MM, (y - cy) * MM  # mm from between the brows
    outer = np.hypot(a / 95, (b - 10) / 125) < 1
    face = np.hypot(a / 62, (b - 35) / (35 + line)) < 1
    part = np.where(face, h.FACE, np.where(outer, h.HAIR, 0)).astype(np.uint8)
    c, s = np.cos(np.radians(lean)), np.sin(np.radians(lean))
    wave = sum(np.sin(2 * np.pi * (a * c + b * s) / w) for w in (0.75 * 2, 3, 6, 12)) / 4
    light = 0.25 * np.exp(0.5 * stripes * wave)
    deep = cv2.distanceTransform((part != 0).astype(np.uint8), cv2.DIST_L2, 5) * MM
    light = light * np.where(deep < 8, rim, 1.0)
    im = np.ones((HIGH, WIDE, 3), np.float32)
    im[part == h.HAIR] = (light[..., None] * (1.6, 0.9, 0.5))[part == h.HAIR]
    im[part == h.FACE] = (0.85, 0.68, 0.6)
    im = (np.clip(im, 0, 1) * 255).astype(np.uint8)
    for k in range(loose):
        t = 2 * np.pi * (k + 0.5) / loose + np.linspace(-0.12, 0.12, 40)
        out = -2 + 9 * np.cos(np.linspace(-np.pi / 2, np.pi / 2, 40))
        p = np.c_[cx + (95 + out) * np.sin(t) / MM, cy + (10 - (125 + out) * np.cos(t)) / MM]
        cv2.polylines(im, [np.rint(p * 16).astype(np.int32)], False, (190, 165, 150), 1, cv2.LINE_AA, 4)
    q = np.zeros((478, 2), np.float32)
    q[9], q[10], q[152], q[[33, 133, 362, 263]] = (cx, cy), (cx, cy - 87 / MM), (cx, cy + 90 / MM), (cx, cy + 20 / MM)
    return im, part, q


class HairEvenTests(unittest.TestCase):
    def off(self, **other) -> tuple[dict, list[str]]:
        one, two = (h.of(im, part, q, MM) for im, part, q in (head(), head(**other)))
        off = h.compare(one, two)
        return off, h.judged(off)

    def test_the_same_hair_passes(self) -> None:
        self.assertEqual(self.off()[1], [])

    def test_a_hairline_too_high_is_named(self) -> None:
        off, said = self.off(line=70)
        self.assertAlmostEqual(off["line"][0], 10, delta=1.5)
        self.assertTrue(any("hairline at +0" in s and "too high" in s for s in said), said)

    def test_a_dark_rim_is_named_and_the_inside_left_alone(self) -> None:
        _, said = self.off(rim=0.4)
        self.assertTrue(any("1 to 4 mm deep" in s and "too dark" in s for s in said), said)
        self.assertFalse(any("25 to 40 mm deep" in s for s in said), said)

    def test_hair_without_strands_is_named(self) -> None:
        off, said = self.off(stripes=0.4)
        self.assertLess(off["strands"]["above"][3], 0.6)
        self.assertTrue(any("strands of 2 to 4 mm" in s for s in said), said)

    def test_loose_hairs_are_counted_and_missing_ones_named(self) -> None:
        off, said = self.off(loose=10)
        outline = np.pi * (95 + 125 + 10) / 10  # centimetres, near enough
        for hers, ours in off["stray"]["all"][:2]:
            self.assertAlmostEqual(hers, 2 * 24 / outline, delta=0.15)
            self.assertAlmostEqual(ours, 2 * 10 / outline, delta=0.1)
        self.assertEqual(off["stray"]["all"][2], (0, 0))
        self.assertTrue(any("loose hairs 5 mm outside" in s for s in said), said)

    def test_strands_that_run_another_way_are_named(self) -> None:
        off, said = self.off(lean=30)
        self.assertAlmostEqual(off["way"], 30, delta=5)
        self.assertTrue(any("degrees off" in s for s in said), said)


if __name__ == "__main__":
    unittest.main()
