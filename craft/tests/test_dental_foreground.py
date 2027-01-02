"""What a partially occluded dental portrait can and cannot tell the cast."""
from types import SimpleNamespace
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint.mouth_foreground import foreground
from thrum_pipeline.sculpt.joint.teeth import Fit, Shot


class Foreground(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((160, 240))
        self.hole = (x > 14) & (x < 226) & (y >= 10) & (y < 150)
        self.image = np.full((160, 240, 3), (30, 10, 10), np.uint8)
        self.ivory = (214, 192, 182)
        self.image[10:47, 42:190] = self.ivory
        self.image[70:, 48:192] = (174, 106, 115)
        # Exposed posterior teeth on both sides.
        self.image[92:140, 21:48] = self.ivory
        self.image[92:140, 192:219] = self.ivory

    def test_only_the_lower_soft_surface_is_hidden(self):
        for step in (1, 2):
            for gain in (1., .63):
                image = (self.image[::step, ::step]*gain).astype(np.uint8)
                hole = self.hole[::step, ::step]
                mask = foreground(image, hole)
                self.assertIsNotNone(mask)
                self.assertFalse((mask & ~hole).any())
                self.assertTrue(mask[110//step, 120//step])
                self.assertFalse(mask[25//step, 120//step])
                self.assertFalse(mask[110//step, 30//step])
                self.assertFalse(mask[110//step, 210//step])

    def test_an_oblique_view_can_have_its_brightest_teeth_to_one_side(self):
        self.image[10:47, :150] = (63, 23, 24)
        self.image[10:47, 150:225] = self.ivory
        for sign in (-1, 1):
            mask = foreground(self.image[:, ::sign], self.hole[:, ::sign])
            self.assertTrue(mask[120, 120])
            self.assertFalse(mask[28, 180 if sign > 0 else 60])

    def test_a_strip_of_enamel_below_the_tongue_preserves_the_row(self):
        self.image[134:150, 42:191] = self.ivory
        self.assertIsNone(foreground(self.image, self.hole))

    def test_a_dark_opening_or_a_bright_glint_is_insufficient(self):
        self.image[70:, 48:192] = (42, 16, 13)
        self.image[110:120, 110:121] = (246, 191, 170)
        self.assertIsNone(foreground(self.image, self.hole))

    def test_sparse_or_indeterminate_pixels_produce_no_mask(self):
        for hole in (np.zeros_like(self.hole), self.hole & (np.arange(240) == 80),
                     self.hole & (np.arange(160)[:, None] < 41)):
            self.assertIsNone(foreground(self.image, hole))
        image = np.full_like(self.image, 175)
        self.assertIsNone(foreground(image, self.hole))

    def test_a_tongue_does_not_close_the_lips(self):
        x = np.linspace(20, 220, 25)
        uv = np.column_stack([np.tile(x, 2), np.repeat([10, 150], 25)])
        shot = Shot("test", self.image, self.image, 1., (0., 0.), 720., uv=uv)
        shot.occluded = foreground(self.image, self.hole)
        fit = SimpleNamespace(slot=np.arange(50), is_lip=np.ones(50, bool), at=np.arange(50),
                              dental=SimpleNamespace(adapter=SimpleNamespace(
                                  vertex_groups={"upper_lip": np.arange(50) < 25})))
        aperture = Fit.opening(fit, shot)
        visible = Fit.opening(fit, shot, teeth=True)
        self.assertGreater(aperture[118, 120], 20.)
        self.assertEqual(visible[118, 120], 0.)
        self.assertGreater(visible[32, 120], 10.)

    def test_only_the_free_pose_can_use_the_obstructed_lower_markers(self):
        class Probe(Fit):
            def __init__(self):
                self.seen = []

            def _search(self, shots, log, **kw):
                self.H = "bite"
                self.seen.append([s.name for s in shots])
                return [s.name+"1" for s in shots]

            def run(self, shots, *, frozen, views=None, **kw):
                self.H = "local"
                self.seen.append(([s.name for s in shots], frozen, kw["lens_sd"]))
                return ["start" if views is None else views[0]+"3"]

            def place_jaw(self, s, v, log):
                return v+"2"

        def shot(name, covered=False, together=False):
            return Shot(name, self.image, self.image, 1., (0., 0.), 720., together=together,
                        occluded=self.hole if covered else None)

        fit = Probe()
        result = fit.search([shot("front", together=True), shot("hidden", covered=True),
                             shot("side")], lens_sd=60.)
        self.assertEqual(result, ["front1", "start23", "side1"])
        self.assertEqual(fit.seen, [["front", "side"], (["hidden"], True, 60.), (["hidden"], True, 60.)])
        self.assertEqual(fit.H, "bite")
