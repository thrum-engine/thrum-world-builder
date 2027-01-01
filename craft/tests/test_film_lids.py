"""An oblique camera must not add asymmetry to the brows or median squint."""
import unittest
from pathlib import Path
import tempfile

import numpy as np

from thrum_pipeline.sculpt.joint.speech import eyemotion as eyes


class Lids(unittest.TestCase):
    def test_removed_gap_follows_each_stroke_through_the_two_clocks(self):
        delta = [0., 1., 4., 2., .1, 0., 1., 2., 2., .6, -.2, .5]
        closure = eyes.strokes(delta, [2, 7])
        np.testing.assert_allclose(closure, [0, .25, 1, .5, .025, 0, .5, 1, 1, .3, 0, 0])
        film = np.arange(len(delta))/24 - .25
        retimed = film + np.maximum(film, 0) * .5
        a, b = [np.array(eyes.pack(t, closure)["blinkTrack"]) for t in (film, retimed)]
        np.testing.assert_array_equal(a[:, 1], b[:, 1])
        np.testing.assert_allclose(b[:, 0], retimed, atol=1e-6)
        np.testing.assert_allclose(a[:, 0], film, atol=1e-6)

    def test_no_blink_does_not_schedule_a_synthetic_one(self):
        self.assertEqual(eyes.pack([0, .1], eyes.strokes([1., 0.], [])), {})
        self.assertEqual(eyes.pack([0, .1], []), {})
        with self.assertRaises(ValueError):
            eyes.pack([0, -.1], [1., 0.])
        with self.assertRaises(ValueError):
            eyes.pack([0, .1], [1., np.nan])

    def test_partial_visibility_limits_the_full_close_around_a_blink(self):
        lids = np.zeros((7, 2, 7, 2, 2))
        lids[..., 1, 1] = np.arange(1., 8.) * 2
        lids[2:4] = np.nan
        lids[2, 0, 2] = [[0., 0.], [0., 3.]]
        lids[4, :, :, 1, 1] *= .6
        closure = eyes.strokes([0, 0, 9, 10, 7, 0, 0], [3], lids)
        np.testing.assert_allclose(closure, [0, 0, .5, 1, .4, 0, 0])
        lids.fill(np.nan)
        np.testing.assert_allclose(eyes.strokes([0, 0, 9, 10, 7, 0, 0], [3], lids), [0, 0, .9, 1, .7, 0, 0])

    def test_scale_and_rotated_eye(self):
        points = np.zeros((2, 478, 3))
        points[:, [263, 133], 0] = 45
        points[:, eyes.LOWER[0], 1] = 16
        points[:, eyes.LOWER[1], 1] = 12
        points[1, :, :2] = 2 * points[0, :, :2] @ np.array([[0, 1], [-1, 0]])
        points[1, :, :2] += [23, 40]
        np.testing.assert_allclose(eyes.gaps(points, np.array([2,4])), [[8,6],[8,6]])

    def test_projection_preserves_squint_and_brows_and_keeps_real_wink(self):
        rng = np.random.default_rng(42)
        matrix = rng.standard_normal((6, 40))
        psi = rng.standard_normal((24, 40))
        gap = np.tile([7., 8.], (24,1))
        gap[1] = np.nan
        gap[12] = [1., 8.]
        result = eyes.align(psi, gap, slice(5), [19], matrix)
        prev = psi @ matrix.T
        seen = result @ matrix.T
        np.testing.assert_allclose(result[[1,17,19,23]], psi[[1,17,19,23]])
        np.testing.assert_allclose(seen[:,2:], prev[:,2:], atol=1e-10)
        np.testing.assert_allclose(seen[:,:2].sum(1), prev[:,:2].sum(1), atol=1e-10)
        self.assertAlmostEqual(seen[12,0] - seen[12,1], -6)
        self.assertAlmostEqual(seen[8,0] - seen[8,1], 0)

    def test_other_recording_cannot_take_over_one_eye(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "observed.npz"
            np.savez(path,source="abc")
            with self.assertRaisesRegex(ValueError, "different captures"):
                eyes.measured(path, {"source": "prefix:def"})
