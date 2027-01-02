"""Cross-check wet lip contours with the camera before moving the mesh."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from thrum_pipeline.sculpt.joint.speech import lip_pixels as edge


def setup_frame():
    image = np.full((80, 120, 3), [109, 119, 191], dtype=np.uint8)
    image[34:49] = [78, 70, 135]
    marks = np.zeros((478, 2))
    for ids, y in ((edge.UPPER, 34.), (edge.LOWER, 48.)):
        marks[ids, 0] = np.linspace(13., 107., len(ids))
        marks[ids, 1] = y
    marks[[78,308], 1] = 41.
    points = np.zeros((2,33,2))
    points[..., 0] = np.linspace(13.,107.,33)
    points[..., 1] = 41.
    return image, marks, points


class Camera(unittest.TestCase):
    def test_exact_exposures_and_panel_coordinates(self):
        with TemporaryDirectory() as d:
            file = Path(d)/"line.video.npz"
            data = dict(rects=[[0,0,320,192],[320,0,320,192]],
                        seconds=np.arange(4)/24., fps=24., points=np.zeros((4,2,478,3)))
            data["points"][:, 1, :, 0] = 4.
            np.savez(file, **data)
            view = edge.load(file, 4, (192,320), 24.)
            self.assertEqual(view.shape, (4,478,2))
            self.assertFalse(view.any())
            for n, size, fps in [(3,(192,320),24.), (4,(320,192),24.), (4,(192,320),30.)]:
                with self.assertRaises(ValueError):
                    edge.load(file, n, size, fps)
            np.savez(file, **dict(data, seconds=data["seconds"]+1/24))
            with self.assertRaisesRegex(ValueError, "clocks"):
                edge.load(file, 4, (192,320), 24.)

    def test_two_colour_boundaries_are_subpixel_and_in_physical_units(self):
        image, marks, points = setup_frame()
        delta = edge.observe(image, points, 2., marks, np.full(33, 12.), np.zeros(33))
        # Rims at 33.5 and 48.5 instead of 29 and 53 camera pixels.
        np.testing.assert_allclose(delta[:, 16], [2.25, 2.25], atol=.06)
        np.testing.assert_array_equal(delta[:, [0,-1]], 0)
        # Reversing the contrast must measure the very same edge.
        np.testing.assert_allclose(
            edge.observe(255-image, points, 2., marks, np.full(33,12.), np.zeros(33)), delta, atol=1e-6)

    def test_missing_or_unordered_markers_and_flat_light_cannot_change_the_hole(self):
        image, marks, points = setup_frame()
        def measurement():
            return edge.observe(image, points, 1., marks, np.full(33, 24.), np.zeros(33))
        self.assertTrue(measurement().any())
        original = marks.copy()
        marks[13, 0] = np.nan
        marks[14, 0] = -20.
        self.assertFalse(measurement().any())
        marks[:] = original
        image[:] = 11
        self.assertFalse(measurement().any())

    def test_off_camera_and_unconfirmed_edge_do_not_remove_visible_tissue(self):
        image, marks, points = setup_frame()
        # The two chains really share 78 and 308. With a wide opening,
        # check the independent centre instead of moving those corners
        # to two different heights in the same picture.
        marks[edge.UPPER[1:-1], 1] = 21.
        marks[edge.LOWER[1:-1], 1] = 60.
        np.testing.assert_allclose(edge.observe(image, points, 1., marks, np.full(33,24.), np.zeros(33))[:, 16], 0.)
        x = np.arange(60, 140, 2.)
        m = np.array([[60, 34], [139, 34]])
        delta = edge.boundary(image, x, np.full_like(x, 29.), np.full_like(x, 24.), 1, 1., m)
        self.assertGreater(delta[0], 4)
        self.assertFalse(delta[x>=119].any())


class Adjustment(unittest.TestCase):
    def test_seal_and_biting_edges_survive_the_neighbouring_exposures(self):
        gap = np.full((5, 33), 8.)
        gap[1] = 0.
        marks = np.tile([5., 13., 8., 10., 3., 3.], (5,1))
        marks[1] = [9., 9., 9., 9., 0., 0.]
        moves = np.tile([[1.], [2.]], (5,1,33))
        g, line, central = edge.adjust(gap, np.zeros_like(gap), marks, moves, .51)
        self.assertFalse(g[1].any())
        self.assertFalse(line[1].any())
        np.testing.assert_array_equal(central[:, 2:4], marks[:, 2:4])
        np.testing.assert_allclose(central[2], [6., 11., 8., 10., 2., 1.])
        np.testing.assert_allclose(g[2], 5.)
        np.testing.assert_allclose(line[2], -.5)
        np.testing.assert_array_equal(marks[0], [5., 13., 8., 10., 3., 3.])

    def test_unreliable_enamel_is_not_invented_when_the_lips_close(self):
        gap = np.ones((5,33))
        marks = np.tile([0., .5, np.nan, np.nan, 0., 0.], (5,1))
        moves = np.full((5,2,33), 1.5)
        g, mid, middle = edge.adjust(gap, np.zeros_like(gap), marks, moves, .51)
        self.assertFalse(g.any())
        self.assertFalse(mid.any())
        np.testing.assert_allclose(middle[:,0], middle[:,1])
        np.testing.assert_array_equal(middle[:,4:], 0.)
        moves[4,0,12] = np.nan
        with self.assertRaises(ValueError):
            edge.adjust(gap, np.zeros_like(gap), marks, moves, .51)


class EnamelBoundary(unittest.TestCase):
    def fixture(self):
        image, _, points = setup_frame()
        labels = np.tile([-7., 7., -2., 2., 5., 5.], (33, 1))
        return image, points, labels

    def test_dark_enamel_bounds_the_upper_roll_on_its_own_rays(self):
        image, points, marks = self.fixture()
        image[35:40, 45:76] = [97, 103, 113]
        limit = edge.enamel_ceiling(image, points, 1., np.full(33, 14.), np.zeros(33), marks)
        self.assertTrue(.1 < limit[0, 16] < 1.2)
        self.assertTrue(np.isinf(limit[1]).all())
        self.assertTrue(np.isinf(limit[0, :7]).all())

    def test_no_constraint_for_unresolved_or_obscured_enamel(self):
        image, points, marks = self.fixture()
        image[34:40] = [118, 135, 141]
        marks[2, 2:4] = np.nan
        marks[4, 4] = .25
        points[:, 0, 0] = -20.
        with np.errstate(all="raise"):
            limit = edge.enamel_ceiling(image, points, 1., np.full(33, 14.), np.zeros(33), marks)
        self.assertTrue(np.isinf(limit[0, [0, 2, 4]]).all())
        self.assertEqual(limit[0, 16], 0.)
        self.assertTrue(np.isinf(limit[1]).all())

    def test_adjacent_frames_cannot_cover_a_measured_cutting_edge(self):
        gap = np.full((5, 33), 12.)
        marks = np.tile([-6., 6., -1., 2., 5., 4.], (5, 1))
        moves = np.ones((5, 2, 33))*2.
        limit = np.full_like(moves, np.inf)
        limit[2, 0, 16] = .2
        g, line, middle = edge.adjust(gap, np.zeros_like(gap), marks, moves, .57, ceiling=limit)
        self.assertAlmostEqual(g[2, 16], 9.8)
        self.assertAlmostEqual(line[2, 16], -.9)
        np.testing.assert_allclose(middle[2], [-5.8, 4., -1., 2., 4.8, 2.])
        np.testing.assert_array_equal(moves, 2.)
        for bad in (limit[:, :1], np.full_like(moves, -.1), np.full_like(moves, np.nan)):
            with self.assertRaises(ValueError):
                edge.adjust(gap, np.zeros_like(gap), marks, moves, .57, ceiling=bad)


if __name__ == "__main__":
    unittest.main()
