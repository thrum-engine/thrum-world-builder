"""Motion measurements distinguish a partly covered incisor from a wet lip."""
import unittest
import numpy as np
from thrum_pipeline.sculpt.joint.speech import aperture, rim_colour as rim


IVORY = np.array([.92, .87])
PINK = np.array([.65, .60])
BASE = np.array([-6., 4., -3., 1., 3., 3.])


def colour(mark=BASE, white=1., gain=1., scale=2.):
    # A pixel is 0.5 mm high. Put both boundaries halfway between rows.
    x, y = 20., 25.5
    bgr = np.zeros((48, 41, 3), dtype=np.uint8)
    bgr[...] = (120, 130, 200)
    tooth = (PINK+(IVORY-PINK)*white)[::-1]
    a, b = [int(y+u*scale+.5) for u in mark[[3, 1]]]
    bgr[a:b] = np.rint(200*np.r_[tooth, 1.])
    return rim.strip(bgr*gain, (x, y), scale, mark)


class WetEdge(unittest.TestCase):
    def test_strip_preserves_illumination_and_scale(self):
        a = colour()
        b = colour(gain=.75)
        np.testing.assert_allclose(a.colour, b.colour)
        tooth, tissue, loss = rim.anchors([a, b, a])
        np.testing.assert_allclose(tooth, IVORY)
        np.testing.assert_allclose(tissue, PINK)
        self.assertAlmostEqual(loss, 0)
        anchor = (tooth, tissue, loss)
        for k in (1., 2., 4.):
            for f in (0., .5, 1.):
                self.assertAlmostEqual(rim.amount(colour(scale=k, white=f), anchor)/k, 3*f)

    def test_contact_and_dropout_are_not_jaw_targets(self):
        src = np.tile(BASE, (9, 1))
        src[7, 2] = src[7, 3]-.4
        src[8, 3] = np.nan
        strips = [colour()]*5 + [colour(white=f) for f in (0., .5, 0.)] + [None]
        out = rim.measured(src, strips)
        np.testing.assert_array_equal(src[:5], out[:5])
        np.testing.assert_array_equal(src[7:], out[7:])
        self.assertEqual(out[5, 3], 4)
        self.assertAlmostEqual(out[6, 3], 2.5)
        self.assertEqual(out[5, 5], 0)
        self.assertEqual(src[5, 5], 3)
        seen = aperture.exposures(out)
        self.assertEqual(seen[5, 5], 0)
        self.assertAlmostEqual(seen[6, 2], 1.5)
        with self.assertRaises(ValueError):
            rim.measured(src, strips[:-1])

    def test_strip_and_landmarks_do_not_hide_the_same_tooth_twice(self):
        # The bottom 1.5 mm of a 3 mm label belongs to lip in both
        # measurements. A second subtraction would lose the entire tooth.
        from pathlib import Path
        from unittest.mock import patch
        from thrum_pipeline.sculpt.joint.speech import lip_pixels
        n = 8
        track = dict(fps=24, capture="paired", size=[48, 41])
        points = np.zeros((n, 2, aperture.COUNT, 2))
        points[..., 0] = np.linspace(2., 38., aperture.COUNT)
        projection = (points, np.full(n, 2.), np.zeros((n, 3)), np.zeros((n, 3)))
        observed = np.tile(BASE, (aperture.COUNT+1, 1))
        profiles = np.full(aperture.COUNT, 10.), np.zeros(aperture.COUNT)
        # No additional enamel edge in this recording. Keep a real camera
        # footprint so the independent edge reader sees an empty strip.
        labels = dict(parts_box=np.tile([0., 0., 41.], (n, 1)), parts=np.zeros((n, 41, 41), dtype="u1"))
        def strips(*args, **kw):
            kw["strips"].extend([colour()]*5+[colour(white=.5)]*3)
            for i in range(n):
                kw["boundary"](i, np.zeros((48, 41, 3), dtype="u1"))
            return np.zeros((n, 3))
        change = np.broadcast_to(np.array([[0.], [1.5]]), (2, aperture.COUNT))
        with patch.object(aperture, "projection", return_value=projection), \
             patch.object(aperture, "observe", return_value=observed), \
             patch.object(aperture, "profiles", return_value=profiles), \
             patch.object(aperture, "corners", side_effect=strips), \
             patch.object(lip_pixels, "load", return_value=[None]*n), \
             patch.object(lip_pixels, "observe", return_value=change):
            rows = aperture.measure(Path("panel.mov"), track, labels, markers=Path("markers.npz"))
        np.testing.assert_allclose(rows[:, 5], 1.5)
        np.testing.assert_allclose(rows[:, 6], 1.)
        np.testing.assert_allclose(rows[:, 7], 4.)
        np.testing.assert_allclose(rows[:, 9+aperture.CENTRE], 8.5)
        np.testing.assert_allclose(rows[:, -2:], np.tile([-9., 9.], (n, 1)))

    def test_unreliable_recording_does_not_invent_an_edge(self):
        for strips in ([colour(), None, colour(white=0.)], [colour(white=0.)]*5):
            src = np.tile(BASE, (len(strips), 1))
            self.assertIsNone(rim.anchors(strips))
            np.testing.assert_array_equal(rim.measured(src, strips), src)
        self.assertIsNone(rim.strip(np.zeros((8, 8, 3)), (4, 4), 1., BASE*0))
        incomplete = rim.Strip(np.arange(4), np.tile(PINK, (4, 1)), 4., 1.)
        self.assertEqual(rim.amount(incomplete, (IVORY, PINK, 0)), 4)

    def test_subpixel_footprints_are_integrated(self):
        mix = rim.Strip(np.array([-1., 0.]), np.stack([PINK, IVORY]), 1.25, 1.)
        self.assertAlmostEqual(rim.amount(mix, (IVORY, PINK, 0)), .5)
        self.assertAlmostEqual(rim.amount(mix, (IVORY, PINK, 1)), 1.25)
