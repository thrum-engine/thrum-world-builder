"""An independent check of radiometry on the central pair of incisors."""
import base64
import tempfile
import unittest
from pathlib import Path

import numpy as np

from thrum_pipeline.sculpt.joint import filmed, mouth_meter as meter
from thrum_pipeline.sculpt.joint.mouth_fit import lab, rgb


def room(sky=1., elevation=0., strength=0., axes=np.eye(3)):
    pixels = np.full((32, 64, 3), sky, dtype="<f2")
    return meter.Environment({
        "key": {"az": 0., "el": elevation, "wide": 2., "E": strength, "colour": [1., 1., 1.]},
        "dome": {"height": 32, "width": 64, "half": base64.b64encode(pixels).decode()},
    }, axes)


def read(env, high, low, *, cut=90., front=1., wall=0.):
    # Both planes defining each lip are seen at the same angle.
    hi, lo, edge = np.tan(np.deg2rad([high, low, cut]))
    rim = np.array([[[[0., hi*8., 8.], [0., hi*10., 10.]],
                      [[0., lo*8., 8.], [0., lo*10., 10.]]]])
    return env.incident(
        np.zeros((1, 3)), np.array([[[0., 0., 1.], [0., 0., -1.]]]),
        np.array([[front, 1.-front]]), rim, np.array([0., edge*4., 4.]), cut < 90.,
        np.full((1, 3), wall),
    )[0]


class MouthMeter(unittest.TestCase):
    def test_constant_room_projected_area_and_inward_face(self):
        env = room()
        for a in (0., 15., 30., 60., 85.):
            # A symmetric slit is a band of the unit disk projected
            # along the surface normal. Height is sin(a) at x=0.
            for outer in (0., .6, 1.):
                expected = outer*np.sin(np.deg2rad(a))
                np.testing.assert_allclose(read(env, a, -a, front=outer), expected, atol=.005)
        np.testing.assert_allclose(read(env, -2., 2.), 0.)
        np.testing.assert_allclose(read(env, 0., 0., wall=.1), .1)

    def test_upper_teeth_obstruct_lower_and_lamp_uses_portrait_axes(self):
        env = room(0., 30., np.pi)
        np.testing.assert_allclose(read(env, 55., -15.), np.cos(np.pi/6), atol=.001)
        np.testing.assert_allclose(read(env, 55., -15., cut=0.), 0., atol=.001)
        axes = [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]
        np.testing.assert_allclose(read(room(0., 30., np.pi, axes), 55., -15.), 0.)
        np.testing.assert_allclose(read(room(0., 120., np.pi), 55., -15.), 0.)
        with self.assertRaises(ValueError):
            room(axes=np.ones((3, 3)))

    def test_incomplete_or_occluded_measurements_cannot_replace_the_still(self):
        invalid = np.full((8, 3), np.nan)
        self.assertIsNone(meter.combine([invalid, np.zeros_like(invalid), np.ones((3, 3))*.4]))
        a, b = [rgb(np.array([light, 2., 12.])) for light in (66., 76.)]
        many = np.tile(a, (100, 1))
        few = np.tile(b, (5, 1))
        many[:15] = np.inf
        np.testing.assert_allclose(meter.combine([many, few]), (a+b)/2., atol=1e-5)
        self.assertLess(lab(meter.combine([np.full((8, 3), .99)]))[0], 90.)
        self.assertGreater(lab(meter.combine([np.full((8, 3), .03)]))[0], 58.)

    def test_two_eroded_arch_cores_in_original_camera_pixels(self):
        source = np.zeros((90, 90, 3), np.uint8)
        labels = np.zeros((90, 90), np.uint8)
        for y, part, colour in ((25, filmed.UPPER_TEETH, [40, 100, 150]), (50, filmed.LOWER_TEETH, [80, 120, 170])):
            labels[y:y+12, 20:70] = part
            source[y:y+12, 20:70] = colour
            source[y, 20:70] = 255
        offset = np.array([8., 11.])
        points = np.broadcast_to(np.array([45., 45.])+offset, (1, 2, 33, 2))
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            np.savez(folder/"original_seen.npz", parts=labels[None], parts_box=[[*offset, 90.]])
            colours = meter.observe(folder/"original_clean.npz", [source], offset, points, [2.])
        np.testing.assert_allclose(colours[:, 0], meter.film.scene(meter.film.linear(
            [[150., 100., 40.], [170., 120., 80.]]
        )))
