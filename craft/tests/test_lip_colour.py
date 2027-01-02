import unittest

import numpy as np
from scipy.special import erf

from thrum_pipeline.sculpt.joint import mouth_performance as performance
from thrum_pipeline.sculpt.joint.speech import lip_colour as colour


class ColourMotion(unittest.TestCase):
    def test_detect_the_opposing_boundaries_not_a_grey_line(self):
        y = np.arange(100.)[:, None]
        red = .5*(erf((y-28.35)/2.)-erf((y-71.4)/2.))
        # Asymmetric chroma change with no step in luminance required.
        bgr = np.broadcast_to(np.array([142., 147., 201.]) + red[..., None]*[-18, -50, 0],
                              (100, 88, 3)).copy()
        seed = np.array([[24., 26.], [64., 76.]])
        direction = np.array([1., -1.])
        y, confidence = colour.locate(bgr, seed, direction, 3.)
        np.testing.assert_allclose(y, [28.35, 71.4], atol=1.)
        self.assertTrue(np.all(confidence > .04))
        grey = np.mean(bgr, axis=2, keepdims=True)
        _, confidence = colour.locate(np.repeat(grey, 3, 2), seed, direction, 3.)
        np.testing.assert_allclose(confidence, 0., atol=1e-8)

    def test_crop_and_wrong_polarity_cannot_drive_the_face(self):
        image = np.full((90, 90, 3), 150.)
        image[45:, :, 2] += 60
        _, strength = colour.locate(image, np.array([[3., 45.], [47., 45.]]),
                                    np.array([1., -1.]), 3.)
        np.testing.assert_allclose(strength, 0., atol=1e-8)

    def test_an_entire_press_can_happen_in_a_single_sample(self):
        fields = np.zeros((3, 6, 3))
        fields[[0, 2], :, 1] = 9.
        samples = np.zeros((3, 160))
        samples[[0, 2], 10:43] = 18.
        result = performance.denoise(fields, samples)
        self.assertLess(float(result[1].max()), .05)
        # With one steady articulation the same filter still damps noise.
        quiet = performance.denoise(fields, samples*0.)
        self.assertGreater(float(quiet[1].max()), 1.)
        np.testing.assert_array_equal(performance.denoise(fields[:1], samples[:1]), fields[:1])

    def test_one_colour_transition_has_one_location_for_different_seeds(self):
        y = np.arange(120.)[:, None]
        red = .5*(1.+erf((y-60.2)/2.))
        border = np.array([142., 147., 201.]) + red[..., None]*[-18, -50, 0]
        image = np.broadcast_to(border, (120, 110, 3)).copy()
        seed = np.array([[30., 54.], [45., 60.], [62., 67.]])
        result, response = colour.locate(image, seed, np.ones(3), 4.)
        self.assertTrue(np.all(response > .04))
        self.assertLess(float(np.ptp(result)), .15)
        np.testing.assert_allclose(result, 60.2, atol=.5)

    def test_slow_travel_has_no_half_pixel_jump(self):
        y = np.arange(102.)[:, None]
        positions = np.arange(38., 41., .0625)
        for scale in (1.5, 2.8, 4.):
            found = []
            for pos in positions:
                red = .5*(1.+erf((y-pos)/2.))
                rgb = np.array([142., 147., 201.]) + red[..., None]*[-18, -50, 0]
                bgr = np.broadcast_to(rgb, (102, 90, 3)).copy()
                where, strength = colour.locate(bgr, np.array([[45., 41.]]), np.ones(1), scale)
                found.append(where[0])
                self.assertGreater(strength[0], .04)
            np.testing.assert_allclose(np.diff(found), np.diff(positions), atol=.01)
