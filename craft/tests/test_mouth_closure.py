import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from thrum_pipeline.sculpt.joint import film, mouth_closure as closure


class LipContact(unittest.TestCase):
    def test_spectral_optical_depth_beats_a_single_colour_ratio(self):
        d = np.linspace(0., 2.6, 53)
        widths = np.array([.3, .45, .825])
        losses = np.array([[.25, .6, .7], [.7, 1.15, 1.42], [.43, .52, .49]])
        trace = -np.exp(-((d[None, :] / widths[:, None]) ** 1.5))
        samples = np.log([.22, .09, .069]) + trace[:, :, None] * losses[:, None]
        np.testing.assert_allclose(closure.fit(samples, d), np.c_[losses, widths], atol=1e-6)

    def test_sharp_and_soft_sides_in_original_sensor_space(self):
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "master.png"
            # Same contact colour, a much wider fold below the line.
            y = np.arange(-100, 101)[:, None] / 12.
            loss = np.array([.83, 1.25, 1.44])
            scale = np.where(y < 0, .45, .975)
            radiance = [.35, .168, .112] * np.exp(-np.exp(-(abs(y) / scale)**1.5) * loss)
            light = film.shown(radiance)
            pixels = np.where(light < .0031308, 12.92*light, 1.055*light**(1./2.4)-.055)
            a = np.broadcast_to(np.rint(pixels * 255).astype(np.uint8)[:, None], (201, 740, 3)).copy()
            a[90:113, 370] = 254
            Image.fromarray(a).save(image)
            points = np.column_stack((np.linspace(70, 670, 33), np.full(33, 100.)))
            values = np.asarray(closure.measure(image, points, 50.))
            self.assertEqual(values.shape, (33, 2, 4))
            np.testing.assert_allclose(np.median(values[:, :, 3], 0), [.45, .975], atol=.05)
            np.testing.assert_allclose(np.median(values[:, :, :3], (0, 1)), loss, atol=.08)
            self.assertTrue(np.all(values[16, :, 1] > .93))
            with self.assertRaises(ValueError):
                closure.measure(image, points[::-1], 50.)
            with self.assertRaises(ValueError):
                closure.measure(image, points + [205., 0.], 50.)

    def test_no_contact_in_flat_light(self):
        data = np.full((2, 51, 3), -1.35)
        table = closure.fit(data, np.linspace(0., 2.5, 51))
        np.testing.assert_allclose(table[:, :3], 0., atol=1e-10)

    def test_press_uses_this_films_contrast_and_releases_at_opening(self):
        y = np.arange(60)[:, None, None] - 30.
        closed = np.exp(-.5*(y/1.35)**2)
        sequence = [1., 1., 1., .32, 1.8, .45]
        frames = [np.broadcast_to((200 - 128*closed*t).clip(1, 255), (60, 140, 3)).copy()
                  for t in sequence]
        n, width = len(frames), 33
        gap = np.zeros((n, width))
        gap[4] = 9.
        points = np.full((n, 2, width, 2), 30.)
        points[..., 0] = np.linspace(10., 130., width)
        result = closure.pressure(frames, points, np.full(n, 3.), gap, gap*0., slice(0, 3))
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_allclose(result[:3], 1.)
        self.assertTrue(np.all(result[3] < .6))
        np.testing.assert_allclose(result[4], 1.)
        self.assertTrue(np.all(result[5] < .7))
        with self.assertRaises(ValueError):
            closure.pressure(frames[1:], points, np.full(n, 3.), gap, gap*0., slice(0, 3))
