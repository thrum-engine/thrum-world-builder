import base64
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import onto_cast, shaded


def lamp(az=0.0, el=35.0, room=0.3):
    dome = np.full((24, 48, 3), room / np.pi, np.float16)
    return {"key": {"az": az, "el": el, "colour": [1, 1, 1], "E": 3.0}, "dome": {"width": 48, "height": 24, "half": base64.b64encode(dome.tobytes()).decode()}}


def sheet(n=61, size=60.0):
    u = np.linspace(-size / 2, size / 2, n)
    x, y = np.meshgrid(u, u)
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = (v.ravel() for v in (i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]))
    return x.ravel(), y.ravel(), np.vstack([np.c_[a, b, c], np.c_[a, c, d]])


def normals(p, T):
    n = np.zeros_like(p)
    np.add.at(n, T.ravel(), np.repeat(shaded.crossed(p, T), 3, 0))
    return n / np.linalg.norm(n, axis=1, keepdims=True)


class Shaded(unittest.TestCase):
    def test_a_lamp_lights_what_faces_it_and_says_how_that_changes(self):
        light = shaded.Lamp(lamp(el=0.0, room=0.3))
        n = np.array([[0, 0, 1.0], [0, 0, -1.0], [0.6, 0, 0.8]])
        much, grad = light(n)
        np.testing.assert_allclose(much, [3.3, 0.3, 2.7], atol=0.03)
        step = 1e-4
        for k in range(3):
            np.testing.assert_allclose((light(n + step * np.eye(3)[k])[0] - light(n - step * np.eye(3)[k])[0]) / 2 / step, grad[:, k], atol=1e-3)

    def test_a_bump_is_found_by_its_shade(self):
        x, y, T = sheet()
        flat, bump = np.c_[x, y, -(x**2 + y**2) / 200], 1.5 * np.exp(-((x - 4) ** 2 + (y + 6) ** 2) / 2 / 6**2)
        light = shaded.Lamp(lamp(az=20, el=40))
        true = flat + np.c_[0 * x, 0 * x, bump]
        lighter = np.log(light(normals(true, T))[0]) - np.log(light(normals(flat, T))[0])
        edge = (np.maximum(abs(x), abs(y)) > 28).astype(float)
        h = shaded.moved(flat, T, light, lighter, 1 - edge, np.tile([0.0, 0, 1], (len(x), 1)), edge)
        self.assertGreater(np.corrcoef(h, bump)[0, 1], 0.93)
        self.assertGreater(h.max(), 0.45)
        self.assertLess(h.max(), 1.6)

    def test_what_light_cannot_tell_stays(self):
        x, y, T = sheet()
        light = shaded.Lamp(lamp(az=0, el=0))  # right before a flat piece: leaning a little either way changes nothing
        noise = 0.05 * np.sin(x / 2.0) * np.cos(y / 3.0)
        h = shaded.moved(np.c_[x, y, 0 * x], T, light, noise, np.ones(len(x)), np.tile([0.0, 0, 1], (len(x), 1)), 0 * x)
        self.assertLess(np.abs(h).max(), 0.1)

    def test_light_that_goes_by_the_way_a_place_faces_is_no_form(self):
        R = np.random.default_rng(0)
        n = R.normal(size=(5000, 3)) * [0.6, 0.6, 0.2] + [0, 0, 1]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        own = 0.05 * (R.uniform(size=5000) < 0.1)
        left = shaded.without_light(0.2 * n[:, 0] - 0.1 * n[:, 1] + 0.05 + own, n, np.ones(5000))
        self.assertLess(np.abs(left - own).mean(), 0.01)


class Outline(unittest.TestCase):
    def test_only_the_outline_one_sees(self):
        # a chin before a throat: two balls, the second behind the first and a little higher, its lower edge hidden
        t, p = np.meshgrid(np.linspace(0.02, np.pi - 0.02, 50), np.linspace(0, 2 * np.pi, 81)[:-1], indexing="ij")
        unit = np.stack([np.sin(t) * np.cos(p), np.cos(t), np.sin(t) * np.sin(p)], -1).reshape(-1, 3)
        i = np.arange(50 * 80).reshape(50, 80)
        q = np.stack([i[:-1], np.roll(i, -1, 1)[:-1], np.roll(i, -1, 1)[1:], i[1:]], -1).reshape(-1, 4)
        x = np.vstack([0.05 * unit, 0.05 * unit + [0, 0.002, -0.09]])
        n, quads = np.vstack([unit, unit]), np.vstack([q, q + len(unit)])
        cam = {"position": [0, 0, 1.0], "right": [1, 0, 0], "up": [0, 1, 0], "back": [0, 0, 1], "fov_y_deg": 15, "aspect": 1.0, "metres_away": 1.0}
        high = 800
        a = np.radians(np.linspace(20, 160, 30))
        r = 0.5 * high / np.tan(np.radians(7.5)) * 0.05 / np.sqrt(1 - 0.05**2)
        oval = np.stack([400 + r * np.cos(a), 400 + r * np.sin(a)], 1)
        e, uv, out = onto_cast.rim(x, n, quads, cam, high, oval, 0.33)
        self.assertGreater(len(e), 20)
        self.assertTrue((e < len(unit)).all())
        np.testing.assert_allclose(np.linalg.norm(uv - 400, axis=1), r, atol=1.5)


if __name__ == "__main__":
    unittest.main()
