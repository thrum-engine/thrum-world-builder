"""The bench for a talking face, on made-up cameras and mouths where the truth is known."""

import base64
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import filmed


def turn(yaw: float, pitch: float) -> np.ndarray:
    a, b = np.radians([yaw, pitch])
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])


def mouth(open_mm: float, wide_mm: float, mm: float, *, lower: float = 0, smear: float = 0) -> tuple[np.ndarray, np.ndarray]:
    """A drawn mouth and its parts: two lips of 8 mm round an opening, upper teeth in its upper third, `lower` mm of the lower row, the rest black."""
    n = 600
    y, x = ((np.mgrid[:n, :n] - n / 2) * mm)
    inner = (x / (0.42 * wide_mm)) ** 2 + (y / max(open_mm / 2, 1e-3)) ** 2 < 1
    outer = (x / (wide_mm / 2)) ** 2 + (y / (open_mm / 2 + 8)) ** 2 < 1
    m = np.full((n, n), 3, np.uint8)
    m[outer & (y < 0)], m[outer & (y >= 0)] = filmed.UPPER_LIP, filmed.LOWER_LIP
    m[inner] = 3
    m[inner & (y < -open_mm / 6)] = filmed.UPPER_TEETH
    m[inner & (y > open_mm / 2 - lower)] = filmed.LOWER_TEETH
    im = np.full((n, n, 3), (214, 170, 150), np.uint8)
    im[np.isin(m, (filmed.UPPER_LIP, filmed.LOWER_LIP))] = (170, 95, 90)
    im[inner] = (4, 2, 2)
    im[np.isin(m, (filmed.UPPER_TEETH, filmed.LOWER_TEETH))] = (225, 220, 205)
    if smear:
        im[outer & (np.abs(x) > wide_mm / 2 - smear)] = (70, 30, 28)
    return im, m


def seen(A: np.ndarray) -> dict:
    return {"right": A[:, 0].tolist(), "up": A[:, 1].tolist(), "back": A[:, 2].tolist()}


class Light(unittest.TestCase):
    def test_the_light_stays_where_it_is_when_the_head_turns(self):
        w, h = 48, 24
        v, u = np.meshgrid((np.arange(h) + 0.5) / h * np.pi - np.pi / 2, (np.arange(w) + 0.5) / w * 2 * np.pi - np.pi, indexing="ij")
        g = np.stack([np.cos(v) * np.sin(u), np.sin(v), np.cos(v) * np.cos(u)], -1)
        room = lambda d: np.exp(4 * (g @ d - 1))[..., None] * np.ones(3)
        at = lambda az, el: np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
        d = at(np.radians(30), np.radians(20))
        lamp = {"key": {"az": 30.0, "el": 20.0, "E": 2.0}, "dome": {"width": w, "height": h, "half": base64.b64encode(room(d).astype(np.float16).tobytes()).decode()}}
        A = turn(25, 10)
        got = filmed.moved(lamp, seen(np.eye(3)), seen(A))
        want = A @ d
        a, e = np.radians([got["key"]["az"], got["key"]["el"]])
        self.assertLess(np.linalg.norm(at(a, e) - want), 0.003)
        back = np.frombuffer(base64.b64decode(got["dome"]["half"]), np.float16).reshape(h, w, 3)
        self.assertLess(np.abs(back - room(want)).max(), 0.03)


class Camera(unittest.TestCase):
    def test_a_size_turn_and_shift_are_found_again(self):
        rng = np.random.default_rng(0)
        a = rng.normal(0, 0.05, (200, 3))
        R, t = turn(12, -5), np.array([0.1, 1.5, 0.02])
        size, found, shift = filmed.similar(a, 1.07 * a @ R.T + t, np.ones(200))
        self.assertAlmostEqual(size, 1.07, 5)
        self.assertTrue(np.allclose(found, R, atol=1e-6) and np.allclose(shift, t, atol=1e-6))

    def test_what_moves_counts_less(self):
        """A chin that hangs 2 cm lower in the film does not turn the skull."""
        rng = np.random.default_rng(1)
        a = rng.normal(0, 0.06, (300, 3))
        b, w = a.copy(), np.ones(300)
        chin = a[:, 1] < -0.05
        b[chin, 1] -= 0.02
        w[chin] = 1e-4
        _, R, t = filmed.similar(a, b, w)
        self.assertLess(np.degrees(np.arccos((np.trace(R) - 1) / 2)), 0.2)
        self.assertLess(np.linalg.norm(t), 0.0005)

    def test_the_lamp_stays_where_it_is_while_the_head_turns(self):
        lamp = {"key": {"az": 30.0, "el": 20.0}, "dome": {}}
        self.assertEqual(filmed.turned(lamp, np.eye(3))["key"], {"az": 30.0, "el": 20.0})
        self.assertAlmostEqual(filmed.turned(lamp, turn(-25, 0))["key"]["az"], 5.0, 1)


class Mouth(unittest.TestCase):
    def test_a_mouth_is_measured_in_millimetres(self):
        im, m = mouth(12, 50, 0.25)
        q = filmed.mouth_of(im, m, 0.25)
        self.assertAlmostEqual(q["wide"], 50, delta=1)
        self.assertAlmostEqual(q["high"], 28, delta=1)
        self.assertAlmostEqual(q["open"], np.pi * 21 * 6, delta=12)
        self.assertGreater(q["upper teeth"], 80)
        self.assertEqual(q["lower teeth"], 0)
        self.assertGreater(q["black"], 200)

    def test_two_mouths_a_millimetre_apart(self):
        a, b = (filmed.mouth_of(*mouth(o, 50, 0.25), 0.25) for o in (12, 14))
        self.assertAlmostEqual(filmed.beside(a["outline"], b["outline"], 0.25), 0.7, delta=0.35)
        self.assertEqual(filmed.beside(a["outline"], a["outline"], 0.25), 0)

    def test_a_smear_at_the_corners_is_seen(self):
        clean, dirty = (filmed.mouth_of(*mouth(10, 50, 0.25, smear=s), 0.25)["corners"] for s in (0, 5))
        self.assertGreater(clean, -2)
        self.assertLess(dirty, clean - 8)

    def test_more_of_the_lower_row_is_seen(self):
        self.assertGreater(filmed.mouth_of(*mouth(14, 50, 0.25, lower=4), 0.25)["lower teeth"], 40)


if __name__ == "__main__":
    unittest.main()
