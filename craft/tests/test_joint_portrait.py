"""The camera behind a portrait, on a made-up head and a camera that is known."""

import unittest
from unittest import mock

import numpy as np

from thrum_pipeline.sculpt.joint import finished, portrait


def head(n: int = 400) -> np.ndarray:
    """Points on the front of an egg as large as a head, with a nose, in metres. y is up, z is forward, x is the person's left."""
    rng = np.random.default_rng(3)
    a, h = rng.uniform(-1.2, 1.2, n), rng.uniform(-1, 1, n)
    r = np.sqrt(1 - 0.8 * h**2)
    p = np.column_stack([0.072 * r * np.sin(a), 1.52 + 0.105 * h, 0.09 * r * np.cos(a)])
    p[:, 2] += 0.022 * np.exp(-((p[:, 0] / 0.013) ** 2 + ((p[:, 1] - 1.51) / 0.02) ** 2))
    return p


def seen(x: np.ndarray, at: np.ndarray, turn: float, tilt: float, lens_mm: float, size: tuple[int, int]) -> np.ndarray:
    """Where a camera at `at`, turned by `turn` and tilted by `tilt` degrees, shows these points."""
    a, b = np.radians([turn, tilt])
    back = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    right = np.cross([0, 1, 0], back)
    right /= np.linalg.norm(right)
    up, d, f = np.cross(back, right), x - at, lens_mm / 36 * max(size)
    z = -(d @ back)
    return np.column_stack([size[0] / 2 + f * (d @ right) / z, size[1] / 2 - f * (d @ up) / z])


class Camera(unittest.TestCase):
    def test_a_known_camera_is_found(self):
        x, size, at = head(), (1600, 1600), np.array([0.5, 1.6, 1.75])
        uv = seen(x, at, 16.0, 3.0, 110.0, size) + np.random.default_rng(0).normal(0, 0.6, (len(x), 2))
        cam = portrait.solve(x, uv, np.full(len(x), 1.5), size)
        self.assertLess(cam["face_mm"][0], 0.35)
        self.assertLess(abs(cam["lens_mm"] - 110), 12)
        d = np.array(cam["position"]) - x.mean(0)
        self.assertLess(np.degrees(np.arccos(d @ (at - x.mean(0)) / np.linalg.norm(d) / np.linalg.norm(at - x.mean(0)))), 1.0)

    def test_the_wall_is_read_past_the_hair(self):
        im = np.full((1000, 1000, 3), (150, 70, 30), np.uint8)  # red hair reaches every edge
        im[:120, :150] = im[:120, -150:] = (236, 237, 240)
        wall = portrait.backdrop_of(im)
        self.assertLess(max(wall) / min(wall), 1.12)
        self.assertGreater(min(wall), 0.4)

    def test_a_wall_of_one_colour_stays_what_it_is(self):
        im = np.full((800, 800, 3), (180, 178, 176), np.uint8)
        self.assertTrue(np.allclose(portrait.backdrop_of(im), portrait.scene(im[:1, :1]).ravel(), atol=0.01))


class Paper(unittest.TestCase):
    def test_a_white_wall_has_no_tint_and_a_grey_or_painted_one_keeps_its_own(self):
        self.assertEqual(portrait.paper([1.195, 1.351, 1.195]), [portrait.PAPER] * 3)
        self.assertEqual(portrait.paper([0.6, 0.596, 0.608]), [0.6, 0.596, 0.608])
        self.assertEqual(portrait.paper([2.0, 1.1, 1.05]), [2.0, 1.1, 1.05])

    def test_a_picture_of_a_white_wall_comes_back_as_white(self):
        im = np.full((400, 320, 3), 253, np.uint8); im[..., 1] = 254
        shown = portrait.show(np.array([portrait.backdrop_of(im)])) if hasattr(portrait, "show") else None
        self.assertEqual(portrait.backdrop_of(im), [portrait.PAPER] * 3)
        if shown is not None: self.assertGreaterEqual(int(shown.min()), 250)


class Body(unittest.TestCase):
    """Hue and mottling of the skin on arms and legs, from a drawn figure whose joints are known."""

    def figure(self, tone, blotch: float) -> np.ndarray:
        im = np.full((1600, 1000, 3), (225, 225, 225), np.float32)
        rng = np.random.default_rng(5)
        spots = finished.cv2.GaussianBlur(rng.normal(0, 1, (1600, 1000)).astype(np.float32), (0, 0), 2.6)
        im[300:1500, 300:700] = tone
        im[..., 0] += blotch * spots / spots.std()
        return np.clip(im, 0, 255).astype(np.uint8)

    def read(self, im: np.ndarray) -> dict:
        q = np.zeros((33, 2))
        for s, x in ((0, 420), (1, 580)):
            for k, y in ((11, 330), (13, 560), (15, 780), (23, 800), (25, 1120), (27, 1440)):
                q[k + s] = x, y
        with mock.patch.object(finished, "joints", lambda _: q):
            return finished.body(im)

    def test_a_yellower_and_an_even_skin_are_told_apart(self):
        pink, yellow = self.read(self.figure((214, 160, 146), 6)), self.read(self.figure((214, 170, 130), 0))
        self.assertGreater(yellow["shin"]["hue"], pink["shin"]["hue"] + 15)
        self.assertLess(yellow["shin"]["mottled"][1], 0.5 * pink["shin"]["mottled"][1])
        said = finished.judge({"page": {"parts": {}, "faults": []}, "photos": {}, "body": {"shin": (pink["shin"], yellow["shin"])}})
        self.assertTrue(any("yellow" in s for s in said) and any("too even" in s for s in said), said)


if __name__ == "__main__":
    unittest.main()
