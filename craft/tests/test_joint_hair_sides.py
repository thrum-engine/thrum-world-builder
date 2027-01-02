"""The strands that are followed in the pictures of her sides and back (hair_sides.py)."""

import base64
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint import hair_sides as s

FRONT = {"position": [0, 0, 1.0], "right": [1, 0, 0], "up": [0, 1, 0], "back": [0, 0, 1], "fov_y_deg": float(np.degrees(2 * np.arctan(0.1))), "aspect": 1.0}  # 200 mm high a metre away


def straight(n: int = 3, k: int = 25, long: float = 100.0) -> np.ndarray:
    x = np.zeros((n, k, 3))
    x[:, :, 0] = np.arange(n)[:, None]
    x[:, :, 1] = -np.linspace(0, long, k)
    return x


class Lamps(unittest.TestCase):
    def test_turned_lamps_stand_by_so_many_degrees_further_round(self):
        half = np.zeros((24, 48, 4), np.float16)
        half[12, 10] = 7
        lamp = {"key": {"az": 20.0, "el": 30}, "glint": [1], "dome": {"width": 48, "height": 24, "half": base64.b64encode(half.tobytes()).decode()}}
        out = s.turned(lamp, 90.0)
        self.assertEqual(out["key"], {"az": 110.0, "el": 30})
        self.assertNotIn("glint", out)
        got = np.frombuffer(base64.b64decode(out["dome"]["half"]), np.float16).reshape(24, 48, 4)
        self.assertEqual([int(i) for i in np.argwhere(got[..., 0] > 1)[0]], [12, 22])  # a quarter of a circle is 12 of 48 columns
        self.assertEqual(lamp["key"]["az"], 20.0)
        again = np.frombuffer(base64.b64decode(s.turned(out, -90.0)["dome"]["half"]), np.float16).reshape(24, 48, 4)
        np.testing.assert_array_equal(again, half)


class Cut(unittest.TestCase):
    def test_a_strand_ends_where_it_may_not_be_and_a_scrap_is_left_out(self):
        x = straight()
        ok = np.ones((3, 25), bool)
        ok[1, 15:] = False  # runs into her body after 60 mm
        ok[2, 2:] = False  # hardly any of it is left
        got = {"x": x.copy(), "at": x[..., :2].copy(), "down": np.zeros((3, 25)), "tip": np.zeros(3, bool), "root": np.ones(3, bool), "spare": np.zeros(3, bool)}
        s.cut(got, ok)
        np.testing.assert_array_equal(got["x"][0], x[0])
        self.assertAlmostEqual(got["x"][1, -1, 1], -14 * 100 / 24, places=6)
        self.assertAlmostEqual(got["x"][1, 0, 1], 0.0)
        self.assertEqual(got["spare"].tolist(), [False, False, True])
        self.assertEqual(got["tip"].tolist(), [False, True, False])

    def test_of_two_stretches_the_longer_one_stays(self):
        ok = np.ones((1, 25), bool)
        ok[0, 5:8] = False
        which, begins, ends, x = s.kept(straight(1), ok)
        self.assertEqual((which.tolist(), begins.tolist(), ends.tolist()), ([0], [False], [True]))
        self.assertAlmostEqual(x[0, 0, 1], -8 * 100 / 24)
        self.assertEqual(x.shape, (1, 25, 3))


class Behind(unittest.TestCase):
    def view(self) -> tuple[SimpleNamespace, np.ndarray, np.ndarray]:
        """A picture of 400 by 400 pixels, half a millimetre each, with hair in its middle that begins 950 mm away."""
        mass = np.zeros((400, 400), bool)
        mass[50:350, 120:280] = True
        front = SimpleNamespace(mm=0.5, high=400, wide=400, body=np.zeros((400, 400), bool), skin=np.full((400, 400), 1e6, np.float32), cam=FRONT, middle=np.zeros(3),
                                axes=(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])))
        return front, mass, np.full((400, 400), 950.0, np.float32)

    def test_they_stand_behind_what_the_picture_shows_and_inside_of_its_outline(self):
        front, mass, near = self.view()
        x = straight(3, 25, 60.0) + [0, 30, 0]
        x[:, :, 0] = np.array([0, 43, 80])[:, None]  # in the middle; three millimetres outside of her outline; far off
        x[:, :, 2] = 52  # nearer to the camera than the strands it shows
        out, ok = s.behind(front, x, mass, near)
        depth = 1000 - out[:, 5:-5, 2]
        self.assertGreater(depth[:2].min(), 950 + 0.6 * s.BEHIND)
        self.assertTrue(ok[0, 5:-5].all())
        self.assertTrue(ok[1, 5:-5].all())
        self.assertLess(out[1, 5:-5, 0].max(), 40.5)
        self.assertFalse(ok[2, 5:-5].any())


if __name__ == "__main__":
    unittest.main()
