"""The lamps of the pictures of her hair from all sides (hair_sides.py)."""

import base64
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import hair_sides as s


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


if __name__ == "__main__":
    unittest.main()
