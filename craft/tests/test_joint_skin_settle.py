"""Which portraits say what about a skin, and when it needs another round (skin_settle.py). No browser."""

import unittest

from thrum_pipeline.sculpt.joint.skin_settle import left, portraits


def shot(metres, fov):
    return {"camera": {"metres_away": metres, "fov_y_deg": fov}, "lamp": {"measured": "on the page"}}


class Portraits(unittest.TestCase):
    def test_near_ones_are_told_from_far_ones_by_their_cameras(self):
        book = {"head": shot(2.4, 8.0), "face": shot(1.2, 7.0), "words": "by hand", "unlit": {"camera": {"metres_away": 1, "fov_y_deg": 5}}}
        self.assertEqual(portraits(book), (["head", "face"], ["face"]))


class Left(unittest.TestCase):
    def test_what_was_changed_is_what_was_wrong(self):
        rest = left({"parts": {"thigh": [0.0, 0.01, 0.17], "hand": [0.1, 0, 0]}}, {"parts": {"thigh": [0.0, 0.01, 0.0], "hand": [0.1, 0, 0]}})
        self.assertAlmostEqual(rest["thigh"], 0.2)
        self.assertEqual(rest["hand"], 0)

    def test_the_first_round_counts_from_nothing(self):
        self.assertAlmostEqual(left({"parts": {"chest": [-0.085, 0, 0]}}, None)["chest"], 0.1)


if __name__ == "__main__":
    unittest.main()
