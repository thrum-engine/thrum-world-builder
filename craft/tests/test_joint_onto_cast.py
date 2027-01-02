"""The face laid onto the picture somebody was cast with: no page, no picture, only the sums."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from thrum_pipeline.sculpt.joint import onto_cast as o

CAM = {"position": [0, 1.6, 1.5], "right": [1, 0, 0], "up": [0, 1, 0], "back": [0, 0, 1], "fov_y_deg": 12.0, "metres_away": 1.4, "aspect": 1.0}


def sheet(n: int = 21, wide: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """A curved sheet of skin before the camera, as points and quads."""
    u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    x = np.stack([wide * u.ravel(), 1.6 + wide * v.ravel(), 0.1 - 0.05 * (u.ravel() ** 2 + 0.5 * v.ravel() ** 2)], 1)
    i = np.arange(n * n).reshape(n, n)
    return x, np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)


class Onto(unittest.TestCase):
    def test_a_point_before_the_camera_lies_in_the_middle_and_one_to_the_right_further_right(self):
        uv, z = o.project(np.array([[0, 1.6, 0.1], [0.05, 1.6, 0.1], [0, 1.65, 0.1]]), CAM, 2000)
        np.testing.assert_allclose(uv[0], [1000, 1000], atol=1e-6)
        self.assertGreater(uv[1, 0], 1000)
        self.assertLess(uv[2, 1], 1000, "rows are counted from the top")
        np.testing.assert_allclose(z, 1.4)

    def test_the_camera_that_took_a_picture_is_found_again(self):
        x = np.random.default_rng(0).normal(0, 1, (400, 3)) * [0.05, 0.07, 0.03] + [0, 1.6, 0.06]
        there = CAM | {"position": [0.012, 1.593, 1.52]}
        got = o.aimed(x, o.project(x, there, 2431)[0], np.ones(len(x)), CAM, 2431)
        off = np.linalg.norm(o.project(x, {**CAM, **got}, 2431)[0] - o.project(x, there, 2431)[0], axis=1)
        self.assertLess(off.max(), 0.3, "pixels")

    def test_the_face_goes_where_the_picture_has_it_smoothly_and_what_nobody_sees_stays(self):
        x, quads = sheet()
        seen = abs(x[:, 0]) < 0.05
        off = np.zeros_like(x)
        off[seen, 0] = 0.001
        still = np.where(abs(x[:, 0]) > 0.09, 1.0, o.STILL)
        d = o.changed(x, quads, off[:, :2], seen.astype(float), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), still)
        middle, far = d[abs(x[:, 0]) < 0.02, 0], d[abs(x[:, 0]) > 0.095, 0]
        np.testing.assert_allclose(middle, 0.001, atol=2e-4)
        self.assertLess(abs(far).max(), 4e-4)
        self.assertLess(abs(d[:, 2]).max(), 1e-9, "depth stays as the sheets have it")

    def test_hair_that_still_sits_is_told_which_body_it_is_now_and_other_hair_is_not(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            (home / "hair.json").write_text(json.dumps({"glb_sha256": "old", "own": 3}))
            self.assertEqual(o.tied_again("her", home, "new", o.ROOTED + 1), [])
            self.assertEqual(o.tied_again("her", home, "new", 0.3), ["hair.json"])
            self.assertEqual(json.loads((home / "hair.json").read_text()), {"glb_sha256": "new", "own": 3})


def woven(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A surface of rows and columns, mm in and metres out, facing +z, and its triangles."""
    h, w = x.shape
    k = np.arange(h * w).reshape(h, w)
    a, b, c, d = (q.ravel() for q in (k[:-1, :-1], k[:-1, 1:], k[1:, 1:], k[1:, :-1]))
    return np.stack([x, y, z], -1).reshape(-1, 3) / 1000, np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])


FRONT = {"position": [0, 0, 1.0], "right": [1, 0, 0], "up": [0, 1, 0], "back": [0, 0, 1], "fov_y_deg": float(np.degrees(2 * np.arctan(0.03))), "aspect": 1.0}  # 60 mm high a metre away


class Wings(unittest.TestCase):
    def test_the_sides_of_a_nose_are_found_where_it_meets_the_cheek(self):
        y, x = np.meshgrid(np.arange(-25, 25.1, 0.35), np.arange(-25, 25.1, 0.35), indexing="ij")
        z = 12 * np.sqrt(np.maximum(1 - (x**2 + y**2) / 144, 0))
        v, T = woven(x, y, z)
        high = 480
        py, px = np.mgrid[:high, :high]
        nose = np.hypot(px - 240, py - 240) < 12 * 8
        got = o.wings(v, T, np.zeros(len(v)), FRONT, high, nose, 0.125)
        self.assertEqual(len(got), 2)
        for (line, way), side in zip(got, (-1, 1)):
            self.assertGreater(np.ptp(line[:, 1]), 60)
            self.assertLess(np.abs(np.hypot(*(line - 240).T) / 8 - 12).max(), 0.8)
            self.assertGreater((way[:, 0] * side).min(), 0.5)

    def test_an_edge_that_lies_further_out_in_the_picture_is_found_there(self):
        im = np.full((200, 200, 3), (205, 165, 145), np.uint8)
        im[:, 104:] = (225, 190, 170)  # the cheek
        line = np.column_stack([np.full(60, 100.0), np.linspace(60, 140, 60)])
        way = np.tile([1.0, 0.0], (60, 1))
        off, clear = o.crossing(im, line, way, 0.125)
        self.assertLess(np.abs(off - 0.5).max(), 0.11)
        self.assertGreater(clear.min(), 0.3)
        im[:, 96:99] = (120, 80, 60)  # a dark line says more than a step
        self.assertLess(np.abs(o.crossing(im, line, way, 0.125)[0] + 0.3).max(), 0.15)


class Eased(unittest.TestCase):
    def step(self):
        """A cheek, a wall four millimetres high within half a millimetre, and the nose behind it: one profile, drawn out upward."""
        x = np.r_[np.arange(-20, -0.25, 0.4), np.linspace(-0.25, 0.25, 9), np.arange(0.5, 20, 0.4)]
        z = np.interp(x, [-0.25, 0.25], [0.0, 4.0])
        y = np.arange(-12, 12.1, 0.4)
        v, T = woven(np.tile(x, (len(y), 1)), np.tile(y[:, None], (1, len(x))), np.tile(z, (len(y), 1)))
        mm = 1000 * 1.1 / FRONT["f"] * FRONT.get("size", [1080, 1920])[1] / 480 if "f" in FRONT else None
        return v, T, mm

    def test_a_wall_that_the_picture_does_not_show_becomes_a_slope_and_keeps_its_places_in_the_picture(self):
        from thrum_pipeline.sculpt.joint import shaded
        from thrum_pipeline.sculpt.joint.onto_cast import project

        v, T, _ = self.step()
        uv, z = project(v, FRONT, 480)
        mm = 20.0 / abs(uv[np.argmax(v[:, 0]), 0] - uv[np.argmin(np.abs(v[:, 0])), 0])  # a pixel
        row = np.abs(v[:, 1]) < 0.011
        line = np.column_stack([np.full(40, uv[np.abs(v[:, 0]) < 1e-4, 0].mean()), np.linspace(uv[row, 1].min(), uv[row, 1].max(), 40)])
        out, many = shaded.eased(v, T, FRONT, 480, [line], np.ones((480, 480), bool), np.zeros(len(v)), mm, say=lambda _: None)
        self.assertGreater(many, 10)
        np.testing.assert_allclose(project(out, FRONT, 480)[0], uv, atol=1e-6)
        mid = np.abs(v[:, 1]) < 1e-4
        steep = lambda q: np.abs(np.diff(q[mid, 2]) / np.diff(q[mid, 0])).max()
        self.assertGreater(steep(v), 7)
        self.assertLess(steep(out), 2.3)
        far = np.abs(v[:, 0]) > 0.0065
        np.testing.assert_allclose(out[far], v[far], atol=2e-5)

    def test_what_the_camera_cannot_see_only_follows(self):
        """A flap in front of the cheek, as the wing of a nose is before the inside of a nostril."""
        from thrum_pipeline.sculpt.joint import shaded
        from thrum_pipeline.sculpt.joint.onto_cast import project

        u = np.r_[np.arange(0, 20, 0.4), np.arange(20, 4, -0.4), np.arange(4, 24, 0.4)]  # from the left to x = 10, back behind itself to -6, and on to the right, 9 mm deeper each way
        x = np.r_[np.arange(-10, 10, 0.4), np.arange(10, -6, -0.4), np.arange(-6, 14, 0.4)]
        z = np.interp(np.arange(len(u)), [0, 49, 52, 88, 91, len(u) - 1], [0, 0, -9, -9, -18, -18])
        y = np.arange(-8, 8.1, 0.4)
        v, T = woven(np.tile(x, (len(y), 1)), np.tile(y[:, None], (1, len(x))), np.tile(z, (len(y), 1)))
        uv, _ = project(v, FRONT, 480)
        row = np.abs(v[:, 1]) < 1e-4
        mm = 20.0 / np.ptp(uv[row & (v[:, 2] > -1e-4), 0])
        line = np.column_stack([np.full(40, uv[row & (v[:, 2] > -1e-4), 0].max()), np.linspace(uv[:, 1].min(), uv[:, 1].max(), 40)])
        out, many = shaded.eased(v, T, FRONT, 480, [line], np.ones((480, 480), bool), np.zeros(len(v)), mm, say=lambda _: None)
        moved = np.linalg.norm(out - v, axis=1)
        self.assertGreater(many, 10)
        self.assertLess(moved.max(), 0.0021)
        e = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        e = e[(np.abs(v[e][..., 1]) < 0.005).all(1)]  # a face has no such rim above and below
        self.assertLess(np.abs(moved[e[:, 0]] - moved[e[:, 1]]).max(), 0.0014, "nothing tears")

    def test_where_the_picture_shows_the_line_and_where_lips_and_lids_are_held_nothing_moves(self):
        from thrum_pipeline.sculpt.joint import shaded

        v, T, _ = self.step()
        line = np.column_stack([np.full(40, 240.0), np.linspace(200, 280, 40)])
        for plain, hold in ((np.zeros((480, 480), bool), np.zeros(len(v))), (np.ones((480, 480), bool), np.ones(len(v)))):
            out, many = shaded.eased(v, T, FRONT, 480, [line], plain, hold, 0.2, say=lambda _: None)
            self.assertEqual(many, 0)
            np.testing.assert_allclose(out, v, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
