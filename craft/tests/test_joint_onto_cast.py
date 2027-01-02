"""The face laid onto the picture somebody was cast with: no page, no picture, only the sums."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from thrum_pipeline.sculpt.joint import face_traced
from thrum_pipeline.sculpt.joint import onto_cast as o
from thrum_pipeline.sculpt.joint.onto_side import silhouette
from thrum_pipeline.sculpt.joint.smoothly import smoothest
from thrum_pipeline.sculpt.sparse_multires import compute_vertex_normals

sys.path.insert(0, str(Path(__file__).parent))
from test_joint_onto_side import Egg  # noqa: E402

CAM = {"position": [0, 1.6, 1.5], "right": [1, 0, 0], "up": [0, 1, 0], "back": [0, 0, 1], "fov_y_deg": 12.0, "metres_away": 1.4, "aspect": 1.0}


def camera_in_front(turned: float = 0.0) -> dict:
    """What looks at the head of the tests from 1.4 m away, `turned` degrees to her left."""
    a = np.radians(turned)
    back, right = np.array([np.sin(a), 0, np.cos(a)]), np.array([np.cos(a), 0, -np.sin(a)])
    return {"position": (np.array([0, 1.58, 0.05]) + 1.4 * back).tolist(), "right": right.tolist(), "up": [0, 1, 0], "back": back.tolist(), "fov_y_deg": 12.0, "aspect": 1.0, "metres_away": 1.35}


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

    def test_hair_that_still_sits_is_told_which_body_it_is_now_and_other_hair_is_not(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            (home / "hair.json").write_text(json.dumps({"glb_sha256": "old", "own": 3}))
            self.assertEqual(o.tied_again("her", home, "new", o.ROOTED + 1), [])
            self.assertEqual(o.tied_again("her", home, "new", 0.3), ["hair.json"])
            self.assertEqual(json.loads((home / "hair.json").read_text()), {"glb_sha256": "new", "own": 3})


class Smoothly(unittest.TestCase):
    def setUp(self):
        x, quads = sheet()
        self.x, self.T = 1000 * x, np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])

    def test_what_lies_between_goes_along_and_what_is_held_stays(self):
        at = np.flatnonzero(abs(self.x[:, 0]) < 25)[::7]
        still = np.where(abs(self.x[:, 0]) > 90, 50.0, 0.0)
        one = np.ones((len(at), 1))
        got = smoothest(self.x, self.T, [(at[:, None], np.dstack([one, 0 * one]), np.full(len(at), 1.5), np.ones(len(at)))], still, 22.0, ways=2)
        np.testing.assert_allclose(got[abs(self.x[:, 0]) < 15, 0], 1.5, atol=0.16)
        self.assertLess(abs(got[still > 0]).max(), 0.2)
        self.assertLess(abs(got[:, 1]).max(), 1e-9, "nothing was asked that way")

    def test_one_place_that_asks_for_something_else_is_not_believed(self):
        at = np.flatnonzero((abs(self.x[:, 0]) < 40) & (abs(self.x[:, 1] - 1600) < 40))
        much = np.zeros(len(at))
        much[len(at) // 2] = 12.0
        got = smoothest(self.x, self.T, [(at[:, None], np.ones((len(at), 1)), much, np.ones(len(at)))], np.zeros(len(self.x)), 22.0)
        self.assertLess(abs(got).max(), 1.0)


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
        e, uv, out = o.rim(x, n, quads, cam, high, oval, 0.33)
        self.assertGreater(len(e), 20)
        self.assertTrue((e < len(unit)).all())
        np.testing.assert_allclose(np.linalg.norm(uv - 400, axis=1), r, atol=1.5)


@mock.patch.object(o, "TURNS", 3)
class Face(unittest.TestCase):
    """A head with a nose, lips and a chin, and a picture of somebody a little different."""

    def picture(self, head: Egg, cam: dict) -> np.ndarray:
        on = silhouette(head.x, head.tris, cam, o.HIGH)
        on[: int(0.3 * o.HIGH)] = False
        return np.where(on[..., None], np.uint8([196, 150, 128]), np.uint8([250, 250, 250]))

    def front(self, head: Egg, hers: Egg, there: dict, search: bool = True) -> o.Front:
        cam = camera_in_front()
        n = compute_vertex_normals(head.x, head.tris)
        face = np.flatnonzero((n[:, 2] > 0.6) & (abs(head.x[:, 1] - 1.57) < 0.05) & (head.x[:, 2] > 0.08))
        picked = np.random.default_rng(1).choice(face, 478)
        here, hers_ = o.project(head.x[picked], cam, o.HIGH)[0], o.project(hers.x[picked], there, o.HIGH)[0]
        a = np.radians(np.linspace(-5, 185, len(o.JAW)))
        z = o.project(np.array([[0, 1.6, 0.05]]), cam, o.HIGH)[1][0]
        mm = 2000 * np.tan(np.radians(cam["fov_y_deg"]) / 2) * z / o.HIGH
        middle = o.project(np.array([[0, 1.6, 0.05]]), cam, o.HIGH)[0][0]
        here[list(o.JAW)] = hers_[list(o.JAW)] = middle + np.column_stack([np.cos(a) * 78, np.sin(a) * 118]) / mm
        seen = {"photo": self.picture(hers, there), "mm": mm, "hers": hers_, "here": here}
        corner = lambda s, out: int(np.argmin(np.linalg.norm(head.x - [s * (0.045 if out else 0.016), 1.6, 0.12], axis=1)))
        o.CORNERS, kept = tuple(corner(s, out) for s, out in ((-1, 0), (-1, 1), (1, 0), (1, 1))), o.CORNERS
        try:
            return o.Front(head.x, head, cam, seen, o.project(hers.x[list(o.CORNERS)], there, o.HIGH)[0], search)
        finally:
            o.CORNERS = kept

    def test_it_goes_where_the_picture_has_it_and_no_deeper_than_it_was_sculpted(self):
        sculpt, hers = Egg(), Egg()
        hers.x = hers.x + np.column_stack([0.002 * np.exp(-(((hers.x[:, 1] - 1.55) / 0.04) ** 2)) * np.tanh(hers.x[:, 0] / 0.03), 0.001 * np.exp(-(((hers.x[:, 1] - 1.58) / 0.04) ** 2)), np.zeros(len(hers.x))])
        f = self.front(sculpt, hers, camera_in_front())
        got = o.solved(f, None)
        self.assertGreater(np.percentile(f.misses(sculpt.x), 50), 0.3)
        self.assertLess(np.percentile(f.misses(got), 90), 0.35)
        self.assertLess(abs(got - sculpt.x)[:, 2].max(), 2e-4)

    def test_a_head_that_is_turned_a_little_has_no_crooked_chin(self):
        sculpt = Egg()
        f = self.front(sculpt, Egg(), camera_in_front(1.5))
        self.assertAlmostEqual(np.degrees(np.arctan2(f.cam["back"][0], f.cam["back"][2])), 1.5, delta=0.3)
        self.assertAlmostEqual(o.turned(f.cam, camera_in_front()), 1.5, delta=0.3)
        self.assertLess(1000 * np.percentile(np.linalg.norm(o.solved(f, None) - sculpt.x, axis=1), 95), 0.4)

    def test_measured_from_where_it_was_drawn_a_turned_head_is_off(self):
        f = self.front(Egg(), Egg(), camera_in_front(1.5), search=False)
        self.assertEqual(f.cam, camera_in_front())
        self.assertGreater(np.percentile(f.misses(f.x), 50), 0.5)


class Look(unittest.TestCase):
    def test_a_new_form_is_read_from_the_sculpt_and_a_check_from_what_is_published(self):
        asked = []

        class Page:
            extra = "&only=skin"

            def __init__(self, *_) -> None:
                asked.append(self.extra)
                self.page = self

            def evaluate(self, *_) -> None: ...

            def close(self) -> None: ...

        shot = mock.Mock(at=None, mm=0.1, photo=np.zeros((8, 8, 3)), ours=np.zeros((8, 8, 3)))
        with mock.patch.object(face_traced, "Front", Page), mock.patch.object(face_traced, "Shot", lambda *_: shot), mock.patch.object(o, "other_body", lambda *_: 0.0), mock.patch.object(o, "points", lambda _: None):
            for sculpt in (True, False):
                o.told("her", "cast", {}, {}, np.zeros((1, 3)), sculpt)
        self.assertEqual(["head=shaved" in q for q in asked], [True, False])


if __name__ == "__main__":
    unittest.main()
