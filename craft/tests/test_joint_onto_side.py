"""Her head tied to its side view: no page, no picture, only the sums. The head is an egg with a nose, a mouth and a chin."""

import unittest

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint import onto_side as o
from thrum_pipeline.sculpt.joint.onto_cast import project

FRONT = {"position": [0, 1.6, 1.5], "right": [1, 0, 0], "up": [0, 1, 0], "back": [0, 0, 1], "fov_y_deg": 12.0, "metres_away": 1.4, "aspect": 1.0}


class Same:
    """What the skin keeps its model in: something with .numpy()."""

    def __init__(self, x: np.ndarray) -> None:
        self.x = x

    def numpy(self) -> np.ndarray:
        return self.x


class Egg:
    """A head of quads: `nose`, `chin`, `throat` in metres."""

    def __init__(self, nose: float = 0.022, chin: float = 0.012, throat: float = 0.0, n: int = 140) -> None:
        up, round_ = np.linspace(0.02, np.pi - 0.02, n), np.linspace(0, 2 * np.pi, n, endpoint=False)
        a, b = np.meshgrid(up, round_, indexing="ij")
        y = 0.125 * np.cos(a)
        r = 0.078 * np.sin(a) ** 0.8
        front = np.exp(-((((b + np.pi) % (2 * np.pi) - np.pi) / 0.22) ** 2))  # a ridge down the middle of the face
        bump = lambda at, wide, much: much * np.exp(-(((y - at) / wide) ** 2))
        out = bump(-0.02, 0.014, nose) + bump(-0.047, 0.006, 0.006) + bump(-0.060, 0.006, 0.005) + bump(-0.088, 0.012, chin)
        x = np.stack([r * np.sin(b), 1.6 + y, 0.05 + (1.1 * r + out * front) * np.cos(b) + 0 * y], -1)
        x[..., 1] += throat * front * np.clip((-0.1 - y) / 0.02, 0, 1)
        self.x = x.reshape(-1, 3)
        i = np.arange(n * n).reshape(n, n)
        j = np.roll(i, -1, 1)
        self.quads = np.stack([i[:-1], i[1:], j[1:], j[:-1]], -1).reshape(-1, 4)
        self.tris = np.vstack([self.quads[:, [0, 1, 2]], self.quads[:, [0, 2, 3]]])
        y = self.x[:, 1] - 1.6
        near = lambda lo, hi: ((y > lo) & (y < hi) & (self.x[:, 2] > 0.09)).astype(float)
        none = np.zeros(len(y))
        self.v0 = Same(self.x)
        self.groups = {"nose_region": near(-0.04, 0.02) * (abs(self.x[:, 0]) < 0.02), "forehead_region": near(0.03, 0.08), "lower_lip": near(-0.064, -0.056), "chin_region": near(-0.1, -0.075), "ears": none, "eye_sockets": none}


def seen_from_the_side(head: Egg, cam: dict, high: int = 900) -> np.ndarray:
    on = o.silhouette(head.x, head.tris, cam, high)
    return np.where(on[..., None], np.uint8(120), np.uint8(255)).repeat(3, 2)


def camera(deg: float, size: float = 330.0, lean: float = 0.0) -> dict:
    a, b = np.radians(deg), np.radians(lean)
    back = np.array([np.sin(a), 0, np.cos(a)])
    right, up = np.array([np.cos(a), 0, -np.sin(a)]), np.array([0, 1.0, 0])
    right, up = right * np.cos(b) + up * np.sin(b), up * np.cos(b) - right * np.sin(b)
    return {"position": (np.array([0, 1.59, 0.05]) + back * o.AFAR).tolist(), "right": right.tolist(), "up": up.tolist(), "back": back.tolist(), "fov_y_deg": float(2 * np.degrees(np.arctan(size / 2000 / o.AFAR))), "aspect": 1.0, "metres_away": o.AFAR}


class Outline(unittest.TestCase):
    def test_a_lip_is_found_again_although_it_lies_lower_and_further_out(self):
        s = np.arange(0, 120, o.STEP)
        face = lambda lip: np.column_stack([30 - 8 * np.exp(-(((s - lip) / 6) ** 2)), s])
        of = o.alike(face(60), face(63) - [3, 0], 1.0) * o.STEP
        self.assertAlmostEqual(float(np.interp(60, s, of)), 63, delta=0.8)
        self.assertTrue((np.diff(of) >= -1e-6).all())

    def test_the_outline_runs_down_her_face_and_not_down_the_back_of_her_head(self):
        cam = camera(90)
        line = o.before_her(o.figure(seen_from_the_side(Egg(), cam)), 2.0)
        nose = line[line[:, 0].argmin()]
        tip = project(np.array([[0, 1.58, 0.05 + 1.1 * 0.077 + 0.022]]), cam, 900)[0][0]
        self.assertLess(np.linalg.norm(nose - tip) * 330 / 900, 3)
        self.assertGreater(line[-1, 1], line[0, 1] + 600)

    def test_which_way_she_looks(self):
        im = seen_from_the_side(Egg(throat=0.01), camera(90))
        neck = im.copy()
        h, w = im.shape[:2]
        cv2.rectangle(neck, (int(0.45 * w), int(0.8 * h)), (int(0.75 * w), h), (120, 120, 120), -1)
        self.assertTrue(o.looks_left(neck))
        self.assertFalse(o.looks_left(neck[:, ::-1]))
        cut = o.head_and_neck(neck)
        self.assertLess(len(cut), h)
        self.assertGreater(len(cut), 0.8 * h)


class Depth(unittest.TestCase):
    def lay(self, hers: Egg, sculpt: Egg, left: bool = True) -> tuple[np.ndarray, dict]:
        """The page shows the sculpt, and what that has in common with the picture is known: the sides of her nose."""
        cam = camera(84 if left else -84)
        photo = seen_from_the_side(hers, cam)
        h, w = photo.shape[:2]
        cv2.rectangle(photo, (int(0.42 * w), int(0.84 * h)), (int(0.58 * w), h), (120, 120, 120), -1)
        found = o.found

        def same(x, skin, T, page, areas, c, high):
            to = project(hers.x, cam if left else {**cam, "right": (-np.array(cam["right"])).tolist()}, high)[0]
            on = (x[:, 0] * (1 if left else -1) > 0.004) & (x[:, 2] > 0.09) & (abs(x[:, 1] - 1.56) < 0.05)
            return to, np.where(on & (len(areas) > 1), 1.0, 0.0)

        o.found = same
        try:
            s = o.aim(sculpt.x, sculpt, photo, FRONT, lambda c: {"ours": photo, "at": np.zeros((h, w, 2))}, say=lambda _: None)
        finally:
            o.found = found
        way, far = o.deepened(sculpt.x, sculpt, FRONT, s)
        return sculpt.x + way * far[:, None] / 1000, s

    def test_a_nose_that_lost_its_tip_gets_it_back_and_the_front_sees_no_difference(self):
        hers, flat = Egg(), Egg(nose=0.019, chin=0.009)
        for left in (True, False):
            got, s = self.lay(hers, flat, left)
            tip = lambda e: e[np.abs(e[:, 1] - 1.58) < 0.004, 2].max()
            self.assertAlmostEqual(1000 * tip(got), 1000 * tip(hers.x), delta=0.7)
            self.assertAlmostEqual(s["turned"], 84 if left else -84, delta=3)
            was, now = (np.percentile(o.misses(x, flat, FRONT, s), 90) for x in (flat.x, got))
            self.assertLess(now, 0.7)  # an egg of quads three millimetres long
            self.assertGreater(was, 2 * now)
            kept = o.beside(got, flat, s["photo"] if left else s["photo"][:, ::-1], o.camera(s))  # what a check has: the camera as the page knows it
            self.assertAlmostEqual(np.percentile(o.misses(got, flat, FRONT, kept), 90), now, delta=0.1)
            face = got[:, 1] > 1.55
            np.testing.assert_allclose(project(got, FRONT, 900)[0][face], project(flat.x, FRONT, 900)[0][face], atol=1e-6)

    def test_what_one_side_says_about_the_mouth_holds_for_the_other(self):
        e = Egg()
        _, s = self.lay(e, e)
        on = (e.x[:, 0] > 0.01) & (e.x[:, 0] < 0.02) & (e.x[:, 2] > 0.1) & (abs(e.x[:, 1] - 1.54) < 0.004)
        s["sure"] = on.astype(float)
        s["to"] = project(e.x - [0, 0, 0.002], s["cam"], s["high"])[0]  # the corner of her mouth lies two millimetres further back
        way, far = o.deepened(e.x, e, FRONT, s)
        other = (e.x[:, 0] < -0.01) & (e.x[:, 0] > -0.02) & (e.x[:, 2] > 0.1) & (abs(e.x[:, 1] - 1.54) < 0.004)
        self.assertLess(far[on].mean(), -1.0)
        self.assertAlmostEqual(far[on].mean(), far[other].mean(), delta=0.15)


if __name__ == "__main__":
    unittest.main()
