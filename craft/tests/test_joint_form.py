"""The form a face has with hair, laid onto the sculpt of the shaved head, and the way back."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from thrum_pipeline.sculpt.joint import form
from thrum_pipeline.sculpt.joint.actor import given_back, take_back
from thrum_pipeline.sculpt.joint.skin_meter import SHADE_ALL, TO_Y, like_skin
from thrum_pipeline.sculpt.joint.skin_sheets import beside_brows


def sheet(side: int = 61, step: float = 2.0):
    """A flat piece of skin, `step` mm from point to point, that looks along z."""
    a = (np.arange(side) - side // 2) * step
    x = np.stack([*np.meshgrid(a, a), np.zeros((side, side))], -1).reshape(-1, 3)
    i = np.arange(side * side).reshape(side, side)
    edges = np.vstack([np.c_[i[:, :-1].ravel(), i[:, 1:].ravel()], np.c_[i[:-1].ravel(), i[1:].ravel()]])
    return x, np.tile([0.0, 0.0, 1.0], (len(x), 1)), edges


class FormTests(unittest.TestCase):
    def setUp(self) -> None:
        self.x, self.n, self.e = sheet()
        self.r = np.hypot(self.x[:, 0], self.x[:, 1])
        self.ones = np.ones(len(self.x))

    def test_a_hollow_comes_back_from_the_way_its_skin_leans(self) -> None:
        d = -1.8 * np.exp(-((self.r / 22) ** 2))
        lean = form.leaning(self.x, self.n, self.e, d)
        got = form.heights(self.x, self.e, lean, self.ones, self.ones)
        got += form.heights(self.x, self.e, lean - form.leaning(self.x, self.n, self.e, got), self.ones, self.ones)
        got -= got[self.r > 50].mean() - d[self.r > 50].mean()
        self.assertLess(np.abs(got - d)[self.r < 40].max(), 0.25)

    def test_the_same_shape_asks_for_nothing(self) -> None:
        self.assertLess(np.abs(form.heights(self.x, self.e, np.zeros_like(self.x), self.ones, self.ones)).max(), 1e-9)

    def test_pores_and_creases_are_left_out(self) -> None:
        d = 0.3 * np.sin(2 * np.pi * self.x[:, 0] / 6)
        got = form.heights(self.x, self.e, form.leaning(self.x, self.n, self.e, d), self.ones, self.ones)
        self.assertLess(np.abs(got).max(), 0.05)

    def test_what_may_not_move_stays(self) -> None:
        may = np.clip((self.r - 12) / 10, 0, 1)
        got = form.heights(self.x, self.e, form.leaning(self.x, self.n, self.e, -2 * np.exp(-(((self.r - 40) / 14) ** 2))), self.ones, may)
        self.assertLess(np.abs(got[self.r < 8]).max(), 0.05)
        self.assertGreater(np.abs(got).max(), 0.5)

    def test_a_turn_is_told_by_the_many_that_agree(self) -> None:
        rng = np.random.default_rng(1)
        a = rng.normal(size=(400, 3))
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        c, s = np.cos(0.1), np.sin(0.1)
        R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
        b = a @ R
        b[:60] = a[rng.permutation(60)]  # and some that have changed
        self.assertLess(np.abs(form.turned(a, b, np.ones(400)) - R).max(), 5e-3)

    def test_the_head_that_is_shown(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            at = Path(d)
            (at / "refined_rest.npy").touch(), (at / "detail_rest.npy").touch()
            self.assertEqual(form.shown(at).name, "detail_rest.npy")
            (at / "form_rest.npy").touch()
            self.assertEqual(form.shown(at).name, "form_rest.npy")

    def test_there_and_back(self) -> None:
        rng = np.random.default_rng(2)
        x, n = rng.normal(size=(50, 3)), rng.normal(size=(50, 3))
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        moved, new = np.zeros((50, 3)), n.copy()
        moved[10:20] = 1e-3 * rng.normal(size=(10, 3))
        new[10:20] += 0.1 * rng.normal(size=(10, 3))
        new /= np.linalg.norm(new, axis=1, keepdims=True)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "shaved.bin"
            self.assertEqual(take_back(f, moved, n - new), 10)
            self.assertEqual(f.stat().st_size, 4 + 28 * 10)
            p, q = given_back(f, x + moved, new)
            self.assertLess(np.abs(p - x).max(), 1e-6)
            self.assertLess(np.abs(q - n).max(), 1e-6)
            self.assertEqual(take_back(f, np.zeros((50, 3)), np.zeros((50, 3))), 0)
            self.assertFalse(f.exists())  # a head without the step has no way back
            self.assertIs(given_back(f, x, n)[0], x)


class PaintedShadeTests(unittest.TestCase):
    def test_no_place_is_painted_darker_than_skin_goes(self) -> None:
        want = np.stack([np.full(3, v) for v in (-0.6, -0.05, 0.0, 0.05, 0.6)])
        got = like_skin(want, np.zeros(5)) @ TO_Y
        self.assertTrue((np.abs(got) < SHADE_ALL).all())
        self.assertAlmostEqual(got[2], 0.0)
        self.assertLess(abs(got[1] + 0.05), 0.003)
        self.assertTrue((np.diff(got) > 0).all())

    def test_the_limit_is_for_all_rounds_together(self) -> None:
        so_far = np.zeros(1)
        for _ in range(12):
            so_far = so_far + like_skin(np.full((1, 3), -0.1), so_far) @ TO_Y
        self.assertLess(abs(so_far[0]), SHADE_ALL)

    def test_a_tint_is_left_alone(self) -> None:
        want = np.array([[0.2, -0.1, 0.05]])
        want -= (want @ TO_Y)[:, None]
        self.assertTrue(np.allclose(like_skin(want, np.zeros(1)), want))

    def test_the_rim_of_a_brow_is_not_believed(self) -> None:
        x = np.stack([np.linspace(0, 0.03, 61), np.zeros(61), np.zeros(61)], 1)
        brow = x[:, 0] < 0.004
        left = np.clip((1000 * x[:, 0] - 4) / 3, 0, 1)
        free = beside_brows(x, brow, left)
        self.assertLess(free[(1000 * x[:, 0] > 4) & (1000 * x[:, 0] < 5)].max(), 0.1)
        self.assertGreater(free[1000 * x[:, 0] > 13.5].min(), 0.999)
        self.assertTrue(np.allclose(beside_brows(x, np.zeros(61, bool), left), 1))


class Beside(unittest.TestCase):
    """What is matched to a picture has to be read where that picture shows it, and as large."""

    def test_two_pictures_of_one_face_are_drawn_as_large_as_each_other(self) -> None:
        from thrum_pipeline.sculpt.joint import settle_face as F

        cam = lambda away, deg: {"camera": {"metres_away": away, "fov_y_deg": deg}}
        book = {"portrait": cam(2.0, 14.0), "cast": cam(2.0, 14.0), "half as much in it": cam(1.0, 14.0)}
        self.assertEqual(F.high_as(book, "cast", "portrait"), F.HIGH)
        self.assertEqual(F.high_as(book, "half as much in it", "portrait"), round(F.HIGH / 2))

    def test_a_brow_goes_on_toward_the_temple_and_not_below_itself(self) -> None:
        from types import SimpleNamespace

        from thrum_pipeline.sculpt.joint.skin_sheets import Hairy

        brows = np.zeros((200, 300), bool)
        brows[60:70, 80:180] = True  # half a millimetre a pixel: 50 mm of brow, 40 in from the left
        h = Hairy.__new__(Hairy)
        h.seen, h.corners = SimpleNamespace(at=[np.array([[70.0, 100.0], [190.0, 100.0]])]), {"left": ([0], [1])}
        out = h._thin_ends(0, brows, 0.5, 0.5)
        self.assertTrue(out[65, 185:205].all())
        self.assertFalse(out[65, 215:].any())  # not on for ever
        self.assertFalse(out[80:, :].any())  # the hollow of the eye is as dark, and no hair
        self.assertFalse(out[:, :150].any())  # nor beside the nose


if __name__ == "__main__":
    unittest.main()
