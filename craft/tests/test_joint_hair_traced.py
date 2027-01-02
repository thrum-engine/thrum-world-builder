"""Hair followed strand by strand in the casting picture: the sums, and that Python and the page read the same file alike."""

import re
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from thrum_pipeline.sculpt.joint import hair_traced as h

PAGE = Path(h.__file__).resolve().parents[3] / "web/lab/hair/strands.js"


def locks(n: int = 6, k: int = 73) -> tuple[np.ndarray, np.ndarray]:
    """Locks that hang down in waves side by side, and the way to their side."""
    s = np.linspace(0, 280, k)
    x = np.stack([np.stack([20.0 * i + 4 * np.sin(s / 12 + i), 100 - s, 3 * np.cos(s / 12 + i)], 1) for i in range(n)])
    return x, np.tile([0.0, 0.1, 1.0], (n, k, 1))


class Held(unittest.TestCase):
    def test_a_hair_comes_back_from_beside_its_lock_to_where_it_was(self):
        q, side = locks()
        x = q[2:4, 10:35] + np.random.default_rng(0).normal(0, 2, (2, 1, 3))
        hold = h.held(x, q, np.full(len(q), q.shape[1] - 1))
        self.assertEqual(hold[:, 0].astype(int).tolist(), [2, 3], "the lock that runs beside it")
        p, F = h.frames(q, side, hold)
        beside = np.einsum("nkij,nkj->nki", F, x - p)
        np.testing.assert_allclose(p + np.einsum("nkij,nki->nkj", F, beside), x, atol=1e-6)
        self.assertLess(abs(beside).max(), 12)

    def test_when_the_lock_moves_as_a_whole_the_hair_moves_with_it(self):
        q, side = locks()
        x = q[2:3, 10:35] + [1.0, 0, 2.0]
        hold = h.held(x, q, np.full(len(q), q.shape[1] - 1))
        p, F = h.frames(q, side, hold)
        beside = np.einsum("nkij,nkj->nki", F, x - p)
        a = np.radians(30)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        p, F = h.frames(q @ R.T + 5, side @ R.T, hold)
        np.testing.assert_allclose(p + np.einsum("nkij,nki->nkj", F, beside), x @ R.T + 5, atol=1e-6)


class Colour(unittest.TestCase):
    def test_one_head_has_hair_of_one_colour(self):
        common = np.zeros((1, 1, 3))
        dye = np.array([[[2.0, 2.0, 2.0], [-3.0, -3.0, -3.0], [1.0, 0.0, -1.0], [0.1, 0.2, 0.1]]])
        got = h.modest(dye, common, 1.1)[0]
        light = got @ [0.3, 0.5, 0.2]
        self.assertAlmostEqual(light[0], 1.1, places=5)
        self.assertAlmostEqual(light[1], -1.7, places=5)
        self.assertLessEqual(abs(got[2] - light[2]).max(), 0.5)
        np.testing.assert_allclose(got[3], dye[0, 3], atol=1e-6, err_msg="what is within the usual stays as it is")

    def test_bytes_hold_eight_doublings(self):
        raw = np.frombuffer(h.bytes_of(np.array([[[0.0, 1.0, -1.0]]])), np.uint8)
        self.assertEqual(raw.tolist(), [128, 160, 96, 255])


class OnBelow(unittest.TestCase):
    def test_what_leaves_the_picture_runs_on_beside_its_lock_to_the_end_of_it(self):
        q, _ = locks()
        x = q[1:2, 5:30] + [0.5, 0, 0.5]
        at = np.stack([np.full((1, h.POINTS), 500.0), np.linspace(600, 999, h.POINTS)[None]], -1)
        v = SimpleNamespace(high=1000, wide=1000, mm=0.3)
        last = np.full(len(q), q.shape[1] - 1)
        on, of, ends, tied = h.carried_on(v, x, at, np.array([True]), h.held(x, q, last), q, last, np.random.default_rng(3))
        self.assertGreaterEqual(len(on), 1)
        self.assertEqual(set(of), {0})
        self.assertEqual(ends.tolist(), [False] * (len(on) - 1) + [True], "only the last piece ends in a tip")
        self.assertLess(np.linalg.norm(np.diff(np.concatenate(on), axis=0), axis=1).max(), 8, "in one line")
        self.assertLess(on[-1][-1, 1], x[0, -1, 1] - 50)
        # One that ends inside the picture ends there.
        self.assertEqual(len(h.carried_on(v, x, at * [1, 0.5], np.array([True]), h.held(x, q, last), q, last, np.random.default_rng(3))[0]), 0)


class SameOnThePage(unittest.TestCase):
    def test_both_sides_count_alike(self):
        js = PAGE.read_text()
        number = lambda name: float(re.search(rf"\b{name}=([\d.]+)", js)[1])
        self.assertEqual((number("P"), number("LIT"), number("FINE")), (h.POINTS, h.LIT, h.FINE))
        self.assertEqual(float(re.search(r"const int ROUND=(\d+)", js)[1]), h.ROUND)
        self.assertAlmostEqual(2000 * number("HAIR"), h.HAIR, places=6)


class Hairline(unittest.TestCase):
    def test_hairs_at_the_edge_take_the_colour_of_the_hair_behind_them(self):
        from types import SimpleNamespace

        own = np.full((200, 160, 3), (0.20, 0.09, 0.03), np.float32)
        own[:60] = (0.45, 0.30, 0.22)  # at the hairline skin shines through between them
        rim = np.zeros((200, 160), np.float32)
        rim[:60] = np.linspace(1, 0, 60, dtype=np.float32)[:, None]
        got = h.inward(SimpleNamespace(own=own, rim=rim, mm=0.25), np.ones((200, 160), bool))
        np.testing.assert_allclose(got[0, 80], (0.20, 0.09, 0.03), atol=0.02)
        np.testing.assert_allclose(got[150, 80], (0.20, 0.09, 0.03), atol=1e-4)


class Net(unittest.TestCase):
    def test_before_the_wall_only_hairs_that_the_picture_shows_are_left(self):
        mm, n = 0.125, 40
        through = np.ones((300, 300), np.float32)
        through[:, 99:102] = 0.4  # one hair of hers, and nothing else before the wall
        rng = np.random.default_rng(0)
        at = np.stack([np.tile(np.linspace(20, 280, h.POINTS), (n, 1))] * 2, 2)
        at[..., 0] = np.r_[np.full(n // 2, 100.0), rng.uniform(130, 280, n - n // 2)][:, None]
        got = {"x": np.zeros((n, h.POINTS, 3)), "at": at, "down": np.zeros((n, h.POINTS)), "first": np.ones(n, bool), **{k: np.zeros(n, bool) for k in ("spare", "tip", "young", "flying")}}
        have = h.net(SimpleNamespace(mm=mm), through, got, rng)
        self.assertTrue(got["spare"][n // 2 :].all(), "where the picture has wall there is none")
        self.assertTrue(0 < (~got["spare"][: n // 2]).sum() < 6, "and no more of them than make it as dark as hers")
        self.assertTrue(got["flying"][~got["spare"]].all(), "drawn as fine as they are")
        self.assertTrue(0.6 < have[100:200, 100].mean() < 1.8, "as dark as hers, where hers lies")

    def test_a_strand_that_runs_out_over_the_wall_ends_where_hers_does_in_a_tip(self):
        mm = 0.125
        through = np.ones((300, 300), np.float32)
        through[:200, 90:111] = 0.01
        at = np.stack([np.full((1, h.POINTS), 100.0), np.linspace(20, 290, h.POINTS)[None]], 2)
        got = {"x": at @ np.eye(2, 3), "at": at.copy(), "down": np.zeros((1, h.POINTS)), "first": np.ones(1, bool), **{k: np.zeros(1, bool) for k in ("spare", "tip", "young", "flying")}}
        h.net(SimpleNamespace(mm=mm), through, got, np.random.default_rng(0))
        self.assertFalse(got["spare"][0])
        self.assertTrue(got["tip"][0])
        self.assertAlmostEqual(got["at"][0, -1, 1], 200, delta=14)
        np.testing.assert_allclose(got["x"][0, :, :2], got["at"][0], atol=1e-6)


class Hairlines(unittest.TestCase):
    def test_hair_that_runs_along_the_bare_skin_is_told_from_hair_that_sets_out_from_it(self):
        y, x = np.mgrid[:240, :240].astype(float)
        mass = x > 100
        deep = np.where(mass, (x - 100) * 0.25, 0).astype(np.float32)
        for wave, want in ((y, 1.0), (x, 0.0)):
            lab = np.zeros((240, 240, 3), np.float32)
            lab[..., 0] = 50 + 20 * np.sin(wave * 0.6)
            got = h.across(SimpleNamespace(lab=lab, mm=0.25), mass, deep)[40:-40, 106:116]
            self.assertAlmostEqual(float(np.median(got)), want, delta=0.25)

    def test_depths_are_carried_on_without_a_leap(self):
        near = np.full((40, 60), 1e5, np.float32)
        near[:, :10] = 500.0
        inner = np.zeros((40, 60), bool)
        inner[5:35, :50] = True
        out = h.led(near, inner, 2.0)
        self.assertAlmostEqual(float(out[20, 9]), 500.0)
        self.assertAlmostEqual(float(out[20, 30]), 500.0 + 21 * 2.0, places=3)
        self.assertEqual(float(out[20, 55]), 1e5)


if __name__ == "__main__":
    unittest.main()
