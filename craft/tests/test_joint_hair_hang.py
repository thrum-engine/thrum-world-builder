"""What her hair hangs from: wisps, guides, how both are tied together, and what the solver does when a hand takes hold of it."""

import shutil
import unittest
from types import SimpleNamespace

import numpy as np

from thrum_pipeline.sculpt.joint import hair_hang as hang
from thrum_pipeline.sculpt.joint.hair_outline import unit


def lines(n: int = 40, long: float = 300.0, points: int = 65, swing: float = 0.0, wave: float = 70.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Hair that hangs from a row and leaves it forwards, mm, with waves."""
    rng, s = np.random.default_rng(seed), np.linspace(0, 1, points)[None]
    L = long * rng.uniform(0.8, 1, n)
    d = s * L[:, None]
    x = np.stack([np.linspace(-80, 80, n)[:, None] + swing * np.sin(2 * np.pi * d / wave + 0.4), -d, 30 * np.sqrt(d / long)], -1)
    return x, L


def sides(x: np.ndarray) -> np.ndarray:
    """A side for every point, carried along as the solver does it."""
    way = unit(np.gradient(x, axis=1))
    s = np.zeros_like(x)
    s[:, 0] = unit(np.cross(way[:, 0], [0.0, 0, 1]))
    for i in range(1, x.shape[1]):
        q = s[:, i - 1] - way[:, i] * (s[:, i - 1] * way[:, i]).sum(1, keepdims=True)
        s[:, i] = unit(q)
    return s


class Wisps(unittest.TestCase):
    def test_every_hair_goes_with_the_line_of_its_own_wisp(self):
        rng = np.random.default_rng(1)
        middle, L = lines(12, 320, 129, swing=6)
        wisp = np.repeat(np.arange(12), 30)
        off = rng.normal(0, 1.5, (360, 1, 3))
        g = SimpleNamespace(x=(middle[wisp] + off).astype(np.float32), long=L[wisp] * rng.uniform(0.85, 1, 360), wisp=wisp, fly=rng.random(360) < 0.05, wisps=np.zeros((12, 5, 3)))
        g.x = hang.along(g.x, L[wisp], np.linspace(0, 1, 129)[None] * g.long[:, None])
        x, long, of = hang.carriers(g)
        self.assertEqual(len(x), 12)
        s = np.linspace(0, 1, 9)[None] * g.long[:, None]
        far = np.linalg.norm(hang.along(g.x, g.long, s) - hang.along(x[of], long[of], s), axis=2)
        self.assertLess(np.median(far), 3.5)
        self.assertTrue((long > 0.9 * L[:12]).all(), "a carrier is as long as the long hairs of its wisp")

    def test_guides_have_no_curls_and_keep_their_ends(self):
        x, L = lines(30, swing=7)
        plain, _ = lines(30)
        got = hang.straight(x, L, 70.0)
        self.assertLess(np.abs(got - plain)[:, 12:-12, 0].max(), 1.6)
        np.testing.assert_allclose(got[:, 0], x[:, 0], atol=0.5)
        np.testing.assert_allclose(got[:, -1], x[:, -1], atol=0.5)

    def test_even_pieces(self):
        x, _ = lines(20, swing=5)
        y, long = hang.even(x, 24)
        d = np.linalg.norm(np.diff(y, axis=1), axis=2)
        self.assertLess((d.std(1) / d.mean(1)).max(), 0.01)
        np.testing.assert_allclose(d.sum(1), long)

    def test_an_even_sample(self):
        f = np.random.default_rng(0).random((500, 3))
        k = hang.spread(f, 50, 3)
        self.assertEqual(len(set(k.tolist())), 50)
        near = np.linalg.norm(f[:, None] - f[k][None], axis=2).min(1)
        self.assertLess(near.max(), 0.35)


class Ties(unittest.TestCase):
    def setUp(self):
        x, self.L = lines(60, swing=6)
        G, L = hang.even(hang.straight(x, self.L, 70.0), hang.POINTS)
        self.x, self.G, self.each = x / 1000, G[::3] / 1000, L[::3] / 1000 / (hang.POINTS - 1)
        self.long, self.side = self.L / 1000, sides(self.G)
        self.near = np.stack([np.clip(np.arange(60) // 3 + k, 0, 19) for k in (0, 1, -1)], 1)
        self.share = np.tile([0.6, 0.25, 0.15], (60, 1))
        self.rest = hang.tied(self.x, self.long, self.G, self.side, self.each, self.near)

    def now(self, G, side):
        return hang.carried(self.rest, self.share, self.long, G, side, self.each, self.near)

    def test_in_their_style_wisps_lie_where_they_were(self):
        np.testing.assert_allclose(self.now(self.G, self.side)[0], self.x, atol=1e-9)

    def test_they_turn_with_their_guides(self):
        a = 0.7
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        np.testing.assert_allclose(self.now(self.G @ R.T + [0.1, 0, 0.2], self.side @ R.T)[0], self.x @ R.T + [0.1, 0, 0.2], atol=1e-9)

    def test_where_its_guides_part_a_wisp_goes_with_the_first(self):
        G = self.G.copy()
        G[11:, 8:, 2] += 0.2  # from there on behind her shoulder
        at = self.now(G, self.side)[0]
        k = np.flatnonzero(self.near[:, 0] == 10)
        np.testing.assert_allclose(at[k, 40:], self.x[k, 40:], atol=2e-3)


@unittest.skipUnless(shutil.which("rustc"), "the solver is built with rustc")
class Hands(unittest.TestCase):
    """Hair on a ball of a head, worked out by the very code that the page runs."""

    def setUp(self):
        from thrum_pipeline.sculpt.joint.hair_scalp import Solver

        n, cell, low = 40, 0.01, -0.2
        q = low + cell * np.arange(n)
        z, y, x = np.meshgrid(q, q, q, indexing="ij")
        field = (np.sqrt(x**2 + y**2 + z**2) - 0.09).astype(np.float32).ravel()
        a = unit(np.random.default_rng(2).normal(size=(6000, 3)))
        far = np.tile([[0, -3.0, 0, 0]], (9, 1)).astype(np.float32)
        ring = np.array([[j for j in range(9) if j != i] for i in range(9)], np.uint32)
        self.body = SimpleNamespace(surface=a * 0.09, normal=a, grows=np.where(a[:, 1] > 0.1, 255, 0), skin=far, up=np.tile([[0, 1.0, 0, 0]], (9, 1)).astype(np.float32), ring=ring, bones=np.tile(np.eye(4, dtype=np.float32).ravel(), 2), field=field, corner=[low] * 3, cell=cell, count=[n] * 3)
        # From the top over the side and down.
        t = np.linspace(-0.25, 0.25, 24)
        s = np.linspace(0, 1, 200)
        lines_ = []
        for b in t:
            over = np.minimum(s * 0.36 / 0.095, np.pi / 2)
            down = np.maximum(s * 0.36 - 0.095 * np.pi / 2, 0)
            lines_.append(np.stack([0.095 * np.sin(over) * np.cos(b), 0.095 * np.cos(over) - down, 0.095 * np.sin(over) * np.sin(b)], -1))
        self.G, long = hang.even(np.array(lines_), hang.POINTS)
        self.each = long / (hang.POINTS - 1)
        side = np.cross(unit(self.G[:, 1] - self.G[:, 0]), unit(self.G[:, 0]))
        kin = np.array([[j for j in np.argsort(np.abs(t - t[i])) if j != i][:4] for i in range(24)], np.uint32)
        self.z = Solver()
        self.hand = self.z.put("hand", np.zeros((4, 12), np.float32))
        self.h = hang.hung(self.G, self.each, unit(side), np.zeros(24), self.body, self.z, kin)
        self.out = self.z.view["out"]

    def run_(self, seconds):
        for _ in range(int(60 * seconds)):
            self.z.lib.frame(1 / 60)
        return self.out[..., :3].copy()

    def sweep(self, points, seconds=0.8, radius=0.015):
        """A stick that lies across (x) goes from point to point and leaves."""
        points, was = np.array(points, float), None
        n = int(60 * seconds)
        for f in range(n + 1):
            u = f / n * (len(points) - 1)
            i = min(int(u), len(points) - 2)
            at = points[i] + (points[i + 1] - points[i]) * (u - i)
            self.hand[0] = [*(at - [0.06, 0, 0]), radius, *(at + [0.06, 0, 0]), 1, *((at - was) * 60 if was is not None else np.zeros(3)), 0.4]
            was = at
            self.z.lib.frame(1 / 60)
        self.hand[0] = 0

    def test_it_hangs_where_it_was_combed_and_keeps_still(self):
        self.assertLess(np.median(self.h.off), 4.0)
        before = self.run_(0.5)
        self.assertLess(np.abs(self.run_(1) - before).max(), 5e-4)

    def test_it_stays_where_a_hand_puts_it_until_it_is_styled_again(self):
        before = self.run_(0.5)
        tips = slice(14, None)
        self.sweep([[0.095, -0.10, 0.10], [0.095, -0.10, -0.12]])
        after = self.run_(3)
        gone = (after - before)[:, tips, 2]
        self.assertLess(np.median(gone), -0.02, "it went along with the hand, and two seconds later it is still there")
        self.assertGreater(np.linalg.norm(after, axis=2)[:, 3:].min(), 0.088, "and none of it is in her head")
        self.z.lib.reshape()
        self.z.lib.reset()
        np.testing.assert_allclose(self.run_(1), before, atol=2e-3)

    def test_a_slow_page_takes_a_long_frame_in_parts(self):
        """Six frames a tenth of a second long, with a hand going through the hair, end where twenty-four short ones do."""
        ends = []
        for each in (0.1, 0.025):
            self.z.lib.reshape()
            self.z.lib.reset()
            for _ in range(30):
                self.z.lib.frame(1 / 60)
            go = np.array([0, 0, -0.35])
            for f in range(round(0.6 / each)):
                at = np.array([0.095, -0.10, 0.10]) + go * (f + 1) * each
                self.hand[0] = [*(at - [0.06, 0, 0]), 0.015, *(at + [0.06, 0, 0]), 1, *go, 0.4]
                self.z.lib.frame(each)
            self.hand[0] = 0
            ends.append(self.out[..., :3].copy())
        self.assertLess(np.median(ends[0][:, -1, 2]), -0.03, "it went along")
        np.testing.assert_allclose(*ends, atol=4e-3)

    def test_what_no_hand_touches_keeps_its_style(self):
        before = self.run_(0.5)
        self.sweep([[0.4, -0.10, 0.10], [0.4, -0.10, -0.12]])
        np.testing.assert_allclose(self.run_(1), before, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
