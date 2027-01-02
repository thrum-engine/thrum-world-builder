"""Hair from the roots up: the outline read from pictures, the comb, the roots, the cut and how curls are measured."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from thrum_pipeline.sculpt.joint import hair_brush as brush
from thrum_pipeline.sculpt.joint import hair_groom as groom
from thrum_pipeline.sculpt.joint import hair_outline as outline
from thrum_pipeline.sculpt.joint.hair_outline import unit


def eye(yaw: float, mm: float = 0.5, size: int = 900) -> outline.Eye:
    e = object.__new__(outline.Eye)
    e.mm = mm
    return e.placed(yaw, 0, size / 2, size / 2)


def picture(yaw: float, radii: tuple[float, float, float], size: int = 900, low: float = 0.0) -> dict:
    """An egg of hair before a white wall, as it looks from there."""
    a = np.random.default_rng(0).normal(size=(40000, 3))
    e = eye(yaw, size=size)
    uv, _ = e.of(unit(a) * radii + [0, low, 0])
    mask = cv2.fillConvexPoly(np.zeros((size, size), np.uint8), cv2.convexHull(uv.round().astype(np.int32)), 1).astype(np.float32)
    return {"k": 1, "mm": e.mm, "ink": mask, "L": 100 - 70 * mask, "eye": e}


def ripples(swing: float, wave: float, size: int = 900, mm: float = 0.35) -> np.ndarray:
    """Strands side by side that swing by so many degrees (the middle of it, squared) on waves so many mm long."""
    rng = np.random.default_rng(1)
    y, x = np.mgrid[:size, :size] * mm
    far = np.tan(np.radians(swing * 2**0.5)) * wave / (2 * np.pi)
    lines = cv2.GaussianBlur(rng.normal(size=(1, 4 * size)).astype(np.float32), (0, 0), 1.5)[0]
    at = (x + far * np.sin(2 * np.pi * y / wave)) / mm + size
    grey = np.interp(at, np.arange(4 * size), lines / lines.std())
    return np.repeat(np.clip(110 + 35 * grey, 0, 255).astype(np.uint8)[..., None], 3, 2)


class Outline(unittest.TestCase):
    def test_an_egg_is_found_again_from_its_outlines(self):
        radii = (88.0, 120.0, 104.0)
        M = {n: picture(a, radii) for n, a in (("master", 0), ("west", 90), ("east", -92), ("back", 180), ("back_west", 123))}
        said = []
        made = outline.outside(M, np.full([len(a) for a in outline.axes()], 90.0, np.float32), lambda *a, **k: said.append(a))
        P = outline.edge_of(made["S"])
        P = P[(P[:, 1] > -55) & (P[:, 1] < 90)]  # lower down it may only be as thick as a lock on her chest
        off = (np.linalg.norm(P / radii, axis=1) - 1) * np.mean(radii)
        self.assertLess(np.percentile(np.abs(off), 90), 2.5)
        for middle, _ in outline.agree(made, M).values():
            self.assertLess(abs(middle), 3.0)

    def test_what_she_hides_may_be_wider(self):
        m = picture(0, (90, 120, 100))
        m["L"][:, :200] = 30  # the wall is not behind it on one side
        e = outline.ends(m, m["ink"] > 0.5, np.array([0.0]))
        self.assertEqual(e[0, 1, 2], 1.0)
        m["L"][:] = 30
        self.assertEqual(outline.ends(m, m["ink"] > 0.5, np.array([0.0]))[0, 1, 2], 0.0)

    def test_curls_are_measured(self):
        for swing, wave in ((18.0, 46.0), (10.0, 64.0)):
            im = ripples(swing, wave)
            got = outline.curl(im, np.ones(im.shape[:2], np.float32), 0.35, [(0, len(im))])[0]
            self.assertAlmostEqual(got["wave"], wave, delta=0.12 * wave)
            self.assertAlmostEqual(got["swing"], swing, delta=4.0)


class Comb(unittest.TestCase):
    comb = {"parting": -13.0, "leans": 0.0, "waver": 0.8, "crown": -18.0, "away": 0.75}

    def test_apart_beside_the_middle_and_off_the_face(self):
        n = unit(np.array([[0.1, 1, 0.3], [-0.3, 1, 0.3], [0.2, 0.6, 0.9], [-0.5, 0.6, 0.9], [0, 0.6, -0.9], [1, 0, 0.0]]))
        t = brush.combed(n * 95, n, self.comb)
        self.assertGreater(t[0, 0], 0.5)
        self.assertLess(t[1, 0], -0.5)
        self.assertTrue((t[2:4, 2] < 0.1).all(), "the hair of the forehead goes off the face")
        self.assertLess(t[4, 1], -0.5, "and behind the crown straight down")
        self.assertLess(t[5, 1], -0.8)
        np.testing.assert_allclose((t * n).sum(1), 0, atol=1e-5)

    def test_every_hair_gets_to_the_line_of_the_cut(self):
        X = outline.cells()
        head = np.linalg.norm(X / [75, 95, 90], axis=-1)
        B = ((head - 1) * 86).astype(np.float32)
        S = np.where(X[..., 1] > 0, 115 - np.linalg.norm(X / [1, 1.05, 1.05], axis=-1), 115 - np.hypot(X[..., 0], X[..., 2] / 1.05))
        S = np.minimum(S, X[..., 1] + 230)
        S = np.minimum(S, 40 + 60 * (X[..., 1] > 20) - X[..., 2]).astype(np.float32)  # open before the face
        rng = np.random.default_rng(3)
        n = unit(rng.normal(size=(60000, 3)))
        n = n[(n[:, 1] > 0.25) | ((n[:, 2] < 0) & (n[:, 1] > -0.3))]
        p = (n * [75, 95, 90]).astype(np.float32)
        f = brush.fields({"S": S}, B, p[::5], self.comb)
        came = brush.come(f, p[::4], n[::4])
        f = brush.brushed(f, p[::4], came, lambda *a, **k: None)
        k = groom.spread(p, 400, rng)
        x, long, short = groom.ways(brush.Brushed(f), p[k], n[k], rng)
        self.assertLess(short, 0.03)
        self.assertGreater(np.median(long), 180)
        front = (p[k][:, 2] > 25) & (np.abs(p[k][:, 0] + 13) > 8)
        same = np.sign(x[front, 40, 0] + 13) == np.sign(p[k][front, 0] + 13)
        self.assertGreater(same.mean(), 0.97, "hair stays on its side of the parting")
        self.assertLess(np.median(came[(np.abs(p[::4, 0] + 13) < 4) & (p[::4, 2] > 30)]), 0.5 * np.median(came[p[::4, 2] < -40]), "little comes over the parting, much over the back of her head")


class Roots(unittest.TestCase):
    def test_spread_evenly(self):
        rng = np.random.default_rng(0)
        p = np.c_[rng.random((60000, 2)) * 100, np.zeros(60000)]
        k = groom.spread(p, 2000, rng)
        self.assertEqual(len(k), 2000)
        near = cKDTree(p[k]).query(p[k], 2)[0][:, 1]
        self.assertGreater(np.percentile(near, 3), 0.6 * np.median(near))

    def test_hair_begins_with_few_short_and_fine_ones(self):
        rng, line = np.random.default_rng(0), {"deep": 10.0, "few": 0.2, "short": 0.6}
        edge = rng.uniform(0, 40, 200000)
        r, short, fine = groom.hairline(np.arange(len(edge)), edge, line, rng)
        at = lambda lo, hi: (edge[r] >= lo) & (edge[r] < hi)
        many = lambda lo, hi: at(lo, hi).sum() / ((edge >= lo) & (edge < hi)).sum()
        self.assertAlmostEqual(many(0, 1), 0.2, delta=0.04)
        self.assertEqual(many(10, 40), 1.0)
        self.assertLess(many(2, 4), many(6, 8))
        self.assertAlmostEqual(short[at(0, 1)].mean(), 0.6, delta=0.06)
        self.assertEqual(int(short[at(10, 40)].sum() + fine[at(10, 40)].sum()), 0)
        self.assertGreater(fine[at(0, 2)].mean(), 0.85)

    def test_pieces_join(self):
        u = np.linspace(0, 1, groom.ALONG)[None, :, None]
        x = (u * np.array([[[0, -300, 40.0]], [[10, -60, 0.0]]])).astype(np.float32)
        y, of, nth, many = groom.pieces(x, np.array([302.6, 60.8]))
        self.assertEqual(many.tolist(), [3, 3, 3, 1])
        np.testing.assert_allclose(y[0, -1], y[1, 0], atol=1e-3)
        np.testing.assert_allclose(y[2, -1], x[0, -1], atol=1e-3)
        self.assertEqual(of.tolist(), [0, 0, 0, 1])

    def test_the_recipe_follows_the_pictures_and_her_own_numbers(self):
        seen = {"swing": [8.0, 17.0, 20.0], "wave": [None, 70.0, 74.0], "section": [14.0, 16.0, None]}
        was = groom.h.ROOT
        with tempfile.TemporaryDirectory() as d:
            groom.h.ROOT = Path(d)
            try:
                R = groom.recipe("nobody", seen)
                self.assertEqual(R["curl"]["swing"][1], (0, 0.0))
                self.assertAlmostEqual(R["curl"]["swing"][2][1], 15.0)
                self.assertEqual(R["section"]["many"], 150)
                home = Path(d) / "workspace/studies/hair/nobody"
                home.mkdir(parents=True)
                (home / "recipe.json").write_text(json.dumps({"comb": {"parting": 20.0}, "curl": {"length": 30.0}}))
                R = groom.recipe("nobody", seen)
                self.assertEqual((R["comb"]["parting"], R["comb"]["away"], R["curl"]["length"]), (20.0, groom.RECIPE["comb"]["away"], 30.0))
            finally:
                groom.h.ROOT = was


class Circling(unittest.TestCase):
    def test_hair_that_is_led_round_and_round_ends_where_that_begins(self) -> None:
        class Eddy:
            """Straight down, and 200 mm below round a point for ever: the cut is never reached."""

            def at(self, x: np.ndarray) -> np.ndarray:
                a = np.zeros((len(x), 13))
                a[:, 0], a[:, 1], a[:, 12] = 5, 20, 50
                a[:, 6:9], a[:, 9:12] = (1, 0, 0), (1, 0, 0)
                from_ = x - [0, -200, 0]
                turning = np.stack([np.zeros(len(x)), -from_[:, 2], from_[:, 1]], 1) - 0.4 * from_
                a[:, 3:6] = np.where(x[:, 1:2] < -170, unit(turning), np.array([0.0, -1, 0]))
                return a

        root = np.array([[0.0, 0, 8], [0, 0, 20]])
        P, long, _ = groom.ways(Eddy(), root, np.tile([0.0, 0, 1], (2, 1)), np.random.default_rng(1))
        self.assertTrue((long > 150).all() and (long < 330).all(), long)
        self.assertTrue((P[:, -1, 1] < -140).all())


if __name__ == "__main__":
    unittest.main()
