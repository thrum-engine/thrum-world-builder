"""What the casting picture shows finer than a few millimetres, laid down where it lies: no page, no picture."""

import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import face_traced as f
from thrum_pipeline.sculpt.joint.skin import Table


class LaidDown(unittest.TestCase):
    def test_a_freckle_lands_on_the_skin_its_pixel_shows(self):
        # A picture of 200 by 160 pixels that sees a tilted piece of the layout.
        x, y = np.meshgrid(np.arange(200.0), np.arange(160.0))
        at = np.dstack([0.2 + 0.0006 * x + 0.0001 * y, 0.3 + 0.0007 * y])
        v = np.zeros((160, 200, 3), np.float32)
        spot = np.hypot(x - 120, y - 70) < 4
        v[spot] = [-0.2, -0.4, -0.6]
        box, size = (0.2, 0.3, 0.14, 0.112), (280, 224)
        got, sure = f.laid_down(at, v, np.ones((160, 200), np.float32), box, size)
        place = np.array([0.2 + 0.0006 * 120 + 0.0001 * 70, 0.3 + 0.0007 * 70])
        i = ((place - box[:2]) / box[2:] * size).astype(int)
        np.testing.assert_allclose(got[i[1], i[0]], [-0.2, -0.4, -0.6], atol=0.02)
        self.assertGreater(sure[i[1], i[0]], 0.9)
        self.assertLess(abs(got[i[1], i[0] + 30]).max(), 0.01)

    def test_nothing_is_laid_down_where_a_pixel_shows_no_skin(self):
        at = np.full((50, 50, 2), np.nan)
        got, sure = f.laid_down(at, np.ones((50, 50, 3), np.float32), np.ones((50, 50), np.float32), (0, 0, 1, 1), (64, 64))
        self.assertEqual((float(got.max()), float(sure.max())), (0, 0))


class Lids(unittest.TestCase):
    def test_between_lashes_one_finds_the_skin(self):
        rng = np.random.default_rng(0)
        a = np.full((60, 80, 3), np.log(0.4), np.float32) + rng.normal(0, 0.01, (60, 80, 3)).astype(np.float32)
        a[:, ::4] = np.log(0.03)  # every fourth pixel is a lash
        ok = np.ones((60, 80), bool)
        got = f.between(a, ok, ok, 4)
        np.testing.assert_allclose(got[10:-10, 10:-10], np.log(0.4), atol=0.02)

    def test_what_is_not_known_gets_what_lies_next_to_it(self):
        a, w = np.zeros((80, 80, 3), np.float32), np.ones((80, 80), np.float32)
        a[:, :40], a[:, 40:] = -0.3, 0.1
        a[30:50, 10:30], w[30:50, 10:30] = 9, 0
        got = f.filled(a, w, 0.125)
        np.testing.assert_allclose(got[40, 12:28], -0.3, atol=0.08)
        np.testing.assert_allclose(got[10, 70], 0.1, atol=0.01)

    def test_nothing_is_painted_on_skin_that_is_hidden_in_a_fold(self):
        x, y = np.meshgrid(np.arange(100.0), np.arange(80.0))
        at = np.dstack([0.1 + 0.001 * x, 0.1 + 0.001 * y + 0.03 * (y >= 40)])  # thirty pixels of skin are tucked away below row 40
        self.assertEqual(np.unique(np.nonzero(f.leaps(at, np.ones((80, 100), bool)))[0]).tolist(), [39])
        v = np.ones((80, 100, 3), np.float32)
        got, sure = f.laid_down(at, v, np.ones((80, 100), np.float32), (0.1, 0.1, 0.1, 0.11), (100, 110))
        self.assertGreater(sure[20, 50], 0.9)
        self.assertGreater(sure[90, 50], 0.9)
        self.assertEqual(float(sure[45:65].max()), 0.0)


def shot(photo: np.ndarray, page: np.ndarray, mm: float, **more) -> f.Shot:
    """Picture and page as two small drawings of skin, without a browser."""
    h, w = photo.shape[:2]
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    s, light = object.__new__(f.Shot), lambda im: np.log(np.maximum(f.undone(im).astype(np.float32), 2e-3))
    at = np.dstack([0.2 + 0.0004 * x, 0.2 + 0.0004 * y])
    flat = lambda v: np.full((h, w), v, np.float32)
    s.__dict__.update(photo=photo, ours=page, mm=mm, at=at, log=[light(photo), light(page)], bare=light(page), skin=flat(1), aslant=flat(1), open=flat(1), zone=flat(0),
                      around=flat(0), area=np.ones((h, w), int), lids=np.zeros((h, w), bool))
    s.__dict__.update(more)
    return s


SKIN = 215, 175, 155


def painted(h: int, w: int, colour) -> np.ndarray:
    return np.full((h, w, 3), colour, np.uint8)


class Seen(unittest.TestCase):
    def test_hers_ends_softly_at_the_edge_of_the_face_and_never_reaches_the_neck(self):
        area = np.zeros((400, 400), int)
        area[40:280, 40:360] = f.C.AREAS.index("cheeks") + 1  # a quarter of a millimetre to a pixel
        area[280:] = f.C.AREAS.index("neck") + 1
        seen = shot(painted(400, 400, SKIN), painted(400, 400, SKIN), 0.25, area=area).seen
        self.assertGreater(seen[150, 200], 0.99)
        self.assertLess(seen[278, 200], 0.02)
        self.assertEqual(float(seen[281:].max()), 0)
        self.assertLess(abs(np.diff(seen[40:200, 200])).max(), 0.06)  # no step

    def test_eyes_and_mouth_are_no_edge_of_it(self):
        area = np.full((400, 400), f.C.AREAS.index("cheeks") + 1)
        skin = np.ones((400, 400), np.float32)
        skin[190:210, 180:220] = 0
        self.assertGreater(shot(painted(400, 400, SKIN), painted(400, 400, SKIN), 0.25, area=area, skin=skin).seen[185, 200], 0.99)


class Beside(unittest.TestCase):
    """Two pigments on a map, half a millimetre a texel: on its left half the picture shows her."""

    def setUp(self):
        rng, n = np.random.default_rng(2), 400
        y, x = np.mgrid[:n, :n]

        def freckles(many, strong):
            a = np.zeros((n, n), np.float32)
            for cy, cx, s in zip(*rng.integers(5, n - 5, (2, many)), rng.gamma(4, strong / 4, many)):
                a += s * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 2 / 1.2**2)
            return np.dstack([a, 0.3 * a]) + rng.normal(0, 0.05 * strong, (n, n, 2)).astype(np.float32)

        self.mm, self.light, self.x = 0.5, np.float32([-0.02, -0.01]), x
        self.picture, self.heads = 100 + freckles(1500, 30), 100 + freckles(900, 12)
        self.hers = np.clip((220 - x) / 16, 0, 1).astype(np.float32)
        self.on, self.much = np.ones((n, n), bool), np.ones((n, n), np.float32)

    def changed(self, live):
        more = (self.picture - live) * self.hers[..., None]
        return f.beside(live, self.heads, more, self.hers, self.much, self.on, self.light, self.mm)

    def test_beside_the_picture_freckles_are_as_dark_as_hers(self):
        got, times = self.changed(self.heads.copy())
        new = (self.heads + got) @ self.light
        new = new - f.blurred(new.astype(np.float32), 6)
        for share in (0.01, 0.05):
            a, b = (np.quantile(new[:, c], share) for c in (slice(100, 200), slice(250, 390)))
            self.assertLess(abs(b / a - 1), 0.25, (share, a, b))
        self.assertGreater(min(times), 1.5)

    def test_done_again_it_changes_nothing(self):
        live = self.heads + self.changed(self.heads.copy())[0]
        again, _ = self.changed(live)
        self.assertLess(float(abs(again).mean()), 0.1 * float(abs(live - self.heads).mean()))

    def test_what_an_earlier_step_left_beside_the_picture_goes(self):
        live = self.heads.copy()
        live[200:202, 260:380] += 40  # a line
        got = live + self.changed(live)[0]
        clean = self.heads + self.changed(self.heads.copy())[0]
        self.assertLess(float(abs(got - clean)[200:202, 262:378].mean()), 6)

    def test_a_mole_stays_as_the_heads_show_it(self):
        self.heads[300:308, 320:328] += 150
        got = self.heads + self.changed(self.heads.copy())[0]
        self.assertLess(abs(float(got[304, 324, 0] - self.heads[304, 324, 0])), 25)


class Hue(unittest.TestCase):
    def test_a_pink_page_is_told_to_be_less_pink_and_no_darker(self):
        page = painted(200, 200, (222, 160, 150))
        s = shot(painted(200, 200, SKIN), page, 0.25)
        t, w = s.hue()
        self.assertGreater(w[100, 100], 0.9)
        self.assertLess(t[100, 100, 0], -0.01)
        self.assertGreater(t[100, 100, 1], 0.01)
        self.assertAlmostEqual(float(t[100, 100] @ f.LIGHT), 0, delta=0.01)


class Specks(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:320, :400]
        self.eye = ((x - 200) / 110) ** 2 + ((y - 140) / 40) ** 2 < 1  # an eye of 28 mm, an eighth of a millimetre to a pixel
        self.x, self.y = x, y
        self.at = np.dstack([0.2 + 0.0002 * x, 0.2 + 0.0002 * y]).astype(float)
        self.at[self.eye] = np.nan
        self.around = np.where(self.eye, 0, 1).astype(np.float32) * (np.hypot((x - 200) / 1.6, y - 140) < 110)

    def test_a_dark_speck_of_the_page_goes_and_lashes_of_the_picture_stay_out(self):
        photo, page = painted(320, 400, SKIN), painted(320, 400, SKIN)
        photo[(self.x % 16 < 2) & (self.y > 180) & (self.y < 206)] = (40, 25, 20)  # her lower lashes
        speck = np.hypot(self.x - 205, self.y - 200) < 3
        page[speck] = (160, 120, 102)
        out, _ = shot(photo, page, 0.125, at=self.at, around=self.around).lid()
        gone = (shot(photo, page, 0.125).log[1][200, 205] - shot(photo, page, 0.125).log[1][260, 205]) @ f.LIGHT
        self.assertGreater(out[200, 205] @ f.LIGHT, -0.6 * gone)
        lash = (self.x == 33 + 16 * 8) & (self.y > 186) & (self.y < 200)
        self.assertGreater((out[lash] @ f.LIGHT).min(), -0.2)


class Lid(Specks):
    def setUp(self):
        super().setUp()
        edge = 140 - 40 * np.sqrt(np.clip(1 - ((self.x - 200) / 110) ** 2, 0, 1))
        self.fold = edge - 40  # 5 mm above the eye
        self.at[..., 1] -= 0.003 * (self.y < self.fold)  # under it 3 mm of the layout are hidden
        self.lid = (self.y > self.fold + 8) & (self.y < edge - 6) & (abs(self.x - 200) < 70)

    def test_the_lid_takes_its_broad_colour_and_neither_the_gaps_between_lashes_nor_the_fold(self):
        photo, page = painted(320, 400, SKIN), painted(320, 400, (190, 160, 150))
        over = (self.y > self.fold) & (self.y < 140) & ~self.eye
        photo[over & (self.x % 14 < 3)] = (70, 45, 38)  # lashes, as far up as the fold
        photo[over & (self.x % 14 == 9)] = (250, 225, 205)
        photo[abs(self.y - self.fold) < 3] = (120, 70, 55)
        out, _ = shot(photo, page, 0.125, at=self.at, around=self.around).lid()
        y = out @ f.LIGHT
        want = float((shot(photo, page, 0.125).log[0][300, 5] - shot(photo, page, 0.125).log[1][300, 5]) @ f.LIGHT)
        along = np.array([y[:, c][self.lid[:, c]].mean() for c in range(140, 260)])
        self.assertLess(np.ptp(along - np.poly1d(np.polyfit(np.arange(120), along, 2))(np.arange(120))), 0.03, "no beads")
        self.assertAlmostEqual(float(along.mean()), want, delta=0.12)
        at_fold = np.array([y[int(self.fold[0, c]), c] for c in range(140, 260)])
        self.assertGreater(at_fold.min(), want - 0.15, "the fold is not painted")

    def test_what_lies_under_the_fold_is_told_from_what_lies_above(self):
        off = np.maximum(140 - self.y, 0) * 0.125
        on = f.under_fold(off, np.abs(self.y - 100) < 1)
        self.assertTrue(on[104:140].all())
        self.assertFalse(on[:98].any())
        self.assertFalse(f.under_fold(off, np.zeros_like(off, bool)).any())


class Pigment(unittest.TestCase):
    def test_what_a_freckle_takes_from_the_light_is_melanin(self):
        table = Table()
        m, b = np.full(4, np.log(0.02)), np.full(4, np.log(0.02))
        more = np.array([0.0, 0.3, 0.8, -0.4])
        want = np.log(table(m + more, b)) - np.log(table(m, b))
        got = f.as_pigment(want, m, b, table)
        np.testing.assert_allclose(got[0], more, atol=0.05)
        np.testing.assert_allclose(got[1], 0, atol=0.06)

    def test_soft_looks_only_at_what_counts(self):
        a, w = np.ones((40, 40), np.float32), np.ones((40, 40), np.float32)
        a[:, 20:] = 9
        w[:, 20:] = 0
        np.testing.assert_allclose(f.soft(a, w, 3.0)[:, :18], 1, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
