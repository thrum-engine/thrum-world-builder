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
    s.__dict__.update(photo=photo, ours=page, mm=mm, at=at, under=at, log=[light(photo), light(page)], bare=light(page), scalp=light(page), leans=flat(1), skin=flat(1), aslant=flat(1), open=flat(1), zone=flat(0),
                      around=flat(0), area=np.ones((h, w), int), lids=np.zeros((h, w), bool))
    s.__dict__.update(more)
    return s


SKIN, HAIR, DARK = (215, 175, 155), (200, 140, 92), (110, 62, 30)


def painted(h: int, w: int, colour) -> np.ndarray:
    return np.full((h, w, 3), colour, np.uint8)


class Hairline(unittest.TestCase):
    def test_the_scalp_gets_the_darkness_of_light_hair_and_the_forehead_none(self):
        photo, page = painted(260, 200, SKIN), painted(260, 200, SKIN)
        photo[:110], photo[:60] = HAIR, DARK  # the forehead begins at row 110, a quarter of a millimetre to a pixel
        zone, area = np.zeros((260, 200), np.float32), np.ones((260, 200), int)
        zone[220:230], area[:110] = 1, 0
        s = shot(photo, page, 0.25, zone=zone, area=area)
        want, w = s.hairline()
        self.assertGreater(w[95:100, 50:150].min(), 0.9)
        self.assertLess(w[120:, :].max(), 0.05)
        self.assertLess(w[:30].max(), 0.05)  # further in hair hides it
        np.testing.assert_allclose(want[97, 100], (s.log[0] - s.scalp)[97, 100], atol=0.03)

    def test_a_scalp_seen_through_hair_is_brown_and_never_gold(self):
        gold, shade = np.float32([0.0, -0.3, -1.2]), np.float32([-0.9, -1.0, -1.1])
        brown = f.through_hair(gold)
        self.assertLess(brown @ f.LIGHT, -0.4)
        self.assertLess(brown[0] - brown[2], 0.8)
        np.testing.assert_allclose(f.through_hair(shade) @ f.LIGHT, shade @ f.LIGHT, atol=1e-5)
        np.testing.assert_allclose(f.through_hair(np.zeros(3, np.float32)), 0, atol=1e-6)

    def test_a_freckle_is_no_hair(self):
        photo = painted(260, 200, SKIN)
        photo[:110] = HAIR
        y, x = np.mgrid[:260, :200]
        photo[np.hypot(x - 100, y - 150) < 2.5] = HAIR
        zone, area = np.zeros((260, 200), np.float32), np.ones((260, 200), int)
        zone[220:230], area[:110] = 1, 0
        self.assertLess(shot(photo, painted(260, 200, SKIN), 0.25, zone=zone, area=area).hairline()[1][140:160, 90:110].max(), 0.05)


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
