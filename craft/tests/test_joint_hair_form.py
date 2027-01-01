"""The waves and folds of the hair (hair_form.py): what is asked of the locks, and what holds them back."""

import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from thrum_pipeline.sculpt.joint import hair_form as F


def normals(z: np.ndarray) -> np.ndarray:
    """Of a surface given by how near it is to the camera, in millimetres on the layout."""
    down, right = np.gradient(z, F.CELL)
    n = np.stack([-right, down, np.ones_like(z)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


class HairForm(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.mgrid[:70, :90] * F.CELL
        self.sure, self.still = np.ones(self.x.shape), np.zeros(self.x.shape, bool)

    def test_a_wave_that_only_she_has_is_found(self):
        cap = 0.002 * (self.x - 90) ** 2
        wave = 6 * np.sin(2 * np.pi * self.x / 45)
        z = F.surface(normals(wave - cap), normals(-cap), self.sure, self.still)
        inside = np.s_[12:-12, 12:-12]
        self.assertGreater(np.corrcoef(z[inside].ravel(), wave[inside].ravel())[0, 1], 0.97)
        self.assertAlmostEqual(z[inside].std() / wave[inside].std(), 1, delta=0.2)

    def test_what_is_not_sure_asks_for_nothing_and_skin_stays(self):
        wave = 6 * np.sin(2 * np.pi * self.x / 45)
        nothing = F.surface(normals(wave), normals(0 * wave), 0 * self.sure, self.still)
        self.assertLess(np.abs(nothing).max(), 1.0)
        self.still[:, :30] = True
        z = F.surface(normals(wave), normals(0 * wave), self.sure, self.still)
        self.assertLess(np.abs(z[:, 2:26]).max(), 0.1)
        self.assertGreater(np.abs(z[:, 40:]).max(), 4)

    def test_straight_strands_swing_aside_like_her_waves(self):
        turned = lambda angle: np.dstack([np.cos(2 * angle), np.sin(2 * angle)])  # to the right and down
        wave = 3 * np.sin(2 * np.pi * self.y / 45)
        lean = np.arctan(3 * 2 * np.pi / 45 * np.cos(2 * np.pi * self.y / 45))  # how far a strand that hangs down leans to the right there
        side, sure = F.aside(turned(np.pi / 2 - lean), turned(np.full(self.y.shape, np.pi / 2)), self.sure, self.still)
        inside = np.s_[8:-8, 8:-8]
        self.assertGreater(sure.min(), 0.99)
        self.assertGreater(np.corrcoef(side[inside][..., 0].ravel(), wave[inside].ravel())[0, 1], 0.97)
        self.assertAlmostEqual(side[inside][..., 0].std() / wave[inside].std(), 1, delta=0.2)
        self.assertLess(np.abs(side[inside][..., 1]).max(), 0.2)

    def test_the_outline_goes_where_hers_is(self):
        mm, high, wide = 0.5, 400, 600
        y, x = np.mgrid[:high, :wide]
        def head(left, right):
            im = np.full((high, wide, 3), 250, np.uint8)
            im[(x > left) & (x < right)] = (150, 70, 30)
            return im
        hair = np.ones((high, wide), bool)
        hers, ours = head(150, 450), head(180, 440)
        hers[300:, 100:500] = (120, 120, 120)  # a shoulder: no hair there
        hair[300:] = False
        rows = round(high * mm / F.CELL)
        a, b = F.edges(hers, hair, mm, rows), F.edges(ours, hair, mm, rows)
        np.testing.assert_allclose(a[20], [75, 225], atol=1)
        self.assertTrue(np.isnan(a[80:]).all())
        to, where, apart = F.outward(a, b, (rows, round(wide * mm / F.CELL)))
        self.assertAlmostEqual(apart, 10, delta=1)
        self.assertAlmostEqual(to[20, 46], -15, delta=1)
        self.assertAlmostEqual(to[20, 109], 5, delta=1)
        self.assertEqual(where[20, 75], 0)
        runs = np.dstack([np.full(where.shape, -0.9), np.zeros(where.shape)])  # upright strands in both
        side, sure = F.aside(runs, runs, np.ones(where.shape), np.zeros(where.shape, bool), rim=(to, where))
        self.assertLess(side[20, 47, 0], -11)
        self.assertGreater(side[20, 108, 0], 3)
        self.assertLess(np.abs(side[20, 47, 1]), 1)
        self.assertGreater(sure[20, 47], 0.9)

    def test_the_way_of_strands_is_read_from_a_picture(self):
        y, x = np.mgrid[:300, :300]
        for angle in (20, 75, 140):
            a = np.radians(angle)
            im = np.repeat((128 + 90 * np.sin((-np.sin(a) * x + np.cos(a) * y) * 0.9))[..., None], 3, 2).astype(np.uint8)
            c, s = F.strands(im, 0.3)[150, 150]
            self.assertAlmostEqual(np.degrees(0.5 * np.arctan2(s, c)) % 180, angle, delta=2)
            self.assertAlmostEqual(F.run_alike(F.strands(im, 0.3), F.strands(im, 0.3), np.ones((300, 300))), 1, delta=0.01)

    def test_a_lock_before_bare_skin_is_pushed_beside_it_with_all_that_hangs_below(self):
        v = object.__new__(F.View)
        v.back, v.up, v.right, v.eye = np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
        v.focus, v.pixels, v.mm, v.shape = 1000.0, (200, 200), 1.0, (100, 100)
        bare = np.zeros((200, 200), bool)
        bare[60:120, 80:120] = True  # from 20 left to 20 right of the middle and from 40 above it to 20 below
        x, y = np.meshgrid(np.arange(-60, 61, 4.0), np.arange(-60, 61, 4.0))
        hair = np.zeros((200, 200), bool)
        hair[:, 124:] = True
        v.shows(bare, hair, np.stack([x.ravel(), y.ravel(), np.full(x.size, -8.0)], 1), np.zeros(3))
        down = np.linspace(80, -80, 41)
        lock = lambda x: np.stack([np.full(41, x), down, np.zeros(41)], 1)
        behind = lock(0.0) - [0, 0, 60]
        laid = SimpleNamespace(middle=np.zeros(3), along=np.tile(80 - down, (3, 1)), load=np.ones((3, 41)), count=3, points=41)
        p, told = F.off_bare_skin(np.vstack([lock(12.0), lock(40.0), behind]), [v], laid)
        a, b, c = p.reshape(3, 41, 3)
        self.assertEqual(told[-1], 0)
        before = (down < 38) & (down > -18)
        self.assertGreater(a[before, 0].min(), 19.9)
        self.assertLess(a[before, 0].max(), 25)
        np.testing.assert_allclose(a[-1, 0], a[before, 0].max(), atol=0.01)  # its end goes along
        self.assertLess(a[0, 0], 15)
        np.testing.assert_allclose(b, lock(40.0))
        np.testing.assert_allclose(c, behind)

    def test_no_lock_is_bent_until_it_runs_level(self):
        down = np.linspace(0, -160, 41)
        lock = np.stack([np.zeros(41), down, np.zeros(41)], 1)
        laid = SimpleNamespace(place=np.vstack([lock, lock]), along=np.tile(-down, (2, 1)), load=np.ones((2, 41)), count=2, points=41)
        d = np.zeros((2, 41, 3))
        d[0, :, 0] = np.where(down < -80, 18.0, 0.0)  # torn aside from one point to the next
        d[0, 21:24, 0] = [6, 12, 18]
        d[0, 21:24, 1] = [4, 8, 12]
        d[1, :, 0] = 5 * np.sin(down / 12)  # a wave stays as it is
        self.assertGreater(F.level(laid.place.reshape(2, 41, 3) + d, laid.load)[0].max(), 10)
        out = F.hanging(d.reshape(-1, 3), laid).reshape(2, 41, 3)
        self.assertLess(F.level(laid.place.reshape(2, 41, 3) + out, laid.load)[0].max(), 10.01)
        self.assertGreater(out[0, -1, 0], 8)
        np.testing.assert_allclose(out[1], d[1])

    def test_a_curl_keeps_the_turns_it_has_and_gets_no_new_ones(self):
        laid, _ = self.hanging(np.arange(20, 60, 2.0), lambda x, y: 0 * x, long=240.0, points=61)
        curl = laid.place + np.stack([22 * np.sin(2 * np.pi * laid.along.ravel() / 50), 0 * laid.along.ravel(), 0 * laid.along.ravel()], 1)
        self.assertGreater(F.level(curl.reshape(laid.count, laid.points, 3), laid.load).max(), 2)
        push = np.tile([3.0, 0, 0], (len(curl), 1))
        np.testing.assert_allclose(F.hanging(push, laid, most=2.0, start=curl), push)  # what it runs level already is its own
        lifted = np.zeros_like(curl).reshape(laid.count, laid.points, 3)
        lifted[:, 40:, 1] = lifted[:, 40:, 0] = np.arange(21) * 4.0  # its tip swung up until it runs level
        got = F.hanging(lifted.reshape(-1, 3), laid, start=laid.place).reshape(lifted.shape)
        self.assertLess(np.abs(got).max(), 0.8 * np.abs(lifted).max())

    def test_no_lock_bends_in_a_corner(self):
        down = -np.linspace(0, 160, 41)
        wave, wire = np.zeros((41, 3)), np.zeros((41, 3))
        wave[:, 1] = wire[:, 1] = down
        wave[:, 0] = 5 * np.sin(down / 9)
        wire[:, 0] = wave[:, 0]
        wire[20:, 0] += np.where(np.arange(21) % 6 < 3, 6.0, 0.0)
        laid = SimpleNamespace(count=2, points=41)
        out = F.supple(np.vstack([wave, wire]), laid).reshape(2, 41, 3)
        np.testing.assert_allclose(out[0], wave)
        s = np.diff(out[1], axis=0)
        s /= np.linalg.norm(s, axis=1, keepdims=True)
        self.assertLess(np.degrees(np.arccos((s[1:] * s[:-1]).sum(1))).max(), F.MOST_TURN + 2)
        np.testing.assert_allclose(out[1][:18], wire[:18], atol=0.3)

    def test_two_cameras_say_it_together_and_one_alone_only_along_its_own_way(self):
        ahead, side = np.array([0.0, 0, 1]), np.array([1.0, 0, 0])
        one, sure, unsure = np.ones(1), np.ones(1), np.zeros(1)
        np.testing.assert_allclose(F.together([(ahead, 5 * one, sure), (side, 3 * one, sure)], hold=1e-3), [[3, 0, 5]], atol=0.02)
        np.testing.assert_allclose(F.together([(ahead, 5 * one, sure), (side, 3 * one, unsure)], hold=1e-3), [[0, 0, 5]], atol=0.02)
        np.testing.assert_allclose(F.together([(ahead, 5 * one, unsure), (side, 3 * one, unsure)]), 0, atol=1e-9)

    def test_hair_stays_out_of_the_skin_but_keeps_where_it_grew(self):
        a = np.random.default_rng(1).normal(size=(4000, 3))
        out = a / np.linalg.norm(a, axis=1, keepdims=True)
        skin, tree = 90 * out, cKDTree(90 * out)
        was = np.array([[0, 0, 91.0], [0, 0, 100.0], [0, 90.0, 0]])
        moved = np.array([[0, 0, 88.0], [0, 0, 94.0], [0, 85.0, 0]])
        far = np.linalg.norm(F.out_of_skin(moved, was, tree, skin, out), axis=1) - 90
        np.testing.assert_allclose(far, [1, 4, 0], atol=0.35)

    def hanging(self, x: np.ndarray, near, points: int = 41, long: float = 120.0):
        """Locks that hang side by side before one camera that looks at them straight on. x: where each hangs, near(x, y): how near it is to the camera."""
        down = np.linspace(0, long, points)
        X, Y = np.meshgrid(x, down, indexing="ij")
        place = np.stack([X, -Y, near(X, Y)], -1)
        n = len(x)
        laid = SimpleNamespace(count=n, points=points, place=place.reshape(-1, 3), along=np.tile(down, (n, 1)), load=np.ones((n, points)), middle=np.zeros(3),
                               skin=np.array([[90.0, -70, -400]]), out=np.array([[0.0, 0, 1]]))
        view = SimpleNamespace(right=np.array([1.0, 0, 0]), up=np.array([0, 1.0, 0]), back=np.array([0, 0, 1.0]), shape=self.x.shape, sure=np.ones(self.x.shape),
                               see=lambda p, middle: (np.stack([p[:, 0], 10 - p[:, 1]], 1), p[:, 2]), hers=normals(0 * self.x))
        return laid, view

    def curls(self, high: float = 6.0, long: float = 60.0):
        """The way strands run that swing so far to either side, as a picture tells it (twice the angle, to the right and down)."""
        angle = np.pi / 2 - np.arctan(high * 2 * np.pi / long * np.cos(2 * np.pi * self.y / long))
        return [np.dstack([np.cos(2 * angle), np.sin(2 * angle)])]

    def test_a_lock_is_led_along_her_curls(self):
        laid, view = self.hanging(np.arange(20, 160, 2.0), lambda x, y: 0 * x)
        view.runs = self.curls()
        d = F.led(laid, [view]).reshape(laid.count, laid.points, 3)
        self.assertLess(np.abs(d[:, 0]).max(), 0.1)  # where it grows it stays
        wave = 6 * np.sin(2 * np.pi * (10 + laid.along) / 60)
        inside = np.s_[20:-20, 8:-4]
        self.assertGreater(np.corrcoef(d[inside][..., 0].ravel(), wave[inside].ravel())[0, 1], 0.85)
        self.assertLess(np.abs(d[..., 2]).max(), 0.5)  # a picture from the front does not say how near a lock hangs

    def test_locks_swing_as_far_as_hers_about_their_way(self):
        laid, view = self.hanging(np.arange(20, 160, 2.0), lambda x, y: 0 * x)
        view.runs = self.curls(6.0)
        small = laid.place + np.stack([4 * np.sin(2 * np.pi * (10 + laid.along.ravel()) / 60), np.zeros(laid.count * laid.points), np.zeros(laid.count * laid.points)], 1)
        hers, ours = F.swings(small, laid, [view])
        self.assertAlmostEqual(ours / hers, 4 / 6, delta=0.12)
        more = F.swung(small, laid, 1.5)
        gain = F.swings(more, laid, [view])[1] / ours  # near the skin nothing swings further, so over the whole lock it is less than was asked
        self.assertTrue(1.15 < gain < 1.5, gain)
        self.assertLess(np.abs((more - small).reshape(laid.count, laid.points, 3)[:, :5]).max(), 0.2)

    def test_locks_that_hang_side_by_side_curl_as_one(self):
        laid, view = self.hanging(np.arange(20, 160, 2.0), lambda x, y: 0 * x, long=240.0, points=61)
        n, m = laid.count, laid.points
        late = np.random.default_rng(3).uniform(0, 60, n)[:, None]  # each lock curls at a place of its own
        p = laid.place.copy()
        p[:, 0] += (6 * np.sin(2 * np.pi * (late + laid.along) / 60)).ravel()
        q = F.gathered(p, laid, [view], 32.0).reshape(n, m, 3)
        x = q[:, m // 2 :, 0]
        wave = x - F.gaussian_filter1d(x, 6, axis=1, mode="nearest")
        beside = lambda w: np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(w[:-1], w[1:])])
        self.assertGreater(beside(wave), 0.75)
        was = p.reshape(n, m, 3)[:, m // 2 :, 0]
        self.assertLess(beside(was - F.gaussian_filter1d(was, 6, axis=1, mode="nearest")), 0.3)
        gaps = np.sort(np.diff(np.sort(x[:, -1])))  # drawn together at their tips, with room between one curl and the next
        self.assertLess(np.median(gaps), 1.2)
        self.assertGreater(gaps[-3], 6.0)
        np.testing.assert_allclose(q[:, :8], p.reshape(n, m, 3)[:, :8], atol=0.3)  # near the skin each goes its own way

    def test_how_far_apart_curls_hang_is_read_from_the_light_across_the_strands(self):
        high, wide = 120, 110
        x = np.arange(wide) * F.CELL
        down = np.dstack([-np.ones((high, wide)), np.zeros((high, wide))])  # twice a right angle: every strand hangs
        light = np.repeat(np.cos(2 * np.pi * x / 34)[None], high, 0).astype(np.float32)
        view = SimpleNamespace(sure=np.ones((high, wide), np.float32), runs=[down, down], light=[light, np.random.default_rng(0).normal(size=(high, wide)).astype(np.float32)])
        apart, clear = F.spacing([view])
        self.assertAlmostEqual(apart, 34, delta=2)
        self.assertGreater(clear, 1.2)
        self.assertLess(F.spacing([view], 1)[1], 0.25)

    def test_hair_of_her_other_side_goes_back_behind_her_face(self):
        mm = 0.5
        im = np.full((200, 300, 3), 250, np.uint8)
        im[40:, 120:200] = (225, 180, 165)  # a face with the wall to its left, and hair to its right
        im[40:, 200:280] = (120, 60, 30)
        bare = np.zeros((200, 300), bool)
        bare[40:, 120:198] = True
        back = F.past_face(im, bare, mm)
        self.assertAlmostEqual(back[100, 110], 7, delta=1.1)  # ten pixels from the face, and two millimetres more
        self.assertEqual(back[100, 60], 0)  # too far off to be hair that looks out from behind it
        self.assertEqual(np.abs(back[60:, 120:]).max(), 0)  # hair may stand before the wall on its own side
        self.assertEqual(np.abs(back[:30]).max(), 0)

    def test_a_lock_that_still_hangs_before_bare_skin_ends_above_it(self):
        laid, _ = self.hanging(np.arange(10, 170, 1.5), lambda x, y: 0 * x, long=130.0)

        class Cheek:  # bare from 40 mm to 60 mm across, from 50 mm down on, and a curl may swing over its edge by three
            def off_bare(self, p, middle):
                x, y = p[:, 0], -p[:, 1]
                far = np.where((x > 40) & (x < 60) & (y > 50), np.minimum(x - 40, 60 - x), 0)
                return np.stack([far, 0 * far, 0 * far], 1), far > 0

        q, cut = F.cut_off(laid.place.copy(), laid, [Cheek()])
        n, m = laid.count, laid.points
        was, now = laid.place.reshape(n, m, 3), q.reshape(n, m, 3)
        x = was[:, 0, 0]
        inside, outside = (x > 43.1) & (x < 56.9), (x < 42.9) | (x > 57.1)
        self.assertEqual(cut, int(inside.sum()))
        self.assertLess((-now[inside][:, :, 1]).max(), 54)
        np.testing.assert_allclose(now[outside], was[outside])
        np.testing.assert_allclose(now[:, 0], was[:, 0])

    def test_a_gap_between_locks_comes_forward_and_nothing_goes_back(self):
        gap = lambda x, y: -22 * np.exp(-(((x - 90) / 14) ** 2) - ((y - 65) / 25) ** 2)
        laid, view = self.hanging(np.arange(10, 170, 1.5), gap, long=130.0)
        p, deep = F.filled(laid.place.copy(), laid, [view])
        x, y = laid.place[:, 0], -laid.place[:, 1]
        middle, beside = (np.abs(x - 90) < 6) & (np.abs(y - 65) < 10), (np.abs(x - 90) > 45) & (y > 20)
        self.assertGreater(deep[0], 1)
        self.assertGreater(p[middle, 2].mean(), 0.45 * laid.place[middle, 2].mean())
        self.assertGreater((p - laid.place)[beside, 2].min(), -1)

    def test_relief_is_compared_by_waves_not_by_the_cap(self):
        wave, other = np.sin(2 * np.pi * self.x / 45), np.sin(2 * np.pi * self.y / 45)
        same = F.alike(normals(6 * wave), normals(3 * wave + 0.1 * self.x), self.sure)
        self.assertGreater(same[0], 0.97)
        self.assertAlmostEqual(same[1], 0.5, delta=0.08)
        self.assertLess(abs(F.alike(normals(6 * wave), normals(6 * other), self.sure)[0]), 0.1)


if __name__ == "__main__":
    unittest.main()
