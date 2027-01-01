"""The flat skin map: pulling one picture straight by another, telling strands from freckles, and bringing pictures to one light."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from thrum_pipeline.sculpt.joint import wrap


def forms(size: int, seed: int = 3) -> np.ndarray:
    """A made-up flat picture with clear forms in it, in log light."""
    rng, im = np.random.default_rng(seed), np.zeros((size, size), np.float32)
    for x, y, r, v in zip(rng.uniform(20, size - 20, 260), rng.uniform(20, size - 20, 260), rng.uniform(3, 9, 260), rng.uniform(-0.3, 0.3, 260)):
        cv2.circle(im, (int(x), int(y)), int(r), float(v), -1)
    return cv2.GaussianBlur(im, (0, 0), 1.2)


class Straight(unittest.TestCase):
    def test_a_known_smooth_shift_is_found(self):
        size, mm = 360, 0.4
        ref = forms(size)
        yy, xx = np.mgrid[:size, :size].astype(np.float32)
        dx, dy = 4 + 2 * np.sin(yy / 90), -3 + 1.5 * np.cos(xx / 110)  # in texels: up to 2.4 mm
        one = cv2.remap(ref, (xx - dx).astype(np.float32), (yy - dy).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        sure = np.ones((size, size), np.float32)
        flow, _ = wrap.straight(ref, sure, one, sure, mm)
        inner = np.s_[60:-60, 60:-60]
        off = np.hypot(flow[..., 0] - dx, flow[..., 1] - dy)[inner] * mm
        self.assertLess(np.median(off), 0.35)
        self.assertLess(np.percentile(off, 95), 1.0)

    def test_unlike_pictures_are_left_where_they_are(self):
        sure = np.ones((300, 300), np.float32)
        for a, b in ((1, 2), (3, 4), (5, 6)):
            flow, _ = wrap.straight(forms(300, a), sure, forms(300, b), sure, 0.4)
            self.assertEqual(np.abs(flow).max(), 0)


class Threads(unittest.TestCase):
    def test_a_strand_counts_and_a_freckle_does_not(self):
        im, w = np.zeros((200, 200), np.float32), np.ones((200, 200), np.float32)
        cv2.line(im, (30, 40), (120, 150), -0.35, 1, cv2.LINE_AA)
        cv2.circle(im, (155, 50), 3, -0.35, -1, cv2.LINE_AA)
        t = wrap.threads(im, w, 0.4)
        self.assertGreater(t[95, 75], 0.055 * 1.5)
        self.assertLess(t[45:56, 150:161].max(), t[90:100, 70:80].max())


class Agree(unittest.TestCase):
    def test_tints_and_leaning_light_are_taken_out(self):
        n, rng = 200, np.random.default_rng(0)
        yy, xx = np.mgrid[:n, :n].astype(np.float32) / n * 2 - 1
        normal = np.dstack([xx, yy, np.sqrt(np.clip(1.6 - xx**2 - yy**2, 0.05, None))]).astype(np.float32)
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        skin = np.dstack([-0.2 + 0.1 * np.cos(3 * xx), -0.8 + 0.1 * np.cos(4 * yy), -1.1 + 0.05 * np.cos(3 * xx)]).astype(np.float32)
        low, weigh = [], []
        for k in range(4):
            tint, lean = rng.uniform(-0.15, 0.15, 3), rng.uniform(-0.12, 0.12, (3, 3))
            low.append((skin + tint + normal @ lean).astype(np.float32))
            weigh.append(np.clip(1.2 - np.abs(xx - (-0.75 + 0.5 * k)) * 1.3, 0, 1).astype(np.float32))
        told = []
        add = wrap.agree(low, weigh, normal, 0, 2.0, told.append, [str(k) for k in range(4)])
        apart = lambda ls: np.mean([np.median(np.linalg.norm(ls[a] - ls[b], axis=2)[(weigh[a] > 0.2) & (weigh[b] > 0.2)]) for a, b in ((0, 1), (1, 2), (2, 3))])
        self.assertLess(apart([l + a for l, a in zip(low, add)]), 0.35 * apart(low))
        self.assertEqual(len(told), 1)


def dome(size: int) -> wrap.Flat:
    """A made-up layout: one bulge of skin, 0.2 mm a texel, laid flat."""
    f = object.__new__(wrap.Flat)
    yy, xx = np.mgrid[:size, :size].astype(np.float32) / size * 1.6 - 0.8
    z = np.sqrt(2 - xx**2 - yy**2)
    f.size, f.mm = size, 0.2
    f.rc = np.stack(np.mgrid[:size, :size], -1).reshape(-1, 2).astype(np.int32)
    f.place = np.stack([xx, -yy, z], -1).reshape(-1, 3) * 100
    f.normal = (np.stack([xx, -yy, z], -1) / np.sqrt(2)).reshape(-1, 3).astype(np.float32)
    return f


class Light(unittest.TestCase):
    def test_it_knows_how_much_brighter_a_tip_towards_the_lamp_makes_the_skin(self):
        f, lamp = dome(128), np.array([0.6, 0.3, 0.74])
        shade = lambda n: np.log(0.25 + 0.75 * np.clip(n @ lamp, 0.02, None))
        got = wrap.leaning(f, shade(f.normal), np.ones(len(f.rc), bool), 128)
        right, top = f.ways(128)
        inner = f.grid(np.ones(len(f.rc), np.float32)).astype(bool)
        inner[:12] = inner[-12:] = inner[:, :12] = inner[:, -12:] = False
        for k, way in enumerate((right, top)):
            tipped = f.normal + 0.02 * way
            want = ((shade(tipped / np.linalg.norm(tipped, axis=1, keepdims=True)) - shade(f.normal)) / 0.02).reshape(128, 128)
            self.assertLess(np.median(np.abs(got[..., k] - want)[inner]), 0.12 * np.abs(want[inner]).max())


class Shade(unittest.TestCase):
    def test_a_dark_jaw_is_pressed_down_and_the_face_stays(self):
        clear = np.zeros((100, 100), np.float32)
        clear[:50] = 1
        broad = np.full((100, 100, 3), (-0.4, -0.9, -1.2), np.float32)
        broad[70:] -= (0.35, 0.7, 0.9)  # what little light gets under a jaw is red
        out = wrap.pressed(broad, clear)
        self.assertEqual(np.abs(out[:50] - broad[:50]).max(), 0)
        self.assertLess(np.abs((out[80] - out[20]) @ wrap.Y).max(), 0.1)
        self.assertLess(np.linalg.norm(out[80] - out[20], axis=1).max(), 0.35)


class Calm(unittest.TestCase):
    def test_a_step_of_tint_on_the_scalp_fades_and_the_face_stays(self):
        n = 256
        f = dome(n)
        f.lerp, f.face = lambda a: a, np.ones(n * n, np.float32)
        two = np.full((n, n, 3), (-0.4, -0.9, -1.2), np.float32)
        two[:, n // 2 :] += (0.0, 0.1, 0.1)
        m = {"colour": two.copy(), "on": np.ones((n, n), bool)}
        wrap.calm(f, m, lambda s: None)
        self.assertLess(np.abs(m["colour"] - two).max(), 1e-3)
        f.face = f.face * 0
        m = {"colour": two.copy(), "on": np.ones((n, n), bool)}
        wrap.calm(f, m, lambda s: None)
        step = lambda c: float(np.abs(c[n // 2, n // 2 + 12] - c[n // 2, n // 2 - 13]).max())
        self.assertLess(step(m["colour"]), 0.7 * step(two))


def pores(size: int, seed: int, fine: float, broad: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a, b = (cv2.GaussianBlur(rng.normal(size=(size, size)).astype(np.float32), (0, 0), r) for r in (1.0, 5.0))
    return ((fine * a / a.std() + broad * b / b.std())[..., None] * np.float32([0.6, 1.0, 1.2])).astype(np.float32)


class Grain(unittest.TestCase):
    def test_no_picture_gets_rougher_than_it_is_and_a_rough_one_comes_down_to_the_portrait(self):
        n = 768
        portrait, rough, soft = pores(n, 1, 0.03, 0.02), pores(n, 2, 0.045, 0.034), pores(n, 3, 0.015, 0.009)
        plain, left, right, on = np.ones((n // 4, n // 4), np.float32), np.zeros((n // 4, n // 4), np.float32), np.zeros((n // 4, n // 4), np.float32), np.ones((n // 4, n // 4), np.float32)
        left[:, :120], right[:, 80:] = 1, 1
        owned = (np.arange(n // 4)[None] < 96) * on
        strong = lambda a, cut: np.array([np.abs(b @ wrap.Y)[cut].mean() for b in wrap.Grain(0.1, plain).by_size(a)[:3]])
        far, seam = np.s_[64:-64, 560:700], np.s_[64:-64, 384:404]
        for other, limit in ((rough, "portrait"), (soft, "itself")):
            g = wrap.Grain(0.1, plain)
            g.hear("portrait", {"colour": portrait}, left)
            g.hear("other", {"colour": other}, right)
            g.meet({"portrait": owned, "other": on - owned}, on)
            out, _ = g.same("other", "colour", other, right)
            want = strong(portrait, np.s_[64:-64, 64:360]) if limit == "portrait" else strong(other, far)
            self.assertLess(np.abs(strong(out, far) / want - 1).max(), 0.15)
            self.assertGreater(np.corrcoef((out @ wrap.Y)[far].ravel(), (other @ wrap.Y)[far].ravel())[0, 1], 0.9)
            self.assertLess((strong(out, np.s_[64:-64, 330:700]) / strong(other, np.s_[64:-64, 330:700])).max(), 1.25)
        self.assertGreater((strong(out, seam) / strong(soft, seam)).min(), 1.1)  # beside the rougher portrait the softer one comes a little towards it

    def test_relief_and_pigment_of_a_picture_together_are_the_picture(self):
        n = 256
        g, pic = wrap.Grain(0.1, np.ones((n // 4, n // 4), np.float32)), pores(n, 4, 0.03, 0.02)
        deep, tint = g.two(pic)
        self.assertLess(np.abs(deep + tint - pic).max(), 1e-5)
        self.assertGreater(np.abs(tint).mean(), 0.1 * np.abs(pic).mean())

    def test_shade_is_relief_and_a_brown_spot_is_pigment(self):
        n = 256
        g, (yy, xx) = wrap.Grain(0.1, np.ones((n // 4, n // 4), np.float32)), np.mgrid[:n, :n]
        spot = -0.3 * np.exp(-(((xx - 128) ** 2 + (yy - 128) ** 2) / 2 / 10.0**2)).astype(np.float32)[..., None]  # two millimetres wide
        deep, tint = g.two(spot * np.float32([1, 1, 1]))
        self.assertLess(np.abs(tint).max(), 0.03)
        deep, tint = g.two(spot * np.float32([0.48, 0.70, 1.0]))
        self.assertLess(np.abs(deep).max(), 0.03)


class Freckles(unittest.TestCase):
    def test_each_is_as_strong_as_the_picture_shows_it(self):
        n, px = 600, 9.0
        depth, lost = np.zeros((n, n), np.float32), np.zeros((n, n, 3), np.float32)
        yy, xx = np.mgrid[:n, :n]
        spots = [(100, 100, 5, 0.30, 0.5), (300, 120, 14, 0.40, 1.5), (480, 300, 9, 0.35, 1.0), (180, 420, 12, 0.45, 1.4)]  # place, size, true depth, what the table says against it
        for x, y, r, d, table in spots:
            soft = 1 / (1 + np.exp((np.hypot(xx - x, yy - y) - r) / 1.2))
            depth += (d * soft).astype(np.float32)
            lost += (d * table * soft)[..., None].astype(np.float32) * np.float32([0.5, 0.8, 1.0])
        linear = np.float32([0.55, 0.33, 0.25]) * np.exp(-depth[..., None] * np.float32([0.5, 0.8, 1.0]))
        rgb = np.uint8(np.clip(np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055) * 255 + 0.5, 0, 255))
        got = wrap.as_seen(rgb, lost, px)
        for x, y, r, d, table in spots:
            self.assertLess(abs(got[y, x, 2] / d - 1), max(0.15, 0.6 * abs(table - 1)))
            self.assertLess(abs(got[y, x, 2] / d - 1), max(0.15, abs(table - 1)))


class Limbs(unittest.TestCase):
    def test_exposure_is_taken_out_and_the_tint_of_the_photograph_stays(self):
        from thrum_pipeline.sculpt.joint import wrap_limbs as limbs

        n, rng = 160, np.random.default_rng(4)
        yy, xx = np.mgrid[:n, :n].astype(np.float32) / n * 2 - 1
        normal = np.dstack([xx, yy, np.sqrt(np.clip(1.6 - xx**2 - yy**2, 0.05, None))]).astype(np.float32)
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        skin = np.dstack([-0.5 + 0.05 * np.cos(3 * xx), -1.0 + 0.05 * np.cos(4 * yy), -1.3 + 0.05 * np.cos(3 * xx)]).astype(np.float32)
        grey, tint = np.ones(3, np.float32), np.float32([0.02, -0.03, 0.05])
        low, weigh = [], []
        for k in range(4):  # the first is the photograph; the others are close-ups of one maker, exposed as they liked
            low.append((skin + (0 if k == 0 else tint) + rng.uniform(-0.3, 0.3) * grey).astype(np.float32))
            weigh.append(np.clip(1.2 - np.abs(xx - (-0.75 + 0.5 * k)) * 1.3, 0, 1).astype(np.float32))
        add = limbs.one_tone(low, np.stack(weigh), normal, [True, False, False, False], list("abcd"), lambda s: None)
        red = lambda a: a[..., 0] - a[..., 1]
        for l, a, w in zip(low, add, weigh):
            self.assertLess(np.median(np.abs(red(l + a) - red(skin))[w > 0.3]), 0.02)
        apart = [np.median(np.abs((low[i] + add[i] - low[i + 1] - add[i + 1]) @ wrap.Y)[(weigh[i] > 0.2) & (weigh[i + 1] > 0.2)]) for i in range(3)]
        self.assertLess(max(apart), 0.04)

    def test_white_is_read_from_the_wall(self):
        from thrum_pipeline.sculpt.joint import wrap_limbs as limbs

        im = np.full((400, 300, 3), (196, 200, 208), np.uint8)
        im[100:300, 80:220] = (214, 168, 150)  # skin does not count, however light it is
        white = limbs.white_of(im, 1.0)
        self.assertGreater(white[2], white[0])
        self.assertLess(abs(float(white @ wrap.Y)), 1e-5)
        self.assertEqual(np.abs(limbs.white_of(im[100:300, 80:220], 1.0)).max(), 0)


if __name__ == "__main__":
    unittest.main()
