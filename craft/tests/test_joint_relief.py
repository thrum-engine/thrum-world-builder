"""Relief of the skin from lamp pictures, checked on a made-up piece of skin whose height is known.

The made-up skin holds more than the solver knows about: shadows that pores and folds throw, light that does not reach into pits and light that bounces
in them, light that wanders under the surface, freckles, a film curve, noise and eight bits, lamps that stand elsewhere than the words say, and broad
normals that are a few degrees wrong.
"""

import unittest

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint import relief as r
from thrum_pipeline.sculpt.joint.pores import method as m

WASH_MM = (0.084, 0.168, 0.35, 0.7, 1.4, 2.8, 5.6)  # sideways reach of light in skin and its share in red, green, blue: skin.build_table, 160,000 photons
WASH = np.array([[0.125, 0.250, 0.397], [0.052, 0.111, 0.133], [0.171, 0.285, 0.315], [0.257, 0.334, 0.154], [0.299, 0.020, 0.001], [0.092, 0, 0], [0.004, 0, 0]])
PLACE = {"cross": (0, 0), "parallel": (0, 0), "camera": (0, 0), "left": (-45, 0), "right": (45, 0), "above": (0, 45), "below": (0, -45)}


def _blur(a: np.ndarray, s: float) -> np.ndarray:
    if s < 0.3:
        return a
    if s > 12:  # broad blurs on a smaller picture
        k = int(s // 6)
        h, w = a.shape[:2]
        return cv2.resize(cv2.GaussianBlur(cv2.resize(a, (w // k, h // k), interpolation=cv2.INTER_AREA), (0, 0), s / k), (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(a, (0, 0), s)


def skin_height(n: int, mm: float, seed: int = 0, depth: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Height in millimetres: pores, a mesh of fine lines, soft unevenness and one wrinkle. Also where the pores are: row, column, width, depth in mm."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:n, :n].astype(np.float32) * mm
    side = n * mm
    noise = lambda s: (lambda a: a / a.std())(_blur(rng.standard_normal((n, n)).astype(np.float32), s / mm))
    h = 0.010 * noise(0.45) + 0.0035 * noise(0.10)
    # Plates with grooves between them, stretched along one direction as on a cheek.
    turn, cells = rng.uniform(0, np.pi), int((side / 0.75) ** 2)
    p = rng.uniform(-0.1 * side, 1.1 * side, (int(cells * 1.44), 2)).astype(np.float32)
    A = np.array([[np.cos(turn), np.sin(turn)], [-1.5 * np.sin(turn), 1.5 * np.cos(turn)]], np.float32) / 1.2
    from scipy.spatial import cKDTree

    bent = np.stack([y + 0.06 * noise(0.3), x + 0.06 * noise(0.3)], -1)
    d, i = cKDTree(p @ A.T).query(bent.reshape(-1, 2) @ A.T, k=2)
    gap = (d[:, 1] - d[:, 0]).reshape(n, n).astype(np.float32)
    strong = rng.uniform(0.3, 1.0, len(p))[i].mean(1).reshape(n, n).astype(np.float32)
    h -= 0.022 * strong * np.exp(-((gap / 0.13) ** 1.5))
    # Pores: a wide shallow dimple with the opening in its middle.
    pores = []
    for _ in range(int(0.9 * (side / 10) ** 2 * 60)):
        cy, cx, wide, deep = rng.uniform(0, side), rng.uniform(0, side), rng.uniform(0.18, 0.45), rng.uniform(0.02, 0.09)
        a, long = rng.uniform(0, np.pi), rng.uniform(1.0, 1.5)
        u, v = (x - cx) * np.cos(a) + (y - cy) * np.sin(a), (y - cy) * np.cos(a) - (x - cx) * np.sin(a)
        q = (u / long) ** 2 + (v * long) ** 2
        h -= deep * (0.25 * np.exp(-q / (2 * (0.62 * wide) ** 2)) + 0.75 * np.exp(-((q / (0.42 * wide) ** 2) ** 1.5)))
        pores.append((cy / mm, cx / mm, wide, deep))
    path = side * 0.3 + 0.9 * np.sin(x / 3.1) + 0.3 * x
    h -= 0.11 * np.exp(-0.5 * ((y - path) / 0.28) ** 2) * np.clip(np.minimum(x, side - x) / 4, 0, 1)
    return (h * depth).astype(np.float32), np.array(pores)


def _along(z: np.ndarray, az: float, mm: float, reach: float = 1.6) -> np.ndarray:
    """Steepest rise (height over distance) from each place towards one side, within the reach of fine relief. az: 0 right, 90 up."""
    c, s, out = np.cos(az), -np.sin(az), np.full_like(z, -9.0)
    steps = np.unique(np.round(np.geomspace(1, reach / mm, 22)))
    h, w = z.shape
    for k in steps:
        M = np.float32([[1, 0, k * c], [0, 1, k * s]])
        far = cv2.warpAffine(z, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        out = np.maximum(out, (far - z) / (k * mm))
    return out


def _normal(z: np.ndarray, mm: float) -> np.ndarray:
    gy, gx = np.gradient(z, mm)
    n = np.dstack([-gx, gy, np.ones_like(z)])
    return n / np.linalg.norm(n, axis=2, keepdims=True)


def way(az: float, el: float) -> np.ndarray:
    """Unit direction to a lamp so many degrees to the right of the camera and so many above it."""
    a, e = np.radians(az), np.radians(el)
    v = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    return v / np.linalg.norm(v)


class MadeUp:
    """A piece of a face as lamps would show it."""

    def __init__(self, n: int = 384, px_mm: float = 19.12, seed: int = 0, depth: float = 1.0, off: float = 12.0, noise: float = 0.004, soft: float = 0.55, rough: float = 0.26, bend: float = 4.0, lamps=("cross", "left", "right", "above", "below", "camera", "parallel"), contrast: float = 1.35, freckles: bool = True, wash: bool = True):
        rng = np.random.default_rng(seed + 100)
        self.mm = mm = 1 / px_mm
        self.height, self.pores = skin_height(n, mm, seed, depth)
        y, x = (np.mgrid[:n, :n].astype(np.float32) - n / 2) * mm
        lean = rng.uniform(-0.15, 0.15, 2)
        broad = 14 * np.sqrt(np.maximum(1 - (x / 14) ** 2 * 0.75 - (y / 14) ** 2 * 0.55, 0.05)) + lean[0] * x + lean[1] * y
        self.normal = _normal(broad, mm).astype(np.float32)
        z = (broad + self.height / self.normal[..., 2]).astype(np.float32)
        self.fine_normal = _normal(z, mm).astype(np.float32)
        # Colour: fair skin, freckles that take light and have no depth, some redness.
        spots = np.zeros((n, n), np.float32)
        for _ in range(int((n * mm / 10) ** 2 * 45)):
            cv2.circle(spots, (int(rng.uniform(0, n)), int(rng.uniform(0, n))), max(1, int(rng.uniform(0.12, 0.6) / 2 / mm)), float(rng.uniform(0.15, 0.75)), -1, cv2.LINE_AA)
        self.spots = _blur(spots, 0.05 / mm) * freckles
        red = _blur(rng.standard_normal((n, n)).astype(np.float32), 1.2 / mm)
        red *= 0.04 / red.std()
        self.colour = np.log(np.float32([0.62, 0.36, 0.28])) - self.spots[..., None] * np.float32([0.267, 0.632, 1.0]) + red[..., None] * np.float32([0.1, -0.8, -0.7])
        rise = {}
        N, S = self.fine_normal, _along
        up = [2 * np.pi * k / 16 for k in range(16)]
        edge = [np.arctan(np.maximum(S(z, a, mm), -N[..., 0] / N[..., 2] * np.cos(a) - N[..., 1] / N[..., 2] * np.sin(a))) for a in up]
        open_ = sum(N[..., 2] * np.cos(e) ** 2 / 2 + (N[..., 0] * np.cos(a) + N[..., 1] * np.sin(a)) * ((np.pi / 2 - e) / 2 - np.sin(2 * e) / 4) for a, e in zip(up, edge)) * 2 / 16
        self.open = np.clip(open_, 0, 1).astype(np.float32)
        root = np.exp(0.5 * self.colour)
        self.pictures, self.lamp = {}, {}

        def lit(l: np.ndarray, wide: float = 0.05) -> np.ndarray:
            """Light of one lamp, with the shadows that the relief throws."""
            flat = np.hypot(l[0], l[1])
            see = 1.0
            if flat > 0.02:
                a = float(np.arctan2(l[1], l[0]))
                key = round(a, 4)
                if key not in rise:
                    rise[key] = S(z, a, mm)
                see = np.clip(0.5 + (l[2] / flat - rise[key]) / (4 * wide), 0, 1)
            return np.maximum(N @ l.astype(np.float32), 0) * see

        for k in lamps:
            az, el = PLACE[k]
            l = way(az + rng.uniform(-off, off) * (k not in ("cross", "parallel", "camera")) + rng.uniform(-4, 4), el + rng.uniform(-off, off) * (k not in ("cross", "parallel", "camera")) + rng.uniform(-4, 4))
            ring = [l] if k not in ("cross", "parallel") else [(lambda v: v / np.linalg.norm(v))(l + 0.16 * np.array([np.cos(a), np.sin(a), 0])) for a in np.arange(6) * np.pi / 3]
            around = rng.uniform(0.04, 0.12)
            E = (1 - around) * sum(lit(v) for v in ring) / len(ring) + around * self.open
            pic = np.zeros((n, n, 3), np.float32)
            gain = rng.uniform(0.85, 1.15) * np.exp(rng.normal(0, 0.02, 3))
            for c in range(3):
                e = E / (1 - np.exp(self.colour[..., c]) * (1 - self.open)) * root[..., c]  # skin around a pit throws light into it
                pic[..., c] = root[..., c] * (sum(w * _blur(e.astype(np.float32), s / mm) for s, w in zip(WASH_MM, WASH[:, c]) if w > 0) if wash else e) * gain[c]
            if k == "parallel":
                for v in ring:
                    pic += (2 * 0.028 * r.ggx((N * r.unit(v + [0, 0, 1])).sum(2), rough) / 4 / np.maximum(N[..., 2], 0.2) * self.open)[..., None].astype(np.float32) / len(ring) * np.pi * 0.9
            pic = _blur(pic * 0.95, soft)
            film = 0.18 * (np.maximum(pic, 1e-6) / 0.18) ** contrast
            shown = np.where(film <= 0.0031308, 12.92 * film, 1.055 * np.maximum(film, 1e-9) ** (1 / 2.4) - 0.055) + _blur(rng.standard_normal((n, n, 1)).astype(np.float32), 0.6).reshape(n, n, 1) * noise / 0.45 + rng.standard_normal((n, n, 3)) * noise * 0.4
            self.pictures[k], self.lamp[k] = np.clip(shown * 255 + 0.5, 0, 255).astype(np.uint8), l
        # The sculpt knows the broad shape only roughly.
        wrong = np.dstack([_blur(rng.standard_normal((n, n)).astype(np.float32), 4 / mm) for _ in range(3)])
        wrong *= np.radians(bend) / max(1e-9, np.sqrt((wrong[..., :2] ** 2).sum(2).mean()))
        told = self.normal + wrong * [1, 1, 0]
        self.told = (told / np.linalg.norm(told, axis=2, keepdims=True)).astype(np.float32)

    def under(self, to: tuple, around: float, seed: int = 0) -> np.ndarray:
        """The same skin as a photograph under one lamp and light from all around."""
        rng, n = np.random.default_rng(seed + 50), self.fine_normal
        E = (1 - around) * np.maximum(n @ way(*to).astype(np.float32), 0) + around * self.open
        root, pic = np.exp(0.5 * self.colour), np.zeros((*self.height.shape, 3), np.float32)
        for c in range(3):
            e = (E / (1 - np.exp(self.colour[..., c]) * (1 - self.open)) * root[..., c]).astype(np.float32)
            pic[..., c] = root[..., c] * sum(w * _blur(e, s / self.mm) for s, w in zip(WASH_MM, WASH[:, c]) if w > 0)
        film = 0.18 * (np.maximum(_blur(pic * 0.95, 0.55), 1e-6) / 0.18) ** 1.35
        shown = np.where(film <= 0.0031308, 12.92 * film, 1.055 * np.maximum(film, 1e-9) ** (1 / 2.4) - 0.055) + rng.standard_normal(pic.shape) * 0.004
        return np.clip(shown * 255 + 0.5, 0, 255).astype(np.uint8)

    def scores(self, got: np.ndarray, edge_mm: float = 2.0) -> dict:
        """How near a height comes to the true one, both without what is broader than the sculpt's own detail."""
        k = int(edge_mm / self.mm)
        cut = np.s_[k:-k, k:-k]
        true = r.fine(self.height, np.ones_like(self.height), self.mm)
        a, b = got[cut] - got[cut].mean(), true[cut] - true[cut].mean()
        n1, n0 = _normal(got, self.mm)[cut], _normal(true, self.mm)[cut]
        turn = lambda p, q: np.degrees(np.arccos(np.clip((p * q).sum(2), -1, 1)))
        inside = [(int(y), int(x), w) for y, x, w, d in self.pores if k + 6 < y < got.shape[0] - k - 6 and k + 6 < x < got.shape[1] - k - 6 and d > 0.03]
        ring = lambda h, y, x, w: np.median(h[max(0, y - int(0.8 * w / self.mm)) : y + int(0.8 * w / self.mm) + 1, x - int(0.8 * w / self.mm) : x + int(0.8 * w / self.mm) + 1]) - h[y - 1 : y + 2, x - 1 : x + 2].mean()
        deep = np.array([(ring(got, *p), ring(true, *p)) for p in inside]) if inside else np.ones((1, 2))
        return {"um": round(1000 * float(np.sqrt(np.mean((a - b) ** 2))), 2), "of_um": round(1000 * float(b.std()), 2), "alike": round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 3), "size": round(float((a * b).sum() / (b * b).sum()), 3),
                "deg": round(float(turn(n1, n0).mean()), 2), "of_deg": round(float(turn(n0, np.broadcast_to([0, 0, 1.0], n0.shape)).mean()), 2), "pore_depth": round(float(np.median(deep[:, 0] / np.maximum(deep[:, 1], 1e-4))), 3)}


@unittest.skipIf(m is None, "the method lies in workspace/, which is not here")
class Relief(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cv2.setNumThreads(2)
        k = cls.k = MadeUp(seed=1, lamps=("camera", "left", "above", "parallel"))
        cls.n = k.told[::4, ::4].astype(np.float32)
        cls.known = np.zeros(cls.n.shape[:2], np.float32)
        cls.known[3:-3, 3:-3] = 1
        cls.lamps, find = [], m.find_lamps
        m.find_lamps = lambda *a, **b: cls.lamps.extend(find(*a, **b)) or cls.lamps
        try:
            cls.z, cls.sure, cls.which = m.lamp_pattern({"even": k.pictures["camera"], "left": k.pictures["left"], "above": k.pictures["above"]}, "even", cls.n, cls.known, k.mm, lambda _: None)
        finally:
            m.find_lamps = find
        cls.slant = np.maximum(r.sized(cls.n, cls.z.shape)[..., 2], 0.2)
        cls.mask = r.sized(cls.known, cls.z.shape)
        cls.full = m.borrowed(cls.z, cls.sure, cls.known, cls.n, k.mm)

    def fine(self, a: np.ndarray) -> np.ndarray:
        return a - r.even(a, np.ones_like(a), m.CUT * 3 / self.k.mm)

    def test_lamps_are_found_from_the_broad_light(self) -> None:
        for name, l in zip(("camera", "left", "above"), self.lamps):
            off = np.degrees(np.arccos(np.clip(l.to @ self.k.lamp[name], -1, 1)))
            self.assertLess(off, 12, f"{name}: {off:.0f} degrees from where it stands")

    def test_the_pattern_is_that_of_the_skin(self) -> None:
        q = r.sized(self.sure, self.z.shape) > 0.6
        self.assertGreater(q.mean(), 0.2)
        got, true = self.fine(m.level_spots(self.z * self.slant, self.which, self.k.mm)), self.fine(self.k.height)
        self.assertGreater(np.corrcoef(got[q], true[q])[0, 1], 0.75)
        for name, a, b in zip(m.WAVES, m.bands(got, np.ones_like(got), self.k.mm).values(), m.bands(true, np.ones_like(got), self.k.mm).values()):
            self.assertGreater(np.corrcoef(a[q], b[q])[0, 1], {"0.1-0.3": 0.3, "0.3-1": 0.7, "1-3": 0.8}[name], f"{name} mm")

    def test_borrowed_skin_is_as_strong_and_never_empty(self) -> None:
        lean = lambda a, w: np.sqrt(sum(np.average(g**2, weights=w) for g in np.gradient(a)))
        read, lent = r.sized(self.sure, self.z.shape) > 0.95, (r.sized(self.sure, self.z.shape) < 0.05) & (self.mask > 0.9)
        self.assertTrue(np.isfinite(self.full).all())
        ratio = lean(self.full, lent) / lean(self.full, read)
        self.assertTrue(0.6 < ratio < 1.5, f"borrowed skin is {ratio:.2f} times as steep")
        small = r.sized(np.hypot(*np.gradient(self.full)), self.sure.shape)
        self.assertGreater(np.percentile(r.blur(small, 1.0)[self.known > 0.5], 1), 0.15 * np.median(small[self.known > 0.5]), "a smooth hole is left")

    def test_a_step_on_slanted_skin_is_longer_than_it_looks(self) -> None:
        a = m.seen_on_skin(np.array([0.6, 0.0, 0.8]))
        np.testing.assert_allclose(a @ [1, 0], [1.25, 0], atol=1e-6)
        np.testing.assert_allclose(a @ [0, 1], [0, 1], atol=1e-6)
        up = m.seen_on_skin(np.array([0.0, 0.6, 0.8]))
        np.testing.assert_allclose(up @ [0, 1], [0, 1.25], atol=1e-6)

    def deep(self, photo: np.ndarray, times: float = 1.0) -> tuple[np.ndarray, dict]:
        k = self.k
        marks = k.spots.astype(np.float32)
        light = np.log(np.maximum(m.linear(photo), 1e-4)) + marks[..., None] * 1.35 * np.float32([0.267, 0.632, 1.0])
        free = self.mask * (cv2.dilate((marks > 0.04).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
        lamp = m.soft_lamp(light[..., 0], self.n, self.known, k.mm)
        z, share = m.set_depth(self.full * times, light[..., 1], free, self.mask, self.n, lamp, k.mm, np.full(self.known.shape, 0.04, np.float32), lambda _: None)
        return m.within(z * self.slant, self.mask, self.n.shape[:2], k.mm), share

    def test_never_deeper_than_measured_skin_however_strong_the_pattern(self) -> None:
        photo = self.k.under((45, 18), 0.49)
        one, share = self.deep(photo)
        many, _ = self.deep(photo, 5.0)
        for h in (one, many):
            R, ok = m.per_cm2(h, self.mask, self.k.mm)
            self.assertLessEqual(float(R[ok].max()), m.RZ_MM)
            self.assertGreater(float(R[ok].mean()), 0.3 * m.RZ_MM)
        np.testing.assert_allclose(one, many, atol=0.004)  # how strong the lamps drew it does not matter
        for name, v in share.items():
            self.assertLessEqual(v, 1.05, f"more light and shade than the photograph at {name} mm")

    def test_a_blurred_place_is_not_taken_for_smooth_skin(self) -> None:
        mm, n, rng = 0.08, 800, np.random.default_rng(0)  # 64 mm wide, one fifth of it out of focus like the tip of a nose
        z = sum(a * (lambda v: v / v.std())(_blur(rng.standard_normal((n, n)).astype(np.float32), w / mm)) for a, w in ((0.003, 0.06), (0.006, 0.15), (0.010, 0.4)))
        facing = np.broadcast_to(np.float32(r.unit(np.array([0.3, 0.1, 0.95]))), (n // 4, n // 4, 3)).copy()
        lamp, one, shine = r.Lamp(r.unit(np.array([0.7, 0.3, 0.6])), 0.5), np.ones((n, n), np.float32), np.full((n // 4, n // 4), 0.05, np.float32)
        light = 3 * m.shown(z, facing, lamp, mm, shine, colours=(1,))[..., 0]
        edge = 4 * n // 5
        light[:, edge:] = _blur(light, 0.055 / mm)[:, edge:]  # leaves a third or so of the finest detail
        got, share = m.set_depth(z, light, one, one, facing, lamp, mm, shine, lambda _: None)
        strong = lambda q: got[:, q].std() / z[:, q].std()
        self.assertGreater(strong(np.s_[edge + 60 :]) / strong(np.s_[: edge - 60]), 0.8)

    def test_freckles_are_neither_bumps_nor_pits(self) -> None:
        h, _ = self.deep(self.k.under((45, 18), 0.49))
        spots, _ = m.numbered((self.k.spots > 0.06) & (self.mask > 0.5), self.k.mm)
        self.assertGreater(spots.max(), 20)
        off = 1000 * m.stands(m.level_spots(m.level_spots(h, spots, self.k.mm), spots, self.k.mm), spots, self.k.mm)[1:]
        self.assertLess(np.abs(off).max(), 5.0, "micrometres")

    def test_shinier_skin_is_found_and_factors_stay_in_range(self) -> None:
        k = self.k
        half = k.height.shape[1] // 2
        flat = k.pictures["parallel"].astype(np.float32)
        plain = k.pictures["camera"].astype(np.float32)
        more = flat.copy()
        more[:, half:] += 0.8 * np.maximum(flat - plain, 0)[:, half:]
        a, b = (m.gloss(np.clip(p, 0, 255).astype(np.uint8), k.pictures["camera"], np.zeros_like(k.height), self.n, self.known, k.mm, lambda _: None) for p in (flat, more))
        for g in (a, b):
            for name in ("shine", "rough"):
                self.assertTrue(((g[name] >= 0.5) & (g[name] <= 2.0)).all(), name)
        side = lambda g: np.median(g["shine"][60:-60, half + 40 : -60]) / np.median(g["shine"][60:-60, 60 : half - 40])
        self.assertGreater(side(b), 1.05 * side(a))


if __name__ == "__main__":
    unittest.main()
