"""The checks on a finished character, on made-up pictures and faces where the truth is known."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from thrum_pipeline.sculpt.joint import finished, likeness, pod


def face_points(mm: float) -> np.ndarray:
    """478 points spread over a face of 1000 pixels, pupils 63 mm apart."""
    rng = np.random.default_rng(1)
    p = rng.uniform((300, 250), (700, 800), (478, 2))
    p[468], p[473] = (500 - 31.5 / mm, 400), (500 + 31.5 / mm, 400)
    return p


def skin(spots: list[tuple[float, float, float, float]], size: int = 1000, tint=(1.2, 1.0, 0.9)) -> np.ndarray:
    """Even skin with round spots: x, y, radius in pixels, how much darker in log brightness."""
    y, x = np.mgrid[:size, :size]
    dark = np.zeros((size, size))
    for cx, cy, r, d in spots:
        dark = np.maximum(dark, d * np.exp(-0.5 * ((x - cx) ** 2 + (y - cy) ** 2) / r**2))
    return np.clip(255 * (0.45 * np.exp(-dark)[..., None] * tint) ** (1 / 2.2), 0, 255).astype(np.uint8)


class Freckles(unittest.TestCase):
    def setUp(self):
        self.p = face_points(0.2)
        square = [(420, 420), (580, 420), (580, 580), (420, 580)]
        with_ = {"cheek, right": (117, 50, 205, 36)}
        for i, q in zip(with_["cheek, right"], square):
            self.p[i] = q
        self.areas = mock.patch.object(finished, "AREAS", with_)
        self.areas.start()
        self.at = [(x, y) for x in range(440, 580, 30) for y in range(440, 580, 30)]

    def tearDown(self):
        self.areas.stop()

    def test_counts_and_strength(self):
        full = finished.freckles(skin([(*c, 4, 0.5) for c in self.at]), self.p)["cheek, right"]
        half = finished.freckles(skin([(*c, 4, 0.25) for c in self.at]), self.p)["cheek, right"]
        self.assertAlmostEqual(len(self.at) / ((160 * 0.2) ** 2 / 100), full["a_cm2"], delta=0.4)
        self.assertAlmostEqual(0.5, half["dark"] / full["dark"], delta=0.06)
        self.assertAlmostEqual(0.5, half["strength"] / full["strength"], delta=0.06)

    def test_clean_skin_has_none(self):
        self.assertEqual(0, finished.freckles(skin([]), self.p)["cheek, right"]["a_cm2"])


class Grain(unittest.TestCase):
    """Skin with the same spots at half the strength shows half the pattern."""

    def ratio(self, much: float) -> dict:
        rng = np.random.default_rng(3)
        at = rng.uniform(300, 700, (500, 2))
        photo, ours = (skin([(*c, 4, d) for c in at], tint=(1.5, 1.0, 0.75)) for d in (0.2, 0.2 * much))
        p = face_points(0.2)
        return finished.grain(photo, ours, p, p)

    def test_same_skin(self):
        for v in self.ratio(1.0).values():
            self.assertAlmostEqual(1.0, v, delta=0.02)

    def test_half_as_strong_is_plastic(self):
        g = self.ratio(0.5)
        self.assertEqual(set(finished.BANDS), set(g))
        for v in g.values():
            self.assertAlmostEqual(0.52, v, delta=0.06)


class Shape(unittest.TestCase):
    def test_a_smaller_turned_picture_is_the_same_face(self):
        p = face_points(0.2)
        a = np.radians(7)
        r = p @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * 0.6 + [40, -80]
        self.assertLess(finished.shape(p, r)["nine in ten"], 1e-6)

    def test_a_longer_nose_is_read_in_millimetres(self):
        p = face_points(0.2)
        r = p.copy()
        way = (p[2] - p[168]) / np.linalg.norm(p[2] - p[168])
        r[2] += way * 2.0 / 0.2
        a, b = finished.shape(p, r)["rows"]["nose length"]
        self.assertAlmostEqual(2.0, b - a, delta=0.1)


class FromTheSide(unittest.TestCase):
    def test_only_what_the_camera_sees(self):
        left = finished.turned({"back": [0.65, 0.0, 0.76]})
        self.assertAlmostEqual(40.5, left, delta=0.5)
        self.assertTrue(finished.in_sight("cheek, left", left) and finished.in_sight("chin", left))
        self.assertFalse(finished.in_sight("cheek, right", left) or finished.in_sight("face width", left))
        self.assertFalse(finished.in_sight("cheek, left", -left))
        self.assertTrue(finished.in_sight("face width", 3.0) and finished.in_sight("cheek, right", 3.0))


class Judge(unittest.TestCase):
    def report(self, **change):
        same = {k: ([60.0, 10.0, 14.0], [60.0, 10.0, 14.0]) for k in finished.SKIN}
        r = {"mm": 0.15, "shape": {"rows": {"nose length": (45.0, 45.5)}, "middle": 0.4, "nine in ten": 0.8}, "colour": {"skin": same, "parts": {"upper lip": ([50.0, 20.0, 10.0], [51.0, 21.0, 10.0])}},
             "freckles": {"nose": ({"strength": 0.05, "a_cm2": 5.0, "dark": 0.2}, {"strength": 0.04, "a_cm2": 4.0, "dark": 0.15})}}
        r.update(change)
        return {"page": {"parts": {"hair": "on"}, "faults": []}, "sharpest": "face", "photos": {"face": r}}

    def test_nothing_to_say(self):
        self.assertEqual([], finished.judge(self.report()))

    def test_each_fault_is_named(self):
        lips = self.report(colour={"skin": self.report()["photos"]["face"]["colour"]["skin"], "parts": {"upper lip": ([50.0, 20.0, 10.0], [58.0, 20.0, 10.0])}})
        self.assertIn("upper lip", finished.judge(lips)[0])
        few = self.report(freckles={"nose": ({"strength": 0.05, "a_cm2": 5.0, "dark": 0.2}, {"strength": 0.05, "a_cm2": 1.0, "dark": 0.4})})
        said = " ".join(finished.judge(few))
        self.assertIn("freckles on a square centimetre", said)
        self.assertIn("2.0 times as dark", said)
        off = self.report()
        off["page"] = {"parts": {"hair": "broken: no data"}, "faults": ["ERROR: 0:273: 'x' : redefinition"]}
        self.assertEqual(2, len(finished.judge(off)))


class Portraits(unittest.TestCase):
    """A bowl for a face, three cameras, and a nose tip that lies 1.5 mm further down in every portrait."""

    def sets(self, shift, noise=0.0):
        rng = np.random.default_rng(3)
        u = rng.uniform(-0.06, 0.06, (900, 2))
        x = np.column_stack([u, 0.09 - 6 * (u**2).sum(1)])
        g = np.array([(a, b) for a in np.arange(-0.055, 0.056, 0.006) for b in np.arange(-0.055, 0.056, 0.006)])
        c = np.column_stack([g, 0.09 - 6 * (g**2).sum(1)])
        out = []
        for name, turn in (("head", 0.0), ("hair_front_west", 40.0), ("hair_front_east", -40.0)):
            a = np.radians(turn)
            back, up = np.array([np.sin(a), 0, np.cos(a)]), np.array([0, 1.0, 0])
            lens = likeness.Lens({"right": np.cross(up, back), "up": up, "back": back, "position": back * 2.0, "fov_y_deg": 12.0}, (1600, 1600), np.zeros(3))
            mm = 2000 / lens.f
            real = x + shift * np.exp(-0.5 * (x[:, :2] ** 2).sum(1) / 0.015**2)[:, None]
            out.append({"spot": x, "K": likeness.kernel(x, c), "w": np.ones(len(x)), "say": 1.0, "lens": lens, "mm": mm, "name": name, "id": np.arange(len(x)), "aim": lens.see(real) + rng.normal(0, noise / mm, (len(x), 2))})
        return out, c

    def test_what_all_portraits_say_is_found(self):
        sets, c = self.sets(np.array([0, -0.0015, 0]))
        d = likeness.solve(sets, c, np.ones(len(c)), stiff=0.1, small=0.05)
        tip = np.argmin((c[:, :2] ** 2).sum(1))
        self.assertAlmostEqual(-1.5, d[tip, 1], delta=0.35)
        self.assertLess(np.linalg.norm(d[np.linalg.norm(c[:, :2], axis=1) > 0.045], axis=1).mean(), 0.25)

    def test_chance_does_not_help_the_portrait_that_was_left_out(self):
        sets, c = self.sets(np.zeros(3), noise=0.8)
        zero = np.zeros_like(c)
        for i, s in enumerate(sets):
            d = likeness.solve(sets[:i] + sets[i + 1 :], c, np.ones(len(c)), stiff=0.1, small=0.05)
            self.assertGreaterEqual(likeness.miss(s, d), likeness.miss(s, zero) - 0.01)


class Sending(unittest.TestCase):
    def test_only_what_differs_is_sent(self):
        with tempfile.TemporaryDirectory() as t, mock.patch.object(pod, "ROOT", Path(t)):
            (Path(t) / "a/__pycache__").mkdir(parents=True)
            for n in ("a/same.py", "a/new.py", "a/longer.py", "a/__pycache__/x.pyc", "a/big.blend"):
                (Path(t) / n).write_text("abc")
            when = int((Path(t) / "a/same.py").stat().st_mtime)
            there = f"a/same.py 3 {when}.123\na/longer.py 2 {when}.0\n"
            self.assertEqual(["a/longer.py", "a/new.py"], sorted(pod.changed(["a"], there)))
            self.assertRaises(SystemExit, pod.changed, ["missing"], there)


if __name__ == "__main__":
    unittest.main()
