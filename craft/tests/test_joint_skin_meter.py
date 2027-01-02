"""The close work on a face: pictures laid on the sculpt, lashes told from folds, and the skin corrected by what the page shows (skin_sheets.py, skin_meter.py)."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from thrum_pipeline.sculpt.joint import close_ups, light_truth, skin_meter, skin_sheets


def marks(n: int = 240, seed: int = 3, size: float = 3.0) -> np.ndarray:
    """An even field of soft spots, about one in spread."""
    a = cv2.GaussianBlur(np.random.default_rng(seed).normal(size=(n, n)).astype(np.float32), (0, 0), size)
    return a / a.std()


class Beside(unittest.TestCase):
    def found(self, still, other):
        two = lambda a: np.dstack([a, 0.5 * a])  # normals have two slopes
        return skin_sheets.beside(two(still), two(other), np.ones(still.shape, bool), 0.4, (16.0, 8.0, 5.0), own=8.0, odd=1.5)

    def test_a_shift_of_half_a_millimetre_is_found(self):
        a = marks()
        b = cv2.warpAffine(a, np.float32([[1, 0, 1.25], [0, 1, -0.5]]), a.shape[::-1], borderMode=cv2.BORDER_REFLECT)  # pixels of .4 mm
        d = np.median(self.found(0.3 * a, 0.3 * b)[40:-40, 40:-40], (0, 1))
        self.assertLess(np.abs(d - [0.5, -0.2]).max(), 0.1, d)

    def test_skin_without_marks_stays_where_it_is(self):
        noise = lambda s: 1e-4 * np.random.default_rng(s).normal(size=(200, 200)).astype(np.float32)
        self.assertLess(np.abs(self.found(noise(1), noise(2))).max(), 0.1)


class Lashes(unittest.TestCase):
    """An eye 28 mm wide with lashes like rays, the fold of its lid above them and a line of the skin below."""

    MM, SIZE = 0.05, (1000, 800)  # mm a pixel; width and height

    def setUp(self):
        w, h = self.SIZE
        t = np.linspace(0, np.pi, 24)
        mid, wide, high = np.array([w / 2, h / 2]), 14 / self.MM, 5 / self.MM
        self.mid, up = mid, np.c_[mid[0] - wide * np.cos(t), mid[1] - high * np.sin(t)]
        low = np.c_[mid[0] - wide * np.cos(t), mid[1] + high * np.sin(t)]
        ring = np.r_[up, low[::-1]].astype(np.float32)
        im = np.zeros((h, w), np.float32)
        self.lash = np.zeros((h, w), np.uint8)
        for a in np.linspace(0.35, np.pi - 0.35, 22):
            p = mid + [-wide * np.cos(a), -high * np.sin(a)]
            way = np.array([-np.cos(a) * 0.6, -1.0])
            cv2.line(self.lash, tuple(np.rint(p * 16).astype(int)), tuple(np.rint((p + way / np.linalg.norm(way) * 7 / self.MM) * 16).astype(int)), 1, 3, cv2.LINE_8, 4)
        arc = lambda r, side: np.rint(np.c_[mid[0] - (wide + 40) * np.cos(t), mid[1] + side * (high + r / self.MM) * np.sin(t)]).astype(np.int32)[None]
        self.fold, self.line = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
        cv2.polylines(self.fold, arc(4.0, -1), False, 1, 5)
        cv2.polylines(self.line, arc(5.0, 1), False, 1, 5)
        im -= 0.8 * self.lash + 0.35 * self.fold * (1 - self.lash) + 0.25 * self.line
        self.L = np.repeat(cv2.GaussianBlur(im, (0, 0), 1.0)[..., None], 3, 2)
        n = np.tile(np.float32([0, 0, 1]), (len(ring), 1))
        seen = SimpleNamespace(shots=[SimpleNamespace(size=self.SIZE, mm=self.MM)], at=[ring - 0.5], fine_at=[ring - 0.5], n=[n])
        self.hairy = SimpleNamespace(seen=seen, opening={"left": (np.arange(len(ring)), np.ones(len(ring), bool))})
        self.hair, self.folds, self.far = skin_sheets.Hairy._lashes(self.hairy, 0, self.L, self.MM)

    def share(self, of, where):
        return float(of[where].mean())

    def test_lashes_are_found_and_the_line_under_the_eye_is_skin(self):
        free = self.far > 1.5
        self.assertGreater(self.share(self.hair, (self.lash > 0) & free), 0.9)
        self.assertLess(self.share(self.hair, (self.line > 0) & (self.lash == 0)), 0.1)
        self.assertGreater(self.share(self.folds, self.line > 0), 0.6)

    def test_the_fold_of_the_lid_is_left_to_the_page_and_the_lid_is_not(self):
        middle = np.abs(np.arange(self.SIZE[0]) - self.mid[0]) < 180
        self.assertGreater(self.share(self.hair, (self.fold > 0) & middle), 0.9)
        lid = (self.far > 1.5) & (self.far < 3.0) & (np.arange(self.SIZE[1])[:, None] < self.mid[1]) & middle & (cv2.dilate(self.lash, np.ones((9, 9))) == 0)
        self.assertLess(self.share(self.hair, lid), 0.15)

    def test_a_line_knows_its_way(self):
        im = np.zeros((200, 200), np.float32)
        cv2.line(im, (30, 60), (170, 140), 1.0, 3)
        dark, way = skin_sheets.strokes(cv2.GaussianBlur(-0.5 * im, (0, 0), 1), 0.05)
        self.assertGreater(dark[100, 100], 0.1)
        self.assertLess(abs(way[100, 100] - np.arctan2(80, 140)), 0.2)


class Meter(unittest.TestCase):
    N = 96

    def views(self, own=(0, 1, 2, 3), glint=None):
        """Four pictures that want the same thing of the skin, each in a light of its own; and that thing."""
        n = np.dstack([np.meshgrid(np.linspace(-0.8, 0.8, self.N), np.linspace(-0.6, 0.6, self.N))[0], np.meshgrid(np.linspace(-0.8, 0.8, self.N), np.linspace(-0.6, 0.6, self.N))[1], np.ones((self.N, self.N))])
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        basis, want = skin_meter.bases(n.astype(np.float32)), np.repeat(0.05 * marks(self.N, 5, 6.0)[..., None], 3, 2)
        rng = np.random.default_rng(2)
        V = [want + (basis[..., 1:4] @ rng.normal(0, 0.06, 3))[..., None] for _ in own]
        if glint is not None:
            V[0] = V[0] + glint
        return basis, want, V, [np.ones((self.N, self.N), np.float32)] * len(own)

    def test_what_all_want_is_the_skins_and_the_rest_is_light(self):
        basis, want, V, W = self.views()
        common, sure, lights = skin_meter.agreed(V, W, basis)
        fine = lambda v: v - np.stack([(basis @ np.linalg.lstsq(basis.reshape(-1, 9), v[..., c].ravel(), rcond=None)[0]) for c in range(3)], -1)
        self.assertGreater(np.corrcoef(fine(common).ravel(), fine(want).ravel())[0, 1], 0.98)
        self.assertGreater(np.median(sure[np.abs(want[..., 0]) > 0.05]), 0.8)
        self.assertGreater(max(float(np.abs(l).max()) for l in lights), 0.02)

    def test_a_glint_in_one_picture_is_not_believed(self):
        spot = np.zeros((self.N, self.N, 3), np.float32)
        spot[40:50, 40:50] = 0.4
        basis, want, V, W = self.views(glint=spot)
        common, sure, _ = skin_meter.agreed(V, W, basis)
        self.assertLess(np.abs((common - want)[42:48, 42:48]).mean(), 0.06)

    def test_lips_are_hers_and_not_those_of_a_head_drawn_again(self):
        basis, want, V, W = self.views(own=(0, 1, 2, 3, 4))
        mouth = np.zeros((self.N, self.N), np.float32)
        mouth[60:80, 30:66] = 1
        V[3], V[4] = (v - 0.3 * mouth[..., None] for v in V[3:])  # the two with hair, whose lips are darker
        W = [w * (1 - mouth) for w in W[:3]] + W[3:]
        common, sure, _ = skin_meter.agreed(V, W, basis, say=[None] * 3 + [mouth] * 2)
        inside, beside = np.s_[63:77, 34:62], np.s_[30:56, 30:66]
        self.assertAlmostEqual(float(np.median((common - want)[inside]) - np.median((common - want)[beside])), -0.3, delta=0.04)
        self.assertGreater(float(np.median(sure[inside])), 0.7)
        lone, _, _ = skin_meter.agreed(V[:3], [np.ones_like(w) for w in W[:3]], basis)
        self.assertLess(float(np.abs((common - lone)[beside]).mean()), 0.02, "and they say nothing beside the lips")

    def test_only_the_middle_of_the_face_is_left_to_the_portraits_with_hair(self):
        m, areas = skin_meter.middle(), close_ups.areas_on(2048)[: skin_meter.HEAD, : skin_meter.HEAD]
        much = {a: float(np.median(m[areas == close_ups.AREAS.index(a) + 1])) for a in ("nose", "lips", "chin", "cheeks", "forehead", "jaw", "ears")}
        for a in ("nose", "lips", "chin"):
            self.assertGreater(much[a], 0.95, a)
        for a in ("cheeks", "forehead", "jaw", "ears"):  # beside hair a portrait shows the shade of the hair
            self.assertLess(much[a], 0.1, a)
        self.assertLess(float(np.abs(np.diff(m, axis=0)).max()), 0.45, "no border that one would see")

    def test_the_grey_of_the_pores_is_found(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(close_ups, "WEB", Path(d)):
            home = Path(d) / "lab/skin/one"
            home.mkdir(parents=True)
            file = home / "skin.json"
            file.write_text(json.dumps({"face_shade": 0.015}))
            strong = lambda *a, **k: 18.0 * (json.loads(file.read_text())["face_shade"] - 0.004)
            with mock.patch.object(skin_meter, "strength", strong):
                was, shade, now = skin_meter.settle_grain("one", {}, ["head_front", "head_front_left"], None, "close_ups")
            self.assertAlmostEqual(shade, 0.004, 4)
            self.assertAlmostEqual(json.loads(file.read_text())["face_shade"], 0.004, 4)
            self.assertGreater(was, now)


class Made(unittest.TestCase):
    """The ready-made pattern, for skin that no picture gave a relief."""

    def settled(self, real, start=1.0):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d) / "lab/skin/who"
            home.mkdir(parents=True)
            (home / "skin.json").write_text(json.dumps({"relief": start}))
            now = lambda *_: real(json.loads((home / "skin.json").read_text())["relief"])
            with mock.patch.object(skin_meter.C, "WEB", Path(d)), mock.patch.object(skin_meter, "strength_of_made", now):
                return skin_meter.settle_made("who", {}, ["head_left", "head_front"], None, "close_ups"), json.loads((home / "skin.json").read_text())["relief"]

    def test_it_is_taken_down_until_it_is_no_stronger_than_her_own(self):
        told, now = self.settled(lambda r: float(np.log(1.6 * r**0.8)))
        self.assertAlmostEqual(told[0], np.log(1.6), places=5)
        self.assertLess(abs(np.log(1.6 * now**0.8)), 0.07)

    def test_never_more_of_it_than_usual_and_nothing_changes_without_such_skin(self):
        self.assertEqual(self.settled(lambda r: -0.5)[1], 1.0)
        self.assertEqual(self.settled(lambda r: None, 0.8), (None, 0.8))


class Ends(unittest.TestCase):
    def test_all_of_it_on_the_face_and_nothing_where_the_heads_end(self):
        fade, area = skin_meter.ends()[::2, ::2], close_ups.areas_on(1024)[:512, :512]
        for name in ("forehead", "nose", "cheeks", "chin"):
            self.assertGreater(fade[area == close_ups.AREAS.index(name) + 1].min(), 0.98)
        self.assertGreater((fade[area == close_ups.AREAS.index("neck") + 1] > 0.95).mean(), 0.6)
        b = close_ups.body()
        at, quad, _ = b.texels(1024)
        inside = (at < 512).all(1)
        points = lambda q: np.unique(b.skin.quads[np.unique(q)])
        line = np.intersect1d(points(quad[inside]), points(quad[~inside]))
        last = np.isin(b.skin.quads[quad], line).sum(1) >= 2  # the last row of the head's own quads
        there = at[inside & last]
        self.assertGreater(len(there), 500)
        of = np.percentile(fade[there[:, 0], there[:, 1]], (5, 50))
        self.assertLess(of[0], 0.03)  # at the line itself
        self.assertLess(of[1], 0.2)  # half a quad above it


class Grain(unittest.TestCase):
    """Fuzz and shine alone can make the pattern too strong: then there is no grey left to take away."""

    def test_light_sees_less_of_the_relief_and_the_grey_never_ends(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(close_ups, "WEB", Path(d)):
            home = Path(d) / "lab/skin/one"
            home.mkdir(parents=True)
            file = home / "skin.json"
            file.write_text(json.dumps({"face_shade": 0.006, "relief_in_light": 0.25}))

            def strong(*a, **k):
                now = json.loads(file.read_text())
                self.assertGreater(now["face_shade"], 0)
                return 20 * now["face_shade"] + 0.8 * now["relief_in_light"] - 0.1

            with mock.patch.object(skin_meter, "strength", strong):
                _, shade, left = skin_meter.settle_grain("one", {}, ["head_front", "head_front_left"], None, "close_ups")
            self.assertLess(abs(left), 0.03)
            self.assertLess(json.loads(file.read_text())["relief_in_light"], 0.25)

    def test_her_relief_comes_back_when_it_was_taken_out_beside_soft_heads(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(close_ups, "WEB", Path(d)):
            home = Path(d) / "lab/skin/one"
            home.mkdir(parents=True)
            file = home / "skin.json"
            file.write_text(json.dumps({"face_shade": 0.0004, "relief_in_light": 0.0}))

            def strong(*a, **k):
                now = json.loads(file.read_text())
                return 25 * now["face_shade"] + 0.8 * now["relief_in_light"] - 0.8

            with mock.patch.object(skin_meter, "strength", strong):
                _, shade, left = skin_meter.settle_grain("one", {}, ["one_cast"], None, "targets")
            self.assertEqual(json.loads(file.read_text())["relief_in_light"], skin_meter.IN_LIGHT)
            self.assertAlmostEqual(shade, 0.016, delta=0.002)
            self.assertLess(abs(left), 0.03)


class Beside_a_smaller_picture(unittest.TestCase):
    """A portrait has fewer pixels than the page draws: what is fine in ours may not seem too strong for that."""

    def test_ours_is_drawn_as_softly_as_the_picture(self):
        fine = np.repeat((128 + 60 * (np.indices((240, 320)).sum(0) % 2))[..., None], 3, 2).astype(np.uint8)
        broad = np.repeat((128 + 60 * np.sin(np.indices((240, 320))[1] / 20))[..., None], 3, 2).astype(np.uint8)
        self.assertLess(close_ups.softer(fine, 80).std(), 0.1 * fine.std())
        self.assertGreater(close_ups.softer(broad, 80).std(), 0.97 * broad.std())
        self.assertIs(close_ups.softer(fine, 240), fine)
        self.assertIs(close_ups.softer(fine, None), fine)

    def test_only_a_picture_that_shows_pores_says_how_strong_they_are(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(close_ups, "WEB", Path(d) / "web/public"):
            book = {}
            for name, high in (("her_cast", 2500), ("her_hair_front", 1200)):
                Image.new("RGB", (10, high)).save(Path(d) / f"{name}.png")
                book[name] = {"from": f"{name}.png", "camera": {"metres_away": 1.0, "fov_y_deg": 16.0}}
            book["gone"] = {"from": "gone.png", "camera": {"metres_away": 1.0, "fov_y_deg": 16.0}}
            self.assertEqual(skin_meter.sharp(book, list(book)), ["her_cast"])


class Repaint(unittest.TestCase):
    """Within the face the page reads pigments from one picture and lightness from another: a correction has to reach both."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.home = Path(self.dir.name) / "lab/skin/one"
        self.home.mkdir(parents=True)
        save = lambda a, n: Image.fromarray(a.astype(np.uint8)).save(self.home / n, "WEBP", lossless=True, exact=True)
        flat = lambda n, v: np.tile(np.uint8(v), (n, n, 1))
        save(flat(256, [128, 128, 128, 128]), "pigment.webp")
        save(flat(128, [128, 128, 255, 128]), "face.webp")
        save(flat(64, [128, 128, 128]), "relief.webp")
        save(flat(64, [128, 128, 128]), "face_gloss.webp")
        (self.home / "thin.bin.gz").write_bytes(gzip.compress(np.zeros((8, 8, 3), np.float16).tobytes()))
        (self.home / "skin.json").write_text(json.dumps({"pigment": "pigment.webp", "face": "face.webp", "face_relief": "relief.webp", "face_gloss": "face_gloss.webp", "thin": "thin.bin.gz", "thin_size": 8,
                                                         "face_window": [0.06, 0.08, 0.38], "melanin_log_range": [-6.0, -0.5], "blood_log_range": [-7.8, -1.8], "fair_range": 1.6, "rosy_range": 0.4,
                                                         "own_colour": [1.0, 1.0, 1.0], "relief_range_mm": 0.12}))
        self.patch = mock.patch.object(close_ups, "WEB", Path(self.dir.name))
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.dir.cleanup()

    def test_it_shows_within_the_face_and_beside_it(self):
        places = np.array([[[0.25, 0.27], [0.75, 0.75]]])  # one within the window of the face, one outside
        before = close_ups.Maps("one").colour(places)
        n = 128
        want = np.tile(np.float32([0.12, 0.04, -0.06]), (n, n, 1))
        skin_meter.repaint("one", want)
        got = np.log(close_ups.Maps("one").colour(places) / before)
        self.assertLess(np.abs(got - [0.12, 0.04, -0.06]).max(), 0.03, got)

    def test_where_nothing_is_asked_nothing_changes(self):
        was = [np.asarray(Image.open(self.home / f)).copy() for f in ("pigment.webp", "face.webp")]
        skin_meter.repaint("one", np.zeros((128, 128, 3), np.float32))
        for w, f in zip(was, ("pigment.webp", "face.webp")):
            self.assertTrue((w == np.asarray(Image.open(self.home / f))).all())


class Start(unittest.TestCase):
    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.folder = Path(held.name) / "lab/skin/somebody"
        (self.folder / "baked").mkdir(parents=True)
        (self.folder / "skin.json").write_text(json.dumps({"face": "face.webp", "pigment": "pigment.webp"}))
        rng = np.random.default_rng(0)
        self.was = {(f, k): rng.integers(0, 256, (16, 16, 4), np.uint8) for f in (".", "baked") for k in ("face", "pigment")}
        for (f, k), im in self.was.items():
            self.save(self.folder / f / f"{k}.webp", im)
        np.save(self.folder / "toned.npy", np.zeros(3))
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(close_ups, "WEB", Path(held.name)).start()

    def save(self, to: Path, im: np.ndarray) -> None:
        Image.fromarray(im).save(to, "WEBP", lossless=True, exact=True)

    def now(self, k: str) -> np.ndarray:
        return np.asarray(Image.open(self.folder / f"{k}.webp"))

    def test_every_run_begins_with_what_the_sheets_gave_and_keeps_how_skin_shines(self):
        for _ in range(2):
            skin_meter.from_the_sheets("somebody")
            np.testing.assert_array_equal(self.now("pigment"), self.was["baked", "pigment"])
            np.testing.assert_array_equal(self.now("face")[..., :2], self.was["baked", "face"][..., :2])
            np.testing.assert_array_equal(self.now("face")[..., 2:], self.was[".", "face"][..., 2:])
            self.assertFalse((self.folder / "toned.npy").exists())
            self.save(self.folder / "pigment.webp", 255 - self.now("pigment"))  # what a run does to it

    def test_with_half_of_it_kept_nothing_is_touched(self):
        (self.folder / "baked/pigment.webp").unlink()
        skin_meter.from_the_sheets("somebody")
        np.testing.assert_array_equal(self.now("face"), self.was[".", "face"])
        self.assertTrue((self.folder / "toned.npy").exists())


class Plain(unittest.TestCase):
    def test_on_plain_skin_only_what_is_broad_goes_down_and_it_ends_softly(self):
        h = 200
        x = np.arange(h) * skin_meter.MM
        v = np.zeros((h, h, 3), np.float32)
        v[:] = (0.1 * np.sin(2 * np.pi * x / 60) + 0.2 * np.sin(2 * np.pi * x / 2.5))[None, :, None]  # a cheek that is redder in places, and the edges of shadows
        sure = np.zeros((h, h), np.float32)
        sure[:, 40:160] = 1
        sure[::9, 170::9] = 1  # dots
        on = np.ones_like(sure)
        on[:60] = 0  # lips
        got, known = skin_meter.even(v, sure, on)
        np.testing.assert_allclose(got[100, 60:140, 0], 0.1 * np.sin(2 * np.pi * x / 60)[60:140], atol=0.015)
        np.testing.assert_array_equal(got[:50], v[:50])
        np.testing.assert_array_equal(known[:50], sure[:50])
        self.assertLess(np.abs(np.diff(known[100])).max(), 0.25)
        self.assertEqual(float(known[100, 168:].max()), 0.0)
        self.assertGreater(known[100, 60:140].min(), 0.99)


class AllOver(unittest.TestCase):
    def test_the_tint_of_all_her_skin_is_read_without_the_light_and_never_runs_away(self):
        rng = np.random.default_rng(0)
        light = rng.normal(0.1, 0.05, (60, 60, 1))  # the picture is lighter, here more and there less
        v = (light + np.array([0.0, -0.06, -0.02]) + rng.normal(0, 0.004, (60, 60, 3))).astype(np.float32)
        w = np.ones((60, 60), np.float32)
        v[:20] += [0, -0.3, -0.3]  # lips, of which it is not told
        w[:20] = 0
        np.testing.assert_allclose(skin_meter.tint(v, w), [0, -0.06, -0.02], atol=0.003)
        self.assertEqual(float(np.abs(skin_meter.tint(v * 10, w)).max()), np.float32(skin_meter.ALL_OVER))
        self.assertFalse(skin_meter.tint(v, w * 0).any())


class LightTruth(unittest.TestCase):
    def test_skin_keeps_more_of_its_light_the_flatter_it_is_seen(self):
        left = light_truth.loses(np.array([1.0, 0.7, 0.5, 0.35, 0.2]))
        self.assertAlmostEqual(left[0], 1.0, 1)
        self.assertTrue((np.diff(left) < 0).all(), left)
        self.assertGreater(left[2], 0.9)

    def test_a_hollow_that_is_too_light_is_named(self):
        h, w = 300, 400
        label = np.full((h, w), close_ups.AREAS.index("cheeks") + 1, np.uint8)
        label[:, 200:] = close_ups.AREAS.index("ears") + 1
        truth = np.tile(np.float32([0.39, 0.22, 0.17]), (h, w, 1)) * np.linspace(0.7, 1, h, dtype=np.float32)[:, None, None]
        page = 1.6 * truth  # another exposure is no fault
        page[100:200, 250:350] *= 1.25
        by, d = light_truth.beside(page, truth, np.ones((h, w), bool), label, 0.3)
        self.assertLess(np.abs(by["cheeks"][0]).max() + by["cheeks"][1].max(), 0.02)
        self.assertGreater(by["ears"][1].min(), 0.05)
        self.assertAlmostEqual(float(d[150, 300, 1]), np.log(1.25), 2)

    def test_the_face_gets_the_colour_of_the_casting_picture_and_not_its_light(self) -> None:
        # The heads drawn again blush at the outer cheeks; the casting picture does not. It was taken in a light that falls off to one side.
        h = skin_meter.HEAD
        yy, xx = (np.mgrid[:h, :h].astype(np.float32) - h / 2) / (h / 2)
        n = np.dstack([xx, yy, np.sqrt(np.clip(1 - np.clip(xx**2 + yy**2, 0, 0.99), 0, 1))])
        basis, face = skin_meter.bases(n), (np.hypot(xx, yy) < 0.7).astype(np.float32)
        pale = np.exp(-((np.abs(xx) - 0.45) ** 2 + yy**2) / 0.02)[..., None] * np.float32([0.0, 0.10, 0.13])
        light = 0.25 * xx + 0.1 * n[..., 2]
        v, w = (pale + light[..., None]).astype(np.float32), face.copy()
        common, sure = np.zeros((h, h, 3), np.float32), np.full((h, h), 0.5, np.float32)
        own = skin_meter.face_of(w, face)
        got, much = skin_meter.as_cast(common, sure, v, w, basis, np.zeros((h, h), np.float32), own)
        on = own > 0.99
        self.assertGreater(on.mean(), 0.25)
        self.assertLess(float(np.abs(got - pale)[on].max()), 0.03)
        self.assertGreater(float(much[on].min()), 0.99)
        far = np.hypot(xx, yy) > 0.98  # well beside the face the heads keep their say, and on the way there nothing jumps
        self.assertLess(float(np.abs(got[far]).max()), 0.02)
        self.assertLess(float(np.abs(np.diff(got[h // 2], axis=0)).max()), 0.02)

    def test_eyes_and_brows_belong_to_the_face_and_its_border_is_wide(self) -> None:
        h = skin_meter.HEAD
        face, w = np.zeros((h, h), np.float32), np.zeros((h, h), np.float32)
        face[200:800, 200:800] = w[200:800, 200:800] = 1
        w[400:412, 300:420] = 0  # a brow says nothing about skin
        own = skin_meter.face_of(w, face)
        self.assertGreater(float(own[406, 360]), 0.95)
        edge = own[500, 190:260]
        self.assertLess(float(edge[:8].max()), 0.05)
        self.assertLess(float(np.abs(np.diff(edge)).max()), 0.12)


if __name__ == "__main__":
    unittest.main()
