"""From accepted sheets to a character: what is missing is named, nothing is built twice, and the measuring steps find what was put in."""

import contextlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from thrum_pipeline.sculpt.joint import eye_mirror, from_studio, hair_lay, hair_shine, hair_waves, settle_face, skin_light_page, skin_shine


class Sheets(unittest.TestCase):
    def setUp(self):
        self.kept = tempfile.TemporaryDirectory()
        self.top = Path(self.kept.name)
        self.addCleanup(self.kept.cleanup)

    def person(self, **sheets) -> from_studio.Person:
        return from_studio.Person("somebody", "v1", sheets)

    def test_names_what_the_studio_still_has_to_make(self):
        self.assertEqual(from_studio.wanting(self.person()), ["Sheet 1, body and head"])
        body = self.top / "body"
        body.mkdir()
        self.assertEqual(from_studio.wanting(self.person(body=body)), ["the normals and depth of sheet 1", "Sheet 6, skin close up", "Sheet 2, hair"])
        self.assertEqual(from_studio.wanting(self.person(body=body), "sculpt"), ["the normals and depth of sheet 1"], "her shape waits for nothing else")
        (body / "maps/body").mkdir(parents=True)
        (body / "maps/body/maps.json").write_text("{}")
        self.assertEqual(from_studio.wanting(self.person(body=body, skin=body, hair=body)), [])

    def test_without_a_dressed_copy_the_bare_sheet_is_covered_before_anything_is_cut_from_it(self):
        from PIL import Image

        body, cloth = self.top / "body", np.zeros((300, 200), bool)
        body.mkdir()
        cloth[100:120, 60:140] = True  # on the clay, at half the size of the sheet
        (body / "order_body.json").write_text(json.dumps({"height": 600, "fields": [{"id": "body_front", "group": "body", "yaw": 0, "x": 0, "y": 0, "w": 400, "h": 600, "mm_per_px": 1.5}]}))
        Image.new("RGB", (400, 600), (210, 160, 140)).save(body / "body.png")
        with mock.patch("thrum_pipeline.playground.sheets.grey.cloth_of", return_value=cloth):
            got = np.asarray(from_studio.covered(body))
        flat = (got == 120).all(2)
        self.assertTrue(flat[200:240, 120:280].all())
        self.assertEqual((flat[:, 200].nonzero()[0].min(), flat[:, 200].nonzero()[0].max()), (190, 249), "15 mm further than on the clay")
        self.assertTrue((got[~flat] == (210, 160, 140)).all())

    def test_sheets_of_an_earlier_casting_are_not_built_from(self):
        runs, of = {"body": "b2", "hair": "h1", "skin": "s1", "hands": "x"}, lambda m, b: {"master": m, "body": b}
        made = {"body": {"master": "new"}, "hair": of("new", "b2"), "skin": of("new", "b2"), "hands": of("old", "b1")}
        self.assertEqual(from_studio.out_of_date(runs, made, "new"), [], "what it does not read may be old")
        self.assertEqual(from_studio.out_of_date(runs, made | {"hair": of("new", "b1")}, "new"), ["hair"], "drawn from the sheet before")
        self.assertEqual(from_studio.out_of_date(runs, made, "newer"), ["body", "hair", "skin"])

    def test_brows_lashes_and_irises_come_from_the_picture_she_was_cast_with(self):
        from PIL import Image

        head, out = self.top / "cast.png", self.top / "her.png"
        out.write_bytes(b"of an older casting")
        from_studio.cast(head, out)
        self.assertFalse(out.is_file(), "no picture of the casting: what an older one left must not stand in for it")
        Image.new("RGB", (1500, 2048), (200, 190, 180)).save(head)
        points = np.zeros((478, 3))
        points[10], points[152] = (375, 300, 0), (375, 700, 0)  # forehead and chin, in a picture 1024 high
        with mock.patch("thrum_pipeline.playground.sheets.checks.face", return_value=None):
            from_studio.cast(head, out)
        self.assertFalse(out.is_file(), "nobody in it")
        with mock.patch("thrum_pipeline.playground.sheets.checks.face", return_value={"points": points}):
            from_studio.cast(head, out)
        with Image.open(out) as im:
            self.assertEqual(im.size, (1500, 1520), "forehead to chin nearly twice, as far as the picture goes")

    def test_a_step_runs_again_only_when_what_it_reads_has_changed(self):
        f = self.top / "a.png"
        f.write_bytes(b"one")
        first = from_studio.stamp([self.top])
        self.assertEqual(first, from_studio.stamp([self.top]))
        (self.top / ".small").mkdir()
        (self.top / ".small/a.jpg").write_bytes(b"somebody looked at it")
        self.assertEqual(first, from_studio.stamp([self.top]))
        f.write_bytes(b"other")
        self.assertNotEqual(first, from_studio.stamp([self.top]))

    def test_a_file_that_a_later_step_works_on_is_not_made_again(self):
        ws, hair = self.top / "ws", self.top / "hair.bin"
        made = []

        def writes(name, text):
            def run(p):
                made.append(name)
                hair.write_text(text)
            return run

        steps = lambda p: [("locks", "", [hair], [hair], writes("locks", "laid"), 1), ("waves", "", [self.top / "portrait"], [hair], writes("waves", "waved"), 1)]
        hair.write_text("grown")
        (self.top / "portrait").write_text("her")
        person = mock.Mock(ws=ws, tag="v1", id="her-v1")
        with mock.patch.multiple(from_studio, steps=steps, accepted=lambda who: {}, Person=lambda *a: person, wanting=lambda p, upto: [], page_up=lambda: True), mock.patch("sys.argv", ["from_studio", "her"]), mock.patch("builtins.print"):
            from_studio.main()
            self.assertEqual(made, ["locks", "waves"])
            from_studio.main()
            self.assertEqual(made, ["locks", "waves"], "nothing has changed since")
            hair.write_text("grown anew")
            from_studio.main()
            self.assertEqual(made, ["locks", "waves", "locks"])
            with mock.patch("sys.argv", ["from_studio", "her", "--from", "locks", "--done", "waves"]):
                from_studio.main()
        self.assertEqual(made, ["locks", "waves", "locks", "locks"], "what was made by hand is kept, whatever is made again before it")

    def test_a_step_on_the_page_that_breaks_off_gets_a_second_go_and_no_more(self):
        made, tries = self.top / "made", self.top / "tries"
        code = f"import pathlib,sys;t=pathlib.Path({str(tries)!r});n=len(t.read_text()) if t.exists() else 0;t.write_text('x'*(n+1));pathlib.Path({str(made)!r}).write_text('half' if n<int(sys.argv[1]) else 'whole');n<int(sys.argv[1]) and 1/0"
        person = mock.Mock(ws=self.top, tag="v1", id="her-v1")
        for name, breaks, wants in (("waves", 1, "whole"), ("waves", 2, None), ("skin", 1, None)):
            for f in (made, tries, self.top / "v1/from_studio.json"):
                f.unlink(missing_ok=True)
            steps = lambda p: [(name, "", [], [made], ["python3", "-c", code, str(breaks)], 0.1), *([] if name == "waves" else [("waves", "", [], [], ["true"], 0.1)])]
            with (mock.patch.multiple(from_studio, steps=steps, accepted=lambda who: {}, Person=lambda *a: person, wanting=lambda p, upto: [], page_up=lambda: True, ON_THE_PAGE=("waves",)),
                  mock.patch("sys.argv", ["from_studio", "her"]), mock.patch.dict("os.environ", {"THRUM_TURNS": str(self.top / "turns.json")}), contextlib.redirect_stdout(io.StringIO())):
                if wants:
                    from_studio.main()
                    self.assertEqual(made.read_text(), wants)
                else:
                    with self.assertRaises(SystemExit):
                        from_studio.main()
            self.assertEqual(len(tries.read_text()), 1 if name == "skin" else 2)

    def test_every_step_that_needs_the_page_comes_last(self):
        for cast, without in ((False, {"onto", "again", "strands", "edge", "traced", "dyed"}), (True, {"loose", "lustre", "count"})):
            with self.subTest(cast=cast):
                if cast:
                    (self.top / "her_head.png").write_bytes(b"")
                names = [s[0] for s in from_studio.steps(self.person(body=self.top))]
                there = [n for n in from_studio.ON_THE_PAGE if n not in without]
                self.assertFalse(without & set(names), "with the picture she was cast with everything is read from that, without it nothing is")
                self.assertTrue(all(names.index(n) >= names.index(there[0]) for n in there))
                self.assertEqual(len(names), len(set(names)))
                self.assertEqual([n for n in names if n in from_studio.ON_EACH_OTHER], [n for n in from_studio.ON_EACH_OTHER if n not in without])

    def test_a_step_that_changes_what_an_earlier_one_read_says_so(self):
        (self.top / "her_head.png").write_bytes(b"")
        made = {s[0]: s for s in from_studio.steps(self.person(body=self.top))}
        body = next(f for f in made["actor"][3])
        self.assertIn(body, made["onto"][3], "or eyes and hair would be made from the start the next time")


class Age(unittest.TestCase):
    def test_the_words_of_the_casting_say_it(self) -> None:
        for words, years in (("a woman in her early 30s with a heart shaped face", 32), ("a man in his mid-40s", 45), ("a woman in her late 20s", 28), ("in his 50s", 55), ("a 34-year-old man", 34), ("she is 61 years old", 61),
                             ("a woman, aged 27", 27), ("a woman with red hair, photographed at 50mm", None), ("", None)):
            self.assertEqual(from_studio.age_of(words), years, words)

    def test_they_are_those_of_the_picture_the_sheet_was_made_from(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            about = {"generations": [{"id": "gen-old", "compiled_prompt": "aged 18"}, {"id": "gen-new", "compiled_prompt": "in her early 30s"}]}
            self.assertEqual(from_studio.cast_with(run, about), "")
            (run / "run.json").write_text(json.dumps({"made_from": {"master": "gen-new"}}))
            self.assertEqual(from_studio.cast_with(run, about), "in her early 30s")
            self.assertEqual(from_studio.cast_with(run, {}), "")


class Waves(unittest.TestCase):
    @staticmethod
    def strands(swing: float, half: float, px: float = 4.0) -> np.ndarray:
        """A picture of strands side by side that swing by so many degrees, half a wave so many millimetres long."""
        import cv2

        H, W, rng = 900, 700, np.random.default_rng(2)
        im = np.full((H, W), 120, np.uint8)
        y = np.arange(-10, H + 10, 2.0)
        far = np.tan(np.radians(swing)) * half * px / np.pi
        for x in np.arange(-60, W + 60, 2.5):
            p = np.stack([x + far * np.sin(np.pi * y / (half * px)), y], 1)
            cv2.polylines(im, [np.rint(p * 8).astype(np.int32)], False, int(rng.integers(60, 200)), 1, cv2.LINE_AA, 3)
        return np.dstack([im] * 3)

    def read(self, swing: float, half: float) -> tuple[float, float]:
        rgb = self.strands(swing, half)
        got = hair_waves.read(rgb, np.ones(rgb.shape[:2], bool), 4.0, 450.0)
        self.assertTrue(got)
        return tuple(np.mean([g[:2] for g in got.values()], 0))

    def test_reads_how_long_a_wave_is_and_how_far_it_swings(self):
        soft, curly, long = self.read(12, 18), self.read(30, 18), self.read(30, 30)
        self.assertGreater(curly[0], 1.6 * soft[0])
        self.assertAlmostEqual(curly[1], 18, delta=4)
        self.assertAlmostEqual(long[1], 30, delta=6)

    def test_straight_hair_has_no_waves(self):
        self.assertLess(self.read(0, 20)[0], 3)


class Curl(unittest.TestCase):
    def test_only_the_steps_that_are_named_are_changed(self):
        usual, mine = json.loads(hair_lay.usual({})), json.loads(hair_lay.usual({"curl": {"own": 0.5}, "loosen": {"some": 9}}))
        self.assertEqual([n for n, _ in usual], [n for n, _ in mine])
        for (name, a), (_, b) in zip(usual, mine):
            self.assertEqual({**a, **{"curl": {"own": 0.5}, "loosen": {"some": 9}}.get(name, {})}, b)

    def test_waves_begin_away_from_the_root_and_after_all_else_is_laid(self):
        steps = json.loads(hair_lay.usual({}))
        names = [n for n, _ in steps]
        self.assertGreater(dict(steps)["curl"]["soon"][0], 0)
        self.assertLess(max(names.index(n) for n in ("hang", "front", "layer", "finer")), names.index("curl"))

    def test_curls_that_turn_each_by_itself_leave_the_mass_and_waves_in_step_do_not(self):
        def own(order: float) -> dict:
            waves = {h: (18.0, 20.0) for h in hair_waves.HEIGHTS}
            with tempfile.TemporaryDirectory() as d, mock.patch.object(hair_waves, "ROOT", Path(d)), mock.patch.object(hair_waves, "measured", lambda *_: (waves, order)):
                (Path(d) / "web/public/lab/hair/somebody").mkdir(parents=True)
                (Path(d) / "web/public/lab/hair/somebody/hair.json").write_text(json.dumps({"scalp": {"middle": [0, 0, 0]}}))
                return hair_waves.table("somebody", Path(d))[1]

        self.assertEqual((own(0.8)["curl"]["own"], own(0.8)["loosen"]["some"]), (0, 0))
        self.assertEqual(own(0.76)["loosen"]["some"], 0)
        self.assertGreater(own(0.6)["curl"]["own"], 0.9)
        self.assertGreater(own(0.6)["loosen"]["some"], own(0.7)["loosen"]["some"])


class Shine(unittest.TestCase):
    """Four portraits of one patch of skin: its colour is wrong in all of them alike, its shine lies elsewhere in each."""

    def sums(self, times: float, fault: float) -> list[np.ndarray]:
        n, out = skin_shine.N, []
        at = np.mgrid[:n, :n][1] / n
        for k in range(4):
            x = np.repeat((0.06 * np.exp(-(((at - 0.2 - 0.2 * k) / 0.15) ** 2)))[..., None], 2, -1)
            y = times * x + np.array([fault, -0.5 * fault])
            out.append(np.concatenate([np.ones((n, n, 1)), x, y, x * x, x * y], -1).astype(np.float32))
        return out

    def test_tells_shine_from_a_fault_in_the_colour(self):
        for times in (0.5, 1.6):
            k, sure = skin_shine.by_place(self.sums(times, 0.08))
            middle = slice(skin_shine.N // 3, 2 * skin_shine.N // 3)
            self.assertAlmostEqual(float(np.median(k[middle, middle])), times, delta=0.1)
            self.assertAlmostEqual(skin_shine.one(sum(self.sums(times, 0.08)))[0], times, delta=0.02)

    def test_where_nothing_mirrors_it_keeps_what_it_has(self):
        dull = [s * [1, 0, 0, 1, 1, 0, 0, 0, 0] for s in self.sums(1.0, 0.1)]
        self.assertAlmostEqual(float(np.median(skin_shine.by_place(dull)[0])), 1.0, delta=0.01)

    def test_the_map_changes_only_in_its_one_colour(self):
        im = np.full((64, 64, 4), 128, np.uint8)
        got = skin_shine.onto_gloss(im, np.full((skin_shine.N, skin_shine.N), 1.5), 3)
        self.assertTrue((got[..., :3] == 128).all())
        self.assertAlmostEqual(float(got[..., 3].mean()) / 128, 1.5, delta=0.02)


class Lustre(unittest.TestCase):
    def test_the_numbers_of_the_page_are_named_and_kept_within_reach(self):
        got = hair_shine.said(np.array([0.1, 0.2, 0.3, 0.9, 0.5, 0.2, 0.3]))
        self.assertEqual(set(got["look"]), {"silver", "gloss", "tail", "white", "lets"})
        self.assertLessEqual(got["look"]["gloss"], 1.5)

    def test_roots_are_the_hair_just_above_the_forehead(self):
        px, on = 4.0, np.zeros((600, 500), bool)
        on[80:240] = True  # hair down to the hairline, then the forehead
        on[80:560, :60] = True  # and hair that hangs beside the face
        got = hair_shine.roots(on, px, 500.0, 250.0)
        rows, columns = np.flatnonzero(got.any(1)), np.flatnonzero(got.any(0))
        self.assertAlmostEqual((239 - rows[-1]) / px, 3, delta=0.6)
        self.assertAlmostEqual((239 - rows[0]) / px, 14, delta=0.6)
        self.assertGreater(columns[0], 60)


class Wall(unittest.TestCase):
    """Skin seen from the front says nothing about the light behind it; the wall in the picture does."""

    def found(self, wall: float | None) -> tuple[float, float]:
        D, rng = skin_light_page.patches()[0], np.random.default_rng(3)
        n = rng.normal(size=(500, 3))
        n[:, 2] = np.abs(n[:, 2]) + 0.4
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        far = np.clip(-2 * D[:, 2] - 0.6, 0, 1)
        room = np.where(D[:, 2] > 0, 0.6, 0.6 + 0.5 * far)
        soft = np.repeat(0.05 * skin_light_page.PATCH * np.maximum(D @ n.T, 0)[..., None], 3, -1)
        at = types.SimpleNamespace(seen=np.tensordot(room / skin_light_page.PATCH, soft, 1), of=np.zeros(500, int), weight=np.ones(500))
        if wall is not None:
            at.wall = far, wall
        r = skin_light_page.shares(at, soft, soft[:1] * 0, D)[0][: len(D)] * skin_light_page.PATCH
        return float(r[D[:, 2] < -0.8].mean()), float(r[D[:, 2] > 0.3].mean())

    def test_the_wall_is_as_bright_as_the_picture_shows_it_and_the_front_stays(self):
        behind, front = self.found(1.1)
        self.assertAlmostEqual(behind, 1.1, delta=0.05)
        self.assertAlmostEqual(front, 0.6, delta=0.06)
        self.assertLess(self.found(None)[0], 0.9)


class Lids(unittest.TestCase):
    """Two pictures of a lid full of lashes that stand in other places in each."""

    def eye(self, times: float, first: int) -> np.ndarray:
        im = np.full((400, 500, 3), (0.30, 0.17, 0.13), np.float32)
        im[100:200] *= times
        im[:200, first::12] *= 0.2
        im[:200, first + 1 :: 12] *= 0.2
        return settle_face.picture(im)

    def test_the_skin_between_the_lashes_is_what_is_compared(self):
        points = np.zeros((478, 2))
        for ids, x in zip(settle_face.LIDS.values(), (150, 350)):
            a = np.linspace(0, 2 * np.pi, len(ids), endpoint=False)
            points[list(ids)] = np.stack([x + 60 * np.cos(a), 210 + 25 * np.sin(a)], 1)
        ours = self.eye(0.7, 5)
        at = np.random.default_rng(1).random((400, 500, 2))
        at[:200, 5::12] = at[:200, 6::12] = np.nan
        got = settle_face.sockets({"ours": ours, "laid": self.eye(1.0, 0), "mm": 0.1, "at": at, "points": points, "eyes": [("right", 150.0, 210.0, 60.0), ("left", 350.0, 210.0, 60.0)]})
        self.assertAlmostEqual(float(np.median(got["log"][130:160, 120:180])), -np.log(0.7), delta=0.06)
        self.assertGreater(got["off"], 5)

    def test_under_the_lower_lashes_all_of_it_counts(self):
        points = np.zeros((478, 2))
        for ids, x, way in zip(settle_face.LIDS.values(), (150, 350), (1, -1)):  # the outer corner first
            a = np.linspace(np.pi, 3 * np.pi, len(ids), endpoint=False)
            points[list(ids)] = np.stack([x + way * 60 * np.cos(a), 210 + 25 * np.sin(a)], 1)
        w = settle_face.under_lashes((400, 500), points, 0.1)
        self.assertGreater(w[250, 150], 0.9)  # a millimetre and a half below the edge
        self.assertGreater(w[250, 350], 0.9)
        self.assertEqual(max(w[150:190, 90:210].max(), w[190:230, 130:170].max()), 0)  # neither what is above the eye nor the eye
        self.assertEqual(w[300:].max(), 0)
        self.assertGreater(w[215:240, 60:80].max(), 0.5)  # round the outer corner, but not the inner one
        self.assertLess(w[215:240, 215:240].max(), 0.05)
        im = np.full((400, 500, 3), (0.30, 0.17, 0.13), np.float32)
        dark = im.copy()
        dark[w > 0.5] *= 0.8
        at = np.random.default_rng(1).random((400, 500, 2))
        got = settle_face.sockets({"ours": settle_face.picture(im), "laid": settle_face.picture(dark), "mm": 0.1, "at": at, "points": points, "eyes": [("right", 150.0, 210.0, 60.0), ("left", 350.0, 210.0, 60.0)]})
        self.assertAlmostEqual(float(np.median(got["log"][w > 0.95])), np.log(0.8), delta=0.05)
        self.assertLess(got["under"][0], got["under"][1])


class Settling(unittest.TestCase):
    def test_thin_red_hair_on_skin_becomes_as_the_photograph_has_it(self):
        """From too pale and too thin: thickness and pigment together, in three rounds."""
        skin = np.array([0.55, 0.33, 0.26])
        look = lambda cover, sigma: 1 - cover + cover * settle_face.look_of("brow", sigma, skin)
        hers = look(0.62, np.array([0.9, 0.5]) @ settle_face.PIGMENTS)
        cover, sigma = 0.45, np.array([0.25, 0.6]) @ settle_face.PIGMENTS
        first = np.abs(np.log(look(cover, sigma) / hers)).max()
        for _ in range(3):
            thicker, sigma = settle_face.dye("brow", sigma, -np.log(np.stack([hers, look(cover, sigma)])), skin)
            cover = 1 - (1 - cover) ** thicker
        self.assertGreater(first, 0.1)
        self.assertLess(np.abs(np.log(look(cover, sigma) / hers)).max(), 0.03)


class Mirror(unittest.TestCase):
    """An eye in front of a camera, and a round lamp somewhere above it."""

    ABOUT = {"iris": 5.9, "ball": 11.6, "limbus": 10.0, "end": 0.61, "bulge": [0.99812, 0.67049, -1.47669, 9.77569, -18.95753, 10.92884]}
    SIDE = 640

    def shot(self) -> dict:
        cam = {"position": [0.0, 0.0, 1.0], "right": [1, 0, 0], "up": [0, 1, 0], "back": [0, 0, 1], "fov_y_deg": 4.0, "aspect": 1.0}
        high = np.tan(np.radians(2.0))
        at = lambda x: [0.5 + 0.5 * x / (1 - 0.0104) / high, 0.5]
        return {"camera": cam, "pupils": [at(-0.03), at(0.03)], "lamp": {}}

    def picture(self, around: float | None, up: float) -> np.ndarray:
        from scipy.interpolate import griddata

        shot, im = self.shot(), np.full((self.SIDE, self.SIDE, 3), 60.0)
        high = np.tan(np.radians(2.0))
        for x in (-0.03, 0.03):
            th, a = np.meshgrid(np.linspace(0.004, 0.62, 90), np.linspace(-np.pi, np.pi, 240, endpoint=False), indexing="ij")
            p, n = eye_mirror.cornea(self.ABOUT, np.array([0.0, 0.0, 1.0]), th, a)
            p = p * 1e-3 + [x, 0, 0]
            v = np.array(shot["camera"]["position"]) - p
            v /= np.linalg.norm(v, axis=-1, keepdims=True)
            r = 2 * (n * v).sum(-1, keepdims=True) * n - v
            light = np.full(th.shape, 60.0)
            if around is not None:
                d = np.array([np.sin(np.radians(around)) * np.cos(np.radians(up)), np.sin(np.radians(up)), np.cos(np.radians(around)) * np.cos(np.radians(up))])
                light = np.where(r @ d > np.cos(np.radians(9)), 215.0, light)
            u, w = ((0.5 + 0.5 * p[..., 0] / (1 - p[..., 2]) / high) * self.SIDE, (0.5 - 0.5 * p[..., 1] / (1 - p[..., 2]) / high) * self.SIDE)
            y, z = np.mgrid[: self.SIDE, : self.SIDE]
            got = griddata(np.stack([u.ravel(), w.ravel()], 1), light.ravel(), np.stack([z.ravel() + 0.5, y.ravel() + 0.5], 1), method="linear").reshape(self.SIDE, self.SIDE)
            im = np.where(np.isfinite(got)[..., None], got[..., None], im)
        return im.astype(np.uint8)

    def read(self, *lamp) -> dict | None:
        forms = {"eye": self.ABOUT, "eyes": [{"centre": [x, 0.0, 0.0], "size": 1.0, "side": s} for s, x in (("left", 0.03), ("right", -0.03))]}
        with mock.patch.object(eye_mirror, "between", lambda e, d: np.ones(d.shape[:-1], bool)):
            return eye_mirror.read(self.picture(*lamp), self.shot(), forms)

    def test_finds_the_lamp_where_it_stands(self):
        for around, up in ((0, 25), (-20, 32)):
            got = self.read(around, up)["seen"]
            self.assertAlmostEqual(got["round"], around, delta=2.5)
            self.assertAlmostEqual(got["up"], up, delta=2.5)
            self.assertEqual(got["eyes"], 2)
            self.assertGreater(got["white_walls"], 10)

    def test_without_a_lamp_there_is_none(self):
        self.assertIsNone(self.read(None, 0))

    def test_the_pieces_the_heads_were_drawn_from_are_no_pictures_of_their_own(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for n in ("head_front", "head_front_part", "head_front_left", "head_front_left_drawn", "head_below", "head_below_part", "body_front"):
                (Path(d) / f"{n}.png").touch()
            self.assertEqual([f.stem for f in from_studio.heads_of(Path(d))], ["head_below", "head_front", "head_front_left"])


if __name__ == "__main__":
    unittest.main()
