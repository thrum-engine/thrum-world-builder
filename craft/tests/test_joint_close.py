"""Relief, light and freckles of a head from its sharp portraits (thrum_pipeline/sculpt/joint/close), on made-up skin: no picture, no page, no network."""

import inspect
import os
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint import film
from thrum_pipeline.sculpt.joint.close import face, gauge, head, lids, portrait, solve, studio
from thrum_pipeline.sculpt.joint.pores import method as m
from thrum_pipeline.sculpt.joint.relief import STEP

MM = 0.05
SIDE = 640
RNG = np.random.default_rng(3)
CODE = Path(os.environ["CLOSE_CODE"]) if "CLOSE_CODE" in os.environ else None  # a folder with shader.js and skin.js that are not live yet
LAB = Path(studio.ROOT) / "web/lab"
SHADER, LOADER = (CODE / "shader.js", CODE / "skin.js") if CODE else (LAB / "skin/shader.js", LAB / "skin.js")


def skin(depth_mm: float = 0.02) -> np.ndarray:
    """Pores and lines: hollows of a third of a millimetre, and creases that cross them."""
    a = np.zeros((SIDE, SIDE), np.float32)
    y, x = RNG.integers(20, SIDE - 20, (2, 700))
    a[y, x] = -1
    pores = cv2.GaussianBlur(a, (0, 0), 0.10 / MM)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE] * MM
    lines = np.sin((xx + 0.35 * yy) * 2 * np.pi / 0.9).astype(np.float32)
    h = pores / float(np.abs(pores).max()) + 0.25 * lines
    return (h - h.mean()) * depth_mm


def answers(shine: float = 0.05) -> dict[str, np.ndarray]:
    s = (SIDE // STEP, SIDE // STEP)
    flat = lambda v: np.full(s, v, np.float32)
    return {"ax": flat(0.20), "ay": flat(0.12), "sx": flat(0.10), "sy": flat(0.05), "shine": flat(shine), "nz": flat(1.0), "scene": flat(0.4)}


def thrown(h: np.ndarray, a: dict) -> np.ndarray:
    gy, gx = np.gradient(h, MM)
    j = lambda c: float(a["a" + c][0, 0] + a["s" + c][0, 0])
    k = 100 * (float(a["shine"][0, 0]) * solve.DULL + (1 - float(a["shine"][0, 0])) * solve.CAVE)
    return (j("x") * gx - j("y") * gy + k * h).astype(np.float32)


def picture(light: np.ndarray, name: str = "front", side: int = SIDE, mm: float = MM, marks: np.ndarray | None = None) -> portrait.Portrait:
    one = np.ones((side, side), np.float32)
    box = tuple(np.int64(v) for v in (0, side, 0, side))  # as they come out of a file
    return portrait.Portrait(name, light, 0 * one, one, one, one, box, box[1::2], mm, np.zeros((478, 2)) if marks is None else marks, 0 * one[::4, ::4], 0 * one, 0 * one)


def quiet(*_) -> None: ...


class Close(unittest.TestCase):
    def test_what_is_dark_lies_deep_whichever_way_the_lamp_stands(self):
        """Dots stay dots: read as slopes towards a lamp from the side, they would become streaks."""
        dots, a = skin() * 5, answers()
        dots -= cv2.GaussianBlur(dots, (0, 0), 1.0 / MM)
        got = solve.solve(picture(dots), a | {"ay": 0 * a["ay"], "sy": 0 * a["sy"]}, quiet, threads=2)["height"]
        c = np.s_[60:-60, 60:-60]
        band = lambda v: cv2.GaussianBlur(v, (0, 0), 1.0) - cv2.GaussianBlur(v, (0, 0), 0.5 / MM)
        assert np.corrcoef(band(dots)[c].ravel(), band(got)[c].ravel())[0, 1] > 0.9
        steep = lambda v: np.divide(*(float(g[c].std()) for g in np.gradient(band(v))))
        self.assertAlmostEqual(1.0, steep(got) / steep(dots), delta=0.1)

    def test_no_square_centimetre_is_rougher_than_skin(self):
        a = answers()
        for times in (1, 6):
            got = solve.solve(picture(times * thrown(skin(0.03), a)), a, quiet, threads=2)
            r, known = m.per_cm2(got["height"], np.ones((SIDE, SIDE), np.float32), MM)
            assert 1000 * r[known].max() <= 1000 * m.RZ_MM * 1.02

    def test_what_the_relief_may_not_show_is_light(self):
        """Far more contrast than skin can throw: the second map takes over what is missing, dark in hollows and light on crests."""
        a = answers()
        seen = skin(0.03) * 8
        got = solve.solve(picture(seen), a, quiet, threads=2)
        light = solve.light_of(picture(seen), got, None)
        assert solve.DEEP[0] <= light.min() and light.max() <= solve.DEEP[1]
        k = 100 * (0.05 * solve.DULL + 0.95 * solve.CAVE)
        c = np.s_[60:-60, 60:-60]
        assert 0.6 < np.std((k * light)[c]) / np.std(seen[c]) < 0.95
        assert np.corrcoef((k * light)[c].ravel(), seen[c].ravel())[0, 1] > 0.95

    def test_down_hair_goes_and_creases_stay(self):
        t, one = np.zeros((SIDE, SIDE), np.float32), np.ones((SIDE, SIDE), np.float32)
        noise = 0.004 * RNG.standard_normal(t.shape).astype(np.float32)
        crease = np.zeros_like(t)
        for i in range(24):  # a crease has a dark line and a light one side by side
            cv2.line(crease, (40, 30 + 24 * i), (600, 60 + 24 * i), -0.2, 2)
            cv2.line(crease, (40, 33 + 24 * i), (600, 63 + 24 * i), 0.2, 2)
        hairs, hairy = portrait.without_hair(crease + noise, one, MM)
        self.assertLess(float(hairy.mean()), 0.02)
        self.assertLess(float(hairs.std()), 0.03 * float(crease.std()))
        hair = np.zeros_like(t)
        for _ in range(420):
            x, y = RNG.integers(0, SIDE - 50, 2)
            cv2.line(hair, (int(x), int(y)), (int(x) + 50, int(y) + int(RNG.integers(-10, 10))), 0.3, 1)
        hairs, hairy = portrait.without_hair(hair + noise, one, MM)
        self.assertGreater(float(hairy[20:-20, 20:-20].mean()), 0.5)
        self.assertLess(float((hair - hairs)[60:-60, 60:-60].std()), 0.75 * float(hair[60:-60, 60:-60].std()))

    def test_a_strand_beside_the_hair_is_no_line_of_the_skin(self):
        light = 0.01 * RNG.standard_normal((SIDE, SIDE)).astype(np.float32)
        hair = np.zeros((SIDE // STEP, SIDE // STEP), bool)
        hair[:, : 60 // STEP] = True
        cv2.line(light, (150, 80), (210, 330), -0.5, 3)  # 5 mm from the hair
        cv2.circle(light, (120, 500), 8, -0.6, -1)  # a freckle
        cv2.line(light, (600, 80), (600, 330), -0.5, 3)  # as long, 27 mm from it
        got = portrait.strands(light, hair, MM)
        self.assertGreater(got[205, 180], 0.9)
        self.assertLess(got[480:520, 100:140].max(), 0.05)
        self.assertLess(got[:, 560:].max(), 0.05)

    def test_lines_run_on_under_a_lash(self):
        yy, xx = np.mgrid[0:SIDE, 0:SIDE] * MM
        v = 0.1 * np.sin((yy + 0.3 * xx) * 2 * np.pi / 0.6).astype(np.float32)
        known = np.ones((SIDE, SIDE), np.float32)
        for x in range(80, 600, 90):
            cv2.line(known, (x, 60), (x + 30, 580), 0, 6)
        got = lids.carry_on(v * known, known, MM)
        gap = (known == 0) & (yy > 6) & (yy < 26)
        self.assertGreater(np.corrcoef(got[gap], v[gap])[0, 1], 0.8)
        self.assertAlmostEqual(1, float(got[gap].std() / v[gap].std()), delta=0.3)

    def test_where_no_skin_shows_nothing_is_made_up(self):
        yy, xx = np.mgrid[0:SIDE, 0:SIDE] * MM
        v = 0.1 * np.sin(yy * 2 * np.pi / 0.6).astype(np.float32)
        known = np.ones((SIDE, SIDE), np.float32)
        cv2.circle(known, (SIDE // 2, SIDE // 2), int(3 / MM), 0, -1)
        got = lids.carry_on(v * known, known, MM)
        middle = np.hypot(yy - SIDE / 2 * MM, xx - SIDE / 2 * MM) < 1.5
        self.assertLess(float(np.abs(got[middle]).max()), 0.005)
        self.assertEqual(0, float(np.abs(lids.carry_on(0 * v, 0 * known, MM)).max()))

    def test_eyes_and_mouth_are_written_once_more_and_finer(self):
        """A place of the strip shows the same skin as its place on the head, and skin.json says where."""
        n, wide = 1024, 1024
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        height = 0.01 * np.sin(xx / 9) * np.cos(yy / 13)
        one = np.array([(0.10, 0.12, 0.10 + 400 / 2.5 / n * 0.5, 0.12 + 1024 / 2.5 / n * 0.5, 0, 0, 400, 1024)])
        relief = {"fine_height": np.zeros((1024, wide), np.float32), "fine_light": np.zeros((1024, wide), np.float32), "fine_window": one}
        relief["fine_height"][:, :400] = head.finer(height, one[0], cv2.INTER_CUBIC)
        out, entry = head.strip(relief, (0.0, 0.0, 0.5), np.ones((n, n), np.float32))
        (x, y, w, h, x0, y0, times) = entry["face_relief_panes"]["of"][0]
        self.assertAlmostEqual(2.5, times, 3)
        a, b = 100, 200  # texels into the strip
        self.assertAlmostEqual(float(out[0][y0 + b, x0 + a]), float(cv2.remap(height, np.float32([[x + (a + 0.5) / times - 0.5]]), np.float32([[y + (b + 0.5) / times - 0.5]]), cv2.INTER_CUBIC)[0, 0]), 3)

    def test_neither_freckles_nor_noise_of_the_colours_count_as_relief(self):
        """A yardstick that takes the noise of a photograph for pores asks the page for pores nobody has."""
        rng = np.random.default_rng(5)
        mm, side, w = 0.1, 600, np.ones((600, 600), np.float32)
        waves = lambda s, k: (lambda v: v / v.std() * s)(cv2.GaussianBlur(rng.standard_normal((side, side)).astype(np.float32), (0, 0), k / mm))
        shade, brown, blood = waves(0.012, 0.12), waves(0.012, 0.15), waves(0.008, 0.2)
        noise = np.dstack([waves(0.008, 0.07) for _ in range(3)])
        light = shade[..., None] + brown[..., None] * np.float32([0.36, 0.64, 1.0]) + blood[..., None] * np.float32([0.1, 0.85, 0.55]) + noise
        told, found = face.by_size(np.dstack([shade] * 3), mm, w)[0], face.by_size(light, mm, w)[0]
        for b in range(3):
            self.assertAlmostEqual(1.0, float(np.sqrt(np.median(found[b]) / np.median(told[b]))), delta=0.15)
        self.assertLess(float(np.median(face.by_size(noise, mm, w)[0][0])), 0.1 * float(np.median(told[0])))

    def test_bands_add_up(self):
        v = RNG.standard_normal((SIDE, SIDE)).astype(np.float32)
        g = np.ones((3, SIDE // STEP, SIDE // STEP), np.float32)
        assert np.allclose(solve.in_bands(v, g, MM), v, atol=1e-4)

    def test_freckles_are_told_from_shade_by_their_colour(self):
        """A brown dot takes most from blue; a pore shades all colours alike."""
        lost, shade = np.zeros((SIDE, SIDE), np.float32), np.zeros((SIDE, SIDE), np.float32)
        for i, (y, x) in enumerate(RNG.integers(30, SIDE - 30, (120, 2))):
            cv2.circle(lost if i % 2 else shade, (int(x), int(y)), 6, 1.0, -1)
        lost, shade = (cv2.GaussianBlur(v, (0, 0), 1.2) for v in (lost, shade))
        fine = -(0.25 * lost[..., None] * portrait.TAKES + 0.2 * shade[..., None]) + 0.002 * RNG.standard_normal((SIDE, SIDE, 3)).astype(np.float32)
        brown = portrait.spots_by_colour(fine, np.ones((SIDE, SIDE), np.float32), MM)
        assert brown[lost > 0.9].mean() > 0.12
        assert brown[(shade > 0.9) & (lost < 0.01)].mean() < 0.25 * brown[lost > 0.9].mean()

    def test_a_place_is_seen_when_it_faces_the_camera_and_nothing_stands_before_it(self):
        n, half = 256, 128
        v, u = np.mgrid[0:n, 0:n].astype(np.float32) / n
        wall = np.dstack([(u - 0.5) * 0.4, (0.5 - v) * 0.4, 0.02 * np.cos(6 * u) * np.cos(5 * v)])  # 40 cm wide, slightly curved, 1.5 m away
        plate = np.dstack([(u - 0.5) * 0.1, (0.5 - v) * 0.1, 0.03 + 0 * u])  # 10 cm wide, 3 cm before it
        side = np.dstack([0.15 + 0 * u, (0.5 - v) * 0.1, 0.1 + (u - 0.5) * 0.1])  # stands on edge
        place = np.full((2 * half, 3 * half, 3), np.nan, np.float32)
        for i, part in enumerate((wall, plate, side)):
            place[8 : 8 + 100, i * half + 8 : i * half + 108] = cv2.resize(part, (100, 100))
        f = 3000 / (1.5 - place[..., 2])
        at = np.nan_to_num(np.dstack([500 + f * place[..., 0], 500 - f * place[..., 1]]))
        clean = np.isfinite(place[..., 0]).astype(np.float32)
        clean[:, half:] = 0  # colour could not be read from the plate and the side
        clean[40:60, 20:30] = 0  # nor in a highlight on the wall
        got = head.in_sight(at, (1000, 1000), clean, place)
        self.assertGreater(got[45:55, 22:28].min(), 0.9)  # the highlight counts
        self.assertGreater(got[20:96, half + 20 : half + 96].min(), 0.9)  # the plate too
        self.assertEqual(0, got[54:62, 54:62].max())  # the wall behind it does not
        self.assertLess(got[20:96, 2 * half + 20 : 2 * half + 96].max(), 0.15)  # nor what stands on edge
        self.assertEqual(0, got[:, :6].max())

    def test_every_place_of_the_head_has_one_owner(self):
        n = 1024
        mm = 0.4125
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
        at = np.dstack([xx, yy])
        byte = lambda v: np.clip(v * 255, 0, 255).astype(np.uint8)
        seen = {"face": face.smooth(1.6 - 4 * np.abs(xx - 0.5)), "face_front_west": face.smooth(2.0 - 4 * xx), "face_front_east": face.smooth(4 * xx - 2.0)}
        places = {f"{k}_at": np.round(at * 65535).astype(np.uint16) for k in seen} | {f"{k}_seen": byte(v) for k, v in seen.items()} | {"mm": mm}
        one, t = np.ones((n, n), np.float32), np.zeros((n, n), np.float32)
        marks = np.full((478, 2), n / 2.0) + RNG.normal(0, 60, (478, 2))
        for i, ids in enumerate((*face.LIDS, face.LIPS)):  # three discs, 40 mm apart
            turn = np.arange(len(ids)) * 2 * np.pi / len(ids)
            marks[list(ids)] = np.c_[np.cos(turn), np.sin(turn)] * 30 + [n / 2 + 100 * (i - 1), n / 2 + 80 * (i == 2)]
        portraits = {k: picture(t, k, n, np.float64(mm), marks) for k in portrait.VIEWS}
        light = {k: one * v / 10 for k, v in (("front", 0.01), ("west", 0.02), ("east", 0.03))}
        solved = {k: {"height": one * v, "rough": np.full((n // STEP, n // STEP), 0.8, np.float32)} for k, v in (("front", 0.01), ("west", 0.02), ("east", 0.03))}
        usual = {"window": np.float32([0, 0, 0.5]), "place": np.dstack([xx, yy, 0 * xx])}
        r = head.join(portraits, solved, light, {}, places, {k: byte(0 * xx) for k in portraits}, usual, None, quiet)
        assert r["trust"].max() <= 1.001 and r["height"].dtype == np.float32
        middle, west, east = (r["owner"][n // 2, int(v * n)] for v in (0.5, 0.08, 0.92))
        assert (middle, west, east) == (1, 2, 3)
        assert abs(float(np.median(r["light"][400:600, int(0.08 * n)])) - 0.002) < 2e-4
        everywhere = head.join(portraits, solved, light, {}, places | {"face_seen": byte(1.0 * (yy < 0.6)), "face_front_west_seen": byte(0 * yy), "face_front_east_seen": byte(0 * yy)}, {k: byte(0 * xx) for k in portraits}, usual, None, quiet)
        self.assertGreater(float(everywhere["trust"][400, 500]), 0.9)
        assert everywhere["trust"][880, 500] == 0 and everywhere["height"][880, 500] == 0  # no picture shows it, and nothing is made up

    def test_one_portrait_can_be_asked_what_another_shows(self):
        """Two pictures of one flat patch, the second shifted: what the first says of a place lands on the same place of the second."""
        n, side = 256, 512
        one = np.ones((side, side), np.float32)
        at = np.dstack(np.meshgrid(*[np.linspace(0.25, 0.75, n)] * 2)).astype(np.float32)
        places = {"mm": np.float32(0.2), "face_at": (at * 65535).astype(np.uint16), "face_front_west_at": ((at + 0.125) * 65535).astype(np.uint16)}
        places |= {f"{k}_seen": np.full((n, n), 255, np.uint8) for k in ("face", "face_front_west")}
        a, b = picture(one, side=side, mm=0.1), picture(one, "west", side=side, mm=0.1)
        value = np.tile(np.linspace(1, 2, side // STEP, dtype=np.float32), (side // STEP, 1))
        got = head.across([value], a, b, places)[0]
        self.assertAlmostEqual(float(value[60, 64]), float(got[60 + side // STEP // 8, 64 + side // STEP // 8]), delta=0.02)
        self.assertTrue(np.isinf(got[2, 2]))

    def test_freckles_are_not_mixed_in_twice(self):
        n = 512
        full = np.clip(cv2.GaussianBlur(RNG.random((n, n)).astype(np.float32), (0, 0), 1.5) * 4 - 1.7, 0, 1)
        relief = {"mm": np.float32(0.1), "trust": np.ones((n, n), np.float32), "spots": 1.2 * np.roll(full, 1, 0), "spots_more": np.full((n, n), 1.3, np.float32)}
        once = head.freckles(full, relief, 1.2)
        again = head.freckles(once, relief, 1.2, had=relief["spots_more"])
        self.assertLess(float(np.abs(again - once)[40:-40, 40:-40].mean()), 0.03 * float(once.std()))
        self.assertGreater(float(np.abs(head.freckles(once, relief, 1.2) - once)[40:-40, 40:-40].mean()), 0.1 * float(once.std()))

    def test_broad_patches_of_the_freckle_map_stay(self):
        n = 512
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
        full = 0.3 + 0.1 * np.sin(xx * 0.1 * 2 * np.pi / 12.0)
        relief = {"mm": 0.1, "trust": np.ones((n, n)), "spots": np.zeros((n, n)), "spots_more": np.ones((n, n))}
        got = head.freckles(full, relief, 0.93)
        c = np.s_[60:-60, 60:-60]
        assert np.abs(got - full)[c].max() < 0.02

    def test_the_pages_shader_still_takes_the_dials(self):
        text, start = studio.with_dials(SHADER.read_text())
        self.assertEqual(set(studio.DIALS), set(start))
        for i in range(len(studio.DIALS)):
            self.assertIn(f"skinTry[{i}]", text)
        self.assertIn("skinTry", studio.with_numbers(LOADER.read_text(), start))

    def test_the_page_is_handed_the_shader_and_not_the_request(self):
        handler, got = studio.served("the shader"), {}
        self.assertEqual(1, len(inspect.signature(handler).parameters))
        handler(mock.Mock(fulfill=lambda **a: got.update(a), fetch=lambda: mock.Mock(text=lambda: "")))
        self.assertEqual("the shader", got["body"])
        page = """import * as T from "/deps/three.js?v=1"\nimport {a} from "/lab/eyes/form.js?t=2" """  # what the page's server makes of the same lines
        studio.served("import * as T from 'three'\nimport {a} from './form.js'")(mock.Mock(fulfill=lambda **a: got.update(a), fetch=lambda: mock.Mock(text=lambda: page)))
        self.assertEqual("""import * as T from "/deps/three.js?v=1"\nimport {a} from "/lab/eyes/form.js?t=2\"""", got["body"])

    def test_page_and_solver_count_with_the_same_numbers(self):
        """What the solver takes for the page's own rules stands in the shader."""
        text = SHADER.read_text()
        n = lambda v: f"{v:g}".lstrip("0") if v < 1 else f"{v:g}."
        assert f"exp({n(solve.CAVE)}*skinByLight*tall)" in text and f"exp(mix(.12,{n(solve.DULL)},skinByLight)*min(tall,3.))" in text

    def test_a_picture_is_developed_with_the_pages_own_film(self):
        light = np.linspace(0.02, 1.2, 60)[:, None, None] * np.ones((1, 8, 3))
        shown = np.clip(film.shown(light), 0, 1)
        rgb = np.where(shown <= 0.0031308, 12.92 * shown, 1.055 * shown ** (1 / 2.4) - 0.055) * 255
        assert np.abs(np.exp(face.light(np.rint(rgb).astype(np.uint8))) / light - 1)[:50].max() < 0.06

    def test_a_portrait_is_compared_as_large_as_the_page_draws_the_head(self):
        marks = RNG.random((478, 2)) * 1800 + 100
        p = portrait.Portrait("west", *[None] * 5, (0, 2000, 0, 2000), (2000, 2000), 0.05, marks, *[None] * 3)
        for smaller in (0.5, 0.22):
            photo, mm = gauge.small_copy(np.zeros((2000, 2000, 3), np.float32), p, marks * smaller + 40)
            self.assertAlmostEqual(0.05 / smaller, mm, 6)
            self.assertAlmostEqual(2000 * smaller, photo.shape[0], delta=1)
        fine = np.dstack([128 + 40 * np.sin(np.mgrid[0:2000, 0:2000][1] * 2 * np.pi / 16).astype(np.float32)] * 3)  # waves of 8 pixels when half as large
        photo, _ = gauge.small_copy(fine, p, marks * 0.5 + 40)
        self.assertGreater(photo[100:-100, 100:-100].std(), 0.97 * fine.std())

    def test_relief_that_shades_too_much_becomes_shallower_and_no_other(self):
        one = np.ones((8, 8), np.float32)
        theirs = [1.0 * one, 1.0 * one, 1.0 * one]
        slopes = [0.9 * one, 0.3 * one, 0.3 * one]
        slopes[1][:4], slopes[2][:4] = 1.2, 1.2
        depth = gauge.shallower(slopes, theirs, one, 1.0)
        self.assertTrue((depth[4:] == 1).all())
        left = sum(slopes[b][0, 0] * depth[0, 0] ** 2 for b in (1, 2))
        self.assertAlmostEqual(gauge.GOALS[1] ** 2 + gauge.GOALS[2] ** 2, float(left), 4)
        fine = gauge.shallower([2.25 * one, 0.3 * one, 0.3 * one], theirs, one, 1.0)
        self.assertAlmostEqual(gauge.GOALS[0] / 1.5, float(fine[0, 0]), 4)  # the finest waves count by themselves

    def test_a_run_can_be_gone_on_with(self):
        import tempfile

        was = {n: gauge.Lacks(RNG.random((3, 8, 9)).astype(np.float32), RNG.random((8, 9)).astype(np.float32), RNG.random((8, 9)).astype(np.float32)) for n in ("front", "west")}
        with tempfile.TemporaryDirectory() as d:
            for shine in (None, RNG.random((5, 5)).astype(np.float32)):
                gauge.keep(was, shine, Path(d) / "lacks.npz")
                got, light = gauge.kept(Path(d) / "lacks.npz")
                self.assertEqual(set(was), set(got))
                self.assertLess(np.abs(got["west"].light - was["west"].light).max(), 1e-3)
                self.assertEqual(shine is None, light is None)

    def test_goals_never_ask_for_more_than_the_portrait_has(self):
        assert max(gauge.GOALS) <= 1 and gauge.CEILING <= 1.05


if __name__ == "__main__":
    unittest.main()
