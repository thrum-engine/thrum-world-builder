"""The checks of a character sheet: a good sheet passes, and every kind of bad one is caught by the check that is meant for it.

The good sheet is the clay itself, painted in skin colour, with the grain of a photograph: right place, right side, dressed, evenly lit. Each bad one is made out of it by
one change. Nothing is drawn by a model and nothing is fetched; without the reading models on this machine the tests are skipped.
"""
from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from thrum_pipeline.playground.sheets import SHEETS, orders
from thrum_pipeline.playground.sheets import checks as K, clay as C, sheets as S
from thrum_pipeline.playground.sheets.parts import IS

CRAFT = Path(__file__).resolve().parents[1]
MODELS = [CRAFT / ".cache/face_landmarker.task", CRAFT / ".cache/body83/face_recognition_sface_2021dec.onnx", CRAFT / ".cache/body83/hand_landmarker.task"]
SOME = ("body_front", "body_back", "body_left", "head_front", "head_back", "head_left")
SKIN = np.array([0.86, 0.69, 0.60])


def ready() -> bool:
    try:
        K.reader()
    except Exception:
        return False
    return all(m.is_file() for m in MODELS)


class Sheets(unittest.TestCase):
    def test_plain_json(self) -> None:
        for s in SHEETS.values():
            json.dumps(dataclasses.asdict(s))
            for w, h in s.sizes.values():
                self.assertEqual((w % 64, h % 64), (0, 0), f"{s.id}: the picture model draws multiples of 64")
            self.assertTrue(set(s.needs) <= set(SHEETS))

    def test_words_follow_the_frame(self) -> None:
        text = f"<Subject 1> wears {S.WEAR}. She is seen from her left; in all of them she looks into the lens."
        self.assertEqual(S.spoken(text, "female"), text)
        he, they = S.spoken(text.replace("She", "Now she"), "male"), S.spoken(text.replace("She", "Now she"), None)
        self.assertIn("Now he is seen from his left; in all of them he looks", he)
        self.assertNotIn("bra", he)
        self.assertIn("Now they are seen from their left; in all of them they look", they)
        self.assertIn(S.WEAR, they)
        for s in SHEETS.values():
            self.assertNotRegex(s.what_for, r"\b([Hh]er|[Ss]he|[Hh]is|[Hh]e)\b")


PICTURES = CRAFT / "workspace/studies/pictures/ciara"
FEELINGS = [i.removeprefix("feel_") for i in SHEETS["expressions"].fields]


@unittest.skipUnless(ready(), "the models that read a picture are not on this machine")
class Bodies(unittest.TestCase):
    def test_paint_follows_the_frame(self) -> None:
        # Default clay for Sheet 1 (bare sculpt source) has no clothing painted on
        for f in ("female", "male", None):
            bare_c = C.clay(None, f)
            self.assertFalse((bare_c.cloth > 0).any(), f"bare clay ({f}) must have no painted underwear")
        # Clothed clay remains available when explicitly requested
        got = {f: C.clay(None, f, clothed=True) for f in ("female", "male", None)}
        chest = got["female"].v[:, 1] > got["female"].joint["spine_1"][1]
        for f, c in got.items():
            self.assertTrue((c.cloth[~chest] > 0).any(), "everybody wears briefs when clothed=True")
            self.assertEqual(bool((c.cloth[chest] > 0).any()), f != "male")

    @unittest.skipUnless(all((PICTURES / f"ciara_{i}.png").is_file() for i in FEELINGS), "the photographs are not on this machine")
    def test_movements(self) -> None:
        """Twelve single photographs: each does what its name says, and the calm face does none of the others."""
        got = {i: K.moved(np.asarray(Image.open(PICTURES / f"ciara_{i}.png").convert("RGB").resize((768, 768), Image.LANCZOS))) for i in FEELINGS}
        for i in FEELINGS:
            with self.subTest(i):
                self.assertGreaterEqual(K.as_asked(got[i], K.asked_of(f"feel_{i}"))[1], 1)
                if i != "neutral":
                    self.assertLess(K.as_asked(got["neutral"], K.asked_of(f"feel_{i}"))[1], 1)


@unittest.skipUnless(ready(), "the models that read a picture are not on this machine")
class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        c = C.clay()
        fields = [f for f in S.body_fields(c) if f.id in SOME]
        said = S.layout(c, fields, S.BASE, 3072, skin=SKIN)
        grain = np.random.default_rng(0).normal(0, 2.2, (3072, S.BASE, 1))
        rgb = said["rgb"].astype(float) + np.where((said["parts"] > 0)[..., None], grain, 0)
        cls.good = rgb.clip(0, 255).astype(np.uint8)
        cls.said = said
        cls.order = {"sheet": "body", "name": "body", "width": S.BASE, "height": 3072, "seed": 1, "prompt": "", "references": [], "fields": [f.times(1) for f in fields],
                     "settings": {"clay": {**S.keep(said, cls.folder, "body"), "figure": None}}}
        cls.at = {f["id"]: (slice(f["y"], f["y"] + f["h"]), slice(f["x"], f["x"] + f["w"])) for f in cls.order["fields"]}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_a_draft_may_miss_by_more(self) -> None:
        for said in ({}, {"limits": {"place": .80}}, {"limits": {"place": .50, "lamp": 20.0}}):
            full, draft = K.limits_of(said, False), K.limits_of(said, True)
            self.assertLessEqual(draft["place"], full["place"])
            self.assertGreaterEqual(draft["lamp"], full["lamp"])
            self.assertEqual({k for k in full if full[k] != draft[k]} - set(K.DRAFT), set())
        self.assertEqual(K.limits_of({}, False), K.LIMITS)

    def failed(self, rgb: np.ndarray) -> set[tuple[str, str | None]]:
        p = self.folder / "picture.png"
        Image.fromarray(rgb).save(p, compress_level=1)
        r = K.check(self.order, p, {})
        json.dumps(r.json())
        self.assertEqual(r.ok, all(c["ok"] for c in r.checks))
        return {(c["id"], c["field"]) for c in r.checks if not c["ok"]}

    def changed(self, *ids: str) -> tuple[np.ndarray, list[np.ndarray]]:
        rgb = self.good.copy()
        return rgb, [rgb[self.at[i]] for i in ids]

    def test_good(self) -> None:
        self.assertEqual(self.failed(self.good), set())

    def test_a_narrower_face_is_told_and_a_nod_is_not(self) -> None:
        first = np.random.default_rng(3).uniform(-1, 1, (478, 2)) * [70, 90] + [500, 600]
        first[[468, 473]] = [[468.5, 580], [531.5, 580]]
        spread = np.ones(478)
        spread[np.ravel(K.ACROSS)] = 0.955
        narrow = np.stack([500 + (first[:, 0] - 500) * spread, first[:, 1]], 1)
        level = first.copy()
        for a, b in K.ACROSS:  # both ends of a width at one height, as in a face from the front
            level[b, 1] = level[a, 1]
            narrow[[a, b], 1] = level[a, 1]
        self.assertAlmostEqual(K.broader(level, level), 0, 6)
        self.assertAlmostEqual(K.broader(narrow, level), 100 * np.log(0.955), 1)
        self.assertGreater(abs(K.broader(narrow, level)), K.LIMITS["shape"])
        nod = 600 + (level[:, 1:] - 600) * 0.93
        self.assertAlmostEqual(K.broader(np.hstack([level[:, :1], nod]) * 1.7, level), 0, 6)

    def test_front_in_place_of_the_back(self) -> None:
        rgb, (back,) = self.changed("body_back")
        front = self.good[self.at["body_front"]]
        w = min(front.shape[1], back.shape[1])
        back[:] = 255
        back[:, (back.shape[1] - w) // 2:][:, :w] = front[:, (front.shape[1] - w) // 2:][:, :w]
        self.assertIn(("direction", "body_back"), self.failed(rgb))

    def test_face_at_the_back_of_the_head(self) -> None:
        rgb, (back,) = self.changed("head_back")
        back[:] = self.good[self.at["head_front"]][:, :back.shape[1]]
        self.assertIn(("mouth", "head_back"), self.failed(rgb))

    def test_mirrored(self) -> None:
        rgb, (side, head) = self.changed("body_left", "head_left")
        side[:] = side[:, ::-1].copy()
        head[:] = head[:, ::-1].copy()
        bad = self.failed(rgb)
        self.assertIn(("mouth", "head_left"), bad)
        self.assertTrue({("direction", "body_left"), ("place", "body_left")} & bad)

    def test_lamp_from_one_side(self) -> None:
        rgb, (body, head) = self.changed("body_front", "head_front")
        for v in (body, head):
            v[:] = np.where(v.min(2, keepdims=True) < 250, v * np.linspace(1, .55, v.shape[1])[None, :, None], v).astype(np.uint8)
        bad = self.failed(rgb)
        self.assertIn(("lamp", "body_front"), bad)
        self.assertIn(("lamp", "head_front"), bad)

    def test_clothing_detected_on_bare_sheet(self) -> None:
        rgb, (body,) = self.changed("body_front")
        parts = self.said["parts"][self.at["body_front"]]
        torso = parts == IS["torso"]
        skin = body[torso].copy()
        body[torso] = (skin * 0.45).clip(0, 255).astype(np.uint8)  # skin in the shade is darker and still skin
        self.assertNotIn(("bare", "body_front"), self.failed(rgb))
        body[torso] = (skin.mean(-1, keepdims=True) * 0.6).astype(np.uint8)  # grey cloth
        self.assertIn(("bare", "body_front"), self.failed(rgb))

    def test_hair_left(self) -> None:
        rgb, (head,) = self.changed("head_front")
        parts = self.said["parts"][self.at["head_front"]]
        y, x = np.nonzero(parts == IS["face_neck"])
        middle, high = x[y < y.min() + 120].mean(), y.min()
        yy, xx = np.mgrid[:parts.shape[0], :parts.shape[1]]
        cap = (parts == IS["face_neck"]) & (yy < high + 105 + ((xx - middle) / 9.5) ** 2 / 2.2)  # over the forehead and down to the ears
        strands = cv2.GaussianBlur(np.random.default_rng(1).normal(0, 1, parts.shape), (0, 0), sigmaX=1.0, sigmaY=9.0)
        head[:] = np.where(cap[..., None], (np.array([92, 50, 26]) * (1 + 1.6 * strands[..., None])).clip(0, 255), head).astype(np.uint8)
        self.assertIn(("bald", "head_front"), self.failed(rgb))

    def test_out_of_place(self) -> None:
        rgb, (body,) = self.changed("body_front")
        moved = np.full_like(body, 255)
        moved[:, 45:] = body[:, :-45]
        body[:] = moved
        self.assertIn(("place", "body_front"), self.failed(rgb))

    def test_empty_field(self) -> None:
        rgb, (body,) = self.changed("body_left")
        body[:] = 255
        self.assertIn(("place", "body_left"), self.failed(rgb))

    def test_tinted(self) -> None:
        rgb, (head,) = self.changed("head_left")
        head[:] = np.where(head.min(2, keepdims=True) < 250, head * [1.0, .86, .80], head).astype(np.uint8)
        self.assertIn(("skin", "head_left"), self.failed(rgb))

    def test_soft(self) -> None:
        rgb = cv2.resize(cv2.resize(self.good, None, fx=.3, fy=.3, interpolation=cv2.INTER_AREA), (S.BASE, 3072), interpolation=cv2.INTER_CUBIC)
        self.assertIn(("sharp", "head_front"), self.failed(rgb))

    def test_what_shows_that_a_sheet_is_sharp(self) -> None:
        view = lambda yaw, pitch=0, group="head": {"group": group, "yaw": yaw, "pitch": pitch}
        self.assertTrue(all(K.skin_shows_it("body", view(y, p)) for y, p in ((0, 0), (180, 0), (0, 45))))
        self.assertEqual([K.skin_shows_it("hair", view(y)) for y in (0, 45, -90, 135, 180)], [True, True, True, False, False])
        self.assertFalse(K.skin_shows_it("hair", view(0, 45)), "from above it is the hair that counts")
        self.assertFalse(K.skin_shows_it("hands_feet", view(0, 0, "hand")))

    def test_lattice(self) -> None:
        lines = 1 - .03 * (np.arange(S.BASE) % 16 < 2)[None, :, None]
        self.assertTrue(any(i == "lines" for i, _ in self.failed((self.good * lines).astype(np.uint8))))

    def test_blown_out(self) -> None:
        rgb, (head,) = self.changed("head_front")
        h, w = head.shape[:2]
        cv2.circle(head, (w // 2, h // 3), 22, (255, 255, 255), -1)
        self.assertIn(("blown", "head_front"), self.failed(rgb))

    def test_grey_background(self) -> None:
        rgb = self.good.copy()
        rgb[self.said["parts"] == 0] = 225
        self.assertIn(("ground", None), self.failed(rgb))


if __name__ == "__main__":
    unittest.main()
