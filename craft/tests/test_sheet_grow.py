"""Sheet 6: the accepted views drawn once more, larger, from the character's own words. Needs no model and no card."""

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from thrum_pipeline.playground.sheets import SHEETS, grow, orders


def person(w: int, h: int, freckles: int = 0, colour=(216, 178, 160), shift: int = 0) -> np.ndarray:
    im = np.full((h, w, 3), 255, np.uint8)
    cv2.ellipse(im, (w // 2 + shift, h // 2), (w // 3, int(h * 0.42)), 0, 0, 360, colour, -1, cv2.LINE_AA)
    for k, (x, y, r) in enumerate(((0.42, 0.4, 0.05), (0.58, 0.4, 0.05), (0.5, 0.55, 0.04), (0.5, 0.68, 0.07), (0.45, 0.8, 0.05))):  # features
        cv2.circle(im, (int(w * x) + shift, int(h * y)), int(w * r), (150 + 8 * k, 100, 90), -1, cv2.LINE_AA)
    rng = np.random.default_rng(1)
    for x, y in rng.uniform(0.35, 0.65, (freckles, 2)):
        cv2.circle(im, (int(w * x) + shift, int(h * y)), max(1, w // 300), (190, 140, 120), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(im, (0, 0), w / 400)


class Grow(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        at = Path(self.tmp.name)
        w, h, fields = 512, 640, []
        ids = SHEETS["skin"].fields
        sheet = np.full((h, w * len(ids), 3), 255, np.uint8)
        for i, id_ in enumerate(ids):
            sheet[:, w * i : w * (i + 1)] = person(w, h)
            fields.append({"id": id_, "label": id_.replace("_", " "), "group": id_.split("_")[0], "x": w * i, "y": 0, "w": w, "h": h, "mm_per_px": 0.5, "yaw": 90 if "left" in id_ else 0, "pitch": 0, "roll": 0.0,
                           "cx": w * i + 256.0, "cy": 320.0, "at": [0, 1.5, 0], "only": []})
        Image.fromarray(sheet).save(at / "body.png")
        (at / "order_body.json").write_text(json.dumps({"fields": fields, "prompt": ""}))
        self.inputs = {"body": {"body": {"picture": str(at / "body.png"), "order": str(at / "order_body.json")}}, "said": "a woman of 30 with long, curly red hair, copper red eyebrows and freckles", "frame": "female"}
        self.at = at

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_every_view_is_one_picture_and_keeps_its_shape(self) -> None:
        got = orders("skin", "final", 5, self.inputs, self.at / "run")
        self.assertEqual([o.name for o in got], SHEETS["skin"].fields)
        for o in got:
            self.assertEqual((o.width % 64, o.height % 64), (0, 0))
            self.assertLess(abs(o.width / o.height / (512 / 640) - 1), 0.03)
            f = o.fields[0]
            self.assertEqual((f["x"], f["y"], f["w"], f["h"]), (0, 0, o.width, o.height))
            self.assertAlmostEqual(f["mm_per_px"], 0.5 * 512 / o.width, delta=0.01)
        self.assertEqual([o.name for o in orders("skin", "draft", 5, self.inputs, self.at / "draft")], ["head_front"])

    def test_the_words_are_her_own_without_the_hair(self) -> None:
        head, body = grow.words(self.inputs["said"], "head"), grow.words(self.inputs["said"], "body")
        self.assertNotIn("curly", head)
        self.assertIn("eyebrows", head)
        self.assertIn("zero clothing", body)
        self.assertNotIn("clothing", head)
        self.assertEqual(grow.without_hair("tall. Thick, loose, gently curling red hair, Green eyes with long lashes"), "tall. Green eyes with long lashes")
        self.assertEqual(grow.without_hair("a man with a short beard, brown eyes"), "a man, brown eyes")

    def test_it_is_drawn_on_from_the_middle_without_a_reference(self) -> None:
        o = dataclasses.asdict(orders("skin", "draft", 5, self.inputs, self.at / "g")[0])
        g = grow.graph(o, "part.png")
        self.assertEqual(g["46"]["inputs"]["sigmas"], "0.7500, 0.5336, 0.2326, 0.0000")
        self.assertEqual(g["25"]["inputs"]["latent_image"], ["44", 0])
        self.assertEqual((g["43"]["inputs"]["width"], g["43"]["inputs"]["height"]), (o["width"], o["height"]))
        self.assertEqual(sum(n["class_type"] == "LoadImage" for n in g.values()), 1)

    def test_what_passes_and_what_does_not(self) -> None:
        o = next(x for x in orders("skin", "final", 5, self.inputs, self.at / "c") if x.name == "head_left")
        o.width, o.height = 1024, 1280
        o.fields = [{**o.fields[0], "w": 1024, "h": 1280, "mm_per_px": 0.25}]

        def failed(im: np.ndarray) -> list[str]:
            Image.fromarray(im).save(self.at / "new.png")
            r = grow.check(o, self.at / "new.png")
            self.assertEqual(r.ok, all(c["ok"] for c in r.checks))
            return [c["id"] for c in r.checks if not c["ok"]]

        self.assertEqual(failed(person(1024, 1280, freckles=200)), [])  # new freckles are what it is for
        self.assertIn("place", failed(person(1024, 1280, shift=60)))
        self.assertIn("colour", failed(person(1024, 1280, colour=(170, 130, 110))))
        self.assertIn("moved", failed(person(1024, 1280)[:, ::-1][::-1]))


if __name__ == "__main__":
    unittest.main()
