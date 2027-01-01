"""Every sheet is read in the colours of the casting picture."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from thrum_pipeline.sculpt.joint import sheet_colour as S


def head(tint=(1.0, 1.0, 1.0), lamp=0.0, spots=0) -> np.ndarray:
    """A made-up head: skin that goes from light to dark across it, before a white wall. lamp: how much darker it gets to the right."""
    y, x = np.mgrid[:512, :512] / 512
    skin = np.array([0.55, 0.33, 0.24]) * (1 - lamp * x[..., None]) * (0.8 + 0.3 * y[..., None])
    a = np.where((np.hypot(x - 0.5, y - 0.5) < 0.42)[..., None], skin * np.array(tint), 1.0)
    for k in range(spots):
        a[60 + 9 * k : 64 + 9 * k, 100:400] *= 0.6
    return np.rint(S.shown(a)).astype(np.uint8)


def found(im) -> dict:
    q = np.zeros((478, 3))
    i = np.arange(478)
    q[:, 0], q[:, 1] = 512 + 260 * np.cos(i * 2.4) * np.sqrt(i / 478), 512 + 260 * np.sin(i * 2.4) * np.sqrt(i / 478)
    q[33, :2], q[263, :2] = (380, 450), (640, 450)
    q[10, :2], q[152, :2] = (512, 300), (512, 740)
    return {"points": q}


class SheetColour(unittest.TestCase):
    def setUp(self) -> None:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.at = Path(d.name)
        p = mock.patch("thrum_pipeline.playground.sheets.checks.face", side_effect=found)
        p.start()
        self.addCleanup(p.stop)
        Image.fromarray(head()).save(self.at / "her_head.png")

    def sheet(self, a: np.ndarray, kind: str = "skin") -> Path:
        run = self.at / kind / "one"
        run.mkdir(parents=True)
        Image.fromarray(a).save(run / "head_front.png")
        return run

    def test_a_tint_is_taken_back_whatever_the_lamp_and_the_wall_stays_white(self) -> None:
        run = self.sheet(head(tint=(1.05, 0.97, 1.08), lamp=0.3))
        gain = S.measure(run, self.at / "her_head.png", log=lambda *_: None)
        want = np.array([1 / 1.05, 1 / 0.97, 1 / 1.08])
        np.testing.assert_allclose(gain / gain[1], want / want[1], atol=0.012)
        got, plain = (np.asarray(im).astype(int) for im in (S.picture(run / "head_front.png"), Image.fromarray(head(lamp=0.3))))
        inside = np.hypot(*(np.mgrid[:512, :512] / 512 - 0.5)) < 0.4
        hue = lambda a: np.log(S.light(a[inside])) @ np.array([[1, 0], [-1, -1], [0, 1]])
        self.assertLess(float(np.abs(np.median(hue(got) - hue(plain), 0)).max()), 0.012)
        self.assertEqual(got[2, 2].tolist(), [255, 255, 255])
        self.assertLess(abs(float(np.median(S.light(got[inside]) @ S.LUMA / (S.light(np.asarray(Image.open(run / "head_front.png"))[inside]) @ S.LUMA))) - 1), 0.02)

    def test_a_sheet_of_somebody_else_is_not_bent_to_fit(self) -> None:
        run = self.sheet(head(tint=(1.3, 0.9, 0.7)))
        self.assertIsNone(S.measure(run, self.at / "her_head.png", log=lambda *_: None))
        self.assertFalse((run / S.NOTE).exists())
        self.assertTrue(np.array_equal(np.asarray(S.picture(run / "head_front.png")), head(tint=(1.3, 0.9, 0.7))))

    def test_the_head_is_found_on_a_sheet_of_many(self) -> None:
        run = self.at / "body" / "one"
        run.mkdir(parents=True)
        whole = np.full((512, 1024, 3), 255, np.uint8)
        whole[:, 512:] = head(tint=(1.04, 0.98, 1.05))
        Image.fromarray(whole).save(run / "body.png")
        (run / "order_body.json").write_text(json.dumps({"width": 2048, "fields": [{"id": "body_front", "x": 0, "y": 0, "w": 1024, "h": 1024}, {"id": "head_front", "x": 1024, "y": 0, "w": 1024, "h": 1024}]}))
        gain = S.measure(run, self.at / "her_head.png", log=lambda *_: None)
        self.assertAlmostEqual(float(gain[2] / gain[1]), 0.98 / 1.05, delta=0.012)
        self.assertEqual(S.picture(run / "body.png").size, (1024, 512))

    def test_hair_is_turned_by_a_share_of_its_own(self) -> None:
        def with_hair(skin_tint, hair_tint) -> np.ndarray:
            a = S.light(head(tint=skin_tint))
            y, x = np.mgrid[:512, :512] / 512
            locks = np.array([0.16, 0.045, 0.014]) * (0.5 + 1.2 * np.abs(np.sin(40 * x)))[..., None]
            on = (np.hypot(x - 0.5, y - 0.5) < 0.47) & ((y < 0.24) | (np.abs(x - 0.5) > 0.36))
            a[on] = (locks * np.array(hair_tint))[on]
            return np.rint(S.shown(a)).astype(np.uint8)

        Image.fromarray(with_hair((1, 1, 1), (1, 1, 1))).save(self.at / "her_head.png")
        run = self.sheet(with_hair((1.02, 0.99, 1.05), (1.06, 0.93, 1.12)), "hair")
        S.measure(run, self.at / "her_head.png", log=lambda *_: None)
        self.assertIn("hair", json.loads((run / S.NOTE).read_text()))
        plain, got = (np.asarray(Image.open(self.at / "her_head.png")).astype(int), np.asarray(S.picture(run / "head_front.png")).astype(int))
        for box in ((slice(40, 110), slice(200, 320)), (slice(250, 330), slice(200, 310))):  # hair above the forehead, and a cheek
            hue = lambda a: np.log(np.maximum(S.light(a[box]), 1e-3)).reshape(-1, 3).mean(0) @ np.array([[1, 0], [-1, -1], [0, 1]])
            self.assertLess(float(np.abs(hue(got) - hue(plain)).max()), 0.05)


if __name__ == "__main__":
    unittest.main()
