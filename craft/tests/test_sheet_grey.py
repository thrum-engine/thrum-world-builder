"""The dressed copy of a bare sheet: what is taken over from the drawing, and what is not believed. The figures are plain shapes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from PIL import Image

from thrum_pipeline.playground.sheets import grey

SKIN, CLAY, CLOTH = (200, 150, 125), (178, 178, 178), (105, 105, 105)
FIELDS = [{"id": n, "label": n, "group": "body", "x": x, "y": 0, "w": 400, "h": 900, "mm_per_px": 1.0} for n, x in (("front", 0), ("back", 400))]
SAID = {"width": 800, "height": 900, "fields": FIELDS}


def sheet(*trunks) -> np.ndarray:
    """Two figures: head, trunk, legs and arms. `trunks`: the colour of the trunk, and whether it wears the two pieces."""
    im = np.full((900, 800, 3), 255, np.uint8)
    for (colour, worn), x in zip(trunks, (0, 400)):
        im[40:160, x + 160:x + 240] = SKIN
        im[160:520, x + 120:x + 280] = colour
        im[520:860, x + 125:x + 190] = im[520:860, x + 210:x + 275] = SKIN
        im[180:215, x + 60:x + 120] = im[180:215, x + 280:x + 340] = SKIN
        if worn:
            im[cloth()[:, :400].nonzero()[0], x + cloth()[:, :400].nonzero()[1]] = CLOTH
    return im


def cloth() -> np.ndarray:
    on = np.zeros((900, 800), bool)
    for x in (0, 400):
        on[210:290, x + 120:x + 280] = on[440:510, x + 120:x + 280] = True
    return on


class DressedCopy(unittest.TestCase):
    bare, skin, clay = sheet((SKIN, False), (SKIN, False)), (SKIN, True), (CLAY, True)

    def put(self, *drawn) -> tuple[np.ndarray, dict]:
        out, covered, larger = grey.put_on(self.bare, [sheet(*d) for d in drawn], SAID, cloth())
        return out, grey.check(covered, SAID, larger)

    def test_only_the_clothing_is_taken_over(self):
        out, said = self.put((self.skin, self.skin))
        self.assertTrue(said["ok"], said)
        self.assertEqual(tuple(out[250, 200]), CLOTH)
        self.assertEqual(tuple(out[360, 200]), SKIN)

    def test_briefs_may_sit_lower_than_on_the_mannequin_but_not_cover_less(self):
        low, short = (sheet(self.skin, self.skin) for _ in range(2))
        low[440:475, 120:280] = SKIN
        short[475:510, 120:280] = SKIN
        ok = []
        for drawn in (low, short):
            _, covered, larger = grey.put_on(self.bare, [drawn], SAID, cloth())
            ok.append(grey.check(covered, SAID, larger)["ok"])
        self.assertEqual(ok, [True, False])

    def test_a_hem_that_ends_a_little_early_is_made_longer_with_the_same_cloth(self):
        early = sheet(self.skin, self.skin)
        early[278:290, 120:280] = SKIN
        out, covered, larger = grey.put_on(self.bare, [early], SAID, cloth())
        self.assertTrue(grey.check(covered, SAID, larger)["ok"])
        self.assertLess(np.abs(out[284, 200].astype(int) - CLOTH).max(), 12)
        self.assertEqual(tuple(out[310, 200]), SKIN)

    def test_clay_in_place_of_her_skin_does_not_pass(self):
        _, said = self.put((self.skin, self.clay))
        self.assertFalse(said["ok"])
        self.assertEqual([(c["id"], c["field"]) for c in said["checks"] if not c["ok"]], [("larger", "back")])

    def test_each_figure_takes_its_clothing_from_the_drawing_in_which_it_came_out(self):
        out, said = self.put((self.clay, self.skin), (self.skin, self.clay))
        self.assertTrue(said["ok"], said)
        for x in (200, 600):
            self.assertEqual((tuple(out[250, x]), tuple(out[360, x])), (CLOTH, SKIN))

    def test_the_place_of_the_clothing_is_marked_in_her_own_picture(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(grey, "cloth_of", return_value=cloth()):
            path = Path(tmp) / "bare.png"
            Image.fromarray(self.bare).save(path)
            said = {**SAID, "settings": {"clay": {"frame": "female"}}, "sheet": "body", "name": "body", "fields": [{**f, "mm_per_px": 2.0, "yaw": 180} for f in FIELDS]}
            got = np.asarray(grey.marked(path, said, 6.0))
        flat = (got == 120).all(2)
        self.assertTrue(flat[cloth()].all())
        self.assertEqual(flat[:, 200].nonzero()[0].min(), 207, "6 mm further than on the clay, at 2 mm a pixel")
        self.assertEqual(tuple(got[360, 200]), SKIN)
        self.assertEqual(tuple(got[100, 200]), SKIN)
        for mark, words in ((True, grey.MARKED), (False, grey.WORDS)):
            order = grey.order({**said, "width": 800}, path, "draft", 5, mark)
            self.assertEqual((order.prompt, len(order.references)), (words, 1))

    def test_where_no_drawing_came_out_the_flat_shapes_stay(self):
        flat = self.bare.copy()
        flat[cloth()] = 120
        out, covered, larger = grey.put_on(self.bare, [sheet(self.skin, self.clay), flat], SAID, cloth())
        self.assertTrue(grey.check(covered, SAID, larger)["ok"])
        self.assertEqual((tuple(out[250, 200]), tuple(out[250, 600]), tuple(out[360, 600])), (CLOTH, (120,) * 3, SKIN))

    def test_the_clothing_is_cut_for_her_and_not_for_the_mannequin(self):
        """Her chest goes on 60 mm below the mannequin's piece and 20 mm further to each side; beside it begin the arms."""
        said = {"height": 900, "fields": [{**FIELDS[0], "mm_per_px": 2.0, "yaw": 0}]}
        on, normal = np.zeros((900, 400), np.uint8), np.zeros((900, 400, 3), np.float32)
        on[160:880, 110:290] = 255
        on[215:420, 60:340] = 255  # and the arms
        normal[..., 0] = 1
        normal[290:320, 130:270] = (0.5, -0.86, 0)  # the underside
        for c, to in ((110, 0.3), (289, 0.3)):  # where her chest turns away, in front of the arms
            normal[215:420, c] = (to, 0, 0.95)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(np.flatnonzero(grey.fitted(cloth()[:, :400], said, Path(tmp))[:400].any(1))[-1], 289 + 22, "without normals 45 mm longer")
            cv2.imwrite(f"{tmp}/front_mask.png", on)
            cv2.imwrite(f"{tmp}/front_normal.png", np.rint((normal + 1) * 127.5).astype(np.uint8))
            got = grey.fitted(cloth()[:, :400], said, Path(tmp))
        self.assertTrue(got[cloth()[:, :400]].all())
        self.assertAlmostEqual(np.flatnonzero(got[:400, 200])[-1], 319 + 6, delta=3, msg="to the crease and the hem below it")
        across = np.flatnonzero(got[250])
        self.assertEqual((across[0] >= 108, across[-1] <= 291, across[0] <= 112, across[-1] >= 287), (True,) * 4, f"{across[0]} to {across[-1]}: to the edge of her chest, not on to the arms")
        self.assertTrue((got[420:] == cloth()[420:, :400]).all(), "the lower piece stays")
        briefs = cloth()[:, :400]
        briefs[:400] = False
        self.assertTrue((grey.fitted(briefs, said, Path("nowhere")) == briefs).all(), "a man's stay as they are")

    def test_a_figure_without_clothing_does_not_pass(self):
        _, said = self.put(((SKIN, False), self.skin))
        self.assertIn(("covered", "front"), [(c["id"], c["field"]) for c in said["checks"] if not c["ok"]])


if __name__ == "__main__":
    unittest.main()
