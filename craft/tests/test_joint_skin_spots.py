import unittest

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint import skin_spots as S
from thrum_pipeline.sculpt.joint.skin import Table
from thrum_pipeline.sculpt.joint.skin_tone import undone


class Spots(unittest.TestCase):
    def test_shade_is_no_colour(self):
        light = undone(np.repeat(np.arange(256, dtype=np.uint8)[:, None, None], 3, 2))[:, 0, 0]
        skin = np.full((40, 40, 3), (200, 150, 130), np.uint8)
        dark = np.full((40, 40, 3), [np.interp(0.6 * light[v], light, np.arange(256)).round() for v in (200, 150, 130)], np.uint8)
        np.testing.assert_allclose(S.colours(skin)[..., 1:], S.colours(dark)[..., 1:], atol=0.05)

    def test_a_spot_stays_and_a_broad_change_goes(self):
        y, x = np.mgrid[:200, :200]
        v = np.stack([0.3 * np.exp(-((x - 100) ** 2 + (y - 100) ** 2) / 2 / 4**2), x / 200], -1).astype(np.float32)
        out = S.band(v, np.ones((200, 200), np.float32), 1.0, 20.0)
        self.assertGreater(out[100, 100, 0], 0.25)
        self.assertLess(np.abs(out[60:140, 60:140, 1]).max(), 0.01)

    def test_what_is_painted_gives_the_light_that_was_asked_for(self):
        table = Table()
        m, b = np.full(3, -4.2), np.full(3, -4.0)
        d = np.array([[-0.01, -0.03, -0.05], [0.0, -0.04, -0.03], [0.02, 0.02, 0.02]])
        dm, db, fair, rosy = S.solved(d, m, b, table).T
        got = np.log(table(m + dm, b + db)) - np.log(table(m, b)) + fair[:, None] + rosy[:, None] * [0, 0, 1]
        np.testing.assert_allclose(got, d, atol=0.002)

    def test_a_spot_is_as_dark_as_in_the_picture_and_light_beside_it_is_left_alone(self):
        rng = np.random.default_rng(3)
        y, x = np.mgrid[:200, :200]
        spot = np.exp(-(((x - 100) ** 2 + (y - 100) ** 2) / 200)).astype(np.float32)
        light = 0.05 * rng.normal(size=(200, 200)).astype(np.float32)
        hers, ours = np.dstack([-0.06 * spot + light, -0.05 * spot, -0.15 * spot]), np.dstack([0 * spot, 0 * spot, 0 * spot])
        soft = np.dstack([-0.06 * spot, -0.05 * spot, -0.15 * spot]), ours
        d, there = S.spots(hers, ours, soft, np.ones((200, 200), bool))
        np.testing.assert_allclose(d[100, 100], [-0.06, -0.11, -0.21], atol=0.01)
        self.assertEqual(there[20, 20], 0)
        self.assertEqual(np.abs(d[:40, :40, 0]).max(), 0)

    def test_the_skin_under_an_eye_is_not_the_opening_of_the_eye(self):
        eyes, known = np.zeros((300, 400), bool), np.ones((300, 400), bool)
        eyes[40:260, 60:340] = True  # from the brow far down the cheek, 0.2 mm a pixel
        known[120:150, 140:260] = False  # the eye itself
        known[:, 380:] = False  # hair beside the face
        out = S.openings(eyes & known, known, 0.2)
        self.assertTrue(out[135, 200])
        self.assertFalse(out[220, 200])
        self.assertFalse(out[135, 390])

    def test_hair_before_the_forehead_is_not_taken_for_skin(self):
        mm = 0.2
        im = np.full((300, 300, 3), (214, 176, 155), np.uint8)
        im[:, :60] = (120, 60, 25)  # red hair
        im[200:206, 200:206] = (190, 140, 112)  # a freckle of more than a millimetre
        on = S.no_hair(im, np.ones((300, 300), np.float32), mm)
        self.assertEqual(on[:, :72].max(), 0)  # nor within some two millimetres of it
        self.assertEqual(on[203, 203], 1)
        self.assertEqual(on[100, 150], 1)

    def test_light_hair_on_a_shoulder_is_hair_and_the_shade_under_a_chin_is_skin(self):
        mm = 0.25
        im = np.full((400, 400, 3), (206, 166, 142), np.uint8)
        im[:, :120] = (126, 80, 46)  # a lock in full light: for its red it swallows no more blue than a freckle
        im[:, 120:132] = (158, 111, 78)  # where it gets thin
        im[200:230, 160:] = (140, 98, 74)  # shade
        on = S.no_hair(im, np.ones((400, 400), np.float32), mm, 1.0)
        self.assertEqual(on[:, :134].max(), 0)
        self.assertEqual(on[215, 300], 1)
        self.assertEqual(on[100, 300], 1)

    def test_pixels_come_to_lie_on_their_place_of_the_face(self):
        at = np.dstack(np.meshgrid(np.linspace(0.1, 0.2, 200), np.linspace(0.2, 0.3, 200))).astype(np.float32)
        at[::3] = np.nan
        v = np.where(np.nan_to_num(at[..., :1]) > 0.15, 1.0, 0.0) * [1.0, -1.0]
        out, w = S.laid(at, v, np.ones((200, 200), np.float32) * np.isfinite(at[..., 0]), (0.06, 0.08, 0.38), 256)
        tex = lambda u, q: (int((q - 0.08) / 0.38 * 256), int((u - 0.06) / 0.38 * 256))
        np.testing.assert_allclose(out[tex(0.18, 0.25)], [1, -1], atol=1e-3)
        np.testing.assert_allclose(out[tex(0.12, 0.25)], [0, 0], atol=1e-3)
        self.assertEqual(w[tex(0.4, 0.4)], 0)
        self.assertGreater(w[tex(0.18, 0.25)], 0.99)

    def test_the_edge_of_the_chin_before_the_neck_is_found_and_a_lone_wrong_pixel_is_none(self):
        y, x = np.mgrid[:200, :300].astype(float)
        mm = 0.13
        at = np.dstack([0.2 + x * mm / S.LAYOUT, 0.2 + y * mm / S.LAYOUT])
        at[120:] += [0.0, 0.05]  # below the chin the neck begins, far down on the layout
        at[40, 60] += 0.3
        at[20:30, 20:30] = np.nan
        found = S.breaks(at, mm)
        self.assertTrue(found[119:121].any(0).all())
        self.assertFalse(found[:112].any())
        self.assertFalse(found[128:].any())


if __name__ == "__main__":
    unittest.main()
