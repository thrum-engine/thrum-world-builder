"""Nobody is shown bare: the underwear covers any body, leaves the rest of it alone, and hides what is under it in pictures too."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from thrum_pipeline.export.skinned import Rig
from thrum_pipeline.sculpt.joint.basewear import covers, dress, pattern, style_of
from thrum_pipeline.sculpt.joint.cover import Drawn, body_of, cover
from thrum_pipeline.sculpt.joint.motion_check import Glb
from scripts.build_mara_gnm_multires_stage0 import export_clay_glb


class WearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.skin, cls.fine, _ = pattern("top and briefs")
        cls.body = np.asarray(cls.fine.P @ cls.skin.v0.numpy().astype(float))

    def test_it_covers_and_leaves_the_rest_alone(self) -> None:
        for style in ("top and briefs", "trunks"):
            inside = pattern(style)[2]
            self.assertGreater(min(covers(self.body, style).values()), 12)
            worn = dress(self.body, style)
            np.testing.assert_array_equal(worn[inside < -0.012], self.body[inside < -0.012])
            off = np.linalg.norm(worn - self.body, axis=1)
            self.assertGreater(off[inside > 0.01].min(), 0.0003)  # cloth has a thickness everywhere
            self.assertLess(np.percentile(off[inside > 0.01], 95), 0.012)  # and still follows the body

    def test_only_a_man_goes_without_a_top(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d) / "nobody_we_know"
            ws.mkdir()
            self.assertEqual(style_of(ws), "top and briefs")
            (ws / "basewear.txt").write_text("trunks\n")
            self.assertEqual(style_of(ws), "trunks")

    def test_a_published_sculpt_and_its_pictures_hold_nothing_bare(self) -> None:
        x = np.column_stack([self.body[:, 0], -self.body[:, 2], self.body[:, 1] - 0.85])
        camera = {"camera_mode": "ortho", "azimuth_deg": 0.0, "elevation_deg": 0.0, "distance_m": 4.0, "ortho_scale_m": 1.4, "target_blender_m": [0, 0, 0]}
        w, h = 350, 525
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "bare", Path(d) / "dressed"
            (src / "steps").mkdir(parents=True)
            (src / "refs").mkdir()
            export_clay_glb(x, self.fine.quads, src / "steps/a.glb", adapter=self.skin.adapter, include_eyes=False)
            seen = Drawn(x, "top and briefs", camera, np.ones((h, w), bool))
            Image.fromarray((seen.hit * 255).astype(np.uint8)).save(src / "refs/mask.png")
            Image.fromarray(np.where(seen.hit[..., None], np.uint8([200, 90, 60]), 255).astype(np.uint8)).save(src / "refs/photo.png")
            Image.fromarray(np.clip(127.5 * (seen.normal * [-1, 1, 1] + 1), 0, 255).astype(np.uint8)).save(src / "refs/normal.png")
            view = {"view_name": "front", "camera": camera, "channels": {k: f"refs/{k}.png" for k in ("photo", "mask", "normal")}}
            (src / "manifest.json").write_text(json.dumps({"character_id": "nobody_we_know", "views": [view], "stages": [{"key": "a", "glb": "steps/a.glb"}]}))
            cover(src, out, log=lambda *_: None)
            self.assertEqual(json.loads((out / "manifest.json").read_text())["wears"], "top and briefs")
            g = Glb(out / "steps/a.glb")
            at = body_of(g)["attributes"]
            inside, v = g.read(at["_BASEWEAR"])[:, 0], g.read(at["POSITION"])
            bare = np.column_stack([x[:, 0], x[:, 2], -x[:, 1]])
            self.assertGreater(np.linalg.norm(v - bare, axis=1)[inside > 0.01].min(), 0.0003)
            np.testing.assert_allclose(v[inside < -0.012], bare[inside < -0.012], atol=1e-6)
            photo, normal = (np.asarray(Image.open(out / f"refs/{k}.png")).astype(int) for k in ("photo", "normal"))
            cloth = seen.hit & (seen.inside > 0.004)
            self.assertLess((photo.max(2) - photo.min(2))[cloth].max(), 25)  # grey, with nothing of the skin's colour in it
            self.assertTrue((photo[seen.hit & (seen.inside < -0.006)] == [200, 90, 60]).all())
            before = np.asarray(Image.open(src / "refs/normal.png")).astype(int)
            self.assertTrue((normal[seen.inside < -0.006] == before[seen.inside < -0.006]).all())
            self.assertLess(np.abs(normal - before)[cloth].mean(), 25)  # the same way round as the map it is put into


class HelperBoneTests(unittest.TestCase):
    def test_a_limb_turns_little_by_little(self) -> None:
        axis = np.array([0.0, 1.0, 0.0])
        rig = Rig("r", ("Hips", "Arm", "T1", "T2", "T3"), np.array([-1, 0, 1, 1, 1]), np.zeros((5, 3)), {2: (axis, -1.0), 3: (axis, -2 / 3), 4: (axis, -1 / 3)})
        for turn in (0.3, 1.5, -2.9):
            q = np.tile([0, 0, 0, 1.0], (5, 1))
            q[1] = [0, np.sin(turn / 2), 0, np.cos(turn / 2)]
            q = rig.follow(q)
            total = [turn + 2 * np.arctan2(q[i, 1], q[i, 3]) for i in (2, 3, 4)]
            np.testing.assert_allclose(total, [0, turn / 3, 2 * turn / 3], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
