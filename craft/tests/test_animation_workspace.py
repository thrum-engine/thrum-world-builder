"""Isolate animation output without losing portrait calibration or changing studio inputs."""
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from thrum_pipeline.sculpt.joint import animation_pool as pool
from thrum_pipeline.sculpt.joint import animation_workspace as stage


class Workspace(unittest.TestCase):
    def setUp(self):
        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.root = Path(cache.name).resolve()
        self.member = pool.Member("sample", "v4", "workspace/sheets", True)
        self.path = Path("web/public/actors/sample-v4/targets.json")
        (self.root/self.path).parent.mkdir(parents=True)
        self.shot = dict(
            camera=dict(right=[1, 0, 0], up=[0, 1, 0], back=[0, 0, 1]),
            lamp=dict(dome=dict(width=4, height=2, half=base64.b64encode(bytes(48)).decode()),
                      key=dict(az=0, el=22, colour=[1, .9, .8], E=3., wide=5)),
        )
        self.write(sample_cast=self.shot)

    def write(self, **shots):
        (self.root/self.path).write_text(json.dumps(shots))

    def test_selects_both_original_face_plates_and_their_calibration(self):
        photo = self.root/stage.LAB/"skin"/self.member.actor/"skin.json"
        photo.parent.mkdir(parents=True)
        photo.write_text(json.dumps({"pigment": "base.webp"}))
        speech = stage.STUDIES/"speech"/"from-master"/"sample"
        (self.root/speech).mkdir(parents=True)
        manifest = dict(character="sample", format="multiview-1", master="one", lines=["hello"])
        (self.root/speech/"takes.json").write_text(json.dumps(manifest))
        clip = {"walk": {"film": "walk", "track_sha256": "f"*64}}
        with patch.object(stage.library, "calibrated", return_value=clip), patch.object(stage, "selected", return_value={}):
            files = list(stage.ingredients(self.root, [self.member], "test"))
        self.assertIn(self.path, files)
        self.assertIn(speech/"master/one/head.png", files)
        self.assertIn(speech/"master/one/profile.png", files)
        self.assertIn(stage.LAB/"skin/model.npz", files)
        self.assertIn((photo.parent/"base.webp").relative_to(self.root), files)
        self.assertNotIn(self.path.with_name("character.glb"), files)

    def test_missing_ambiguous_wrong_head_and_missing_axes_stop_before_launch(self):
        for case in ({}, {"other_cast": self.shot},
                     {"sample_cast": self.shot, "other_cast": self.shot},
                     {"sample_cast": {"camera": self.shot["camera"]}},
                     {"sample_cast": {"lamp": self.shot["lamp"]}}):
            self.write(**case)
            with self.assertRaisesRegex(ValueError, "sample-v4.*calibrated"):
                stage.portrait(self.root, self.member)
        (self.root/self.path).unlink()
        with self.assertRaisesRegex(ValueError, "targets.json"):
            stage.portrait(self.root, self.member)

    def test_validate_room_and_axes_before_staging(self):
        self.assertEqual(stage.portrait(self.root, self.member), self.path)
        self.shot["camera"]["up"] = [1, 0, 0]
        self.write(sample_cast=self.shot)
        with self.assertRaisesRegex(ValueError, "orthonormal"):
            stage.portrait(self.root, self.member)
        self.shot["lamp"]["dome"]["width"] = 6
        self.write(sample_cast=self.shot)
        with self.assertRaisesRegex(ValueError, "calibrated"):
            stage.portrait(self.root, self.member)

    def test_refresh_replaces_only_its_own_inputs(self):
        out = self.root/"staging"
        out.mkdir()
        (out/"solved").write_bytes(b"untouched")
        stage.mirror(self.root, out, [self.path])
        self.assertFalse((out/self.path).samefile(self.root/self.path))
        self.write(new=True)
        stage.mirror(self.root, out, [self.path])
        self.assertEqual((out/self.path).read_bytes(), (self.root/self.path).read_bytes())
        stage.mirror(self.root, out, [])
        self.assertFalse((out/self.path).exists())
        self.assertTrue((self.root/self.path).exists())
        self.assertEqual((out/"solved").read_bytes(), b"untouched")

    def test_rejects_non_local_paths_and_links_on_both_sides(self):
        out = self.root/"staging"
        out.mkdir()
        dest = self.root/"elsewhere"
        dest.mkdir()
        (out/"web").symlink_to(dest)
        for name in (self.path, "../other", str(self.root/self.path)):
            with self.assertRaisesRegex(ValueError, "local build"):
                stage.mirror(self.root, out, [name])
        self.assertEqual(list(dest.iterdir()), [])
        (self.root/"copy").symlink_to(self.root/self.path)
        with self.assertRaisesRegex(ValueError, "local build"):
            stage.mirror(self.root, out, ["copy"])


if __name__ == "__main__":
    unittest.main()
