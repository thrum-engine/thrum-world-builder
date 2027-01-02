"""An installed alias always opens the same dressed actor in both inspectors."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from thrum_pipeline.sculpt.joint import actor_inspection, animation_pool, cast_index
from thrum_pipeline.sculpt.joint.mocap.showcase import digest


class RegisteredSculpt(unittest.TestCase):
    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.root = Path(cache.name).resolve()
        self.public = self.root/"web/public"
        self.home = self.public/"actors"
        self.member = animation_pool.Member("lagoon-new", "v4", "workspace/sheets", label="Lagoon",
                                           featured=True, aliases=("lagoon", "lagoon-v1"))
        self.actor = self.member.actor
        self.folder = self.home/self.actor
        self.inspector = self.public/"sculpt-inspector"
        self.index = self.inspector/"index.json"
        self.inspector.mkdir(parents=True)
        self.old = {"characters": [
            {"id":"lagoon", "main":{"subject_id":"lagoon_joint_v1"},
             "experiments":[{"subject_id":"lagoon_joint_v1"}, {"subject_id":"artist"}]},
            {"id":"reef", "name":"Reef"}]}
        self.index.write_text(json.dumps(self.old))
        self.model(self.folder, b"studio")
        target = self.folder/"targets"
        target.mkdir()
        views = {}
        for suffix in ("cast", "side"):
            stem = "lagoon-new_" + suffix
            Image.new("RGB", (1024, 800)).save(target/(stem+".jpg"))
            views[stem] = dict(picture="targets/"+stem+".jpg", camera=dict(
                metres_away=1.5, position=[0,1.56,1.5], back=[0,0,1], up=[0,1,0],
                right=[1,0,0], fov_y_deg=12., aspect=1.28))
        views["other"] = {"picture": "never read this"}
        (self.folder/"targets.json").write_text(json.dumps(views))
        sculpt = self.root/self.member.work/self.member.tag
        sculpt.mkdir(parents=True)
        (sculpt/"solved_cameras.json").write_text(json.dumps({
            "views":{"front":{"camera":{"target_gltf_m":[0,0,0]}, "channels":{"photo":"do not use"}}}}))
        self.out = self.inspector/self.actor

    def model(self, folder, data, wears="base"):
        folder.mkdir(parents=True, exist_ok=True)
        mesh = folder/"character.glb"
        mesh.write_bytes(data)
        (folder/"actor.json").write_text(json.dumps(dict(wears=wears, sha256=digest(mesh))))
        return digest(mesh)

    def test_featured_build_replaces_old_joint_entries_and_retains_artists_work(self):
        with patch.object(actor_inspection, "dressed", return_value=[0, .8, 0]):
            actor_inspection.update(self.home, self.member)
            saved = self.index.read_text()
            actor_inspection.update(self.home, self.member)
            self.assertEqual(self.index.read_text(), saved)
        current, other = json.loads(saved)["characters"]
        self.assertEqual(current["id"], "lagoon")
        self.assertIn("lagoon_joint_v1", current["bookmarks"])
        self.assertEqual(other, self.old["characters"][1])
        self.assertEqual(current["main"]["subject_id"], self.actor)
        self.assertEqual(current["experiments"], [{"subject_id":"artist"}])
        manifest = json.loads((self.out/"manifest.json").read_text())
        self.assertEqual([v["view_name"] for v in manifest["views"]], ["cast","side","front"])
        self.assertEqual(manifest["views"][0]["camera"]["target_gltf_m"], [0,1.56,0])
        self.assertEqual(manifest["views"][-1]["channels"], {})
        self.assertEqual(manifest["views"][-1]["camera"]["target_gltf_m"], [0,.8,0])
        self.assertEqual(set(f.name for f in self.out.iterdir()), {"character.glb","manifest.json","cast.jpg","side.jpg"})
        self.assertEqual(manifest["sha256"], digest(self.folder/"character.glb"))

    def test_failed_checks_preserve_the_old_index(self):
        with patch.object(actor_inspection, "dressed", side_effect=ValueError("No base layer")), \
                self.assertRaisesRegex(ValueError, "No base layer"):
            actor_inspection.update(self.home, self.member)
        self.assertEqual(json.loads(self.index.read_text()), self.old)
        self.model(self.folder, b"refused", wears=None)
        with self.assertRaisesRegex(ValueError, "base garment"):
            actor_inspection.update(self.home, self.member)
        self.assertEqual(json.loads(self.index.read_text()), self.old)

    def test_only_the_expected_approved_face_views_can_be_selected(self):
        filename = self.folder/"targets.json"
        targets = json.loads(filename.read_text())
        targets["lagoon-new_cast"]["picture"] = "../unrelated.jpg"
        filename.write_text(json.dumps(targets))
        with patch.object(actor_inspection, "dressed", return_value=[0,0,0]), \
                self.assertRaisesRegex(ValueError, "portrait"):
            actor_inspection.update(self.home, self.member)
        self.assertEqual(json.loads(self.index.read_text()), self.old)
        self.assertFalse(any(self.out.iterdir()))

    def test_exact_fitted_mesh_and_retirement_when_export_is_replaced(self):
        install = self.root/"web/.local-reference/showcase"
        tag = "d"*64
        source = install/tag/"actors"/self.actor
        row = dict(id=self.actor, studio=digest(self.folder/"character.glb"), body=self.model(source, b"fitted"))
        release = dict(release=tag, members=[row])
        (install/"index.json").write_text(json.dumps(release))
        with patch.object(actor_inspection, "dressed", return_value=[0,0,0]):
            actor_inspection.update(self.home, self.member, cast_index.active(self.home))
        self.assertEqual(digest(self.out/"character.glb"), row["body"])
        self.model(self.folder, b"new")
        with self.assertRaisesRegex(ValueError, "differs"):
            actor_inspection.update(self.home, self.member, release)
        self.assertEqual(cast_index.active(self.home)["members"], [])
        self.assertEqual((source/"character.glb").read_bytes(), b"fitted")
