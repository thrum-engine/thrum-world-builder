"""An eye fit follows the exact resting surface of a published body."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from thrum_pipeline.sculpt.joint.eyes_make import fitted_origin


class PublishedRig(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.actor, self.build = self.root / "actors" / "cast-v8", self.root / "joint" / "cast" / "v8"
        self.actor.mkdir(parents=True)
        self.sha = hashlib.sha256(b"published").hexdigest()
        self.info = json.dumps({"sha256": self.sha, "rig": {"thrumJointFit": {"version": 1}}})
        (self.actor / "actor.json").write_text(self.info)

    def publish(self, run, body=b"published"):
        (run / "actor").mkdir(parents=True)
        (run / "detail_rest.npy").touch()
        (run / "actor" / "actor.json").write_text(self.info)
        (run / "actor" / "character.glb").write_bytes(body)

    def find(self):
        return fitted_origin(self.root / "joint", self.actor, self.sha)

    def test_exact_export_not_foreign_or_interrupted_build(self):
        self.publish(self.build)
        self.publish(self.build.with_name("v7"), b"previous")
        self.publish(self.build.with_name("partial"))
        (self.build.with_name("partial") / "actor" / "actor.json").write_text("{")
        self.assertEqual(self.find(), (self.build.parent, "v8"))

    def test_refuse_unknown_or_changed_export(self):
        with self.assertRaisesRegex(ValueError, "matching fitted rig"):
            self.find()
        self.publish(self.build)
        with self.assertRaisesRegex(ValueError, "changed"):
            fitted_origin(self.root / "joint", self.actor, "stale")

    def test_legacy_uses_the_geometric_check(self):
        (self.actor / "actor.json").write_text("{}")
        self.assertIsNone(self.find())
        (self.actor / "actor.json").unlink()
        self.assertIsNone(self.find())
