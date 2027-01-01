"""Small offline regression set for reusable participants and portable exports."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from thrum_pipeline.cast.__main__ import EXAMPLES, run
from thrum_pipeline.cast.pipeline import build
from thrum_pipeline.cast.probes import measure
from thrum_pipeline.cast.recipes import validate
from thrum_pipeline.cast.release import digest, files, release
from thrum_pipeline.export.skinned import Rig
from thrum_pipeline.receipts import atomic_write_json
from thrum_pipeline.verify.glb_audit import audit_glb_structure
from thrum_pipeline.verify.pose import Performance


def preset(name):
    return json.loads((EXAMPLES / (name + ".json")).read_text())


class TestCast(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_strict_recipes(self):
        for name in run(["describe"])["presets"]:
            self.assertEqual(validate(preset(name))["id"], name)
        for override in [
            {"id": "../unsafe"}, {"tone": "101"}, {"unknown": "ignored"},
            {"stride": float("nan")}, {"equipment": ["glasses", "glasses"]},
            {"body": dict(preset("guide")["body"], mix=[.4, .4, .4])},
        ]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                validate({**preset("guide"), **override})
        with self.assertRaises(ValueError):
            Rig("bad", ("root", "a", "b"), np.array([-1, 2, 1]), np.zeros((3, 3)))

    def test_transfer_to_two_workers_and_gait_guard(self):
        legs = []
        for name in ("guide", "boatman"):
            config = preset(name)
            report, cached = build(self.root, config)
            self.assertFalse(cached)
            model = self.root / name / (name + ".glb")
            readback = audit_glb_structure(model)
            self.assertTrue(readback["passed"], readback["reasons"])
            self.assertEqual(readback["skin_joint_counts"], [54])
            self.assertEqual(readback["draw_calls"], 4)
            self.assertIn("BACK", report["semantics"]["sockets"])
            self.assertEqual(report["semantics"]["assembly"]["wardrobe"], config["wardrobe"])
            motion = report["motion"]
            self.assertEqual(set(motion), {"Idle", "Walk", "Wave"})
            for side in ("Left", "Right"):
                self.assertLess(motion["Walk"][side]["contact_drift_mm"], 2.)
                self.assertGreater(motion["Walk"][side]["clearance_mm"], 70.)
                self.assertLess(motion["Wave"][side]["contact_height_mm"], .1)
            actor = Performance(model)
            walk = actor.sample("Walk")
            lengths = np.linalg.norm(walk.pivots("LeftFoot") - walk.pivots("LeftLeg"), axis=1)
            self.assertLess(np.ptp(lengths), 1e-6)
            legs.append(lengths[0])
            with self.assertRaisesRegex(ValueError, "contact failure"):
                measure(model, dict(config, stride=config["stride"] * .8))
        self.assertGreater(abs(legs[0] - legs[1]), .01)

    def test_birds_and_cache_integrity(self):
        for name in ("heron", "egret"):
            config = preset(name)
            report, cached = build(self.root, config)
            self.assertFalse(cached)
            self.assertEqual(report["semantics"]["joints"], 78)
            self.assertLess(report["motion"]["Fish"]["strike_height_m"], .065)
            self.assertGreater(report["motion"]["Fly"]["wingspan_m"], 1.5)
            self.assertEqual(report["motion"]["Watch"]["Left"]["contact_drift_mm"], 0.)
            self.assertEqual(build(self.root, config), (report, True))
        model = self.root / "egret" / "egret.glb"
        model.write_bytes(b"artist revision")
        with self.assertRaisesRegex(ValueError, "untracked"):
            build(self.root, config)
        self.assertEqual(model.read_bytes(), b"artist revision")
        rebuilt, cached = build(self.root, config, replace=True)
        self.assertFalse(cached)
        self.assertEqual(report["files"], rebuilt["files"])

    def test_receipt_rejects_stale_bytes_and_missing_sdk(self):
        config = preset("docker")
        report, _ = build(self.root, config)
        folder = self.root / "docker"
        preview = folder / "preview.png"
        preview.write_bytes(b"review fixture")
        report.update(passed=True, files=files(folder, config, preview=True))
        atomic_write_json(folder / "review.json", report)
        with self.assertRaisesRegex(ValueError, "Approval"):
            release(folder, config, "0" * 64)
        with self.assertRaisesRegex(ValueError, "thrum"):
            release(folder, config, digest(report))
        preview.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "Runtime bytes"):
            release(folder, config, digest(report))
        self.assertFalse((folder / "kit.json").exists())
