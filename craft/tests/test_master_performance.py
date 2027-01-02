"""A master profile is an independent camera, never a duplicated front track."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from thrum_pipeline.sculpt.joint.speech import agreement, delivery, direct, master, profile


class Master(unittest.TestCase):
    def test_select_whole_master_library_without_replacing_older_dialogue(self):
        import json
        from thrum_pipeline.sculpt.joint.speech import capture, perform

        with TemporaryDirectory() as d, patch.object(perform, "HOME", Path(d)):
            old = Path(d)/"capture"/"speaker"
            old.mkdir(parents=True)
            (old/"takes.json").write_text("legacy")
            self.assertEqual(capture.library("speaker"), old)
            new = Path(d)/"from-master"/"speaker"
            new.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "Missing master"):
                capture.library("speaker")
            data = dict(format="multiview-1", character="speaker", master="plate-v5",
                        lines={"line": {"film":"line-v5"}})
            manifest = new/"takes.json"
            for change in (dict(master=None), dict(master=".."), dict(character="another"),
                           dict(lines={}), dict(format="unknown")):
                manifest.write_text(json.dumps(data | change))
                with self.assertRaises(ValueError):
                    capture.library("speaker")
            manifest.write_text(json.dumps(data))
            self.assertEqual(capture.library("speaker"), new)
            self.assertEqual(capture.library("other"), old.parent/"other")
            self.assertEqual((old/"takes.json").read_text(), "legacy")
            with self.assertRaises(ValueError):
                capture.library("../speaker")

    def test_directions_keep_true_profile_in_a_pair(self):
        import json
        from PIL import Image

        with TemporaryDirectory() as d:
            plate = Path(d)/"angles.png"
            Image.new("RGB", (256, 160)).save(plate)
            views = [dict(yaw=a, panel=[i*128, 0, 128, 160]) for i, a in enumerate((0, 90))]
            meta = dict(version=1, size=[256, 160], views=views, first_sha256=master.digest(plate))
            for angle in (90, -90, 45, 70):
                views[1]["yaw"] = angle
                plate.with_suffix(".json").write_text(json.dumps(meta))
                if angle == 70:
                    with self.assertRaises(ValueError):
                        direct.plate(plate)
                else:
                    self.assertEqual(direct.plate(plate), meta)
                    brief = delivery.direct("An ordinary reply.", "Yes.", angle=angle, audio="camera")
                    self.assertEqual("true side profile" in brief, abs(angle) == 90)
            with self.assertRaises(ValueError):
                delivery.direct("An ordinary reply.", "Yes.", angle=90, profile=True)

    def test_paired_master_ids_and_content(self):
        with TemporaryDirectory() as d:
            cast = Path(d)
            views = []
            for name, yaw in (("head", 0), ("profile", 90)):
                path = cast/(name+".png")
                path.write_bytes(name.encode())
                views.append(dict(field=name, yaw=yaw, portrait_sha256=master.digest(path)))
            slate = dict(master=cast.name, views=views)
            master.verify(cast, slate)
            for other in ({"master": "other"}, {"views": views[:1]}, {"views": views[::-1]}):
                with self.assertRaises(ValueError):
                    master.verify(cast, {**slate, **other})
            (cast/"head.png").write_bytes(b"redrawn")
            with self.assertRaisesRegex(ValueError, "locked head"):
                master.verify(cast, slate)

    def test_robust_scale_and_orientation(self):
        xyz = np.random.default_rng(42).standard_normal((300, 3))*.031
        pixels = xyz[:, [0, 1]]*[7500, -7500] + [900, 920]
        pixels[0] += 280
        front = master.measure(pixels, np.ones(300), xyz, 0)
        self.assertAlmostEqual(front[2], 7.5, places=2)
        with self.assertRaises(ValueError):
            master.measure(pixels, np.ones(300), xyz, 90)
        side = master.measure(xyz[:, [2, 1]]*-5000+[600, 700], np.ones(300), xyz, 90)
        self.assertAlmostEqual(side[2], 5., places=4)
        opposing = xyz[:, [2, 1]]*[5000, -5000]+[700, 600]
        yaw, other = master.oriented(opposing, np.ones(300), xyz, True)
        self.assertEqual(yaw, -90)
        self.assertAlmostEqual(other[2], side[2], places=4)
        with self.assertRaisesRegex(ValueError, "opposite profile"):
            master.measure(opposing, np.ones(300), xyz, 90)
        boxes, pitch = master.crops([(2100, 2250), (1600, 1600)], [front, side], 640, 768)
        for (x, y, w, h), pose in zip(boxes, (front, side), strict=True):
            self.assertLessEqual(abs(h-pitch*pose[2]*768), .5)
            self.assertLessEqual(abs(w-pitch*pose[2]*640), .5)
            self.assertGreaterEqual(min(x, y), 0)

    def test_profile_requires_the_correct_measured_axis(self):
        for yaw in (90, -90):
            slate = dict(views=[dict(yaw=0), dict(yaw=yaw)])
            def cameras(angle):
                return np.stack((np.eye(3), Rotation.from_euler("y", angle, degrees=True).as_matrix()))
            profile.validate_axis(cameras(yaw), slate)
            for angle in (0, 50, -yaw):
                with self.assertRaises(ValueError):
                    profile.validate_axis(cameras(angle), slate)

    def setUp(self):
        n = 72
        self.t = np.arange(n)/24
        gap = sum(np.maximum(0., 1.-np.abs(np.arange(n)-f)/4) for f in (12, 21, 33, 47, 54))*18
        self.gap = np.column_stack((gap, .89*gap))
        self.iris = np.ones(n)*12
        self.sigma = np.ones(n)
        points = np.zeros((n, 2, 478, 3))
        points[:, 0, 263, 0] = 100
        points[:, 0, 14, 1] = gap
        points[:, 0, [145, 144, 153, 374, 380, 373], 1] = 12.
        points[:, 1] = np.nan
        names = ["jawOpen", "mouthSmileLeft", "mouthSmileRight", "eyeBlinkLeft", "eyeBlinkRight", "browInnerUp"]
        self.track = dict(points=points, scores=np.zeros((n, 2, len(names))), names=names, seconds=self.t, fps=24)
        self.slate = {"views": [dict(yaw=0), dict(yaw=90)]}

    def review(self):
        raw = agreement.comparison(self.track)
        self.assertFalse(raw["usable"])
        with patch.object(profile, "near_eye", return_value=("left", self.iris, self.sigma)):
            return profile.review(raw, self.track, dict(fps=24), self.gap)

    def test_missing_profile_requires_an_independent_signal(self):
        self.assertTrue(profile.use_profile(self.track, self.slate))
        self.assertFalse(agreement.comparison(profile.pair(self.track))["usable"])
        self.assertNotIn("usable", agreement.front_evidence(profile.pair(self.track)))
        result = self.review()
        self.assertTrue(result["usable"], result["reasons"])
        self.assertEqual(result["tracked"], [72, 0])
        self.assertEqual(result["profile"]["tracked"], 72)
        self.assertEqual(len(result["profile"]["timing"]), 1)
        self.track["points"][12:18, 1] = 0.
        self.assertFalse(profile.use_profile(self.track, self.slate))

    def test_disagreeing_lids_and_missing_syllables_are_rejected(self):
        self.iris[20:23] = 2.
        self.assertIn("blink", str(self.review()["reasons"]))
        self.iris[:] = 12.
        self.gap[28:38, 1] = 0.
        self.assertIn("Missing profile", str(self.review()["reasons"]))

    def test_bad_front_cannot_be_rescued(self):
        self.track["points"][:16, 0] = np.nan
        result = self.review()
        self.assertFalse(result["usable"])
        self.assertIn("Panel 1", str(result["reasons"]))

    def test_paired_peak_check_uses_complete_margin_tracks(self):
        # Both views show the same sustained opening, but pick different
        # ends as their largest sample. Both crests remain directly visible.
        front = np.array([0]*10+[6, 12, 19, 18, 17, 17, 17, 17.5, 18, 17, 9, 3]+[0]*12, float)
        side = front.copy()
        side[12], side[18] = 18, 19
        data = np.column_stack((front, side))
        peaks = [np.array([12]), np.array([18])]
        sigma = np.full(data.shape, .65)
        proof = profile.profile_samples(data, sigma, peaks, 24)
        self.assertTrue(proof["usable"], proof)
        self.assertEqual(proof["panels"][0]["peaks"], [[12, 12]])
        self.assertEqual(proof["panels"][1]["peaks"], [[18, 18]])
        # Change only a release between the peaks. The peak times are
        # identical but a real closing and reopening must still be caught.
        data[15:17, 1] = 0.
        self.assertFalse(profile.profile_samples(data, sigma, peaks, 24)["usable"])

    def test_pair_refuses_uncertain_edges_missing_peaks_and_delays(self):
        peaks = [np.array([12, 21, 33, 47, 54])]*2
        sigma = np.full_like(self.gap, .5)
        for offset in (-2, 2):
            x = self.gap.copy()
            x[:, 1] = np.roll(x[:, 1], offset)
            self.assertFalse(profile.profile_samples(x, sigma, peaks, 24)["usable"])
        self.assertFalse(profile.profile_samples(self.gap, sigma*10, peaks, 24)["usable"])
        with self.assertRaises(ValueError):
            profile.profile_samples(self.gap, sigma[:24], peaks, 24)
        with self.assertRaises(ValueError):
            profile.profile_samples(self.gap, sigma*np.nan, peaks, 24)
        self.gap[28:38, 1] = 0.
        self.assertFalse(profile.profile_samples(self.gap, sigma, peaks, 24)["usable"])
