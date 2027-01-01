"""Motion sources, cache dependencies and contact limits, with no paid services or artist data."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from thrum_pipeline.sculpt.joint.mocap import fit, look, track
from thrum_pipeline.sculpt.joint.mocap.landing import bounded_step
from thrum_pipeline.sculpt.joint.mocap.recording import current, measurement, solution, writing


class Recording(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.movie = self.root / "gesture.mp4"
        self.movie.write_bytes(b"first")
        self.seen = self.root / "seen.npz"
        self.floor = self.root / "floor.npy"

    def test_motion_belongs_to_a_library_and_can_fit_a_different_body(self):
        wave = {"Wave": {"film": "demo_wave", "kind": "act"}}
        (self.root / "films.json").write_text(json.dumps({"demo": wave, "long-name": {}}))
        with patch.object(fit, "HOME", self.root):
            self.assertEqual(fit.recordings("long-name-v2"), ("long-name", {}))
            self.assertEqual(fit.recordings("long-name-v2", "demo"), ("demo", wave))
            with self.assertRaisesRegex(ValueError, "missing"):
                fit.recordings("long-name-v2", "missing")

    def test_spoken_lines_belong_to_the_speaker(self):
        body = {"Talk": {"kind": "act", "film": "speech_gestures"}}
        all_clips = {**body, "SayHello": {"kind": "act", "film": "greeting"},
                     "Line": {"line": "answer", "kind": "act", "film": "answer"}}
        (self.root / "films.json").write_text(json.dumps({"demo": all_clips}))
        with patch.object(fit, "HOME", self.root):
            self.assertEqual(fit.recordings("demo-v10", "demo")[1], all_clips)
            self.assertEqual(fit.recordings("another-model-v3", "demo")[1], body)

    def test_retake_same_bytesize_same_mtime_needs_fresh_observations(self):
        before = self.movie.stat()
        np.savez(self.seen, recording=measurement(self.movie), pose=[1])
        with patch.object(look, "film") as read:
            self.assertEqual(look.look(self.movie, self.seen)["pose"][0], 1)
            read.assert_not_called()
        self.movie.write_bytes(b"other")
        os.utime(self.movie, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertFalse(current(self.seen, "recording", measurement(self.movie)))
        with patch.object(look, "film", side_effect=ValueError("new read")), self.assertRaisesRegex(ValueError, "new read"):
            look.look(self.movie, self.seen, only_hands=True)

    def test_stale_floor_cannot_follow_a_retake(self):
        np.save(self.floor, {"recording": "old", "horizon": -123, "drift": [7]})
        np.savez(self.seen, recording=measurement(self.movie))
        with patch.object(look, "film", return_value=(np.zeros((2, 1, 1, 3)), 24)) as film, \
                patch.object(track.floor, "read", return_value={"horizon": 42}), \
                patch.object(track.floor, "drift", return_value={"drift": [0]}):
            for _ in range(2):
                _, floor = track.see(self.movie, self.root)
                self.assertEqual(floor, {"horizon": 42, "drift": [0]})
            film.assert_called_once()

    def test_missing_legacy_and_incomplete_observations_are_not_reused(self):
        for run in (lambda: None, lambda: np.savez(self.seen, pose=[0, 1]), lambda: self.seen.write_bytes(b"PK\x03\x04")):
            run()
            self.assertFalse(current(self.seen, "recording", measurement(self.movie)))

    def test_failed_write_preserves_the_previous_complete_take(self):
        self.seen.write_bytes(b"previous")
        with self.assertRaisesRegex(RuntimeError, "aborted"):
            with writing(self.seen) as stream:
                stream.write(b"partial")
                raise RuntimeError("aborted")
        self.assertEqual(self.seen.read_bytes(), b"previous")
        self.assertFalse(list(self.root.glob(".seen*")))

    def test_retrim_and_changed_primary_angle_invalidate_the_fit(self):
        stamp = measurement(self.movie)
        f = self.root / "found.npz"
        f.write_bytes(b"old")
        a = solution(stamp, kind="cycle", first=self.root)
        for args in ({"kind": "act"}, {"kind": "cycle", "lo": 1}, {"kind": "cycle", "hi": 99}):
            self.assertNotEqual(a, solution(stamp, first=self.root, **args))
        f.write_bytes(b"new")
        self.assertNotEqual(a, solution(stamp, kind="cycle", first=self.root))

    def test_lost_pose_is_reported_before_attempting_to_centre_hands(self):
        with patch.object(look, "film", return_value=(np.zeros((2, 4, 4, 3)), 24)), \
                patch.object(look, "body", return_value={"pose": np.full((2, 33, 3), np.nan)}), \
                self.assertRaisesRegex(ValueError, "no person"):
            look.look(self.movie, self.seen)


class JointLimit(unittest.TestCase):
    def test_constrained_angles_keep_other_joint_equations_satisfied(self):
        # The second pose can bend freely. The first would hyperextend the
        # knee, so hip and ankle have to share the correction.
        A = torch.tensor([[[4., 1., 0.], [1., 3., 1.], [0., 1., 2.]]], dtype=torch.float64).repeat(2, 1, 1)
        rhs = torch.tensor([[[1.], [-3.], [0.]], [[1.], [3.], [0.]]], dtype=A.dtype)
        lower = torch.tensor([-.15, -.15], dtype=A.dtype)
        x = bounded_step(A, rhs, 1, lower)
        self.assertAlmostEqual(float(x[0, 1]), -.15)
        torch.testing.assert_close(x[1], torch.linalg.solve(A[1], rhs[1])[:, 0])
        residual = (A @ x[:, :, None] - rhs)[:, :, 0]
        torch.testing.assert_close(residual[:, [0, 2]], torch.zeros((2, 2), dtype=A.dtype))
        self.assertGreater(float(residual[0, 1]), 0)

    def test_many_leg_shapes_match_a_reduced_solve(self):
        gen = torch.Generator().manual_seed(1)
        J = torch.randn((200, 9, 7), generator=gen, dtype=torch.float64)
        A = J.mT @ J + 1e-6 * torch.eye(7, dtype=J.dtype)
        force = torch.randn((200, 7, 1), generator=gen, dtype=A.dtype)
        lower = torch.full((len(A),), -.07, dtype=A.dtype)
        x = bounded_step(A, force, 3, lower)
        known = torch.linalg.solve(A, force)[..., 0]
        free = [0, 1, 2, 4, 5, 6]
        active = known[:, 3] < lower
        known[active, 3] = lower[active]
        P = A[active][:, free]
        target = force[active][:, free, 0] - P[:, :, 3] * lower[active, None]
        torch.testing.assert_close(x[active][:, free], torch.linalg.solve(P[:, :, free], target))
        torch.testing.assert_close(x[~active], known[~active])
        torch.testing.assert_close(x[:, 3], known[:, 3])
