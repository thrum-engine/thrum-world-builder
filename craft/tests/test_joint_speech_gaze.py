import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from thrum_pipeline.sculpt.joint.speech import learn, perform
from thrum_pipeline.sculpt.joint.speech.__main__ import check_recordings


class GazeTests(unittest.TestCase):
    def test_partial_closure_stays_when_the_film_still_resolves_the_lids(self):
        psi = np.zeros((30, 383))
        psi[13:16, :2] = -4
        lids = np.zeros((30, 2, 7, 2, 2))
        lids[..., 1, 1] = 18
        lids[13:16, :, :, 1, 1] = 7
        lids[13:16, 1] = np.nan  # only one eye is clearly seen
        with patch.object(perform, "rows", return_value=np.eye(2, 383)):
            kept, shut = perform.blinks(psi, lids=lids)
            self.assertEqual(shut, [])
            np.testing.assert_array_equal(kept, psi)
            lids[14] = np.nan
            closed, shut = perform.blinks(psi, lids=lids)
            self.assertEqual(len(shut), 1)
            np.testing.assert_array_equal(closed, 0)

    def test_bad_eye_track_cannot_replace_the_live_one(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "test.wav").write_bytes(b"sample")
            (folder / "test.bin").write_bytes(bytes(8))
            face = {"file": "test.bin", "numbers": 1, "samples": 1}
            book = {"takes": [{"file": "test.wav", "face": face}]}
            check_recordings(book, folder)
            for track in ([], [[0, 0]], [[0, 0, np.nan]], [[0, 2, 3], [0, 4, 5]]):
                face["gaze"] = track
                with self.assertRaisesRegex(ValueError, "gaze"):
                    check_recordings(book, folder)
            face["gaze"] = [[-0.1, 1., 0.], [0, 0, 0]]
            check_recordings(book, folder)

    def test_offsets_are_per_eye_and_removed_at_rest(self):
        baseline = np.array([[-7., 13.], [3., 11.]])
        eyes = np.broadcast_to(baseline, (24, 2, 2)).copy()
        eyes[12:] += [4., -3.]
        angles = perform.eye_motion(np.radians(eyes), slice(1, 6), [])
        np.testing.assert_allclose(angles[0], [0, 0], atol=1e-5)
        np.testing.assert_allclose(angles[-1], [4, 3], atol=1e-5)

    def test_bad_readings_and_blinks_are_bridged(self):
        motion = np.zeros((24, 2, 2))
        motion[3] = np.nan
        motion[12:15] = np.radians(30)
        angles = perform.eye_motion(motion, slice(1, 6), [13])
        np.testing.assert_array_equal(angles, 0)
        self.assertIsNone(perform.eye_motion(motion, slice(2, 4), []))
        self.assertEqual(perform.gaze_track(np.arange(4), None), {})

    def test_track_requires_one_pair_per_increasing_time(self):
        for times in ([1., 1.], [1., 0.], [np.nan, 1.], [0.]):
            with self.assertRaises(ValueError):
                perform.gaze_track(np.array(times), np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            perform.eye_motion(np.zeros((12, 1, 2)), slice(1, 6), [])

    def test_second_voice_uses_the_same_clock_for_head_and_eyes(self):
        t = np.linspace(-.5, 2.5, 73)
        clip = {"clip": "recording", "at": t, "map": t, "blinks": [], "psi": np.zeros((len(t), 4)),
                "head": np.column_stack((t, t, t)), "eyes": np.column_stack((t, -t))}
        timing = (np.array([0., .5, 1.]), np.array([0., .8, 2.]))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "new.face.bin"
            row = learn.Learned.at_the_pace_of(None, {"seconds": 1.}, clip, timing, path)
            data = np.fromfile(path, dtype="<i2").reshape(-1, 7)
            samples = np.array(row["gaze"])
            np.testing.assert_allclose(data[:, -3] * row["turn"], samples[:, 1], atol=row["turn"])
            np.testing.assert_allclose(samples[:, 1], -samples[:, 2])
            self.assertAlmostEqual(np.interp(.5, samples[:, 0], samples[:, 1]), .8, places=4)
            del clip["eyes"]
            old = learn.Learned.at_the_pace_of(None, {"seconds": 1.}, clip, timing, path)
            self.assertNotIn("gaze", old)
            np.testing.assert_array_equal(data.ravel(), np.fromfile(path, dtype="<i2"))
