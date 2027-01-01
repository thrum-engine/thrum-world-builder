"""Source exposure times and interruptible head measurement."""
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from thrum_pipeline.sculpt.joint import film_reader
from thrum_pipeline.sculpt.joint.speech import perform


class Camera(unittest.TestCase):
    def test_signed_guide_keeps_camera_clock_through_a_plosive(self):
        n = 48
        data = dict(psi=np.zeros((n, 4)), gaze=np.zeros((n, 2, 2)), turn=np.tile(np.eye(3), (n,1,1)))
        clock = np.arange(n) / perform.RATE - perform.BEFORE
        # The independent sound estimate would stretch the second half.
        estimate = np.interp(clock, [-.5, 0., 1., 1.5], [-.5, .02, 1.087, 1.587])
        turns = np.arange(3*n).reshape(n,3)
        with patch.object(perform, "in_time", return_value=(estimate, clock, -.03, "timing")), \
             patch.object(perform, "head", return_value=turns), \
             patch.object(perform, "blinks", return_value=(data["psi"], [18])), \
             patch.object(perform, "lids_free", side_effect=lambda a,b:a), \
             patch.object(perform, "settled", side_effect=lambda k,t:(t,"")) as settled:
            args = (data, {}, perform.BEFORE, 5., "test", lambda s:None)
            mine, at, _, actual, _, shut = perform.timed_frames(*args, camera_clock=True)
            np.testing.assert_array_equal(mine, np.arange(n))
            np.testing.assert_array_equal(at, clock)
            np.testing.assert_array_equal(actual, turns)
            self.assertEqual(shut, [18])
            settled.assert_not_called()
            self.assertTrue(np.allclose(perform.timed_frames(*args)[1], estimate))
            settled.assert_called_once()

    def test_interruption_resumes_only_identical_exposures(self):
        with TemporaryDirectory() as home:
            folder, crop = Path(home), np.ones((35, 3))
            clip = folder / 'source.mp4'
            clip.write_bytes(b'film1')
            buf = np.arange(len(crop)*2,dtype=np.int16).reshape(len(crop),2)
            a = film_reader.Parts(folder, clip, crop, 'mps')
            self.assertEqual(a.read(buf), 0)
            a.save(buf,0)
            a.file(24).write_bytes(b'incomplete')
            b = film_reader.Parts(folder, clip, crop, 'mps')
            read = np.zeros_like(buf)
            self.assertEqual(b.read(read),24)
            np.testing.assert_array_equal(read[:24],buf[:24])
            b.save(buf,24)
            c = film_reader.Parts(folder, clip, crop, 'mps')
            self.assertEqual(c.read(read),len(buf))
            np.testing.assert_array_equal(read,buf)
            self.assertEqual(film_reader.Parts(folder,clip,crop,'cuda').read(read),0)
            self.assertEqual(film_reader.Parts(folder,clip,crop*2,'mps').read(read),0)
            clip.write_bytes(b'film2')
            self.assertEqual(film_reader.Parts(folder,clip,crop,'mps').read(read),0)
            c.done()
            self.assertFalse(c.file(0).exists())
