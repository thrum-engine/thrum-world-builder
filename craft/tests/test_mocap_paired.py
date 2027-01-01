"""An unobserved action, a wrong calibration and a silent failure are different."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from thrum_pipeline.sculpt.joint.mocap import paired
from tests.test_mocap_multiview import camera


class MarkedRecording(unittest.TestCase):
    def setUp(self):
        self.sheet = dict(cameras=[camera(0),camera(90)],size=[1280,896])

    def test_equal_split(self):
        paired.cameras(self.sheet)
        with self.assertRaises(ValueError):
            paired.cameras(dict(self.sheet,size=[1278,896]))
        with self.assertRaises(ValueError):
            paired.cameras(dict(self.sheet,cameras=[camera(0),camera(0)]))

    def test_no_evidence(self):
        film = dict(marks=np.full((2,9,4,6),np.nan),pose=np.full((2,9,33,3),np.nan),fps=24)
        result = paired.compare(self.sheet,film)
        self.assertEqual(result["ankles"],dict(valid=0,total=18))
        self.assertEqual(result["steps"]["same"]["left"]["front"], [])

    def test_replace_film_or_calibration(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            film = folder/'walk.mp4'
            film.write_bytes(b"first")
            sample = np.zeros((1,896,1280,3),np.uint8)
            empty = np.full((1,33,3),np.nan)
            with patch('thrum_pipeline.sculpt.joint.mocap.look.film', return_value=(sample,24)) as movie, \
                    patch('thrum_pipeline.sculpt.joint.mocap.look.body',return_value=dict(pose=empty,deep=empty)):
                paired.observations(film,folder,self.sheet)
                paired.observations(film,folder,self.sheet)
                self.assertEqual(movie.call_count,1)
                film.write_bytes(b"again")
                paired.observations(film,folder,self.sheet)
                self.assertEqual(movie.call_count,2)
                with self.assertRaises(ValueError):
                    paired.observations(film,folder,dict(self.sheet,size=[1280,898]))
