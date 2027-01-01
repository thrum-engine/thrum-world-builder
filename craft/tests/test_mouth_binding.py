"""A change in the tooth contact region must not invalidate the photographed lips."""
import base64
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import mouth_binding as binding


class BindingTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.path = Path(self.home.name)
        offsets = np.array([[8, -9, 0], [1, 0, -4]], dtype="<i2")
        self.shape = dict(count=2, unit=2.e-7, move=base64.b64encode(offsets.tobytes()).decode())
        self.portrait = self.path / "portrait.json"
        self.portrait.write_text(json.dumps(dict(shape=self.shape, level=[.001])))
        self.cast([31, 16])

    def cast(self, ids):
        table = dict(type="uint32", shape=[len(ids)], at=12)
        about = dict(character="first", vertices=64, arrays={"vertex": table})
        (self.path/"fitted.json").write_text(json.dumps(about))
        (self.path/"fitted.bin").write_bytes(bytes(12)+np.array(ids, dtype="<u4").tobytes())

    def test_records_original_indices_once_even_when_the_count_stays_the_same(self):
        self.assertTrue(binding.preserve(self.path, "first", lambda *a: None))
        self.cast([17, 31])
        self.assertFalse(binding.preserve(self.path, "first"))
        fitted = json.loads(self.portrait.read_text())
        self.assertEqual(fitted["level"], [.001])
        self.assertEqual(fitted["shape"], dict(self.shape, body=64, character="first", vertex=[31, 16]))

    def test_no_guess_when_the_source_has_already_changed(self):
        original = self.portrait.read_bytes()
        self.assertFalse(binding.preserve(self.path, "second", lambda *a: None))
        self.cast([30,31,32])
        self.assertFalse(binding.preserve(self.path, "first", lambda *a: None))
        self.assertEqual(self.portrait.read_bytes(), original)

    def test_tables_must_be_one_to_one(self):
        for bad in ([2,2], [-1,0], [0,64], [1], [1,2.5]):
            with self.assertRaises(ValueError):
                binding.bind(self.shape, "first", 64, bad)
        with self.assertRaises(ValueError):
            binding.bind(dict(self.shape, move="AAAA"), "first", 64, [0,1])

    def test_no_photograph_is_a_valid_first_build(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(binding.preserve(Path(d), "first"))
