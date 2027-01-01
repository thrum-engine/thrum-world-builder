from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from thrum_pipeline.sculpt.joint.mocap import library


class Contract(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.source=self.root/"stage"
        self.source.mkdir()
        self.movie=self.source/"turn-02.mp4"
        self.movie.write_bytes(b"placeholder for planning only")
        self.movie.with_suffix(".json").write_text("{}")
        self.index=self.source/"takes.json"
        self.row=dict(kind="act",film="turn-02")
        self.change()

    def change(self,**other):
        self.index.write_text(json.dumps(dict(format="multiview-1",clips={"Turn":self.row|other})))

    def read(self):
        return library.available(self.root,"test-v1","stage")

    def test_paired_by_default(self):
        self.assertEqual(self.read(),{"Turn":self.row|dict(paired=True)})
        self.change(kind="cycle")
        self.assertTrue(self.read()["Turn"]["paired"])
        self.change(kind="still")
        self.assertTrue(self.read()["Turn"]["paired"])

    def test_incomplete_capture_masks_legacy(self):
        (self.root/"films.json").write_text(json.dumps({"stage":{"Turn":self.row}}))
        self.movie.with_suffix(".json").unlink()
        with self.assertRaisesRegex(ValueError,"Missing multi-view input"):
            self.read()

    def test_cannot_opt_out_or_mix_performances(self):
        for row in [dict(paired=False),dict(also=["turn-side"]),dict(lo=1),dict(kind="wrong"),
                    dict(cycles=2),dict(film="../outside"),dict(kind="cycle",hold=.4)]:
            self.change(**row)
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.read()
