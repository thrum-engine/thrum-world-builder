"""Only labelled, checked head and tooth frames can reach the expression fit."""
from pathlib import Path
import tempfile
import json
import unittest
from unittest.mock import patch

from PIL import Image

from thrum_pipeline.sculpt.joint import performance_refs as refs


class HeadArchive:
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "derived"
        self.sheets = refs.selected(self.root)
        self.mock = patch("thrum_pipeline.sculpt.joint.expression_library.PICTURED", {"laugh": "Laugh"})
        self.mock.start()
        self.addCleanup(self.mock.stop)
        self.sheet("face", ["teeth", "mouth_open_left", "other"])
        self.sheet("expressions", ["feel_neutral", "feel_laugh"])

    def sheet(self, name, keys):
        folder = self.sheets[name]
        folder.mkdir(exist_ok=True)
        data = dict(sheet=name, width=len(keys)*104, height=152,
                    fields=[dict(id=k, x=104*i, y=0, w=103+i, h=151-i) for i, k in enumerate(keys)])
        (folder / f"order_{name}.json").write_text(json.dumps(data))
        Image.new("RGB", (data["width"], data["height"]), (55, 55, 55)).save(folder / f"{name}.png")
        self.grade(name)

    def grade(self, name, key=None):
        fails = [dict(field=key, ok=False, meaning="occluded")] if key else []
        (self.sheets[name] / f"{name}_check.json").write_text(json.dumps(dict(ok=not fails, checks=fails)))


class CheckedCells(HeadArchive, unittest.TestCase):
    def build(self):
        return refs.prepare("test-student", self.sheets, self.out)

    def test_bad_optional_dental_view_is_excluded_and_rebuild_has_own_key(self):
        self.grade("face", "mouth_open_left")
        dest = self.build()
        self.assertEqual(self.build(), dest)
        keys = [p.stem for p in (dest / "test-student").glob("*.png")]
        self.assertEqual(len(keys), 6)
        self.assertIn("test-student_bared_front", keys)
        self.assertNotIn("test-student_open_left45", keys)
        self.assertNotIn("test-student_other", keys)
        for k in ("neutral", "laugh"):
            with Image.open(dest / "test-student" / f"test-student_{k}.png") as image:
                self.assertEqual(image.size, (103, 150))
        self.grade("face")
        self.assertNotEqual(self.build(), dest)

    def test_missing_essential_view_stops_before_writing(self):
        for sheet, key in (("face", "teeth"), ("expressions", "feel_laugh"), ("face", "unknown")):
            self.grade(sheet, key)
            with self.assertRaises(ValueError):
                self.build()
            self.grade(sheet)
            self.assertFalse(self.out.exists())

    def test_damaged_cache_is_not_silently_accepted(self):
        (self.build() / "picks.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Damaged"):
            self.build()

    def test_selection_is_limited_to_named_accepted_runs(self):
        selection = self.root / "accepted.json"
        selection.write_text(json.dumps(dict(face="take-7", expressions="take-1", other="ignore")))
        self.assertEqual(refs.selected(self.root), {k: self.root / k / run for k, run in (("face", "take-7"), ("expressions", "take-1"))})
        selection.write_text(json.dumps(dict(face="../take-8", expressions="take-1")))
        with self.assertRaises(ValueError):
            refs.selected(self.root)
