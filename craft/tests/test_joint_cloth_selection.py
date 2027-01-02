import json
from pathlib import Path
import tempfile
import unittest

from thrum_pipeline.sculpt.joint.clothing.trial import examples, loose, selected_moves


class MovementSelection(unittest.TestCase):
    clips = {"stand": 1, "walk": 2, "sitdown": 3, "sit": 4}

    def test_page_spelling_is_accepted(self):
        self.assertEqual(selected_moves(self.clips, ["SitDown"]), {"stand": 1, "sitdown": 3})

    def test_typo_cannot_pass_by_testing_standing_only(self):
        with self.assertRaisesRegex(ValueError, "sitdwon"):
            selected_moves(self.clips, ["Walk", "SitDwon"])

    def test_full_suite_keeps_order_and_contents(self):
        self.assertEqual(list(selected_moves(self.clips, None).items()), list(self.clips.items()))


class GarmentSelection(unittest.TestCase):
    def test_latest_available_loose_garment_for_each_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(examples(base), [])
            for actor in ("a-b", "a-b-v2", "a-b-v10", "c-v1", "c-v3"):
                folder = base / actor
                folder.mkdir()
                (folder / "outfit.json").write_text("{}")
            (base / "c-v3/wardrobe.json").write_text(json.dumps({"sets": [{"id": "sport", "kind": "tight"}]}))
            self.assertEqual(examples(base), ["a-b-v10", "c-v1"])
            self.assertEqual(examples(base, "dress"), [])
            (base / "c-v3/wardrobe.json").write_text(json.dumps({"sets": [{"id": "dress", "kind": "loose"}]}))
            self.assertEqual(examples(base, "dress"), ["c-v3"])
            self.assertEqual(loose(base / "c-v1", "casual")[0]["file"], "outfit")
