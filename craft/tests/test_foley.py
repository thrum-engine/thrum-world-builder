"""Small offline replay fixtures for generated environmental sounds."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from thrum_pipeline.foley import VOICES, build, install, verify

RECIPES = Path(__file__).resolve().parents[1] / "examples" / "foley"


class TestFoley(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bank = self.root / "build"
        self.game = self.root / "assets" / "sounds"
        self.recipe = json.loads((RECIPES / "covered_walk.json").read_text())

    def test_seed_stability_voice_layers_takes_and_projected_levels(self):
        first = build(self.recipe, self.bank)
        self.assertEqual(4, len(first["cues"]))
        self.assertEqual(4, len({c["sha256"] for c in first["cues"].values()}))
        self.assertEqual(first, verify(self.bank))
        self.assertLess(first["cues"]["shelter"]["seam_dbfs"], -56)
        self.assertTrue(all(c["onset_ms"] < 15 for c in first["cues"].values()))
        self.assertLess(first["mixes"]["passage"]["peak_dbfs"], -1)
        for folder, name, channels in [("sounds", "shelter", 1), ("preview", "passage", 2)]:
            with wave.open(str(self.bank / folder / f"{name}.wav")) as source:
                self.assertEqual((48000, 2, channels), (source.getframerate(), source.getsampwidth(), source.getnchannels()))
        self.recipe["cues"].reverse()
        second = build(self.recipe, self.bank)
        self.assertEqual(second["cues"], first["cues"])
        self.assertEqual(second["mixes"], first["mixes"])
        self.recipe["seed"] += "-new"
        third = build(self.recipe, self.bank)
        for key in first["cues"]:
            self.assertNotEqual(first["cues"][key]["sha256"], third["cues"][key]["sha256"])

    def test_all_builtin_sources_and_unrelated_extensions(self):
        recipe = json.loads((RECIPES / "lowwater.json").read_text())
        self.assertEqual(set(VOICES), {c["voice"] for c in recipe["cues"]})
        # Short variants exercise every instrument without rendering the long listening reel.
        for item in recipe["cues"]:
            item["seconds"] = min(item["seconds"], .69)
        recipe.pop("mixes")
        result = build(recipe, self.bank)
        self.assertEqual(len(result["cues"]), 30)
        for cue in result["cues"].values():
            self.assertLess(cue["peak_dbfs"], -2)
            self.assertGreater(cue["rms_dbfs"], -45)

        def example(n, rng, *, grit=.5):
            return rng.uniform(-grit, grit, n)

        custom = {**VOICES, "example": example}
        recipe["cues"] = [{"id": "test", "voice": "example", "seconds": .35, "level": -21, "volume": .45}]
        self.assertIn("test", build(recipe, self.bank, voices=custom)["cues"])
        with self.assertRaisesRegex(ValueError, "Unknown voice"):
            build(recipe, self.bank)

    def test_invalid_recipe_does_not_write(self):
        for override in ({"id": "../escape"}, {"takes": 3.2}, {"seconds": -1}, {"volume": 2},
                         {"level": float("nan")}, {"voice": "unknown"}, {"params": {"density": .88}},
                         {"params": {"surface": "none"}}, {"unrecognized": True}):
            bad = copy.deepcopy(self.recipe)
            bad["cues"][1].update(override)
            with self.subTest(override=override), self.assertRaises(ValueError):
                build(bad, self.bank)
        self.recipe["cues"].append(self.recipe["cues"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build(self.recipe, self.bank)
        self.assertFalse(self.bank.exists())

    def test_hash_gate_stale_take_cleanup_and_edited_recordings(self):
        build(self.recipe, self.bank)
        install(self.bank, self.game)
        self.assertEqual(len(list(self.game.iterdir())), 4)
        own = self.game / "unrelated.wav"
        own.write_bytes(b"other artist")
        self.recipe["cues"][1]["takes"] = 2
        self.recipe["mixes"][0]["tracks"].pop()
        build(self.recipe, self.bank)
        install(self.bank, self.game)
        self.assertFalse((self.game / "pavers_3.wav").exists())
        self.assertEqual(own.read_bytes(), b"other artist")

        modified = self.game / "pavers_2.wav"
        modified.write_bytes(b"a different take")
        unchanged = self.game / "shelter.wav"
        before = unchanged.read_bytes()
        self.recipe["seed"] += "-changed"
        build(self.recipe, self.bank)
        with self.assertRaisesRegex(ValueError, "Preserving edited"):
            install(self.bank, self.game)
        self.assertEqual(modified.read_bytes(), b"a different take")
        self.assertEqual(before, unchanged.read_bytes())
        (self.bank / "sounds" / "pavers_1.wav").write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
            verify(self.bank)

    def test_silent_nonfinite_or_clipped_mixes_fail_before_export(self):
        def silent(n, rng, *, foliage=.5):
            return np.zeros(n)

        def broken(n, rng, *, foliage=.5):
            return np.full(n, np.nan)

        for source in (silent, broken):
            with self.assertRaisesRegex(ValueError, "Invalid source"):
                build(self.recipe, self.bank, voices={**VOICES, "wind": source})
        self.recipe["mixes"][0]["tracks"] = [{"cue": "shelter"}] * 100
        with self.assertRaisesRegex(ValueError, "Would clip"):
            build(self.recipe, self.bank)
        self.assertFalse(self.bank.exists())
