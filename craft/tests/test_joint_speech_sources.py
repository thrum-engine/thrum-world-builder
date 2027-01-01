"""Reusing an id must never silently attach new words to an old take."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from thrum_pipeline.sculpt.joint.speech import __main__ as build, voices


class RecordedSources(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.stem = self.root / "news_01"
        self.note = self.stem.with_suffix(".json")
        self.wav = self.stem.with_suffix(".wav")
        self.speaker = self.root / "first.json"
        self.speaker.write_text("first speaker")
        self.request = dict(out=str(self.stem), print=str(self.speaker), text="Ready?", dials={"warm": 1}, seed=2)
        self.note.write_text(json.dumps({**self.request, "same": .84}))
        voices.store(self.wav, np.linspace(0, .1, 200), 16000)

    def test_existing_take_needs_no_voice_model(self):
        with patch.object(voices, "zonos") as model:
            self.assertEqual(voices.speak([self.request]), set())
            model.assert_not_called()

    def test_stale_words_seed_mood_and_stress_are_replaced(self):
        for field, value in [("text", "Go."), ("seed", 3), ("dials", {}), ("spans", [[0, 3, {"stress": 1}]])]:
            with self.subTest(field=field), patch.object(voices, "zonos") as model:
                job = {**self.request, field: value}
                self.assertEqual(voices.speak([job], lambda _: None), {str(self.stem)})
                self.assertEqual(model.call_args.args[1], [{**job, "print_hash": voices.print_hash(job)}])
                self.assertFalse(voices.same_recording(job))

    def test_same_voice_name_new_print(self):
        self.note.write_text(json.dumps({**self.request, "print_hash": voices.print_hash(self.request)}))
        self.assertTrue(voices.same_recording(self.request))
        self.speaker.write_text("revised")
        self.assertFalse(voices.same_recording(self.request))

    def test_truncated_wav_or_absent_description_is_not_a_recording(self):
        self.wav.write_bytes(self.wav.read_bytes()[:-10])
        self.assertFalse(voices.same_recording(self.request))
        self.note.unlink()
        self.assertFalse(voices.same_recording(self.request))
        self.note.write_text("{")
        self.assertFalse(voices.same_recording(self.request))

    def test_rebuild_keeps_unaffected_lines_and_observes_new_mood_settings(self):
        cast = {"lines": {"one": {"mood": "calm", "text": "OK."}, "two": {"mood": "sad", "text": "Hm."}},
                "moods": {"calm": {"breath": 1}, "sad": {"breath": 2}}}
        with patch.object(build, "HOME", self.root), patch.object(build, "CAST", cast):
            book = {"takes": [dict(id=k, voice="first", cue=build.cue("first", k)) for k in cast["lines"]]}
            self.assertEqual(build.changed(book, set()), set())
            cast["moods"]["sad"]["breath"] = 1
            self.assertEqual(build.changed(book, set()), {"two"})
            cast["lines"]["one"]["text"] = "Fine."
            self.assertEqual(build.changed(book, set()), {"one", "two"})

    def test_external_take_replaces_the_synthesized_line(self):
        cast = {"lines": {"one": {"mood": "calm", "text": "OK."}}, "moods": {"calm": {}}}
        with patch.object(build, "HOME", self.root), patch.object(build, "CAST", cast):
            book = {"takes": [dict(id="one", voice="first", cue=build.cue("first", "one"))]}
            (self.root / "takes").mkdir()
            (self.root / "takes" / "one-first.wav").write_bytes(self.wav.read_bytes())
            (self.root / "takes" / "one-first.words.json").write_text('{"text": "Okay."}')
            self.assertEqual(build.changed(book, set()), {"one"})

    def test_old_book_compares_text_and_mood(self):
        cast = {"lines": {"one": {"mood": "calm", "text": "OK."}}}
        with patch.object(build, "HOME", self.root), patch.object(build, "CAST", cast):
            book = {"takes": [dict(id="one", voice="first", text="OK.", mood="calm")]}
            self.assertEqual(build.changed(book, set()), set())
            cast["lines"]["one"]["text"] = "No."
            self.assertEqual(build.changed(book, set()), {"one"})
