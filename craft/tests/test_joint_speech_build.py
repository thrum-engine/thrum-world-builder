import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from thrum_pipeline.sculpt.joint.speech import words
from thrum_pipeline.sculpt.joint.speech.__main__ import recorded, recording


class SpeechBuild(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name) / "speaker"
        self.folder.mkdir()
        self.book = self.folder / "speech.json"
        self.book.write_text("before")
        self.sound = self.folder / "line.wav"
        self.sound.write_bytes(b"old")

    @staticmethod
    def index(stage, *files):
        (stage / "speech.json").write_text(json.dumps({"takes": [{"file": name} for name in files]}))

    def test_face_failure_does_not_remove_the_current_recording(self):
        with self.assertRaisesRegex(ValueError, "fit"):
            with recording(self.folder) as stage:
                self.index(stage, "line.wav")
                (stage / "line.wav").write_bytes(b"new")
                raise ValueError("fit failed")
        self.assertEqual(self.sound.read_bytes(), b"old")
        self.assertEqual(self.book.read_text(), "before")
        self.assertEqual(list(self.folder.parent.iterdir()), [self.folder])

    def test_incomplete_index_cannot_replace_the_last_set(self):
        for files, error in (((), ValueError), (("missing.wav",), FileNotFoundError)):
            with self.subTest(files=files), self.assertRaises(error):
                with recording(self.folder) as stage:
                    self.index(stage, *files)
            self.assertEqual(self.book.read_text(), "before")

    def test_partial_recording_keeps_other_tracks(self):
        with recording(self.folder) as stage:
            self.index(stage, "line.wav", "more.wav")
            (stage / "more.wav").write_bytes(b"new")
            (stage / "more.face.bin").write_bytes(b"motion")
        self.assertEqual(len(json.loads(self.book.read_text())["takes"]), 2)
        self.assertEqual(self.sound.read_bytes(), b"old")
        self.assertEqual((self.folder / "more.face.bin").read_bytes(), b"motion")
        self.assertEqual((self.folder / "more.wav").read_bytes(), b"new")

    def test_missing_dictionary_is_distinguished_from_an_unknown_word(self):
        self.addCleanup(words.dictionary.cache_clear)
        path = self.folder / "english.dict"
        with patch.object(words, "CMU", path):
            words.dictionary.cache_clear()
            with self.assertRaisesRegex(FileNotFoundError, "english.dict"):
                words.sounds_of("abracadabra")
            path.write_text("# comment\n\nabracadabra AE1 B R AH0\nabracadabra(2) X\n")
            words.dictionary.cache_clear()
            self.assertEqual(words.sounds_of("Abracadabra"), ("AE1", "B", "R", "AX"))
            with self.assertRaises(KeyError):
                words.sounds_of("notaword")

    def test_new_audio_cannot_inherit_an_old_face_by_accident(self):
        face = {"file": "line.face.bin", "numbers": 2, "samples": 1}
        (self.folder / face["file"]).write_bytes(bytes(10))
        book = {"takes": [{"file": "line.wav", "face": face}]}
        for data, error in ((None, FileNotFoundError), (bytes(8), ValueError), (bytes(12), ValueError)):
            with self.subTest(data=data), self.assertRaises(error):
                with recording(self.folder) as stage:
                    (stage / "speech.json").write_text(json.dumps(book))
                    (stage / "line.wav").write_bytes(b"new")
                    if data is not None:
                        (stage / face["file"]).write_bytes(data)
            self.assertEqual(self.sound.read_bytes(), b"old")
            self.assertEqual(self.book.read_text(), "before")

    def test_reuse_requires_the_whole_cast_and_intact_listening_clips(self):
        self.assertFalse(recorded(self.folder, ["first"], ["line"]))
        track = self.folder / "hear.face.bin"
        book = {"voices": {"first": {}}, "takes": [{"id": "line", "voice": "first", "file": "line.wav"}],
                "hears": [{"file": track.name, "numbers": 2, "samples": 2}]}
        self.book.write_text(json.dumps(book))
        self.assertFalse(recorded(self.folder, ["first"], ["line"]))
        track.write_bytes(bytes(20))
        self.assertTrue(recorded(self.folder, ["first"], ["line"]))
        self.assertFalse(recorded(self.folder, ["first"], ["line", "more"]))
        self.assertFalse(recorded(self.folder, ["first", "second"], ["line"]))
        self.sound.write_bytes(b"")
        self.assertFalse(recorded(self.folder, ["first"], ["line"]))


if __name__ == "__main__":
    unittest.main()
