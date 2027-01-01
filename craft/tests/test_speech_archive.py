"""An animation recording must survive a new character build independently of the old rig."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io.wavfile import write

from thrum_pipeline.sculpt.joint.speech import archive, capture, perform, replay


class Recordings(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = self.home = Path(tmp.name)
        self.index = home / "speech.json"
        self.choice = home / "choices.json"
        self.book = home / "fresh"
        self.data = {"character": "a-b", "takes": [], "voices": {}, "hears": [{"old": True}]}
        self.options = []
        self.line("one", "Wait.")

    def line(self, who, words):
        # Only the length, file and initial sample matter for the guide fingerprint.
        f = self.home / (who + ".wav")
        write(f, 24000, np.r_[np.int16(len(self.options)+1), np.zeros(21000, np.int16)])
        guide = self.home / "guide.wav"
        perform.track(*perform.sound(f), guide)
        slate = self.home / (who + ".json")
        slate.write_text(json.dumps(dict(before=perform.BEFORE, fps=perform.RATE,
            voice_sha256=capture.digest(guide), views=[{}, {}], line=words)))
        film = self.home / (who + ".mp4")
        film.write_bytes(b"fixture, never played")
        self.options.append(dict(id="call", voice=who, movie=film.name, calibration=slate.name))
        self.choice.write_text(json.dumps(self.options))
        self.data["takes"].insert(0, dict(id="call", voice=who, text=words, file=f.name,
            sounds=[], face={"old": True}))
        self.data["voices"][who] = {"title": who}
        self.index.write_text(json.dumps(self.data))

    def with_cast(self):
        cast = self.home / "approved-v1"
        cast.mkdir(exist_ok=True)
        for name in ("head", "profile", "hair"):
            (cast/(name+".png")).write_bytes(name.encode())
        for option in self.options:
            slate = self.home / option["calibration"]
            info = json.loads(slate.read_text())
            info["master"] = cast.name
            info["views"] = [
                dict(field=name, yaw=yaw, portrait_sha256=capture.digest(cast/(name+".png")))
                for name, yaw in (("head",0), ("profile",-90))
            ]
            slate.write_text(json.dumps(info))
        return cast

    def test_exact_master_pair_survives_changes_outside_the_archive(self):
        cast = self.with_cast()
        manifest = archive.freeze(self.home, self.choice, self.book, cast=cast)
        root = self.book / "master" / cast.name
        self.assertEqual({a.name for a in root.iterdir()}, {"head.png","profile.png"})
        (cast/"head.png").write_bytes(b"later portrait")
        self.assertEqual((root/"head.png").read_bytes(), b"head")
        self.assertIn(("call","one"), replay.files("a-b", self.book, manifest))
        (root/"head.png").write_bytes(b"replaced archived head")
        with self.assertRaisesRegex(ValueError, "locked head"):
            replay.pending("a-b", self.book, self.home/"cache")
        (root/"profile.png").unlink()
        with self.assertRaisesRegex(ValueError, "profile"):
            replay.files("a-b", self.book, manifest)

    def test_another_master_on_a_second_voice_fails_atomically(self):
        self.line("two", "Listen.")
        cast = self.with_cast()
        path = self.home/"two.json"
        info = json.loads(path.read_text())
        info["views"][1]["portrait_sha256"] = "0"*64
        path.write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, "locked profile"):
            archive.freeze(self.home, self.choice, self.book, cast=cast)
        self.assertFalse(self.book.exists())

    def test_only_local_material_can_anchor_the_cast(self):
        cast = self.with_cast()
        manifest = archive.freeze(self.home, self.choice, self.book, cast=cast)
        with self.assertRaises(ValueError):
            replay.files("a-b", self.book, {**manifest, "master":"../../" + cast.name})
        target = self.book/"master"/cast.name/"head.png"
        target.unlink()
        target.symlink_to(cast/"head.png")
        with self.assertRaisesRegex(ValueError, "linked head"):
            replay.files("a-b", self.book, manifest)

    def test_requested_measurements_fail_as_one_archive(self):
        def measurements(folder):
            package=folder/"observations"
            package.mkdir()
            (package/"index.json").write_text("{}")
            raise FileNotFoundError("missing shoulder track")
        with patch("thrum_pipeline.sculpt.joint.speech.observations.freeze", side_effect=measurements):
            with self.assertRaises(FileNotFoundError):
                archive.freeze(self.home, self.choice, self.book, with_measurements=True)
        self.assertFalse(self.book.exists())

    def test_removing_an_entire_declared_bundle_does_not_schedule_a_new_solve(self):
        def measurements(folder):
            package=folder/"observations"
            package.mkdir()
            (package/"index.json").write_text("{}")
        with patch("thrum_pipeline.sculpt.joint.speech.observations.freeze",side_effect=measurements):
            meta=archive.freeze(self.home,self.choice,self.book,with_measurements=True)
        directory=self.book/"observations"
        index=directory/"index.json"
        self.assertEqual(meta["measurements_sha256"],capture.digest(index))
        index.write_text("{}\n")
        with self.assertRaisesRegex(ValueError,"measurements"):
            replay.pending("a-b",self.book,self.home)
        index.unlink()
        directory.rmdir()
        with self.assertRaisesRegex(ValueError,"measurements"):
            replay.pending("a-b",self.book,self.home)
        with self.assertRaisesRegex(ValueError,"measurements"):
            replay.files("a-b",self.book,meta)

    def test_independent_readings_match_voice_even_in_reverse_order(self):
        self.line("two", "Hey, wait.")
        manifest = archive.freeze(self.home, self.choice, self.book)
        p = json.loads((self.book/"speech.json").read_text())
        self.assertEqual(p["hears"], [])
        self.assertTrue(all("face" not in t for t in p["takes"]))
        self.assertEqual(manifest["lines"]["call"]["voice"], "one")
        with patch.object(capture, "record", side_effect=lambda t, m, *args, **kw: {"tag":m.stem}):
            replay.apply(p, self.book, self.home)
        for t in p["takes"]:
            self.assertEqual(t["face"]["tag"], t["voice"])
        with self.assertRaises(FileExistsError):
            archive.freeze(self.home, self.choice, self.book)

    def test_measurement_rounds_resume_per_camera_pair(self):
        self.line("two", "Hey, wait.")
        manifest = archive.freeze(self.home, self.choice, self.book)
        cache = self.home/"cache"
        raws = replay.files("a-b", self.book, manifest)
        todo = {capture.key_for(*pair) for pair in raws.values()}
        self.assertEqual(replay.pending("a-b", self.book, cache), todo)
        for (_, voice), pair in raws.items():
            key = capture.key_for(*pair)
            with patch.object(capture, "measure") as one:
                replay.prepare("a-b", key, self.book)
                one.assert_called_once()
                self.assertEqual(one.call_args.args[0]["voice"], voice)
                self.assertEqual(one.call_args.args[1:3], pair)
            # One completed take lets the next resume without re-reading it.
            base = cache/"capture"/key
            base.mkdir(parents=True)
            head = base/(pair[0].stem+".head.npz")
            head.write_bytes(voice.encode())
            (cache/("paired_"+replay.digest(head)[:24]+"_seen.npz")).touch()
            todo.remove(key)
            self.assertEqual(replay.pending("a-b", self.book, cache), todo)
        with self.assertRaises(ValueError):
            replay.prepare("a-b", "stale", self.book)
        for wav in self.book.glob("*.wav"):
            wav.write_bytes(b"changed")
        with patch.object(capture, "measure") as one:
            with self.assertRaisesRegex(ValueError, "Recording changed"):
                replay.prepare("a-b", key, self.book)
            one.assert_not_called()

    def test_measurement_never_publishes_a_face_and_rechecks_after_tracking(self):
        self.line("two", "Hey, wait.")
        manifest = archive.freeze(self.home, self.choice, self.book)
        movie, slate = next(iter(replay.files("a-b", self.book, manifest).values()))
        key = capture.key_for(movie, slate)
        initial = (self.book/"speech.json").read_bytes()
        def changed(*args, **kwargs):
            movie.write_bytes(b"changed")
        with patch.object(capture, "measure", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "changed"):
                replay.prepare("a-b", key, self.book)
        self.assertEqual(initial, (self.book/"speech.json").read_bytes())
        self.assertFalse(any(self.book.glob("*.face.bin")))

    def test_small_reservation_requires_every_camera_take_even_for_a_second_voice(self):
        self.line("two", "Hey, wait.")
        manifest = archive.freeze(self.home, self.choice, self.book)
        cache = self.home/"cache"
        ready = lambda: replay.measured("a-b", self.book, cache)
        self.assertFalse(ready())
        for i, (movie, slate) in enumerate(replay.files("a-b", self.book, manifest).values()):
            base = cache/"capture"/capture.key_for(movie, slate)
            base.mkdir(parents=True, exist_ok=True)
            head = base/(movie.stem+".head.npz")
            head.write_bytes(movie.stem.encode())
            self.assertFalse(ready())
            segmented = cache/("paired_"+replay.digest(head)[:24]+"_seen.npz")
            segmented.touch()
            self.assertEqual(ready(), i==1)
        head.write_bytes(b"changed")
        self.assertFalse(ready())

    def test_warm_replay_will_never_start_segmentation(self):
        from thrum_pipeline.sculpt.joint import film_reader

        archive.freeze(self.home, self.choice, self.book)
        book = json.loads((self.book/"speech.json").read_text())
        take = book["takes"][0]
        movie = self.book/"one.mp4"
        slate = self.book/"one.json"
        n = capture.validate_guide(take, json.loads(slate.read_text()), self.book)
        head = self.home/"head.npz"
        np.savez(head, psi=np.zeros((n, 1)), fps=perform.RATE)
        with patch.object(capture, "KEEP", self.home), patch.object(capture.multiview, "process", return_value=head), \
             patch.object(capture, "panel", return_value=movie), patch.object(film_reader, "see") as see:
            with self.assertRaisesRegex(RuntimeError, "cache changed"):
                replay.apply(book, self.book, self.book, measured_only=True)
            see.assert_not_called()

    def test_changed_film_fails_before_refitting(self):
        self.line("two", "Wait again.")
        manifest = archive.freeze(self.home, self.choice, self.book)
        (self.book/"two.mp4").write_bytes(b"another exposure")
        with self.assertRaisesRegex(ValueError, "Changed additional"):
            replay.files("a-b", self.book, manifest)

    def test_unmatched_words_and_mono_never_create_archive(self):
        self.line("two", "Listen.")
        self.choice.write_text(json.dumps(self.options[:1]))
        with self.assertRaisesRegex(ValueError, "different performance"):
            archive.freeze(self.home, self.choice, self.book)
        self.assertFalse(self.book.exists())
        slate = self.home / "one.json"
        slate.write_text(json.dumps(dict(json.loads(slate.read_text()), views=[{}])))
        with self.assertRaisesRegex(ValueError, "two recorded"):
            archive.freeze(self.home, self.choice, self.book)
        self.assertFalse(self.book.exists())

    def test_wrong_guide_rejected_even_with_matching_words(self):
        write(self.home/"one.wav", 24000, np.zeros(32000, np.int16))
        with self.assertRaisesRegex(ValueError, "audio differs"):
            archive.freeze(self.home, self.choice, self.book)

    def test_edges_are_from_the_bound_takes(self):
        with patch.object(replay, "KEEP", self.home):
            a = self.data["takes"][0]
            key = "a"*24
            a["face"] = dict(mouth=True, capture={"views":2, "detail":True}, film="paired_"+key)
            self.index.write_text(json.dumps(self.data))
            path = self.home / ("paired_"+key+"_clean.npz")
            np.savez(path, capture=key)
            self.assertEqual(list(replay.tracks("a-b", self.home)), [path])
            record = {"actorScale": .91, "headToActor": np.eye(3).tolist()}
            a["face"]["capture"]["projection"] = record
            self.index.write_text(json.dumps(self.data))
            self.assertEqual(replay.tracks("a-b", self.home, with_projection=True), {path: record})
            np.savez(path, capture="b"*24)
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                replay.tracks("a-b", self.home)
