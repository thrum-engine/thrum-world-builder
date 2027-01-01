"""An embedded performance retains its own samples and clock through a fresh archive."""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

from thrum_pipeline.sculpt.joint.speech import archive, camera_audio, capture, perform


class RoomTone(unittest.TestCase):
    def test_silent_ends_only_and_same_word_clock(self):
        import numpy as np
        hz = 32000
        x = np.full(3*hz, 0.0001, dtype="f")
        x[hz:hz+hz//4] = .12
        x[2*hz:2*hz+hz//4] = .09
        x[hz//3] = x[-hz//3] = .003
        saved = x.copy()
        y, (a, b) = camera_audio.voice_window(x,hz)
        np.testing.assert_array_equal(saved,x)
        self.assertEqual(len(y),len(x))
        self.assertLess(a,1.)
        self.assertGreater(b,2.25)
        self.assertFalse(y[hz//3] or y[-hz//3])
        np.testing.assert_array_equal(y[hz:2*hz+hz//4],x[hz:2*hz+hz//4])

    def test_no_sound(self):
        import numpy as np
        for x in (np.zeros(32000),np.array([]),np.array([np.nan])):
            with self.assertRaises(ValueError):
                camera_audio.voice_window(x,32000)


@unittest.skipUnless(shutil.which("ffmpeg"), "needs the same media decoder as capture")
class RecordedSpeech(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = self.home = Path(temp.name)
        self.page = home / "assembled"
        self.movie, self.slate = home/"both.mp4", home/"both.json"
        # Empty panels plus a delayed calibration pulse. No saved face,
        # recognition service, online model or audio generator is needed.
        subprocess.run(["ffmpeg","-v","error","-nostdin","-f","lavfi","-i","color=s=128x64:r=24:d=1",
                        "-f","lavfi","-i",r"aevalsrc=if(between(t\,0.4\,0.45)\,0.4\,0):s=32000:d=1",
                        "-threads","1","-c:v","libx264","-c:a","aac",str(self.movie)], check=True)
        self.meta = dict(before=0, fps=24, line="Wait.", views=[{},{}])
        self.slate.write_text(json.dumps(self.meta))
        self.base = dict(id="wait",voice="reader",file="reference.wav",text="Wait.",face=dict(file="old.bin"),
                         sounds=[["W", .4, .45, 0], ["EY", .45, .55, 1]])
        with wave.open(str(home/self.base["file"]), "wb") as w:
            w.setparams((1,2,32000,0,"NONE",""))
            w.writeframes(bytes(64000))
        (home/"speech.json").write_text(json.dumps(dict(character="stage",voices={"reader":{}},takes=[self.base])))

    def prepare(self):
        with patch.object(camera_audio,"aligned",return_value={
                "text":"Wait.", "words":[[0,4,.4,.55]], "sounds":self.base["sounds"]}):
            return camera_audio.prepare(self.home,self.movie,self.slate,"wait","Wait.",self.page)

    def test_new_line_is_bound_to_speaker_script_and_exposures(self):
        def read(**changes):
            script = dict(character="stage", id="pause", frames=24)
            script.update(changes)
            self.slate.write_text(json.dumps(dict(self.meta, script=script)))
            with patch.object(camera_audio,"aligned",return_value={
                    "text":"Wait.", "words":[[0,4,.4,.55]], "sounds":self.base["sounds"]}):
                return camera_audio.prepare(self.home,self.movie,self.slate,"pause","Wait.",self.page)

        for bad in (dict(id="stop"), dict(character="someone-else"), dict(frames=25)):
            with self.assertRaises(ValueError):
                read(**bad)
            self.assertFalse(self.page.exists())
        self.assertEqual(read()["id"], "pause")
        self.assertEqual(len(json.loads((self.page/"speech.json").read_text())["takes"]), 2)

    def test_whole_take_survives_rebuild_without_replacing_the_old_reading(self):
        row = self.prepare()
        self.assertEqual(row["voice"],"stage-camera")
        self.assertEqual(row["camera_audio"]["frames"],24)
        samples, hz = perform.sound(self.page / row["file"])
        self.assertEqual(len(samples),hz)
        self.assertLess(float(abs(samples[:int(.3*hz)]).max()),.01)
        self.assertGreater(float(abs(samples[int(.39*hz):int(.44*hz)]).max()),.2)
        chosen = self.home/"choices.json"
        chosen.write_text(json.dumps([dict(id="wait",voice=row["voice"],movie=self.movie.name,calibration=self.slate.name)]))
        dest = self.home/"archive"
        archive.freeze(self.page,chosen,dest)
        movie, slate, voice = capture.catalogue("stage",dest)["wait"]
        self.assertEqual(voice,row["voice"])
        old = json.loads((dest/"speech.json").read_text())
        self.assertEqual(len(old["takes"]),2)
        self.assertNotIn("face",old["takes"][1])
        self.assertEqual(capture.validate_guide(old["takes"][0],json.loads(slate.read_text()),dest,movie=movie),24)
        self.assertEqual((self.home/"reference.wav").read_bytes(),(dest/"reference.wav").read_bytes())

    def test_different_audio_leader_or_movie_fails_closed(self):
        row = self.prepare()
        for invalid in [dict(before=.5),dict(fps=25),dict(voice_sha256="external"),dict(line="Wait for me.")]:
            with self.assertRaises(ValueError):
                capture.validate_guide(row, {**self.meta,**invalid}, self.page, movie=self.movie)
        shutil.copyfile(self.page/"reference.wav",self.page/row["file"])
        with self.assertRaisesRegex(ValueError,"camera audio"):
            capture.validate_guide(row,self.meta,self.page,movie=self.movie)
        self.movie.write_bytes(b"other film")
        with self.assertRaisesRegex(ValueError,"source film"):
            capture.validate_guide(row,self.meta,self.page,movie=self.movie)

    def test_must_match_before_alignment(self):
        with self.assertRaisesRegex(ValueError,"spoken words"):
            camera_audio.prepare(self.home,self.movie,self.slate,"wait","Wrong.",self.page)
        self.assertFalse(self.page.exists())
        with self.assertRaisesRegex(ValueError,"already exist"):
            camera_audio.prepare(self.home,self.movie,self.slate,"wait","Wait.",self.page,voice="reader")
        self.assertFalse(self.page.exists())
        with patch.object(camera_audio,"aligned",side_effect=ValueError("not aligned")):
            with self.assertRaisesRegex(ValueError,"not aligned"):
                camera_audio.prepare(self.home,self.movie,self.slate,"wait","Wait.",self.page)
        self.assertFalse(self.page.exists())
