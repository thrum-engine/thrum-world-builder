"""Two builds of the same actor may run side by side."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from thrum_pipeline.sculpt.joint.mocap.recording import digest
from thrum_pipeline.sculpt.joint.speech import binding, replay, perform, archive


class FittedSpeech(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        home=self.home=Path(d.name)
        self.speaker="sample-person"
        self.page=home/"pages"
        self.movie=home/"capture"
        self.movie.mkdir()
        self.wav=self.movie/"s.wav"
        self.wav.write_bytes(b"sample")
        self.script=self.movie/"speech.json"
        self.script.write_text(json.dumps(dict(character=self.speaker,
            voices={"one":{"name":"One"}},takes=[dict(id="yes",voice="one",file="s.wav",text="Yes.")],hears=[])))
        info=dict(character=self.speaker,lines={},audio_sha256={"s.wav":digest(self.wav)},
                  recordings_sha256=digest(self.script))
        (self.movie/"takes.json").write_text(json.dumps(info))
        self.shape=home/"rest"
        self.shape.write_bytes(b"one")
        self.actor=self.speaker+"-v1"
        self.other=self.speaker+"-v2"

    def run_fit(self,actor,mutate=False):
        def measured(*args, **kwargs):
            if mutate:self.shape.write_bytes(b"moved")
            return {"yes"}
        root="thrum_pipeline.sculpt.joint.speech."
        with (patch.object(perform,"PAGE",self.page),
              patch(root+"posture.correspondences",return_value=()),
              patch(root+"__main__.check_recordings"),
              patch.object(replay,"apply",side_effect=measured)):
            return replay.rebuild(self.speaker,self.shape,self.movie,actor=actor)

    def test_second_fit_cannot_replace_the_first_or_a_studio_recording(self):
        family=self.page/self.speaker/"speech.json"
        family.parent.mkdir(parents=True)
        family.write_text("untouched")
        a=self.run_fit(self.actor)
        target=self.page/self.actor/"speech.json"
        prior=target.read_bytes()
        binding.check(a,self.actor,self.shape)
        self.shape.write_bytes(b"two")
        b=self.run_fit(self.other)
        binding.check(b,self.other,self.shape)
        self.assertNotEqual(a["binding"]["rest_sha256"],b["binding"]["rest_sha256"])
        self.assertEqual(self.shape.read_bytes(),b"two")
        self.assertEqual(json.loads((self.page/self.other/"speech.json").read_text()),b)
        self.assertEqual(target.read_bytes(),prior)
        self.assertEqual(family.read_text(),"untouched")
        with self.assertRaises(ValueError):
            binding.check(a,self.actor,self.shape)
        with self.assertRaises(ValueError):
            binding.check(a,self.other)
        with self.assertRaises(ValueError):
            replay.tracks(self.speaker,target.parent,actor=self.other)

    def test_cannot_fit_a_different_speaker_or_traverse_a_path(self):
        for bad in ["else-v1",self.speaker+"-v1/a","../sample-person-v1"]:
            with self.assertRaises(ValueError):
                self.run_fit(bad)
        self.assertFalse(self.page.exists())

    def test_interrupted_change_of_shape_does_not_replace_a_fit(self):
        self.run_fit(self.actor)
        script=self.page/self.actor/"speech.json"
        old=script.read_bytes()
        with self.assertRaises(ValueError):
            self.run_fit(self.actor,mutate=True)
        self.assertEqual(script.read_bytes(),old)

    def test_resume_recreates_the_referenced_takes_and_the_dental_inputs(self):
        book=self.run_fit(self.actor)
        target=self.page/self.actor
        cache=self.home/"cache"
        stem="paired_"+"b"*24
        source="a"*16+"-"+"c"*16
        motion=target/"take.face.bin"
        motion.write_bytes(b"fitted")
        motion=motion.rename(target/f"yes-one.{digest(motion)[:12]}.face.bin")
        take=book["takes"][0]
        index=target/"speech.json"
        def missing():
            return binding.incomplete(target,self.actor,self.shape,self.movie,cache)
        for version in (None,"d"*64):
            info=dict(source=source,detail=True,views=2)
            if version:
                info["measurements"]=version
            take["face"]=dict(file=motion.name,film=stem,capture=info)
            index.write_text(json.dumps(book))
            folder=cache/"recorded"/version if version else cache
            video=folder/"capture"/source/(stem+".mov")
            video.parent.mkdir(parents=True)
            labels=[folder/(stem+"_"+kind+".npz") for kind in ("seen","clean")]
            for p in (video,*labels):
                p.write_bytes(b"seen")
            self.assertEqual(missing(),"")
            for p in (video,*labels,target/self.wav.name,motion):
                before=p.read_bytes()
                p.unlink()
                self.assertIn(p.name,missing())
                p.write_bytes(before)
            for p in (target/self.wav.name,motion):
                before=p.read_bytes()
                p.write_bytes(b"overwritten")
                self.assertIn(p.name,missing())
                p.write_bytes(before)
        index.write_text("{")
        self.assertIn("speech.json",missing())
        index.write_text(json.dumps(book))
        self.shape.write_bytes(b"different")
        self.assertTrue(missing())

