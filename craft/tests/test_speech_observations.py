"""An accepted take can travel with its measurements and without a fitted actor."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from thrum_pipeline.sculpt.joint.mocap.recording import digest
from thrum_pipeline.sculpt.joint.speech import capture, observations, replay


class RecordedTake(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        home = Path(d.name)
        self.book = home / "library"
        self.book.mkdir()
        self.raw, self.other = home/"raw", home/"other"
        movie = self.movie = self.book/"line.mp4"
        slate = self.slate = self.book/"line.json"
        movie.write_bytes(b"sample")
        panels = [[0,0,100,150],[100,0,100,150]]
        slate.write_text(json.dumps({"views":[{"panel":p} for p in panels]}))
        entry = dict(voice="one",film="line",movie_sha256=digest(movie),slate_sha256=digest(slate))
        meta = dict(format="multiview-1",character="speaker",lines={"reply":entry})
        (self.book/"takes.json").write_text(json.dumps(meta))
        self.key = capture.key_for(movie,slate)
        base = self.raw/"capture"/self.key
        base.mkdir(parents=True)
        n = 8
        self.n = n
        points = np.zeros((2,n,3,2))
        source = f"face-track-1:video:version:{digest(movie)}:model:{digest(slate)}"
        np.savez(base/"line.video.npz",fps=24,seconds=np.arange(n)/24,rects=panels,
                 points=np.zeros((n,2,478,3)),source=source)
        body = "glr-plates-1:"+digest(movie)+":model:"+json.dumps(panels)
        np.savez(base/"line.glr.npz",points=points,index=np.arange(3),fps=24,source=body,
                 unsure=np.ones(points.shape[:-1]))
        self.head = base/"line.head.npz"
        data = dict(points=points[0],source="face-joint-1:"+body+":"+source,fps=24,
                    psi=np.zeros((n,383)),index=np.arange(3),size=[150,100],cameras=np.zeros((2,3,3)))
        np.savez(self.head,**data)
        h = digest(self.head)
        np.savez(base/"shoulders.npz",source="torso-2:"+h+":model",flow=np.zeros((2,n,2,2)))
        self.stem = "paired_"+h[:24]
        self.clean = self.raw/(self.stem+"_clean.npz")
        np.savez(self.clean,**data,capture=h,other_points=points[1:],other_sigmas=np.ones((1,n,3)))
        self.seen = self.raw/(self.stem+"_seen.npz")
        np.savez(self.seen,parts=np.zeros((n,15,15),np.uint8),parts_box=np.ones((n,3)),
                 normals=np.zeros((n,100,100,2)),size=[150,100])

    def test_motion_data_travels_without_a_body_or_normal_maps(self):
        self.assertEqual(replay.pending("speaker",self.book,self.other),{self.key})
        observations.freeze(self.book,cache=self.raw)
        self.assertEqual(replay.pending("speaker",self.book,self.other),set())
        block = observations.find(self.movie,self.slate)
        self.assertIsNotNone(block)
        root = observations.root(self.other,{"measurements":block.identity})
        base = root/"capture"/self.key
        block.restore(base)
        self.assertEqual(digest(base/"line.head.npz"),digest(self.head))
        front = base/(self.stem+".mov")
        front.touch()
        block.labels(front,root)
        self.assertEqual(digest(root/self.clean.name),digest(self.clean))
        with np.load(root/self.seen.name) as f:
            self.assertNotIn("normals",f)
            self.assertEqual(len(f["parts"]),self.n)
        self.assertFalse((self.other/self.clean.name).exists())
        with self.assertRaises(FileExistsError):
            observations.freeze(self.book,cache=self.raw)

    def test_mislabeled_frame_count_aborts_before_publication(self):
        np.savez(self.seen,parts=np.zeros((2,10,10),np.uint8),parts_box=np.ones((2,3)))
        with self.assertRaises(ValueError):
            observations.freeze(self.book,cache=self.raw)
        self.assertFalse((self.book/"observations").exists())

    def test_changed_media_or_measurements_cannot_be_replayed(self):
        observations.freeze(self.book,cache=self.raw)
        package = next((self.book/"observations").glob("*.npz"))
        old = self.movie.read_bytes()
        self.movie.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            observations.find(self.movie,self.slate)
        self.movie.write_bytes(old)
        with package.open("ab") as f:
            f.write(b"more")
        with self.assertRaises(ValueError):
            observations.find(self.movie,self.slate)

    def test_bad_pack_is_not_scheduled_as_a_fresh_camera_solve(self):
        observations.freeze(self.book,cache=self.raw)
        next((self.book/"observations").glob("*.npz")).unlink()
        with self.assertRaisesRegex(ValueError, "measurements"):
            replay.pending("speaker", self.book, self.other)

    def test_changed_pack_never_publishes_or_calls_tracking(self):
        from unittest.mock import patch
        book = dict(character="speaker", voices=["one"], takes=[
            dict(id="reply", voice="one", file="one.wav", text="Good.")])
        wav = self.book/"one.wav"
        wav.write_bytes(b"demo")
        source = self.book/"speech.json"
        source.write_text(json.dumps(book))
        path = self.book/"takes.json"
        manifest = json.loads(path.read_text())
        manifest.update(recordings_sha256=digest(source),audio_sha256={wav.name:digest(wav)})
        path.write_text(json.dumps(manifest))
        observations.freeze(self.book,cache=self.raw)
        package = next((self.book/"observations").glob("*.npz"))
        package.write_bytes(b"interrupted")
        self.other.mkdir()
        old = self.other/"speech.json"
        old.write_bytes(b"original")
        with (patch.object(capture.multiview, "process") as detect,
              patch.object(capture,"validate_guide",return_value=self.n),
              patch("thrum_pipeline.sculpt.joint.speech.posture.correspondences", return_value=()),
              self.assertRaisesRegex(ValueError, "measurements")):
            replay.rebuild("speaker", Path("test.npy"), self.book, self.other, measured_only=True)
        detect.assert_not_called()
        self.assertEqual(old.read_bytes(),b"original")

    def test_an_existing_nonmatching_track_is_left_alone(self):
        observations.freeze(self.book,cache=self.raw)
        block = observations.find(self.movie,self.slate)
        base = self.other/"capture"/self.key
        base.mkdir(parents=True)
        f = base/"line.head.npz"
        f.write_bytes(b"other")
        with self.assertRaises(ValueError):
            block.restore(base)
        self.assertEqual(f.read_bytes(),b"other")

    def test_older_library_needs_no_measurement_index(self):
        self.assertIsNone(observations.find(self.movie,self.slate))
        self.assertEqual(observations.root(self.other,{}),self.other)
        with self.assertRaises(ValueError):
            observations.root(self.other,{"measurements":"../old"})

