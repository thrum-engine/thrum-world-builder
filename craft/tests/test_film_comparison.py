"""An inspection must show the exact exposure that drives this voice."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from thrum_pipeline.sculpt.joint.speech import comparison, capture


class Comparison(unittest.TestCase):
    def setUp(self):
        self.rects = [[0, 0, 128, 120], [128, 0, 128, 120]]
        self.slate = dict(version=1, size=[256, 120], line="Right.",
                          views=[dict(yaw=a, panel=p) for a, p in zip([0, 45], self.rects)])
        pts = np.ones((12, 2, 478, 3))
        pts[:, :, 468, :2] = [50, 36]
        pts[:, :, 473, :2] = [78, 36]
        pts[:, :, 13, :2] = [64, 77]
        pts[:, :, 14, :2] = [64, 79]
        pts[:, 1, :, 0] -= 16
        pts[5:, 1, :, 0] -= 8
        self.track = dict(points=pts, rects=self.rects, seconds=np.arange(12) / 24, fps=24.)

    def test_constant_layout_and_matching_camera_clock(self):
        scene = comparison.layout(self.slate, self.track)
        self.assertAlmostEqual(scene["eyes"]["span"], 28 / 120, places=5)
        self.assertEqual(scene["views"][1]["eyes"], [.375, .3])
        self.assertEqual(scene["views"][0]["mouth"], [.5, .65])
        for bad in [dict(rects=self.rects[::-1]), dict(seconds=np.arange(12)/23), dict(fps=25.)]:
            with self.assertRaises(ValueError):
                comparison.layout(self.slate, self.track | bad)
        with self.assertRaises(ValueError):
            comparison.layout(self.slate | dict(views=[self.slate["views"][0]] * 2), self.track)

    def test_audio_timing_preserves_camera_exposures(self):
        rows = [[-.5], [-.412], [-.247], [-.243]]
        clocks = comparison.fitted_clock(dict(mouth=rows), np.arange(4)/24)
        np.testing.assert_array_equal(np.array(clocks)[:, 0], np.ravel(rows))
        np.testing.assert_allclose(np.array(clocks)[:, 1], np.arange(4)/24, atol=1e-6)
        for bad in [rows[:-1], list(reversed(rows)), [], [[0]]*4]:
            with self.assertRaises(ValueError):
                comparison.fitted_clock(dict(mouth=bad), np.arange(4)/24)

    def test_seek_index_preserves_decode_order_and_requires_the_fitted_exposures(self):
        meta = dict(codec_name="h264", codec_tag_string="avc1", extradata_size=8, time_base="1/1200",
                    extradata="\n00000000: 0164 0020 ffe1 001b                      .d. ....\n")
        times = np.arange(4)/24
        samples = [dict(pts=i*50, pos=90+j*10, size=10, flags="K__" if not j else "___")
                   for j,i in enumerate((0,3,1,2))]
        result = comparison.packet_index(meta, samples, times, 130)
        self.assertEqual(result["header"], "01640020ffe1001b")
        self.assertEqual(result["samples"], [[0,90,10,1],[3,100,10,0],[1,110,10,0],[2,120,10,0]])
        self.assertIsNone(comparison.packet_index(dict(meta, codec_name="hevc"), samples, times, 130))
        for index, bad in [(0, dict(flags="___")), (1, dict(pts=0)), (2, dict(pos=90)),
                           (3, dict(size=11)), (1, dict(pts=153))]:
            copy = samples.copy()
            copy[index] = dict(copy[index], **bad)
            with self.assertRaises(ValueError):
                comparison.packet_index(meta, copy, times, 130)
        with self.assertRaises(ValueError):
            comparison.packet_index(meta, samples[:-1], times, 130)

    def test_separate_recording_and_retained_index_after_bad_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "comparison"
            lines, takes = {}, []
            for n, speaker in enumerate(["first", "second"]):
                movie = root / (speaker + ".mp4")
                movie.write_bytes(speaker.encode())
                slate = movie.with_suffix(".json")
                slate.write_text(json.dumps(self.slate))
                entry = dict(voice=speaker, film=speaker, movie_sha256=capture.digest(movie),
                             slate_sha256=capture.digest(slate))
                if n == 0:
                    lines["call"] = entry
                else:
                    lines["call"]["additional"] = [entry]
                source = capture.key_for(movie, slate)
                # A bundle and a live camera cache must both work. No
                # loose tracking data is present at the receiving end.
                stored = n == 1
                identity = "a"*64
                if stored:
                    folder = root/"recorded"/identity
                else:
                    folder = root
                cache = folder / "capture" / source
                cache.mkdir(parents=True)
                head = cache / (speaker + ".head.npz")
                np.savez(head, place=[[0, 0, .6]], size=[120, 128], focal=128)
                np.savez(cache / (speaker + ".video.npz"), **self.track)
                linked = dict(movie=movie.name, source=source, clock="camera")
                if stored:
                    linked["measurements"] = identity
                face = dict(file=speaker + ".bin", capture=linked,
                            mouth=[[float(t)] for t in self.track["seconds"]],
                            film="paired_" + capture.digest(head)[:24])
                takes.append(dict(id="call", voice=speaker, text="Right.", face=face))
            alt = dict(takes[0]["face"], file="alt.bin", capture=dict(takes[0]["face"]["capture"], from_voice="first"),
                       mouth=[[float(t*2)] for t in self.track["seconds"]])
            takes.append(dict(takes[0], voice="alternate", face=alt))
            (root/"takes.json").write_text(json.dumps(dict(format="multiview-1", character="guest", lines=lines)))
            (root/"speech.json").write_text(json.dumps(dict(character="guest", takes=takes)))
            def run():
                return comparison.prepare("guest", root, root, out, cache=root)
            with patch.object(comparison, "indexed", return_value=None), patch.object(comparison, "muted", side_effect=lambda src,dst:dst.write_bytes(src.read_bytes())) as write:
                row = run()["call"]
                self.assertEqual(write.call_count, 2)
                second, other = row["alternates"]
                self.assertNotEqual(row["file"], second["file"])
                self.assertEqual(row["file"], other["file"])
                self.assertEqual(other["clock"][6], [.5, .25])
                expected = sorted({row["file"], second["file"]})
                self.assertEqual(comparison.outputs(root), expected)
                (out / row["file"]).unlink()
                self.assertEqual(comparison.outputs(root), expected)
                run()
                self.assertTrue((out / row["file"]).is_file())
                old = (out/"index.json").read_bytes()
                movie.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    run()
                self.assertEqual(old, (out/"index.json").read_bytes())
