"""Fresh workspaces, camera pairing, binary layout and the clock of the filmed face."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint import expression_library as library, expressions, face_reader
from thrum_pipeline.sculpt.joint.speech import reference


class Portraits(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "pictures" / "test"
        self.source.mkdir(parents=True)
        self.output = self.root / "new" / "read"

    def test_new_build_then_cache_then_replaced_photo(self):
        a = self.source / "test_neutral.png"
        a.touch()
        read = {"names": np.array([a.stem]), "miss_mm": np.array([1.2])}
        with patch.object(expressions, "READS", self.output), patch.object(face_reader, "read", return_value=read) as model:
            expressions.read_pictures(self.source)
            out = self.output / "test.npz"
            self.assertTrue(out.is_file())
            t = out.stat().st_mtime
            os.utime(a, (t - 1, t - 1))
            self.assertEqual(expressions.read_pictures(self.source)["names"].tolist(), [a.stem])
            self.assertEqual(model.call_count, 1)
            os.utime(a, (t + 1, t + 1))
            expressions.read_pictures(self.source)
            self.assertEqual(model.call_count, 2)
            half = self.source / "test_neutral_half.png"
            half.touch()
            expressions.read_pictures(self.source)
            self.assertEqual(model.call_args.args[0], [half])

    def test_empty_study_says_which_inputs_are_missing(self):
        with patch.object(expressions, "READS", self.output), self.assertRaisesRegex(ValueError, "pictures/test"):
            expressions.read_pictures(self.source)

    def test_views_are_compared_with_their_own_rest(self):
        names = ["x_laugh_34_s2", "x_neutral_half", "x_neutral_34", "x_laugh_half", "x_laugh_34r", "x_laugh_right45_half", "x_laughing"]
        self.assertEqual(library.pictures_of(names, "laugh"), [(3, 1), (0, 2), (4, 1), (5, 1)])
        self.assertEqual(library.pictures_of(names + ["x_neutral_34r_half"], "laugh"), [(3, 1), (0, 2), (4, 7), (5, 7)])

    def test_still_reader_preserves_rgb_order_and_aspect(self):
        f = self.source / "pattern.png"
        cv2.imwrite(str(f), np.full((32, 4096, 3), [23, 12, 144], dtype=np.uint8))
        (pic,), fps = face_reader.frames([f])
        self.assertEqual(fps, 0)
        self.assertEqual(pic.shape, (16, 2048, 3))
        self.assertEqual(pic[0, 0].tolist(), [144, 12, 23])

    def test_bad_frame_names_source(self):
        f = self.source / "not_a_frame.png"
        f.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, f.name):
            face_reader.read([f])
        with self.assertRaisesRegex(ValueError, "No pictures"):
            face_reader.read([])

    def test_two_sizes_do_not_share_a_camera(self):
        paths = []
        for n in (16, 32):
            paths.append(self.source / f"{n}.png")
            cv2.imwrite(str(paths[-1]), np.zeros((n, n, 3), np.uint8))
        with self.assertRaisesRegex(ValueError, "same size"):
            face_reader.read(paths)

    def test_pack_offsets_match_javascript_typed_arrays(self):
        builder = expressions.Pack()
        fields = {"ids": np.arange(3, dtype=np.uint8), "weights": np.arange(15, dtype=np.float32).reshape(5, 3).T,
                  "next": np.arange(4, dtype=np.int16)}
        for name, value in fields.items():
            builder.add(name, value)
        builder.write(self.output / "face", {"actor": "test"})
        binary = (self.output / "face.bin").read_bytes()
        index = json.loads((self.output / "face.json").read_text())
        self.assertEqual(index["actor"], "test")
        for name, value in fields.items():
            row = index["arrays"][name]
            self.assertEqual(row["at"] % 8, 0)
            a = np.frombuffer(binary, row["type"], value.size, row["at"]).reshape(row["shape"])
            np.testing.assert_array_equal(a, value)


class FilmClock(unittest.TestCase):
    def test_second_voice_follows_each_phoneme_and_preserves_lead_in(self):
        first = dict(id="line", voice="first", face={"film": "performance"}, text="a",
                     sounds=[["A", 0., .3], ["B", .3, 1.]])
        other = dict(first, voice="other", face={"film": "performance", "pace": 1.},
                     sounds=[["A", 0., .6], ["B", .6, 1.]])
        pairs = [[-.25, 0.], [0., .25], [1., 1.25], [1.5, 1.75]]
        result = reference.other_clocks(first, [first, other], pairs)
        self.assertEqual(result, [{"voice": "other", "clock": pairs[:2]+[[.6, .55]]+pairs[2:]}])
        for different in (dict(other, text="b"), dict(other, face={"film": "different", "pace": 1.}),
                          dict(other, sounds=[["C", 0., 1.]]), dict(other, id="reply")):
            self.assertEqual(reference.other_clocks(first, [different], pairs), [])

    def test_pupil_measurements_ignore_frames_without_tracking(self):
        film = dict(pupils=[[[20, 40], [45, 40]], [[0, 0], [0, 0]], [[21, 44], [46, 44]]], size=[100, 100])
        self.assertEqual(reference.eye_frame(film), {"span": .25, "y": .42})
        self.assertIsNone(reference.eye_frame(dict(film, pupils=np.zeros((2, 2, 2)))))

    def test_distance_is_stable_through_a_tracking_outlier(self):
        film = dict(place=[[0, 0, 1.49], [0, 0, 1.50], [0, 0, 5]], size=[768, 768], focal=4096)
        self.assertAlmostEqual(reference.field_height(film), 1.5 * 768 / 4096)

    def test_variable_rate_and_lead_in(self):
        self.assertEqual(reference.clock([0, 6, 24], [-.42, 0, .51]), [[-.42, 0], [0, .25], [.51, 1]])

    def test_bad_clocks_do_not_produce_a_manifest(self):
        for frames, times in (([0], [1]), ([0, 2], [1]), ([0, 0], [0, 1]), ([0, 2], [1, 0]),
                              ([0, 2], [1, np.nan]), ([-1, 0], [0, 1]), ([0, 2], [1, 1 + 1e-8])):
            with self.subTest(frames=frames, times=times), self.assertRaises(ValueError):
                reference.clock(frames, times)


if __name__ == "__main__":
    unittest.main()
