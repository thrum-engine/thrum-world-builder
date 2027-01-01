"""Visible, closed lips and a consistent source pair on any head."""

import base64
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from tests.test_performance_refs import HeadArchive
from thrum_pipeline.sculpt.joint import mouth_registration as geom, mouth_master as master, person
from thrum_pipeline.sculpt.joint.speech import replay


class PortraitFit(unittest.TestCase):
    def test_profile_silhouette_reverses_with_the_camera(self):
        points = np.array([[1.0, 0.0, 1.0], [5.0, 0.0, 1.0], [5.0, 6.0, 1.0], [1.0, 6.0, 1.0]])
        d = {"faces": np.array([[0, 1, 3], [1, 2, 3]]), "inside": np.zeros(4, dtype=bool)}
        m = np.eye(3, 4)
        for left, expected in [(False, 5.0), (True, 1.0)]:
            d["left"] = left
            rows, x, i, j, t = geom.silhouette(d, points, m, np.arange(1.0, 6.0))
            np.testing.assert_array_equal(rows, np.arange(5))
            np.testing.assert_allclose(x, expected)
            np.testing.assert_allclose(geom.project(m, points[i] + (points[j] - points[i]) * t[:, None])[:, 0], x)

    def test_trace_uses_the_frontmost_surface_and_perspective(self):
        points = np.array([[0.0, 0.0, 1.0], [0.0, 4.0, 2.0], [4.0, 0.0, 2.0]])
        both = np.vstack([3.0 * points, points, 0.5 * points])
        d = {"faces": np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]]), "inside": np.arange(9) > 5}
        hit = geom.trace(d, np.eye(3, 4), both, np.array([[0.5, 0.5], [3.0, 5.0]]))
        np.testing.assert_allclose(hit[0], [2.0 / 3.0, 2.0 / 3.0, 4.0 / 3.0])
        self.assertTrue(np.isnan(hit[1]).all())

    def test_profile_find_subpixel_edge_not_a_fixed_colour(self):
        for left in [False, True]:
            im = np.full((17, 600, 3), 235, np.uint8)
            im[:, 175:] = [183, 127, 99]
            d = {"side": im if left else im[:, ::-1], "left": left, "profileScale": np.ones(2)}
            y, x = geom.outline(d)
            np.testing.assert_allclose(y, np.arange(17.0))
            np.testing.assert_allclose(x, 174.5 if left else 424.5, atol=0.1)

    def test_vertices_are_body_addresses_and_welded_even_across_a_split(self):
        p = np.array([[0.0, 0.0, 1.0], [5.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
        d = {
            "faces": np.array([[0, 1, 2]]),
            "pos": p,
            "skin": np.array([0, 1, 2, 0]),
            "vertex": np.array([22, 3, 8, 7]),
        }
        v = p.copy()
        v[[0, 3], 2] += 0.143
        geom.quality(d, v)
        shape = geom.shape(d, v, "actor", 32)["shape"]
        self.assertEqual(shape["vertex"], [22, 7])
        np.testing.assert_array_equal(np.frombuffer(base64.b64decode(shape["move"]), "<i2"), [0, 0, 143] * 2)
        v[3, 2] += 0.1
        with self.assertRaisesRegex(ValueError, "split"):
            geom.quality(d, v)
        with self.assertRaisesRegex(ValueError, "inverted"):
            geom.quality(d, p[[0, 2, 1, 3]])

    def test_master_pixel_units_and_rejection_of_another_lip_source(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for name in ("head", "profile"):
                Image.new("RGB", (220, 220)).save(root / (name + ".png"))
            first = dict(original=[220, 220], crop=[20, 0, 180, 220], panel=[0, 0, 90, 110])
            second = dict(first, panel=[90, 0, 90, 110], yaw=-90)
            slate = {"views": [first, second]}
            lips = dict(
                line_ends=[[0.25, 0.5], [0.75, 0.5]],
                line=np.full(33, 0.1),
                red=np.full((2, 33), 0.2),
                soft=np.full((2, 33), 0.02),
                portrait=str(root / "head.png"),
                picture=str(root / "head.png"),
            )
            d = master.photograph(root, slate, lips)
            np.testing.assert_allclose(d["want"][16], [45.0, 49.5])
            np.testing.assert_allclose(d["red"], 11.0)
            self.assertFalse(d["left"])
            with self.assertRaisesRegex(ValueError, "verified master"):
                master.photograph(root, slate, dict(lips, picture="other.png"))
            with self.assertRaisesRegex(ValueError, "crop"):
                master.crop(dict(first, crop=[120, 0, 180, 220]))

    def test_rotation_and_contrast_reject_invisible_data(self):
        with self.assertRaisesRegex(ValueError, "visible"):
            geom.notch(np.arange(20.0), np.ones(20), 10.0, 1.0)
        with self.assertRaisesRegex(ValueError, "body"):
            master.surface(np.ones((4, 3)), np.zeros((2, 3), int), {"vertex": np.array([0, 0, 1])})


class Build(HeadArchive, unittest.TestCase):
    def test_one_master_through_the_pipeline(self):
        with patch.object(person, "ROOT", self.root), patch.object(replay, "pending", return_value=set()):
            w = person.words(Path("workspace/joint/test-student"), "v3", "test-student-v3", "test-student", "", "model")
            marker = self.root / "workspace/studies/speech/capture/test-student/takes.json"
            marker.parent.mkdir(parents=True)
            record = {"slate_sha256": "a" * 64, "movie_sha256": "b" * 64}
            marker.write_text(json.dumps({"lines": {"greeting": record}, "master": "source-sheet"}))
            graph = {s.name: s for s in person.animation_steps(w, self.root, voice=True)}
            prefix = "workspace/studies/speech/capture/{who}/master/source-sheet/"
            for name in ("captured speech", "mouth", "crowns"):
                for f in ("head.png", "profile.png"):
                    self.assertIn(prefix + f, graph[name].reads)
            self.assertTrue(graph["mouth"].run[-1].endswith(" " + prefix + "head.png"))
            self.assertTrue(graph["crowns"].run[-1].endswith("--master-library workspace/studies/speech/capture/{who}"))
            self.assertIn("{L}/mouth/{id}/portrait.json", graph["crowns"].makes)
