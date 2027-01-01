"""Small analytic controls for the same measurements used on the portrait and films."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from thrum_pipeline.sculpt.joint import lips_in, mouth, mouth_anatomy, mouth_film, mouth_gum, mouth_teeth, rest_pose, teeth


class TrainingFilms(unittest.TestCase):
    def test_split_is_by_line_for_every_performer(self):
        with TemporaryDirectory() as folder:
            for name in ("first", "second"):
                allowed = ["clip_talk_plain_s1", "say_brother", "say_goose_laugh"]
                for key in [*allowed, *mouth_film.EVALUATION, "say_unseen", "say_unseen_test", "turn"]:
                    Path(folder, f"{name}_{key}.mp4").touch()
                clips = mouth_film.training_clips(Path(folder), name, [])
                self.assertEqual([p.stem for p in clips], [f"{name}_{k}" for k in allowed])

    def test_explicit_input_cannot_leak_validation_frames_into_rest(self):
        with self.assertRaisesRegex(ValueError, "say_help"):
            mouth_film.training_clips(Path("."), "reader", [Path("reader_say_help.mp4")])
        self.assertFalse(mouth_film.for_training("say_unseen"))
        self.assertFalse(mouth_film.for_training("say_boxes"))
        self.assertTrue(mouth_film.for_training("plain_s1"))


class Corners(unittest.TestCase):
    def trace(self, stripes, side=1, scale=10):
        y, x = np.indices((14 * scale, 26 * scale))
        u, v = side * (x / scale - 13), y / scale - 7
        a = np.full((*x.shape, 3), 190, np.uint8)
        for start, stop, h in stripes:
            a[(u >= start) & (u <= stop) & (abs(v - h) <= .24)] = 32
        return mouth_film.line_end(a, np.array([13, 7]) * scale, side, scale)

    def test_follow_both_directions_at_two_resolutions(self):
        for side in (-1, 1):
            for scale in (5, 10):
                length, down, _ = self.trace([(-6, 2, .4)], side, scale)
                self.assertAlmostEqual(length, 2, delta=.3)
                self.assertAlmostEqual(down, .4, delta=.2)

    def test_unrelated_shadow_cannot_wrap_to_other_side(self):
        # The second stripe begins at the opposite edge of the search strip.
        # It is physically impossible to get there over this short distance.
        length, down, _ = self.trace([(-6, 1, -3), (1.1, 2.4, 3)])
        self.assertAlmostEqual(length, 1, delta=.35)
        self.assertAlmostEqual(down, -3, delta=.3)

    def test_missing_and_unbounded_lines_have_no_end(self):
        self.assertIsNone(self.trace([]))
        self.assertIsNone(self.trace([(-6, 9, 0)]))

    def test_closed_lip_ignores_single_dark_pixel(self):
        scores = np.zeros((12, 31))
        scores[3] = 1
        scores[10, 15] = 2
        np.testing.assert_allclose(rest_pose.path(scores, .25), 3)


class DentalGeometry(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[1., 1., 0.], [1., 6., 0.], [6., 6., 0.], [6., 1., 0.]])
        self.q = np.array([[0, 1, 2, 3]])

    def test_patient_left_is_consistent_across_rows(self):
        for quadrant, row, side in [(1,'upper',-1), (2,'upper',1), (3,'lower',1), (4,'lower',-1)]:
            for i in range(1, 8):
                no = quadrant*10+i
                self.assertEqual(mouth_anatomy.kind(no), (row,i))
                self.assertEqual(mouth_anatomy.side(no), side)

    def test_collapsed_crown_quad_keeps_only_real_triangle(self):
        np.testing.assert_array_equal(mouth_anatomy.triangles(np.array([[0,1,2,2]])), [[0,1,2]])

    def test_crown_visibility_rejects_back_faces_and_farther_surfaces(self):
        uv = np.tile(self.v[:, :2], (3,1))
        quads = np.vstack([self.q, self.q+4, self.q[:,::-1]+8])
        for z, expected in [([1.,2.,.5],0), ([2.,1.,.5],1)]:
            image = mouth_teeth.paint(uv, np.repeat(z,4), quads, 8, 8)
            self.assertEqual(image[4,4], expected)
            self.assertEqual(image[0,0], -1)

    def test_pinned_gum_margin_and_translation(self):
        fixed = np.array([True, True, False, False])
        def solve(p):
            return mouth_gum.smooth(p, self.q, fixed, 4)
        after = solve(self.v)
        np.testing.assert_array_equal(after[fixed], self.v[fixed])
        np.testing.assert_allclose(solve(self.v + 27), after + 27)
        self.assertFalse(np.allclose(after[~fixed], self.v[~fixed]))

    def test_lip_boundary_neighbours_do_not_close_across_open_edge(self):
        self.assertEqual(lips_in.rings(self.q,4), [[1,3],[2,0],[3,1],[0,2]])

    def test_winding_and_normals(self):
        normal = mouth.surface_normals(self.v,self.q)
        np.testing.assert_allclose(normal, np.tile([0,0,-1],(4,1)))
        np.testing.assert_allclose(mouth.surface_normals(self.v,self.q[:,::-1]), -normal)

    def test_cached_geometry_tracks_layout_and_values(self):
        self.assertEqual(teeth.named(self.v), teeth.named(np.asfortranarray(self.v)))
        self.assertNotEqual(teeth.named(self.v), teeth.named(self.v.ravel()))
        self.assertNotEqual(teeth.named(self.v), teeth.named(self.v[::-1]))
