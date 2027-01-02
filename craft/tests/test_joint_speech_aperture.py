"""An invented mask and a moving pinhole camera exercise the same speech reader as a film."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from thrum_pipeline.sculpt.joint import filmed, film_reader
from thrum_pipeline.sculpt.joint.speech import aperture as cap
from thrum_pipeline.sculpt.joint.speech.__main__ import check_recordings


class ApertureTests(unittest.TestCase):
    def test_strip_rays_survive_an_asymmetric_turn_and_actor_registration(self):
        points = np.zeros((2, 2, cap.COUNT, 2))
        points[..., 0] = np.linspace(13., 93., cap.COUNT)
        points[1, 0, cap.CENTRE, 0] = 61.
        rays = cap.ray_interval(points, np.array([2., 4.]))
        np.testing.assert_array_equal(rays, [[-20., 20.], [-11., 9.]])
        a = np.zeros((2, cap.WITH_RAYS))
        a[:, -2:] = rays
        a[:, cap.WITH_CONTACT] = .7
        b = cap.on_actor(a, 1.5, np.eye(3))
        np.testing.assert_array_equal(b[:, -2:], 1.5*rays)
        np.testing.assert_array_equal(b[:, cap.WITH_CONTACT], .7)
        times = np.array([0., .1])
        np.testing.assert_array_equal(np.array(cap.pack(b, times)["mouth"])[:, -2:], 1.5*rays)
        for k in (-1, -2):
            invalid = b.copy()
            invalid[1, k] *= -1
            with self.assertRaisesRegex(ValueError, "lip samples"):
                cap.pack(invalid, times)
        points[0, :, cap.CENTRE, 0] = 96.
        with self.assertRaisesRegex(ValueError, "span"):
            cap.ray_interval(points, np.ones(2))

    def test_outer_edges_are_image_heights_with_the_same_origin_as_gap(self):
        image = np.zeros((64,64), dtype=np.uint8)
        image[20:29] = filmed.UPPER_LIP
        image[35:48] = filmed.LOWER_LIP
        points = np.zeros((2,33,2))
        points[:,:,0] = np.linspace(10.,54.,33)
        points[:,:,1] = 31.5
        row = cap.outer_edges(image, (0,0,64), points, 2., 0.)
        np.testing.assert_allclose(row[0], -6.)
        np.testing.assert_allclose(row[1], 8.)
        shifted = cap.outer_edges(image, (0,0,64), points, 2., 1.)
        np.testing.assert_allclose(shifted, row-1.)
        image[20:29,20:44] = 0
        lost = cap.outer_edges(image, (0,0,64), points, 2., 0.)
        self.assertTrue(np.isnan(lost[0,4]))
        missing = cap.outer_track([lost,lost], .5, np.zeros((2,cap.COUNT)))
        np.testing.assert_array_equal(missing,0.)
        isolated = cap.outer_track([row,lost,row], .5, np.zeros((3,cap.COUNT)))
        self.assertLess(isolated[1,0], isolated[0,0])
        np.testing.assert_allclose(isolated[:,1:10], -6.)
        np.testing.assert_allclose(isolated[:,10:], 8.)

    def test_instant_vowel_does_not_transfer_thickness_to_an_adjacent_seal(self):
        gap = np.array([0., 0., 25., 0., 0.])
        shape = np.linspace(.1, 1., cap.COUNT)
        widths = gap[:, None] * shape
        span = np.linspace(.1, 1., cap.BORDER+2)[1:-1] * gap[:, None]
        marks = np.stack([-6. - span/2, 8. + span/2], axis=1)
        learned = cap.outer_track(marks, .6, widths)
        np.testing.assert_allclose(learned[:, 0], 1.)
        np.testing.assert_allclose(learned[:, 1:].reshape(marks.shape), marks)
        absent = cap.outer_track(np.full_like(marks, np.nan), .6, widths)
        np.testing.assert_array_equal(absent, 0.)
        # 24 Hz, where the normalised kernel may sum to 1 + one ULP
        ready = cap.outer_track(marks, .022*24, widths)
        self.assertTrue(np.all(ready[:, 0] <= 1.))
        self.assertTrue(np.all(ready[:, 0] > .99999))

    def test_registered_border_moves_with_the_actor_and_preserves_confidence(self):
        a = np.zeros((3,cap.WITH_BORDER))
        a[:,cap.COLUMNS] = .3
        a[:,cap.WITH_CONTACT] = .9
        a[:,cap.WITH_CONTACT+1:] = np.linspace(-9.,9.,2*cap.BORDER)
        b = cap.on_actor(a,1.2,np.eye(3))
        np.testing.assert_array_equal(b[:,cap.COLUMNS:cap.WITH_CONTACT+1],a[:,cap.COLUMNS:cap.WITH_CONTACT+1])
        np.testing.assert_allclose(b[:,cap.WITH_CONTACT+1:],1.2*a[:,cap.WITH_CONTACT+1:])
        t = np.array([-.05,0.,.05])
        self.assertEqual(len(cap.pack(b,t)["mouth"][0]),cap.WITH_BORDER+1)
        for k in (cap.COLUMNS,cap.WITH_CONTACT):
            bad = a.copy()
            bad[0,k] = 1.5
            with self.assertRaises(ValueError):
                cap.pack(bad,t)

    def test_upper_incisor_at_lower_lip_survives_a_hidden_cutting_edge(self):
        image = np.zeros((32, 32), dtype=np.int16)
        image[8:11] = filmed.UPPER_LIP
        image[11:16] = filmed.UPPER_TEETH
        image[16:20] = filmed.LOWER_LIP
        seen = lambda x: cap.incisor_contact(image, (0, 0, 32), x, 1)
        self.assertEqual(seen(15), 1)
        image[15, 12:15] = filmed.LOWER_TEETH
        self.assertAlmostEqual(seen(15), 4/7)
        image[15] = 0
        self.assertEqual(seen(15), 0)
        self.assertEqual(seen(31), 0)

    def test_tooth_contact_is_dimensionless_and_stays_with_its_exposure(self):
        values = np.zeros((3, cap.WITH_CONTACT))
        values[:, -1] = [0., 1., .3]
        bound = cap.on_actor(values, 1.12, np.eye(3))
        np.testing.assert_array_equal(bound[:, -1], values[:, -1])
        src = {"film": "line", **cap.pack(bound, np.array([0., .1, .2]))}
        timing = (np.array([.1, .3, .7]), np.array([0., .1, .2]))
        out = np.array(cap.transfer(src, {"film": "line"}, timing)["mouth"])
        np.testing.assert_allclose(out[:, 0], timing[0])
        np.testing.assert_array_equal(out[:, -1], values[:, -1])
        values[-1,-1] = -1
        with self.assertRaisesRegex(ValueError, "lip samples"):
            cap.pack(values, timing[0])

    def test_derivatives_include_off_axis_depth(self):
        body = np.zeros((2, cap.COUNT, 3))
        body[:, :, 0] = np.linspace(-.025, .025, cap.COUNT)
        track = dict(turn=np.stack([np.eye(3)] * 2), place=np.array([[.2, -.1, 1.], [0., 0., 2.]]),
                     psi=np.zeros((2, 1)), beta=np.zeros(1), focal=1000., size=np.array([600, 800]))
        bases = np.zeros((1, *body.shape))
        with patch.object(cap, "rim", return_value=(body, bases, bases)):
            image, px, down, right = cap.projection(track)
            np.testing.assert_allclose(image[:, 0, cap.CENTRE], [[600, 200], [400, 300]])
            np.testing.assert_allclose(px, [1., .5])
            np.testing.assert_allclose(down[0], [0., 1., .1])
            np.testing.assert_allclose(right[0], [1., 0., -.2])
            track["place"][1, 2] = 0
            with self.assertRaisesRegex(ValueError, "projection"):
                cap.projection(track)

    def test_touch_is_zero_and_missing_teeth_are_unknown(self):
        mask = np.zeros((80, 80), np.uint8)
        mask[25:40] = filmed.UPPER_LIP
        mask[40:55] = filmed.LOWER_LIP
        points = np.full((2, cap.COUNT, 2), 39.5)
        points[:, :, 0] = np.linspace(10, 70, cap.COUNT)
        marks = cap.observe(mask, np.array([0, 0, 80]), points, 2.)
        self.assertTrue(np.isnan(marks[0, 2:4]).all())
        gap, centre = cap.profiles(points, marks[1:])
        np.testing.assert_array_equal(gap, 0)
        np.testing.assert_array_equal(centre, 0)
        np.testing.assert_array_equal(cap.exposures(marks), 0)

    def test_edges_in_a_gap_and_mm_scale(self):
        mask = np.zeros((80, 80), np.uint8)
        mask[20:32], mask[48:60] = filmed.UPPER_LIP, filmed.LOWER_LIP
        mask[32:38], mask[44:48] = filmed.UPPER_TEETH, filmed.LOWER_TEETH
        points = np.full((2, cap.COUNT, 2), 39.5)
        rows = cap.observe(mask, np.array([0, 0, 160]), points, 4.)
        np.testing.assert_allclose(cap.exposures(rows)[0], [3, 1, 2, 1, 3, 1])

    def test_one_missing_edge_does_not_invent_contact(self):
        rows = np.array([[0, 7, 3, np.nan, 3, 0], [0, 3, 3, np.nan, 3, 0], [0, 8, 4, 6, 4, 2]])
        read = cap.exposures(rows)
        np.testing.assert_allclose(read[:, [1, 3, 5]], [[1, 0, 0], [0, 0, 0], [1, 1, 1]])
        self.assertEqual(read[1, 0], 3.5)
        self.assertEqual(read[2, 4], 2.)

    def test_samples_are_even_in_the_image(self):
        points = np.zeros((2, cap.COUNT, 2))
        points[:, :, 0] = np.linspace(0, 1, cap.COUNT)**2 * 100
        x = points[0, ::2, 0]
        marks = np.column_stack([x, x + 5.])
        gap, mid = cap.profiles(points, marks)
        np.testing.assert_allclose(gap, 5.)
        np.testing.assert_allclose(mid, np.linspace(2.5, 102.5, cap.COUNT))
        marks[:14] = np.nan
        with self.assertRaisesRegex(ValueError, "contour"):
            cap.profiles(points, marks)

    def test_bad_crop_fails_before_the_segmenter_is_loaded(self):
        for box in (np.ones((2, 3)), np.array([[0, 0, np.nan]]), np.zeros((1, 3))):
            with self.subTest(box=box), self.assertRaisesRegex(ValueError, "positive"):
                film_reader.mouth_parts([np.zeros((1, 1, 3))], box, local=True)

    def test_unavailable_corner_returns_no_displacement(self):
        cap0 = unittest.mock.Mock()
        cap0.read.return_value = (True, np.zeros((20, 20, 3)))
        cap0.grab.return_value = False
        with patch.object(cap.cv2, "VideoCapture", return_value=cap0):
            r = cap.corners(Path("test.mp4"), np.zeros((5, 2, cap.COUNT, 2)), np.ones(5),
                            np.full((5, 18, len(cap.FIELDS)), np.nan), 24.)
        cap0.release.assert_called_once()
        np.testing.assert_array_equal(r, 0)

    def test_partial_decode_releases_the_film(self):
        stream = unittest.mock.Mock()
        stream.read.return_value = (False, None)
        with patch.object(cap.cv2, "VideoCapture", return_value=stream), self.assertRaisesRegex(ValueError, "frame 0"):
            cap.corners(Path("test.mp4"), np.zeros((2, 2, cap.COUNT, 2)), np.ones(2), np.zeros((2, 18, 6)), 24.)
        stream.release.assert_called_once()

    def test_second_voice_maps_every_sample_with_its_phoneme(self):
        values = np.zeros((5, cap.COLUMNS))
        values[:, 25] = [0, 5, 0, 3, 0]
        src = {"film": "line", **cap.pack(values, np.array([-.1, .2, .4, .55, .9]))}
        timing = (np.array([.1, .3, 1.1]), np.array([.1, .4, .8]))
        out = np.array(cap.transfer(src, {"film": "line"}, timing)["mouth"])
        np.testing.assert_allclose(out[:, 0], [-.1, .1667, .3, .6, 1.2])
        np.testing.assert_array_equal(out[:, 1:], values)
        self.assertEqual(cap.transfer(src, {"film": "different"}, timing), {})

    def test_rejects_non_monotone_or_truncated_samples(self):
        for at, features in (([0., .00001], cap.COLUMNS), ([.3, .2], cap.COLUMNS),
                             ([0., np.inf], cap.COLUMNS), ([0., .3], cap.COLUMNS - 1)):
            with self.subTest(at=at), self.assertRaisesRegex(ValueError, "lip samples"):
                cap.pack(np.zeros((2, features)), np.array(at))

    def test_replacement_source_invalidates_old_track(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            clip = root / "speaking.mp4"
            clean, seg, target = cap.files(clip, root)
            for path in (clip, clean, seg):
                path.touch()
            values = np.ones((3, cap.COLUMNS))
            np.savez(target, values=values, version=cap.VERSION)
            np.testing.assert_equal(cap.load(clip, folder=root), values)
            os.utime(clip, (target.stat().st_mtime+2,)*2)
            self.assertIsNone(cap.load(clip, folder=root))
            with self.assertRaisesRegex(ValueError, "replacement"):
                cap.build(clip, folder=root)

    def test_malformed_tracks_do_not_reach_the_browser(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"line.wav").write_bytes(b"audio")
            (root/"face.bin").write_bytes(bytes(20))
            face = dict(file="face.bin", numbers=2, samples=2)
            book = {"takes": [dict(file="line.wav", face=face)]}
            face.update(cap.pack(np.zeros((2, cap.COLUMNS)), np.array([0., .1])))
            check_recordings(book, root)
            for k, v in ((0, 0), (12, -1), (21, np.inf), (5, 1.01), (81, -1)):
                with self.subTest(field=k), self.assertRaisesRegex(ValueError, "lip track"):
                    face["mouth"][1][k] = v
                    check_recordings(book, root)
                face["mouth"][1][k] = .1 if k == 0 else 0

    def test_narrow_corner_opening_survives_uneven_marker_spacing(self):
        # A strip width in the image is independent of the vertex spacing.
        x = np.linspace(0., 1., cap.COUNT)
        points = np.full((2, cap.COUNT, 2), 95.5)
        points[:, :, 0] = 16.+160.*x**2
        mask = np.zeros((192, 192), np.uint8)
        mask[76:96] = filmed.UPPER_LIP
        mask[96:120] = filmed.LOWER_LIP
        mask[96:104, 158:165] = 0
        marks = cap.observe(mask, np.array([0., 0., 192.]), points, 4.)
        self.assertEqual(len(marks), 1+cap.COUNT)
        gap, mid = cap.profiles(points, marks[1:])
        self.assertAlmostEqual(gap[29], 2.)
        self.assertAlmostEqual(mid[29], 1.)
        np.testing.assert_array_equal(gap[[27, 28, 30, 31]], 0.)
