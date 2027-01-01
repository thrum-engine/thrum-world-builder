"""Motion of a rigid patch in the original two cameras."""
import unittest
import numpy as np
from thrum_pipeline.sculpt.joint.speech import posture
from tests.test_film_distance import example


class SkullTravel(unittest.TestCase):
    def test_translation_keeps_actor_scale_and_camera_axes(self):
        h, actor, r, scale, q, nod = example()
        shift = np.array([-.004, .002, .015])
        r["place"][5:] += shift
        poses, ratio, axes, err, (anchor, travel) = posture.register(
            r, actor, np.arange(len(actor)), h, slice(5), travel=True)
        np.testing.assert_allclose(anchor, actor.mean(0), atol=1e-9)
        np.testing.assert_allclose(poses.as_matrix(), nod, atol=1e-8)
        np.testing.assert_allclose(travel[:5], 0, atol=1e-9)
        np.testing.assert_allclose(travel[5:], np.tile(scale * shift * [1, -1, -1], (2, 1)), atol=1e-9)

    def test_pivot_is_independent_of_head_origin(self):
        h, actor, r, *_ = example()
        offset = np.array([.03, -.025, .09])
        h.mean += offset
        r["place"] -= r["turn"] @ offset
        *_, (centre, travel) = posture.register(r, actor, np.arange(len(actor)), h, slice(5), travel=True)
        np.testing.assert_allclose(travel, 0, atol=1e-8)

    def test_edited_clock_for_alternative_voice(self):
        ids = np.arange(2, 7)
        first = [1., 2., 3.]
        track = np.arange(7)[:, None] * np.array([[.001, 0, .002]])
        times = np.array([-.1, .0, .04, .08, .11])
        travel = np.array([.01, 1.65, .2]), track
        heads = np.tile(first, (len(ids), 1))
        out = posture.skull_path(travel, ids, times, heads)
        np.testing.assert_allclose(np.array(out["rows"])[:, 0], times)
        np.testing.assert_allclose(out["rows"][0][1:], 0.)
        self.assertEqual(out["first"], first)
        with self.assertRaises(ValueError):
            posture.skull_path(travel, ids, times[::-1], heads)
