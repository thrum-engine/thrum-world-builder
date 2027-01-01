"""A moving rim must not drag the upper incisors around."""

import unittest

import numpy as np

from thrum_pipeline.sculpt.joint import mouth_seating as solve

POINTS = np.array([[-5.0, -1.0, 0.0], [5.0, -1.0, 0.0], [5.0, 4.0, 0.0], [-5.0, 4.0, 0.0]])
FACES = np.array([[0, 1, 2, 3]])


def track(shift, size=6):
    d = np.zeros((size, 160))
    d[:, 2] = -1.0
    d[:, 76] = 1.0
    d[:, [5, 9, 104]] = 1.0
    d[:, 8] = 2.0
    d[:, 26] = np.linspace(10.0, 17.0, size)
    d[:, 106] = np.linspace(-2.0, 1.0, size)
    d[:, 4] = 1.0 - shift - d[:, 106] + 0.5 * d[:, 26]
    return d


def fit(*tracks):
    return solve.fit(tracks, POINTS, FACES, np.zeros(3), lambda *a: None)


class IncisorTests(unittest.TestCase):
    def test_silhouette_requires_teeth_across_the_strip(self):
        for centre, seen in [(0, True), (-6, False), (8, False)]:
            y = solve.edge(POINTS, FACES, np.eye(3)[0], -np.eye(3)[1], centre)
            if seen:
                self.assertEqual(y, 1.0)
            else:
                self.assertTrue(np.isnan(y))

    def test_rim_and_gap_can_change_independently_of_the_crown(self):
        self.assertAlmostEqual(fit(track(-0.77)), -0.77)
        self.assertAlmostEqual(fit(track(1.09)), 1.09)

    def test_pose_and_nonzero_neutral_are_in_actor_axes(self):
        d = track(0.8)
        d[:, 1:4] = [0.0, -0.8, 0.6]
        d[:, 4] = 0.8 * (3.0 - 0.8) - 0.6 - d[:, 106] + 0.5 * d[:, 26]
        self.assertAlmostEqual(solve.fit([d], POINTS, FACES, np.array([0.0, 2.0, 1.0]), lambda *a: None), 0.8)

    def test_one_vote_per_film_and_robust_to_misread_edges(self):
        d = track(-0.2, 80)
        d[:9, 4] += 6.0
        self.assertAlmostEqual(fit(d, track(-0.8)), -0.5)

    def test_uncertain_or_unregistered_frames_do_not_move_the_bite(self):
        for column in (104, 5, 8, 9):
            d = track(0.6)
            d[2:, column] = 0
            with self.assertRaisesRegex(ValueError, "No unobstructed"):
                fit(d, track(0.8)[:, :104])

    def test_reject_conflicting_or_unsafe_solutions(self):
        for tracks in [(track(-0.8), track(0.8)), (track(4.5),)]:
            with self.assertRaisesRegex(ValueError, "Unresolved"):
                fit(*tracks)
