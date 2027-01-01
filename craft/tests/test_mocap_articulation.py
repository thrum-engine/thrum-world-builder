"""A change in the crop must not be interpreted as a change in posture."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from thrum_pipeline.sculpt.joint.mocap import articulation as hand


class HandFit(unittest.TestCase):
    def setUp(self):
        rand = torch.Generator().manual_seed(7)
        self.uv = 30 * torch.randn(4, 2, 21, 2, dtype=hand.D, generator=rand)
        self.mark = torch.cat((self.uv + torch.randn(self.uv.shape, dtype=hand.D, generator=rand),
                               torch.rand(4, 2, 21, 1, dtype=hand.D, generator=rand)), -1)
        self.j = torch.randn(4, 2, 21, 2, 5, dtype=hand.D, generator=rand)
        self.scale = torch.tensor([[190., 550.], [390., 360.], [600., 410.], [240., 360.]], dtype=hand.D)

    def centred(self):
        return hand.centred(self.uv, self.j, self.mark, self.scale)

    def test_independent_offsets_only_change_wrist_association(self):
        r, j, w = self.centred()
        self.mark[..., :2] += torch.arange(16, dtype=hand.D).reshape(4, 2, 1, 2)
        r2, j2, w2 = self.centred()
        torch.testing.assert_close(r2, r)
        torch.testing.assert_close(j2, j)
        norm = lambda a: a / a.sum(-1, keepdim=True)
        torch.testing.assert_close(norm(w2), norm(w))
        self.assertLess(float(w2[-1].sum()), float(w[-1].sum()))

    def test_matches_joint_solve_with_free_camera_translation(self):
        # Eliminate a pair of free variables from the full normal equations.
        r, j, w = self.centred()
        w = w[0, 0].repeat_interleave(2)
        x = self.j[0, 0].reshape(-1, 5)
        y = (self.uv - self.mark[..., :2])[0, 0].flatten()
        a = torch.cat((x, torch.eye(2, dtype=hand.D).repeat(21, 1)), 1)
        joint = torch.linalg.lstsq(a * w.sqrt()[:, None], y * w.sqrt()).solution
        b = j[0, 0].reshape(-1, 5)
        actual = torch.linalg.lstsq(b * w.sqrt()[:, None], r[0, 0].flatten() * w.sqrt()).solution
        torch.testing.assert_close(actual, joint[:5])

    def test_missing_detections_cannot_move_a_neighbour(self):
        base = self.centred()
        self.mark[:, 1] = torch.nan
        self.mark[1, 0, 5, :2] = torch.tensor([torch.inf, torch.nan])
        self.mark[1, 0, 6, 2] = -1
        self.mark[1, 0, 7, 2] = 0
        r, j, w = self.centred()
        for got, old in zip((r, j, w), base):
            self.assertTrue(torch.isfinite(got).all())
            torch.testing.assert_close(got[0, 0], old[0, 0])
        self.assertFalse(w[:, 1].any())
        self.assertFalse(w[1, 0, 5:8].any())

    def test_a_bad_tip_cannot_move_the_whole_palm(self):
        self.mark[..., :2] = self.uv
        self.mark[..., 2] = 1.
        self.mark[..., 8, 0] += 100
        r, _, w = self.centred()
        self.assertLess(float(r[..., 0, :].abs().max()), .12)
        self.assertTrue((w[..., 8] < .01 * w[..., 0]).all())

    def test_uniform_image_motion_has_no_joint_derivative(self):
        self.j[..., 0] = 1.
        _, a, _ = self.centred()
        self.assertLess(float(a[..., 0].abs().max()), 1e-12)

    def test_no_vote_from_duplicate_frames_or_unassociated_fingers(self):
        # Both hands have a thumb and fingers on a repeated picture. On
        # the two genuine exposures the wrist or the fingers are missing.
        h = np.ones((3, 2, 21, 3))
        h[0, :, 0] = np.nan
        h[2, :, 2:] = np.nan
        saved = h.copy()
        q = SimpleNamespace(th=torch.zeros(3, 4))
        hand.refine(SimpleNamespace(m=None), q, [], [SimpleNamespace(seen={"hand": h})],
                    [True, False, True])
        np.testing.assert_equal(saved, h)
        self.assertFalse(q.th.any())

    def test_only_seen_hands_may_turn_about_the_wrist(self):
        names = ["yaw", "Head x", "LeftForeArm bend", "RightArm turn"]
        for side in hand.SIDES:
            names += [side + "ForeArm turn", *(side + "Hand " + axis for axis in "xyz")]
            names += [side + f + " " + a for f in hand.FINGERS
                      for a in ("bend 1", "bend 2", "bend 3", "spread")]
        m = SimpleNamespace(slot={name: i for i, name in enumerate(names)})
        self.assertEqual(hand.columns(m, [True, False]).tolist(), list(range(4, 28)))
        self.assertEqual(hand.columns(m, [False, True]).tolist(), list(range(28, 52)))
        self.assertEqual(hand.columns(m, [False, False]).tolist(), [])
