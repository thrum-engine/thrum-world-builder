"""The steps that turn ten photographs into one surface: inner edges, blending where photographs are weak, toes, close-ups."""

import unittest

import cv2
import numpy as np
from scipy.signal import find_peaks

from thrum_pipeline.sculpt.joint import closeup, lock, toes
from thrum_pipeline.sculpt.joint.detail import Fine
from thrum_pipeline.sculpt.joint.model import Skin, overlap_edges, raster
from thrum_pipeline.sculpt.joint.surface import graph_laplacian
from thrum_pipeline.sculpt.sparse_multires import compute_vertex_normals


def facing(x: np.ndarray, tris: np.ndarray) -> np.ndarray:
    p = x[tris]
    c = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    return c / np.maximum(1e-14, np.linalg.norm(c, axis=1, keepdims=True))


class LockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.skin = Skin()

    def test_a_drawn_body_and_its_photograph_agree_on_which_side_of_an_edge_is_near(self) -> None:
        """`raster` gives distance and photographs give nearness. Mixed up, every inner edge points the wrong way."""
        plate = lambda x0, x1, near: np.array([[x0, near, -0.4], [x1, near, -0.4], [x1, near, 0.4], [x0, near, 0.4]], float)
        v = np.vstack([plate(-0.5, 0.5, 0.0), plate(-0.2, 0.1, 0.2)])  # the camera looks along -Y from +Y
        t = np.array([[0, 2, 1], [0, 3, 2], [4, 6, 5], [4, 7, 6]], np.int32)
        r, u, toward = np.array([-1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0])
        _, (tid, z) = raster(v, t, r, u, toward, 400.0, 256.0, 200.0, 512, 400)
        p, n = overlap_edges(np.where(tid >= 0, -z, np.nan), 1.0)
        self.assertGreater(len(p), 200)
        side = np.abs(n[:, 0]) > 0.9
        away = np.where(p[:, 0] < 256 + 400 * 0.05, -1.0, 1.0)  # out of the near plate, whose middle is at x = -0.05
        self.assertGreater((n[side, 0] * away[side] > 0.9).mean(), 0.98)

    def test_two_photographs_that_disagree_meet_without_a_step(self) -> None:
        skin = self.skin
        x = skin.v0.numpy().astype(np.float64)
        own, c = facing(x, skin.tris), x[skin.tris].mean(1)
        a = np.radians(14.0)
        turned = own @ np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]).T
        left = c[:, 0] > 0
        field = np.where(left[:, None], turned, own)
        cover = np.clip((np.abs(c[:, 0]) - 0.002) / 0.03, 0.03, 1.0)  # both photographs are weak where they meet
        out = lock.bridge(skin, graph_laplacian(skin.quads, len(x)), x, field, cover)
        crown = (c[:, 1] > c[:, 1].max() - 0.05) & (np.abs(c[:, 0]) < 0.05)
        added = np.degrees(np.arccos(np.clip((out * own).sum(1), -1, 1)))
        by = lambda lo, hi: np.median(added[crown & (c[:, 0] > lo) & (c[:, 0] < hi)])
        self.assertLess(by(-0.05, -0.035), 0.5)
        self.assertGreater(by(0.035, 0.05), 8.0)
        self.assertLess(by(0.0, 0.006) - by(-0.006, 0.0), 4.0)  # it was a step of the full 14
        sure = cover > 0.96
        np.testing.assert_allclose(out[sure], field[sure], atol=1e-6)

    def test_every_foot_gets_five_separate_toes_and_the_rest_stays_put(self) -> None:
        skin = self.skin
        fine = Fine(skin)
        v0 = skin.v0.numpy().astype(np.float64)
        x = fine.P @ v0
        own = [skin.joint[f"{s}_{b}"] for s in ("left", "right") for b in ("foot", "toe_base")]
        foot = fine.P @ (skin.lbs_w.numpy() * np.isin(skin.lbs_idx.numpy(), own)).sum(1) > 0.5
        count = {}
        for side, sign in (("left", 1.0), ("right", -1.0)):
            mirror = np.array([sign, 1.0, 1.0])
            t = toes.Toes(x * mirror, compute_vertex_normals(x, fine.tris) * mirror, foot)
            y = x.copy()
            y[t.ids] += t(np.zeros(toes.COUNT)) * mirror
            self.assertTrue((x[t.ids, 0] * sign > 0).all())
            self.assertLess(np.linalg.norm(y - x, axis=1)[~foot].max(), 1e-9)
            # Seen from above, the skin rises and falls once for each toe along a line just past where they join.
            p, grid = y[t.ids], 0.0005
            left, wide = 10 - p[:, 0].min() / grid, int(np.ptp(p[:, 0]) / grid) + 20
            _, (tid, z) = raster(y, fine.tris[foot[fine.tris].all(1)], np.array([1.0, 0, 0]), np.array([0, 0, -1.0]), np.array([0, 1.0, 0]), 1 / grid, left, 0.0, wide, 400)
            across = np.arange(p[:, 0].min(), p[:, 0].max(), grid)
            row, col = np.rint((toes._line(np.abs(across)) + 0.010) / grid).astype(int), np.rint(across / grid + left).astype(int)
            height = np.where(tid[row, col] >= 0, -z[row, col], np.nan)
            floor = np.nanmin(height)
            height = np.r_[floor - 0.01, np.where(np.isfinite(height), height, floor - 0.01), floor - 0.01]
            count[side] = len(find_peaks(height, prominence=0.0015)[0])
        self.assertEqual(count, {"left": 5, "right": 5})

    def test_a_close_up_is_laid_where_the_photograph_shows_the_same_skin(self) -> None:
        rng = np.random.default_rng(1)
        h = cv2.GaussianBlur(rng.normal(size=(640, 640)).astype(np.float32), (0, 0), 9)
        h = h / h.std() * 7
        gy, gx = np.gradient(h)
        n = np.stack([-gx, gy, np.ones_like(h)], -1)
        near = (n / np.linalg.norm(n, axis=2, keepdims=True)).astype(np.float32)
        yy, xx = np.mgrid[0:640, 0:640].astype(np.float32)
        near *= (np.hypot(xx - 320, yy - 320) < 290)[..., None]
        s, dx, dy = 1.012, 6.0, -4.0  # the close-up is a little larger and a little off
        far = cv2.remap(near, (xx - 320) * s + 320 + dx, (yy - 320) * s + 320 + dy, cv2.INTER_LINEAR)
        flow, rec = closeup.align(cv2.resize(far, (160, 160), interpolation=cv2.INTER_AREA), near)
        mid = slice(80, 240)
        yy, xx = np.mgrid[0:320, 0:320] / 320.0
        want = np.stack([(xx - 0.5) * (s - 1) + dx / 640, (yy - 0.5) * (s - 1) + dy / 640], -1)
        self.assertLess(np.abs(flow[mid, mid] - want[mid, mid]).max(), 0.003)
        self.assertLess(rec["apart_deg"][1], rec["apart_deg"][0])


if __name__ == "__main__":
    unittest.main()
