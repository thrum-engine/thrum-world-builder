"""The joint sculpt recovers a known body and refuses to turn image bias into shape."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from thrum_pipeline.sculpt.joint.checks import LIMITS, depth_stats, normal_stats
from thrum_pipeline.sculpt.joint.fit import through_lens
from thrum_pipeline.sculpt.joint.model import camera_basis, contour_points, fit_tilt
from thrum_pipeline.sculpt.joint.texture import harmonics, split_light
from thrum_pipeline.sculpt.sparse_multires import CameraModel


class JointSculptTests(unittest.TestCase):
    def test_camera_axes_match_the_shared_orbit_format(self) -> None:
        for az, el in ((0, 0), (45, 0), (-135, 0), (180, 0), (0, 28), (0, -22)):
            cam = CameraModel.from_orbit_dict({"azimuth_deg": az, "elevation_deg": el, "camera_mode": "ortho", "ortho_scale_m": 1.0, "target_blender_m": [0, 0, 0]}, width=10, height=10)
            r, u, t = camera_basis(torch.tensor(np.deg2rad(az)), torch.tensor(np.deg2rad(el)), torch.zeros((), dtype=torch.float64))
            np.testing.assert_allclose(r, cam.right, atol=1e-9)
            np.testing.assert_allclose(u, cam.up, atol=1e-9)
            np.testing.assert_allclose(t, cam.cam_toward, atol=1e-9)

    def test_tilt_is_recovered_despite_outliers(self) -> None:
        rng = np.random.default_rng(0)
        n = rng.normal(size=(20000, 3))
        n[:, 2] = abs(n[:, 2]) + 0.5
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        seen = n.copy()
        seen[:, :2] = n[:, :2] / 0.9 + [0.02, -0.17]
        seen[:3000] = rng.normal(size=(3000, 3)) * 0.4
        x = fit_tilt(seen, n)
        self.assertLess(abs(x[:, 2] - [-0.018, 0.153]).max(), 0.02)

    def test_outline_sits_on_the_true_edge(self) -> None:
        y, x = np.mgrid[0:200, 0:200] + 0.0
        p, n = contour_points(np.hypot(x - 100, y - 100) < 60)
        self.assertLess(abs(np.hypot(*(p - 100).T) - 60).mean(), 0.5)
        self.assertGreater(((p - 100) / 60 * n).sum(1).min(), 0.95)

    def test_lens_matches_a_pinhole_camera(self) -> None:
        view = SimpleNamespace(width=1664, height=2496, middle=(832.0, 1248.0))
        cam = (*(a.numpy() for a in camera_basis(torch.tensor(0.6, dtype=torch.float64), torch.tensor(0.3, dtype=torch.float64), torch.zeros((), dtype=torch.float64))), 1100.0, 850.0, 1230.0)
        r, u, _, ppm, cx, cy = cam
        v = np.random.default_rng(0).normal(size=(200, 3)) * [0.3, 0.2, 0.6]
        w = through_lens(v, cam, view, 0.2)
        got = np.stack([ppm * (w @ r) + cx, cy - ppm * (w @ u)], 1)
        target = -(cx - 832) / ppm * r + (cy - 1248) / ppm * u
        pin = CameraModel.from_orbit_dict({"azimuth_deg": np.degrees(0.6), "elevation_deg": np.degrees(0.3), "camera_mode": "pinhole", "distance_m": 5.0,
                                           "focal_mm": ppm * 5 * 36 / 1664, "target_blender_m": target.tolist()}, width=1664, height=2496)
        np.testing.assert_allclose(got, pin.project(v)[0], atol=1e-6)

    def test_map_checks_catch_the_faults_they_are_for(self) -> None:
        y, x = np.mgrid[0:1248, 0:832] + 0.0
        a, b = (x - 416) / 260, -(y - 624) / 560
        q = 1 - a**2 - b**2
        mask = q > 0
        z = np.sqrt(np.maximum(q, 1e-4)) * 180  # an ellipsoid, 180 pixels deep
        n = np.stack([a / 260, b / 560, z / 180**2], -1)
        n = np.where(mask[..., None], n / np.linalg.norm(n, axis=2, keepdims=True), [0, 0, 1.0]).astype(np.float32)
        ok = lambda s: s["rim_deg_p50"] < LIMITS["rim_deg_p50"] and s["rim_facing_p50"] < LIMITS["rim_facing_p50"] and s["curl_ratio"] < LIMITS["curl_ratio"]
        self.assertTrue(ok(normal_stats(mask, n)))
        self.assertFalse(ok(normal_stats(mask, n * [-1, 1, 1])))
        r = np.hypot(n[..., 0], n[..., 1])[..., None]  # the old estimator never let the surface turn away at its edge
        xy = n[..., :2] * np.minimum(1, 0.85 / np.maximum(r, 1e-6))
        soft = np.concatenate([xy, np.sqrt(1 - (xy**2).sum(2, keepdims=True))], 2).astype(np.float32)
        self.assertFalse(ok(normal_stats(mask, soft)))
        good, wrong = depth_stats(mask, n, z.astype(np.float32)), depth_stats(mask, n, -z.astype(np.float32))
        self.assertTrue(good["nearer_is_larger"] and good["depth_slope_deg_p50"] < 2.0, good)
        self.assertFalse(wrong["nearer_is_larger"])

    def test_studio_light_is_separated_from_skin_colour(self) -> None:
        rng = np.random.default_rng(0)
        m = 4000
        skin = np.exp(rng.normal(size=(m, 1)) * 0.15 + np.log([0.45, 0.28, 0.2]))
        nrm = rng.normal(size=(8, m, 3))
        nrm[..., 2] = abs(nrm[..., 2])
        nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
        light = np.array([0.0, 0.3, 0.35, 0.25, 0, 0, 0, 0.1, 0])
        col = np.stack([skin * np.exp(harmonics(k) @ light)[:, None] for k in nrm])
        got, _ = split_light(col, nrm, np.ones((8, m)) * nrm[..., 2], np.ones(m, bool))
        err = np.log(got) - np.log(skin)
        self.assertLess((err - err.mean(0)).std(), 0.02)

    def test_eyes_seat_and_blinks_close_on_any_build(self) -> None:
        from thrum_pipeline.sculpt.joint import eyes
        from thrum_pipeline.sculpt.joint.actor import faces
        from thrum_pipeline.sculpt.joint.model import Skin

        skin = Skin()
        full = np.zeros(len(skin.adapter.identity_names))
        full[skin.identity[:6]] = [1.5, -1.0, 0.8, -1.2, 0.6, 1.0]
        x = skin.adapter.evaluate_neutral(full)[0][skin.index]
        # Lids that stand off the eyeball, as a fitted surface leaves them.
        x = x + np.where((skin.groups["left_orbital_region"] > 0.5) | (skin.groups["right_orbital_region"] > 0.5), 1.0, 0.0)[:, None] * [0.0, 0.0, 0.0015]
        made = faces(skin.adapter)
        for e in eyes.seat_pair(skin, x, skin.adapter.split_parts(full)):
            spread = eyes.Spread(skin, x, np.r_[e.upper, e.lower])
            y = x + eyes.rest_on(e, x, spread)
            shut, half = eyes.blink(e, y, made["Blink" + e.side.title()][skin.index], spread)
            r = eyes.report(e, y, shut, half, spread)
            self.assertLess(r["lid_gap_mm"][0], 0.3)
            self.assertLess(r["shut_opening_mm"], 0.3)
            self.assertLess(r["deepest_lid_in_eye_mm"], 0.3)

    def test_parted_lips_close_and_an_open_mouth_stays_open(self) -> None:
        from thrum_pipeline.sculpt.joint.eyes import close_lips
        from thrum_pipeline.sculpt.joint.model import Skin

        skin = Skin()
        x = skin.v0.numpy().astype(np.float64)
        low = np.asarray(skin.groups["lower_lip"]) > 0.5
        for gap, moves in ((0.0025, True), (0.02, False)):
            y = x - low[:, None] * [0.0, gap, 0.0]
            m = close_lips(skin, y)
            self.assertEqual(bool(abs(m).max() > 5e-4), moves)
            if moves:
                self.assertLess(abs(close_lips(skin, y + m)).max(), 3e-4)

    def test_relief_never_folds_the_surface(self) -> None:
        from thrum_pipeline.sculpt.joint.detail import _sharp, _without_folds

        k = 24
        g = np.arange(k * k).reshape(k, k)
        a, b, c, d = g[:-1, :-1].ravel(), g[1:, :-1].ravel(), g[1:, 1:].ravel(), g[:-1, 1:].ravel()
        tris = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
        e = np.unique(np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1), axis=0)
        fine = SimpleNamespace(tris=tris, i=e[:, 0], j=e[:, 1])
        x = np.stack([*np.meshgrid(np.arange(k), np.arange(k), indexing="ij"), np.zeros((k, k))], -1).reshape(-1, 3) * 1e-3
        n = np.tile([0.0, 0.0, 1.0], (k * k, 1))
        h = np.zeros(k * k)
        h[g[12, 12]], h[g[5, 5]] = 5e-3, 1e-4
        eased, hit = _without_folds(fine, x, n, h)
        self.assertGreater(hit, 0)
        self.assertGreater(_sharp(fine, x + n * eased[:, None]).min(), np.cos(np.deg2rad(55)))
        self.assertAlmostEqual(eased[g[5, 5]], 1e-4)  # small relief is left alone


if __name__ == "__main__":
    unittest.main()
