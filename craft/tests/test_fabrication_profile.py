import unittest

import numpy as np

from thrum_pipeline.asset.fabrication.profile import conform, relief_scores


class Profiles(unittest.TestCase):
    def test_patch_recovers_crown_without_moving_seams(self):
        y, x = np.mgrid[-1:1:17j, -1:1:13j]
        guide = 0.5 + 0.3 * y
        actual = guide + 0.14 * (1 - x**2)
        obs = actual.copy()
        obs[8, 6] = np.nan
        obs[7, 6] = 1.7
        obs[9, 6] = 0.31
        use = np.ones_like(guide)
        use[9, 6] = 0.0
        solved = conform(guide, obs, reach=0.25, confidence=use, lock=abs(x) == 1)
        np.testing.assert_array_equal(solved[:, [0, -1]], guide[:, [0, -1]])
        np.testing.assert_allclose(solved, actual, atol=0.019)

    def test_curve_retains_edges_and_holes(self):
        x = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
        np.testing.assert_array_equal(conform(x, np.nan, reach=0.1), x)
        y = conform(x, x + 0.05, reach=0.1, lock=[True] * 3 + [False] * 3)
        np.testing.assert_array_equal(y[:3], x[:3])
        self.assertAlmostEqual(y[-1], 2.05, places=2)
        for arg in (
            dict(reach=0.1, confidence=1.1),
            dict(reach=-1),
            dict(reach=0.1, prior=0.0),
        ):
            with self.assertRaises(ValueError):
                conform(x, x, **arg)

    def test_flattening_is_measurable_even_with_a_perfect_outline(self):
        y, x = np.mgrid[-1:1:21j, -1:1:21j]
        dome = 0.5 - 0.39 * x * x
        same = relief_scores(dome, dome, pitch=0.1, band=0.03)
        self.assertEqual(same["coverage"], 1.0)
        self.assertLess(same["tilt"], 0.00001)
        bad = relief_scores(dome, x * 0 + 0.5, pitch=0.1, band=0.03)
        self.assertLess(bad["coverage"], 0.33)
        self.assertGreater(bad["tilt"], 11.0)
        dome[:5, :] = np.nan
        report = relief_scores(dome, np.ones_like(dome), pitch=0.1, band=1.0)
        self.assertEqual(report["within"], 16 * 21)
        self.assertEqual(report["area"], 21 * 21)


class BendTest(unittest.TestCase):
    def fitting(self):
        from thrum_pipeline.asset.fabrication.assembly import Assembly

        source = Assembly("trim")
        source.grid(
            "steel",
            np.array(
                [
                    [[-1.0, 0.0, 0.125], [1.0, 0.0, 0.125]],
                    [[-1.0, 1.0, 0.125], [1.0, 1.0, 0.125]],
                ]
            ),
        )
        return source

    def test_shear_preserves_relief_and_transports_normals(self):
        from thrum_pipeline.asset.fabrication.profile import bend

        flat = self.fitting()
        curved = bend(flat, [0, 0, 9], lambda q: q[:, 0] ** 2 + 0.25 * q[:, 1])
        name, (p, n, uv, f) = next(curved.batches())
        _, (before, _, prior, indices) = next(flat.batches())
        self.assertEqual(name, "steel")
        np.testing.assert_array_equal(f, indices)
        np.testing.assert_array_equal(uv, prior)
        np.testing.assert_allclose(before[:, 2], 0.125)
        np.testing.assert_allclose(p[:, 2], 1.125 + 0.25 * p[:, 1])
        np.testing.assert_allclose(n[:, 0] + 2 * p[:, 0] * n[:, 2], 0.0, atol=1.0e-6)
        np.testing.assert_allclose(n[:, 1] + 0.25 * n[:, 2], 0.0, atol=1.0e-6)
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1.0e-6)

    def test_bad_field_is_rejected(self):
        from thrum_pipeline.asset.fabrication.profile import bend

        with self.assertRaises(ValueError):
            bend(self.fitting(), [0, 0, 0], lambda q: 0.0)
        with self.assertRaises(ValueError):
            bend(self.fitting(), [0, 1, 1], lambda q: np.nan)
