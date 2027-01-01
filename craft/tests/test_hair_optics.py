"""The table of how one hair scatters light: no light lost or won, the white shine that its surface has, and the file the page loads is the one the code makes."""

import unittest
from pathlib import Path

import numpy as np

from thrum_pipeline.sculpt.joint import hair_optics as optics

TABLE = Path(__file__).resolve().parents[1] / "web/public/lab/hair/optics.bin"
AMONG = TABLE.with_name("many.bin")  # for the light on trial (web/lab/hair/light_try.js)


def around(lobes: np.ndarray) -> np.ndarray:
    """Each lobe summed over all directions around the hair."""
    w = np.full(optics.AZIMUTH, np.pi / (optics.AZIMUTH - 1))
    w[[0, -1]] *= 0.5
    return 2 * (lobes * w[:, None]).sum(2)


class HairOptics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lobes, cls.shares = optics.tables()
        cls.each = around(cls.lobes)

    def test_a_hair_without_pigment_gives_back_all_light(self):
        np.testing.assert_allclose(self.each[0].sum(1), 1, atol=0.01)

    def test_pigment_only_takes_light(self):
        whole = self.each.sum(2)
        self.assertLessEqual(np.diff(whole, axis=0).max(), 1e-6)
        self.assertGreater(whole.min(), 0.05)

    def test_the_white_shine_is_what_the_surface_reflects(self):
        h = (np.arange(4000) + 0.5) / 4000
        for i in (0, 10, 20):
            tilt = 0.5 * np.pi * 0.99 * i / (optics.TILT - 1)
            plain = optics.fresnel(np.cos(tilt) * np.sqrt(1 - h * h)).mean()
            np.testing.assert_allclose(self.each[:, i, 0], plain, rtol=0.02)

    def test_shares_are_the_sums_of_the_lobes(self):
        ahead, back, many, whole = np.moveaxis(self.shares, -1, 0)
        np.testing.assert_allclose(ahead + back, whole)
        np.testing.assert_allclose(whole, self.each.sum(2), atol=1e-6)
        self.assertLessEqual((many + back).max(), 1)

    def test_the_page_loads_this_table(self):
        kept = np.frombuffer(TABLE.read_bytes(), "<f2").astype(float)
        made = np.concatenate([t.astype("<f2").ravel() for t in (self.lobes, self.shares)]).astype(float)
        np.testing.assert_allclose(kept, made, atol=2e-3)

    def test_light_dies_faster_among_darker_hairs_and_never_among_white_ones(self):
        dies = optics.dies(self.shares[..., 0], self.shares[..., 1])
        self.assertLess(dies[0].max(), 0.1)
        self.assertGreater(np.diff(dies[:, 2:], axis=0).min(), 0)
        self.assertLessEqual(dies.max(), 1)

    def test_light_from_hair_to_hair(self):
        """Never less than nothing, less the darker the hairs are, and the table on the disk is the one this code makes."""
        got = np.stack(optics.among(self.lobes[:, 0], self.shares[:, 0], seed=0), -1)  # depth, azimuth, (after, always)
        self.assertGreaterEqual(got.min(), 0)
        self.assertTrue((np.diff(got.sum((1, 2))) < 0).all())
        if AMONG.is_file():
            kept = np.frombuffer(AMONG.read_bytes(), "<f2").astype(float).reshape(optics.DEPTH, optics.TILT, optics.AZIMUTH, 2)
            np.testing.assert_allclose(kept[:, 0], got, atol=2e-3 * got.max())

    def test_thick_hair_has_the_colour_it_was_asked_for(self):
        colour = np.array([0.36, 0.16, 0.08])
        np.testing.assert_allclose(np.exp(-5.888 * np.sqrt(optics.absorption_of(colour))), colour)

    def test_brows_are_made_of_the_two_pigments_hair_has(self):
        both, skin = np.stack([optics.EU, optics.PHEO], 1), np.array([0.56, 0.34, 0.25])
        pale, dark = (optics.natural(np.array(c), skin) for c in ((0.45, 0.27, 0.18), (0.10, 0.06, 0.04)))
        for sigma in (pale, dark):
            much = np.linalg.lstsq(both, sigma, rcond=None)[0]
            self.assertGreater(much.min(), -1e-6)
            np.testing.assert_allclose(both @ much, sigma, atol=2e-3)
        self.assertTrue((dark > pale).all())


if __name__ == "__main__":
    unittest.main()
