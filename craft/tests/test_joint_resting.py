"""The lines of a resting face (thrum_pipeline/sculpt/joint/resting): found, given their depth and judged on made-up skin whose answer is known."""

import unittest

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint.resting import lines, look, solve, studio
from thrum_pipeline.sculpt.joint.resting.flat import Skin, from_page

N, MM = 256, 0.4


def flat_skin() -> Skin:
    """A sheet of skin that the layout stretches by a fifth and leans a little."""
    y, x = np.mgrid[0 : 2 * N, 0 : 2 * N].astype(np.float32) * MM / 2000
    return Skin.of(np.dstack([1.2 * x - 0.1 * y, -y, np.zeros_like(x)]), N)


def fold(at: float = N / 2, deep: float = 0.15, wide: float = 1.6) -> np.ndarray:
    y, x = np.mgrid[0:N, 0:N].astype(np.float32)
    ends = np.clip((N / 4 - np.abs(x - N / 2)) / 8 + 0.5, 0, 1)
    return -deep * np.exp(-0.5 * ((y - at) * MM / wide) ** 2) * ends


def pores() -> np.ndarray:
    r = np.random.default_rng(3).normal(size=(N, N)).astype(np.float32)
    v = cv2.GaussianBlur(r, (0, 0), 1.2)
    return 0.004 * v / v.std()


class Resting(unittest.TestCase):
    def test_slopes_follow_the_skin_and_not_the_layout(self):
        skin = flat_skin()
        y, x = np.mgrid[0:N, 0:N].astype(np.float32) * MM
        s = skin.slopes(0.1 * (1.2 * x - 0.1 * y) + 0.05 * -y)[60:-60, 60:-60]
        assert np.allclose(s[..., 0], 0.1, atol=2e-3) and np.allclose(s[..., 1], 0.05, atol=3e-3)

    def test_a_fold_is_a_line_and_pores_are_none(self):
        skin, w = flat_skin(), np.ones((N, N), np.float32)
        line, way = lines.find([(skin.slopes(fold() + pores()), w)], skin)
        y, x = np.nonzero(line > 0.5)
        assert len(y) > 60 and np.abs((y - N / 2) * MM).max() < 1.5
        assert np.abs(np.sin(way[line > 0.5])).max() < 0.35
        assert (lines.find([(skin.slopes(pores()), w)], skin)[0] > 0.5).sum() == 0

    def test_heights_and_lost_light_are_found_from_shallow_normals_and_freckled_light(self):
        skin, w = flat_skin(), np.ones((N, N), np.float32)
        h = fold()
        c = -0.2 * np.clip(-h / 0.15, 0, 1)
        J = np.zeros((N, N, 3, 3), np.float32)
        J[..., 0], J[..., 1], J[..., 2] = np.float32([0.3, 0.4, 0.45]), np.float32([1.0, 1.25, 1.4]), 1
        s = skin.slopes(h)
        freckle = np.float32([0.55, 1, 1.2])
        spots = -0.1 * (np.random.default_rng(1).random((N, N)) > 0.99).astype(np.float32)
        light = np.einsum("ijcd,ijd->ijc", J, np.dstack([s, c])) + cv2.GaussianBlur(spots, (0, 0), 1.0)[..., None] * 4 * freckle
        view = solve.View("front", 0.6 * s, w, light, J, w, np.stack([freckle, np.float32([0.12, 1, 0.65])]))
        line, way = lines.find([(s, w)], skin)
        got, lost = solve.heights([view], skin, line, way, lambda _: None)
        wanted = (J[..., 1, :] * np.dstack([s, c])).sum(2)
        here = np.abs(np.mgrid[0:N, 0:N][0] - N / 2) * MM < 4
        here[:, : N // 3] = here[:, -N // 3 :] = False
        made = (J[..., 1, :] * np.dstack([skin.slopes(got), lost])).sum(2)
        assert np.corrcoef(made[here], wanted[here])[0, 1] > 0.95
        assert 0.85 < made[here].std() / wanted[here].std() < 1.1
        assert np.abs(lost[~(np.abs(np.mgrid[0:N, 0:N][0] - N / 2) * MM < 6)]).max() < 0.05

    def test_the_check_sees_a_line_that_lies_beside_its_own_and_one_that_is_weak(self):
        skin, w = flat_skin(), np.ones((N, N), np.float32)
        line, way = lines.find([(skin.slopes(fold()), w)], skin)
        part = np.full((N, N), 1, np.uint8)
        row = lambda ours: look.told("front", 2 * fold(), ours, w, line, way, part, skin)[0]
        assert row(2 * fold())["right"] and row(2 * fold())["beside_mm"] == 0
        assert abs(abs(row(2 * fold(N / 2 + 1.5 / MM))["beside_mm"]) - 1.5) <= 0.25 and not row(2 * fold(N / 2 + 1.5 / MM))["right"]
        assert not row(fold())["right"] and abs(row(fold())["strength"] - 0.5) < 0.03

    def test_only_broad_waves_are_handed_over(self):
        skin, w = flat_skin(), np.ones((N, N), np.float32)
        x = np.mgrid[0:N, 0:N][1] * MM * 1.2
        for mm, share in ((1.2, 0.05), (3.0, 0.5), (9.0, 0.93)):
            height, _, _ = solve.handed_over(0.05 * np.sin(2 * np.pi * x / mm).astype(np.float32), np.zeros((N, N), np.float32), w, skin, 2 * N)
            assert abs(height[N // 2 : -N // 2, N // 2 : -N // 2].std() / (0.05 / np.sqrt(2)) - share) < 0.12

    def test_pixels_are_laid_flat_where_they_belong(self):
        layout = np.full((40, 40, 2), np.nan, np.float32)
        layout[10:30, 10:30] = (np.mgrid[0:20, 0:20][::-1].transpose(1, 2, 0) // 2 + 3.5) / (2 * N)
        flat, count, _ = from_page(layout, {"v": np.arange(1600, dtype=np.float32).reshape(40, 40)}, N)
        assert count.sum() == 400 and count[3, 3] == 4 and flat["v"][3, 3] == np.mean([410, 411, 450, 451])

    def test_a_changed_page_is_noticed(self):
        with self.assertRaises(SystemExit):
            studio.worded("something else", studio.SHADER, "shader.js")


if __name__ == "__main__":
    unittest.main()
