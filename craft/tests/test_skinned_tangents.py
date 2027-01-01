"""A skin's normal map is lit the right way up: green leans up the picture, as glTF has it."""

import unittest

import numpy as np

from thrum_pipeline.export.skinned import normals, tangents


class TangentTests(unittest.TestCase):
    def test_the_third_direction_points_up_the_picture(self) -> None:
        v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
        f = np.array([[0, 1, 2], [0, 2, 3]])
        n = normals(v, f)
        for mirrored in (False, True):
            u = 1 - v[:, 0] if mirrored else v[:, 0]
            uv = np.c_[u, 1 - v[:, 1]]  # glTF counts v down the picture: what is on top of the picture is on top of the square
            t = tangents(v, f, uv, n)
            up = np.cross(n, t[:, :3]) * t[:, 3:]
            with self.subTest(mirrored=mirrored):
                np.testing.assert_allclose(up, np.tile([0, 1, 0], (4, 1)), atol=1e-9)
                np.testing.assert_allclose(t[:, :3], np.tile([-1 if mirrored else 1, 0, 0], (4, 1)), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
