import unittest

import numpy as np

from thrum_pipeline.asset.fabrication import Assembly, Finish
from thrum_pipeline.asset.fabrication.support import SupportMesh


class SupportTests(unittest.TestCase):
    def test_only_the_chosen_top_faces_are_tagged(self):
        mesh = SupportMesh()
        part = Assembly("Overpass")
        stone = Finish("Paving")
        part.box(stone, [0, 3, 0], [1, 1, 1])
        with mesh.capture(part, 21):
            part.box(stone, [2, -1, 0], [1, 2, 1])
        with mesh.capture(part, 46):
            part.box(stone, [1, 7, 0], [4, 2, 1])
        data = mesh.triangles()
        self.assertEqual(list(data["tag"]), [21, 21, 46, 46])
        self.assertEqual(data.nbytes, 4 * 40)
        self.assertEqual(data.tobytes()[:4], bytes([21, 0, 0, 0]))
        self.assertTrue(np.all(data["points"][:2, :, 1] == 0))
        self.assertTrue(np.all(data["points"][2:, :, 1] == 8))
        data["tag"][0] = 100
        self.assertEqual(mesh.triangles()["tag"][0], 21)

    def test_steep_and_degenerate_faces_are_removed(self):
        m = SupportMesh()
        p = [[0, 0, 0], [0, 0, 1], [1, 2, 0]]
        m.add(3, p, [[0, 0, 1], [0, 2, 1], [0, 1, 2]], min_up=0.45)
        self.assertEqual(m.triangles().size, 0)
        m.add(3, p, [[0, 0, 1], [0, 2, 1], [0, 1, 2]], min_up=0.44)
        self.assertEqual(m.triangles().size, 1)
        self.assertRaises(ValueError, m.add, 3, p, [[0, 1, -1]])
        self.assertRaises(ValueError, m.add, -1, p, [[0, 1, 2]])

    def test_invalid_blocks_cannot_leak_into_the_next_capture(self):
        m = SupportMesh()
        a = Assembly("Station")
        with self.assertRaises(ValueError), m.capture(a, 1):
            a.box(Finish("Tin"), [0, 0, 0], [1, 1, 1])
            with m.capture(a, 2):
                pass
        self.assertEqual(m.triangles().size, 0)
        with m.capture(a, 3):
            a.box(Finish("Tin"), [1, 2, 3], [1, 1, 1])
        self.assertEqual(m.triangles().size, 2)
