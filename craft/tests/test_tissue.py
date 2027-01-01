"""Anatomical support and a fail-closed attachment to the exact export."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from thrum_pipeline.sculpt.joint.softbody import material as M, response as R
from thrum_pipeline.sculpt.joint.playground import touch_key


class NasalSupport(unittest.TestCase):
    def test_self_similarity_and_scope(self):
        c = np.array([-.003, 1.57, .15])
        points = np.array([[0, 0, 0], [0, .027, -.015], [0, -.021, -.014],
                           [.010, -.005, -.005], [-.010, -.005, -.005]]) + c
        r = np.array([.02, .021, .02])
        mode = M.Nose(c, r).shape(points)
        np.testing.assert_array_equal(mode[:3], [1, 0, 0])
        self.assertAlmostEqual(mode[3], mode[4])
        self.assertGreater(mode[3], 0)
        np.testing.assert_allclose(M.Nose(c*1.17, r*1.17).shape(points*1.17), mode)

    def test_body_not_vertex_count_owns_a_material(self):
        uv = np.array([[.25, .75], [0, .125], [1, 0]], dtype=np.float32)
        h = dict(source="A", vertices=3, center=[0, 1.6, .13], radii=[.02] * 3,
                 muscles=["Belly"], routes=["Ankle"], layout=touch_key(uv))
        data = {k: np.zeros(3, np.uint8) for k in R.COLUMNS}
        data["dermis"][:] = 128
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "attachment.bin"
            p = path.write_bytes(R.encode(h, data))
            self.assertGreater(p, 0)
            self.assertEqual(R.verify(path, "A", uv), 3)
            for source, layout in (("B", uv), ("A", uv[::-1])):
                with self.assertRaises(ValueError):
                    R.verify(path, source, layout)
            for invalid in (dict(radii=[0]*3), dict(columns=[]), dict(vertices=77)):
                if "columns" in invalid:
                    path.write_bytes(R.encode(h, dict(list(data.items())[1:])))
                else:
                    path.write_bytes(R.encode(h | invalid, data))
                with self.assertRaises(ValueError):
                    R.verify(path, "A", uv)
            data["route"][0] = 2
            path.write_bytes(R.encode(h, data))
            with self.assertRaises(ValueError):
                R.verify(path, "A", uv)

    def test_no_invented_muscle_over_cartilage_or_bone(self):
        from unittest.mock import patch
        v = np.ones(4)
        top = SimpleNamespace(count=4, skin=SimpleNamespace(groups={k+"_region":v*0 for k in
            ("forehead", "middle_brow", "left_brow", "right_brow", "left_zygomatic", "right_zygomatic")}))
        ch = SimpleNamespace(top=top)
        lay = SimpleNamespace(bony=np.array([0, 1, 0, 0]), muscle=v*.006, deep=v*.012, gut=v*0, size={"bmi":21})
        geom = (M.Nose(v[:3], v[:3]*.02), np.array([1.,0,0,0]), v*0, v*.003)
        routes = dict(cover=v*0, route=v*-1)
        with patch.object(M, "nose", return_value=geom), patch.object(M, "retain", return_value=v*0), \
             patch.object(M, "smooth", side_effect=lambda t,a,*_:a), patch.object(M, "coat", return_value=(v*.00012, v*.00135)):
            m = M.material(ch, lay, routes)
        np.testing.assert_allclose(m.depth, [.003, .012, .012, .012])
        np.testing.assert_allclose(m.muscle, [0, 0, .006, .006])
        self.assertTrue(np.all(m.fat >= 0))
        self.assertGreater(m.fascia[0], 0)
        self.assertGreater(m.fascia[1], 0)
