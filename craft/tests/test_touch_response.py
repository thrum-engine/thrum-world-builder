"""Anatomical attachment for both actor exports, independent of joint calibration and sculpt."""
import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from thrum_pipeline.sculpt.joint import playground as p


class TouchResponse(unittest.TestCase):
    def test_map_belongs_to_the_ordered_surface_not_just_the_vertex_count(self):
        uv = np.array([[.25, .75], [0, .125], [1, 0]], dtype=np.float32)
        field = np.array([4, 17, 255], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as work, patch.object(p, "HOME", Path(work)), patch.object(p, "pull_layout", return_value=(uv, field)):
            path = p.publish_touch()
            self.assertEqual(gzip.decompress(path.read_bytes()), bytes(field))
            self.assertNotEqual(p.touch_key(uv), p.touch_key(uv[::-1]))
            self.assertEqual(p.touch_key(uv), path.stem)
            self.assertTrue(np.array_equal(p.pull_for(uv.copy()), field))
            self.assertIsNone(p.pull_for(uv[::-1]))

    def test_shared_body_has_no_soft_lining_and_the_nose_is_supported(self):
        from thrum_pipeline.sculpt.sparse_multires import catmull_clark_operator
        from thrum_pipeline.sculpt.joint.actor import split_corners
        from thrum_pipeline.sculpt.joint.model import Skin
        from thrum_pipeline.sculpt.joint.texture import fine_uv

        skin = Skin()
        op, q = catmull_clark_operator(len(skin.index), skin.quads)
        ids, corners, _ = split_corners(q, fine_uv(skin, None, 1))
        uv, mm = p.pull_layout()
        np.testing.assert_array_equal(uv, np.column_stack((corners[:, 0], 1 - corners[:, 1])).clip(0, 1).astype("<f4"))
        self.assertEqual(len(mm), len(ids))
        self.assertEqual(mm.dtype, np.uint8)
        cavity = (op @ skin.cavity.astype(float))[ids] > .5
        np.testing.assert_array_equal(mm == 255, cavity)

        def amount(region):
            here = (op @ np.asarray(skin.groups[region], float))[ids] > .5
            return np.median(mm[here & ~cavity])
        for side in ("left", "right"):
            self.assertGreater(amount(f"{side}_cheek_region"), 2 * amount("nose_region"))
            self.assertGreater(amount(f"{side}_cheek_region"), amount(f"{side}_zygomatic_region"))
        self.assertLess(amount("forehead_region"), amount("nose_region"))
        self.assertLessEqual(mm[~cavity].max(), 60)
