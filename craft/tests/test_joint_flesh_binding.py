"""Bad pose inputs should stop the build while the binding is still in Python."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from thrum_pipeline.sculpt.joint.softbody import core
from thrum_pipeline.sculpt.joint.softbody.fair import Fair


class Binding(unittest.TestCase):
    def setUp(self):
        self.tables = dict(
            parent=np.array([-1, 0]),
            rest=np.zeros((2, 4)),
            bind_start=np.array([0, 1, 3], np.uint32),
            bind_joint=np.array([0, 0, 1], np.uint32),
            bind_weight=np.array([1., .3, .7], np.float32),
        )

    def test_blended_and_rigid_bindings(self):
        core.check_binding(self.tables, 2)

    def test_empty_binding_never_starts_native_solver(self):
        with patch.object(core, "native") as native:
            with self.assertRaisesRegex(ValueError, "at least one joint"):
                core.Core(self.tables | dict(bind_start=np.array([0, 0, 3])))
            native.assert_not_called()

    def test_bad_offsets_and_joints(self):
        for key, values in [
            ("bind_start", [1, 2, 3]),
            ("bind_start", [0, 3, 2]),
            ("bind_start", [0, 1, 4]),
            ("bind_start", [0, 1]),
            ("bind_joint", [0, -1, 1]),
            ("bind_joint", [0, 2, 1]),
            ("bind_joint", [0, 1, 1.5]),
        ]:
            with self.subTest(key=key, values=values), self.assertRaises(ValueError):
                core.check_binding(self.tables | {key: np.array(values)}, 2)

    def test_bad_weights(self):
        for weights in [[1, .2, .7], [1, 0, 0], [1, .2], [1, -.2, 1.2], [1, np.nan, 0]]:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                core.check_binding(self.tables | dict(bind_weight=np.array(weights)), 2)

    def test_fair_requires_joints(self):
        with self.assertRaisesRegex(ValueError, "Solid"):
            Fair(None, SimpleNamespace(carry=None))

