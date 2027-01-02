"""Which build a published body was made from."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from thrum_pipeline.sculpt.joint import eyes_make


class Origin(unittest.TestCase):
    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.joint = Path(held.name) / "joint"
        rng = np.random.default_rng(0)
        self.rest = rng.uniform(0, 1.8, (20000, 3))
        self.face = self.rest.copy()
        self.face[:1500] += rng.uniform(0.0005, 0.002, (1500, 3))  # only the face is another

    def build(self, name: str, rest: np.ndarray, form: np.ndarray | None = None, age: float = 0) -> None:
        folder = self.joint / name
        folder.mkdir(parents=True)
        np.save(folder / "detail_rest.npy", rest)
        if form is not None:
            np.save(folder / "form_rest.npy", form)
        os.utime(folder / "detail_rest.npy", (1e9 - age, 1e9 - age))

    def found(self, name: str, points: np.ndarray) -> str:
        more = np.concatenate([points, np.random.default_rng(1).uniform(0, 1.8, (4000, 3))])  # a published body has points of its own besides
        with mock.patch.object(eyes_make, "JOINT", self.joint), mock.patch.object(eyes_make, "fitted_origin", return_value=None), \
                mock.patch.object(eyes_make, "read_body", return_value={"p": more, "sha256": "x"}):
            folder, tag = eyes_make.origin(name)
        return f"{folder.name}/{tag}"

    def test_of_two_builds_that_differ_in_the_face_alone_it_is_the_one_with_this_face(self):
        self.build("somebody/v1", self.rest)
        self.build("somebody/v2", self.rest, self.face, age=50)  # the older file must not decide
        self.assertEqual(self.found("somebody-v2", self.face), "somebody/v2")
        self.assertEqual(self.found("somebody-v1", self.rest), "somebody/v1")

    def test_of_two_that_are_the_same_it_is_the_one_of_this_name(self):
        self.build("somebody/v1", self.rest)
        self.build("somebody/v2", self.rest, age=50)
        self.assertEqual(self.found("somebody-v2", self.rest), "somebody/v2")

    def test_nobody_is_taken_for_somebody_else(self):
        self.build("somebody/v1", self.rest)
        with self.assertRaises(SystemExit):
            self.found("another-v1", np.random.default_rng(3).uniform(0, 1.8, (20000, 3)))


if __name__ == "__main__":
    unittest.main()
