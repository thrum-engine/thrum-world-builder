"""An angle can be measured in parallel without forking native camera libraries."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import os
import threading
import unittest
from unittest.mock import patch

import numpy as np

from thrum_pipeline.sculpt.joint import mouth_teeth as cast


def read(name, pictures):
    stand = SimpleNamespace(teeth=name, pictures=pictures)
    return cast.Fit._look(stand, np.ones(3), 1.4, 6)


def measure(teeth, view, points, reach, *, within):
    if view is None:
        return None
    if view == "failed":
        raise ValueError("Missing dental projection")
    return {"labels": 1, "enamel": 1, "owner": teeth, "view": view,
            "reach": reach, "within": within, "points": points.tolist()}


@patch("multiprocessing.get_context", side_effect=AssertionError("Do not fork a live native camera process"))
class Workers(unittest.TestCase):
    def test_serial_and_parallel_match_in_camera_order(self, _):
        with patch.object(cast, "edges", measure), patch.dict(os.environ):
            os.environ["THRUM_CORES"] = "1"
            ordered = read("cast", ["left", None, "front", "right"])
            os.environ["THRUM_CORES"] = "3"
            self.assertEqual(read("cast", ["left", None, "front", "right"]), ordered)
            self.assertEqual([x and x["view"] for x in ordered], ["left", None, "front", "right"])
            self.assertEqual(ordered[0], {"owner":"cast", "view":"left", "reach":1.4,
                                         "within":6, "points":[1.,1.,1.]})
            self.assertEqual(read("empty", []), [])

    def test_errors_reach_the_caller(self, _):
        with patch.object(cast, "edges", measure), patch.dict(os.environ, THRUM_CORES="2"):
            with self.assertRaisesRegex(ValueError, "Missing dental projection"):
                read("cast", ["left", "failed", "right"])

    def test_parallel_fits_do_not_share_geometry(self, _):
        barrier = threading.Barrier(2, timeout=5)

        def meet(*args, **kwargs):
            if args[1] == "a":
                barrier.wait()
            return measure(*args, **kwargs)

        with patch.object(cast, "edges", meet), patch.dict(os.environ, THRUM_CORES="1"):
            with ThreadPoolExecutor(2) as pool:
                fits = list(pool.map(lambda name: read(name, ["a", "b"]), ("one","two")))
            self.assertEqual([[x["owner"] for x in row] for row in fits], [["one","one"],["two","two"]])

