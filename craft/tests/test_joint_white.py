"""What a skin that is too warm does to the lamps of a person's portraits, and how it is found (white.py)."""

import base64
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from thrum_pipeline.sculpt.joint import white


def lamp(colour, wall=(0.6, 0.6, 0.6)):
    sky = np.tile(np.asarray(colour) * 0.5, (24, 48, 1)).astype(np.float16)
    return {"key": {"az": 30.0, "el": 25.0, "colour": list(colour), "E": 3.0, "wide": 7.0}, "dome": {"width": 48, "height": 24, "half": base64.b64encode(sky.tobytes()).decode()}, "backdrop": list(wall)}


class White(unittest.TestCase):
    def setUp(self):
        self.was, self.dir = os.getcwd(), tempfile.TemporaryDirectory()
        os.chdir(self.dir.name)
        for p in ("web/public/actors/one", "web/public/lab/skin/one"):
            Path(p).mkdir(parents=True)

    def tearDown(self):
        os.chdir(self.was)
        self.dir.cleanup()

    def run_it(self, lamps, own=(1.0, 1.0, 1.0)):
        cam = {"back": [0, 0, 1]}
        Path("web/public/actors/one/targets.json").write_text(json.dumps({k: {"camera": cam, "lamp": v} for k, v in lamps.items()}))
        Path("web/public/lab/skin/one/skin.json").write_text(json.dumps({"own_colour": list(own)}))
        import sys

        keep, sys.argv = sys.argv, ["white", "one"]
        try:
            self.assertEqual(white.main(), 0)
        finally:
            sys.argv = keep
        return json.loads(Path("web/public/actors/one/targets.json").read_text()), json.loads(Path("web/public/lab/skin/one/skin.json").read_text())

    def test_the_skin_takes_on_what_all_lamps_share(self):
        book, skin = self.run_it({k: lamp((0.92, 1.01, 1.09)) for k in "abc"})
        own = np.array(skin["own_colour"])
        np.testing.assert_allclose(own / own[1], np.array([0.92, 1.01, 1.09]) / 1.01, atol=2e-3)
        for e in book.values():
            c = white.falls(e["lamp"], np.array([0, 0, 1.0]))
            np.testing.assert_allclose(c / c[1], 1, atol=3e-3)

    def test_a_second_run_finds_nothing(self):
        book, skin = self.run_it({"a": lamp((0.92, 1.01, 1.09)), "b": lamp((0.97, 1.0, 1.04))})
        again = white.shared([book], ["head"], say=lambda *_: None)
        np.testing.assert_allclose(again, 1, atol=2e-3)

    def test_what_one_portrait_has_alone_stays_in_its_lamp(self):
        book, _ = self.run_it({"a": lamp((1, 1, 1)), "b": lamp((1, 1, 1)), "c": lamp((0.8, 1.0, 1.2))})
        c = white.falls(book["c"]["lamp"], np.array([0, 0, 1.0]))
        self.assertLess(c[0] / c[1], 0.9)

    def test_a_painted_wall_cannot_say_what_is_white(self):
        book = {"a": {"camera": {"back": [0, 0, 1]}, "lamp": lamp((0.9, 1.0, 1.1), wall=(0.4, 0.5, 0.7))}}
        np.testing.assert_allclose(white.shared([book], [], say=lambda *_: None), 1)


if __name__ == "__main__":
    unittest.main()
