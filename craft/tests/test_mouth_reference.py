import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from thrum_pipeline.sculpt.joint.mouth_reference import publish


class LocalMouthPictures(unittest.TestCase):
    def test_only_the_crop_is_served_and_original_camera_survives(self):
        with tempfile.TemporaryDirectory() as work:
            row = dict(name="open", crop=[9, 7], corner=[122, 55], picture="workspace/pictures/original.png")
            crop = np.full((7, 9, 3), [234, 44, 60], dtype=np.uint8)
            path = publish("actor-v2", [row], [crop], web=Path(work))
            self.assertEqual(path.relative_to(work).as_posix(), ".local-reference/actor-v2/mouth/views.json")
            info, = json.loads(path.read_text())
            self.assertEqual(row["corner"], info["corner"])
            self.assertNotIn("workspace", path.read_text())
            self.assertIn("workspace", row["picture"])
            with Image.open(path.parent / info["picture"]) as img:
                np.testing.assert_array_equal(np.asarray(img), crop)
            self.assertFalse((Path(work) / "public").exists())
            other = publish("actor-v2", [row], [crop], web=Path(work))
            self.assertEqual(json.loads(other.read_text()), [info])
            with self.assertRaises(ValueError):
                publish("actor-v2", [row], [crop[:, :3]], web=Path(work))
            self.assertEqual(json.loads(other.read_text()), [info])

    def test_scope_and_counts(self):
        with tempfile.TemporaryDirectory() as work:
            for actor in ["..", "/tmp", "a/b"]:
                with self.assertRaises(ValueError):
                    publish(actor, [], [], web=Path(work))
            with self.assertRaises(ValueError):
                publish("actor", [{}], [], web=Path(work))
