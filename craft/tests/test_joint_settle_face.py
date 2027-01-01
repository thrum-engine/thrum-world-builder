"""Brows and lashes dyed step by step toward the photograph (settle_face.py), and what a person's waves ask of the laying of hair (hair_waves.py). No browser."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from thrum_pipeline.sculpt.joint import hair_waves, settle_face


def short_hair(folder: Path, look: dict) -> None:
    """A file of short hairs as the build leaves it: for every hair how thick it is and what it absorbs."""
    data, arrays = b"", {}
    for kind, v in look.items():
        q = np.rint(v / 0.001).astype(np.int64).T
        arrays[f"{kind}.look"] = {"at": len(data), "shape": list(v.shape), "step": 0.001, "planes": 3}
        data += b"".join((q >> 8 * k & 255).astype(np.uint8).tobytes() for k in range(3))
    folder.mkdir(parents=True)
    (folder / "face.bin").write_bytes(gzip.compress(data))
    (folder / "face.json").write_text(json.dumps({"arrays": arrays}))


class Dyed(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.folder = Path(self.home.name) / "lab/hair/somebody"
        hairs = np.tile([0.05, 0.4, 0.9, 2.0], (40, 1)) * np.random.default_rng(3).uniform(0.9, 1.1, (40, 1))
        short_hair(self.folder, {"brow": hairs, "lash": hairs})
        patch = mock.patch.object(settle_face, "WEB", Path(self.home.name))
        patch.start()
        self.addCleanup(patch.stop)

    def thickness(self, kind: str) -> float:
        look, _ = settle_face.arrays(self.folder / "face.bin", json.loads((self.folder / "face.json").read_text()), f"{kind}.look")
        return float(np.median(look[:, 0]))

    def test_brows_and_lashes_get_only_so_much_thicker(self):
        was = {k: self.thickness(k) for k in ("brow", "lash")}
        for _ in range(8):
            for kind in was:
                settle_face.dyed("somebody", kind, lambda now, most: (3.0, now))
        self.assertAlmostEqual(self.thickness("brow") / was["brow"], settle_face.THICKER["brow"][1], delta=0.03)
        self.assertAlmostEqual(self.thickness("lash") / was["lash"], settle_face.THICKER["lash"][1], delta=0.06)

    def test_hair_gets_darker_but_not_all_at_once(self):
        about = lambda: json.loads((self.folder / "face.json").read_text())
        dark = lambda: np.median(settle_face.arrays(self.folder / "face.bin", about(), "lash.look")[0][:, 1:], 0)
        before = dark()
        settle_face.dyed("somebody", "lash", lambda now, most: (1.0, 2 * now))
        self.assertTrue((dark() > 1.1 * before).all())
        self.assertTrue((dark() < 2 * before).all())


class Dye(unittest.TestCase):
    def test_hairs_that_may_not_get_thicker_get_darker_instead(self):
        now, skin = 0.8 * settle_face.PIGMENTS[0], np.array([0.6, 0.4, 0.3])
        took = np.array([[0.9, 1.2, 1.4], [0.4, 0.6, 0.7]])  # the photograph's brow takes far more light than ours
        free, colour = settle_face.dye("brow", now, took, skin)
        held, darker = settle_face.dye("brow", now, took, skin, 1.0)
        self.assertGreater(free, 1.1)
        self.assertLess(held, 1.02)
        self.assertGreater(darker.sum(), colour.sum())

    def test_brow_hairs_keep_near_the_colour_that_single_ones_were_seen_to_have(self):
        own, skin = np.array([0.13, 0.75, 2.1]), np.array([0.6, 0.4, 0.3])
        took = np.array([[0.9, 1.2, 1.4], [0.4, 0.6, 0.7]])
        thicker, colour = settle_face.dye("brow", np.array([2.7, 5.1, 11.8]), took, skin, 1.35, own)
        self.assertTrue((colour <= settle_face.OWN[1] * own + 1e-9).all())
        self.assertTrue((colour >= settle_face.OWN[0] * own - 1e-9).all())
        self.assertLessEqual(thicker, 1.36)


class Waves(unittest.TestCase):
    def asked(self, ordered: float) -> dict:
        with tempfile.TemporaryDirectory() as home:
            folder = Path(home) / "web/public/lab/hair/somebody"
            folder.mkdir(parents=True)
            (folder / "hair.json").write_text(json.dumps({"scalp": {"middle": [0, 1.6, 0]}}))
            seen = {h: (20.0, 30.0) for h in hair_waves.HEIGHTS}
            with mock.patch.object(hair_waves, "ROOT", Path(home)), mock.patch.object(hair_waves, "measured", lambda *_: (seen, ordered)):
                return hair_waves.table("somebody", folder)

    def test_the_locks_of_curly_hair_end_further_inside_because_tufts_stand_off_from_them(self):
        self.assertEqual(self.asked(1.0)[1]["match"]["loose"], 0)
        self.assertGreater(self.asked(0.0)[1]["match"]["loose"], 5)

    def test_curls_that_hide_each_other_are_asked_for_wider_and_begin_nearer_the_root(self):
        (combed, calm), (curly, own) = self.asked(1.0), self.asked(0.0)
        self.assertEqual([d for _, d, _ in combed], [20.0] * len(combed))  # hair that waves in step hides nothing
        self.assertTrue(all(d >= 20 for _, d, _ in curly))
        self.assertGreater(curly[0][1], 1.5 * 20)  # near the roots most of all
        self.assertLess(own["curl"]["soon"][1], calm["curl"]["soon"][1])
        self.assertGreater(own["curl"]["start"][1], calm["curl"]["start"][1])


if __name__ == "__main__":
    unittest.main()
