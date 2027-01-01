"""Folds learned from films (thrum_pipeline/sculpt/joint/furrows.py) on a made-up skin whose folds are known."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from thrum_pipeline.sculpt.joint import dense, furrows

try:
    import torch
except ImportError:
    torch = None

SIZE, STEP = 128, 0.5  # texels, and millimetres each
quiet = lambda *a, **k: None


def skin():
    """The left half of the upper face, the right half of it, and the lower face."""
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    low = (y >= SIZE // 2).astype(np.float32)
    return torch.tensor(np.stack([(x >= SIZE // 2) * (1 - low), (x < SIZE // 2) * (1 - low), low]).astype(np.float32))


def line(row, left, right, deep=0.3):
    """A level fold, a millimetre and a half wide."""
    y = np.mgrid[0:SIZE, 0:SIZE][0]
    out = deep * np.exp(-(((y - row) * STEP) ** 2) / 2 / 0.75**2)
    out[:, :left] = out[:, right:] = 0
    return out.astype(np.float32)


@unittest.skipIf(torch is None, "needs torch")
class Folds(unittest.TestCase):
    def setUp(self):
        torch.set_grad_enabled(False)
        self.parts, rng = skin(), np.random.default_rng(3)
        self.upper, self.lower = line(30, 76, 116), line(100, 30, 100)
        self.truth = np.stack([self.upper + self.lower, 0 * self.upper])
        spot = np.zeros((SIZE, SIZE), np.float32)
        y, x = np.mgrid[0:SIZE, 0:SIZE]
        spot += 0.3 * np.exp(-(((y - 85) * STEP) ** 2 + ((x - 20) * STEP) ** 2) / 2 / 0.6**2)
        want, S, film = [], [], []
        for f in range(8):
            for _ in range(6):
                w = furrows.grown(rng.uniform(0, 1, (3, 2)))
                say = np.einsum("im,ihw,mhw->hw", w, self.parts.numpy(), self.truth) + w[2, 0] * spot
                if f == 5:  # a fold that nobody else has
                    say = say + w[2, 0] * line(75, 60, 110)
                want.append(-say + rng.normal(0, 0.01, say.shape))
                S.append(w), film.append(f"film_{f}")
        self.rows = {"names": [str(i) for i in range(len(want))], "want": torch.tensor(np.array(want), dtype=torch.float32).half(), "sure": torch.ones(len(want), SIZE, SIZE).half(), "film": film, "amounts": np.array(S)}
        self.rows["lines"] = self.rows["want"]

    def test_what_films_agree_on(self):
        maps = furrows.fit(self.rows, self.parts, STEP, mirror=False, log=quiet)
        for row, col in ((30, 96), (100, 65)):
            self.assertAlmostEqual(float(maps[0, row, col]), 0.3, delta=0.05)
        self.assertLess(float(np.abs(maps[0, 80:91, 14:27]).max()), 0.08, "a spot is no fold")
        self.assertLess(float(np.abs(maps[0, 72:79, 66:104]).max()), 0.08, "one film alone says nothing")
        self.assertLess(float(np.abs(maps[1]).max()), 0.05, "the other expression has none")

    def test_a_film_left_out_is_foretold(self):
        maps = furrows.fit(self.rows, self.parts, STEP, without=["film_2"], mirror=False, log=quiet)
        off = furrows.missed(self.rows, maps, self.parts, ["film_2"])
        self.assertAlmostEqual(off["before"], 1, places=3)
        self.assertLess(off["after"], 0.35)

    def test_the_other_side(self):
        self.rows["sure"][:, :, : SIZE // 2] = 0  # no film ever sees this half
        maps = furrows.fit(self.rows, self.parts, STEP, log=quiet)
        self.assertGreater(float(maps[0, 30, 96]), 0.2)
        self.assertGreater(float(maps[0, 30, SIZE - 1 - 96]), 0.15)

    def test_colour_and_what_arrives(self):
        """The page dims all colours by 0.7 of what a map says; in the films folds lose less red and more blue than all light together."""
        maps, share, film = self.truth, 0.7, np.array([0.6, 1.1, 1.2])
        say = torch.tensor(np.einsum("tim,ihw,mhw->thw", self.rows["amounts"], self.parts.numpy(), maps), dtype=torch.float32)
        hue = -say[:, None] * torch.tensor(film, dtype=torch.float32)[None, :, None, None]
        plain = {**self.rows, "want": -say, "hue": hue}
        came, tint = furrows.tints(plain, {**plain, "want": -say + share * say, "hue": hue + share * say[:, None]}, maps, self.parts)
        self.assertAlmostEqual(float(came[0, 0]), share, places=2)
        self.assertAlmostEqual(float(came[1, 0]), share, places=2)
        np.testing.assert_allclose(tint[0, 0], film / share, atol=0.02)
        np.testing.assert_allclose(tint[0, 1], 1, err_msg="nothing is lighter here")


class Amounts(unittest.TestCase):
    def test_folds_deepen_faster_than_the_face_moves(self):
        whole, half = furrows.grown(np.array([[1.0, 0.0]])), furrows.grown(np.array([[0.5, 0.0]]))
        self.assertAlmostEqual(float(whole[0, 0]), 1.0)
        self.assertLess(float(half[0, 0]), 0.3)

    def test_moments_are_taken_where_most_happens(self):
        does = np.r_[np.zeros(60), np.ones(40)]
        got = furrows.take(does, 10)
        self.assertEqual(len(got), 10)
        self.assertGreaterEqual(min(got), 59)
        self.assertNotIn(dense.REST, furrows.take(np.zeros(50), 12))


class PageFile(unittest.TestCase):
    def setUp(self):
        self.box = tempfile.TemporaryDirectory()
        self.addCleanup(self.box.cleanup)
        self.films, self.living = Path(self.box.name) / "filmed", Path(self.box.name) / "living"
        (self.living / "somebody-v1").mkdir(parents=True)
        self.films.mkdir()
        (self.living / "somebody-v1" / "own.json").write_text(json.dumps({"span": 1.2, "moods": {"low": 1.5}}))
        for where, to in ((mock.patch.object(dense, "FILMS", self.films)), None), ((mock.patch.object(furrows, "LIVING", self.living)), None):
            where.start()
            self.addCleanup(where.stop)

    def maps(self):
        dark = np.zeros((5, furrows.SIZE, furrows.SIZE), np.float16)
        dark[4, 300:340, 300:340], dark[1, 500:540, 500:540] = 0.4, -0.2
        return {"dark": dark, "own": np.array(["One", "Two", "Three", "Four", "Five"]), "power": 2.5, "most": np.arange(11) / 10, "tint": np.arange(12).reshape(2, 2, 3) / 10, "begins": 1.5}

    def test_written_and_read_again(self):
        np.savez_compressed(self.films / "somebody-v1_furrows.npz", **self.maps())
        self.assertTrue(furrows.page("somebody-v1", 0.7, log=quiet))
        self.assertTrue(furrows.page("somebody-v1", log=quiet))  # again, as after living.py: as strong as was measured
        about = json.loads((self.living / "somebody-v1" / "own.json").read_text())
        self.assertEqual((about["span"], about["films"]["strength"], about["films"]["names"][4]), (1.2, 1.0, "Five"))
        self.assertEqual(about["films"]["most"][3], 0.3)
        with mock.patch.object(furrows, "LIVING", self.living):
            furrows.leave_out("somebody-v1", log=quiet)
        self.assertEqual(json.loads((self.living / "somebody-v1" / "own.json").read_text()), {"span": 1.2, "moods": {"low": 1.5}})
        im = np.asarray(Image.open(io.BytesIO((self.living / "somebody-v1" / "films.webp").read_bytes()))).astype(np.float32)
        self.assertEqual(im.shape, (2 * furrows.PLAYED, furrows.PLAYED, 4))
        at = lambda k, y, x: (im[k // 4 * furrows.PLAYED + y * 4 // 3, x * 4 // 3, k % 4] - 128) / 127 * about["films"]["span"]
        self.assertAlmostEqual(float(at(4, 320, 320)), 0.4, places=2)
        self.assertAlmostEqual(float(at(1, 520, 520)), -0.2, places=2)
        self.assertEqual(about["films"]["tint"][2], [0.6, 0.7, 0.8])
        self.assertEqual(float(at(0, 320, 320)), 0.0)

    def test_learned_before_the_limit_was(self):
        maps = self.maps()
        del maps["most"]
        np.savez_compressed(self.films / "somebody-v1_furrows.npz", **maps)
        self.assertTrue(furrows.page("somebody-v1", log=quiet))
        self.assertNotIn("most", json.loads((self.living / "somebody-v1" / "own.json").read_text())["films"])

    def test_nothing_learned(self):
        before = (self.living / "somebody-v1" / "own.json").read_text()
        self.assertFalse(furrows.page("somebody-v1", log=quiet))
        self.assertEqual(before, (self.living / "somebody-v1" / "own.json").read_text())
        self.assertIsNone(furrows.learn(Path("workspace/joint/somebody"), "v1", "somebody-v1", log=quiet))


if __name__ == "__main__":
    unittest.main()
