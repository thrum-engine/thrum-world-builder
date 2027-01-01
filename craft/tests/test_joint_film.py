"""The film curve of the page and that of the tools that read photographs are one curve (web/lab/skin/film.js, thrum_pipeline/sculpt/joint/film.py)."""

import json
import re
import subprocess
import unittest
from pathlib import Path

import numpy as np

from thrum_pipeline.sculpt.joint import film

PAGE = Path(__file__).resolve().parents[1] / "web/lab/skin/film.js"


class Film(unittest.TestCase):
    def test_there_and_back(self):
        e = np.geomspace(1e-3, 1.2, 60)[:, None] * [1, 0.7, 0.5]
        np.testing.assert_allclose(film.scene(film.shown(e)), e, rtol=2e-3)

    def test_middle_grey_stays(self):
        np.testing.assert_allclose(film.shown(np.full(3, 0.18)), 0.18, atol=1e-3)

    def test_brighter_is_never_darker(self):
        y = film.shown(np.geomspace(1e-4, 50, 4000)[:, None] * np.ones(3))
        self.assertTrue((np.diff(y, axis=0) >= -1e-12).all())
        self.assertLessEqual(y.max(), 1)

    def test_the_page_draws_with_the_same_curve(self):
        e = np.geomspace(1e-3, 3, 40)[:, None] * [1, 0.7, 0.5]
        code = "globalThis.location={search:''};const m=await import(process.argv[1]);const e=JSON.parse(process.argv[2]);console.log(JSON.stringify([e.map(c=>m.shown(c)),e.map(c=>m.unfilm(m.shown(c)))]))"
        copy = Path(__import__("tempfile").mkdtemp()) / "film.mjs"
        copy.write_text(PAGE.read_text())
        r = subprocess.run(["node", "--input-type=module", "-e", code, str(copy), json.dumps(e.tolist())], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        there, back = (np.array(q) for q in json.loads(r.stdout))
        np.testing.assert_allclose(there, film.shown(e), rtol=2e-3, atol=1e-5)
        np.testing.assert_allclose(back, film.scene(film.shown(e)), rtol=5e-3, atol=1e-5)

    def test_what_the_card_computes_has_the_same_numbers(self):
        text = PAGE.read_text()
        said = {k: float(v) for k, v in re.findall(r"\b(A|B|P|TOE|STEEP|SOFT)=([\d.]+)", text)}
        for k, v in said.items():
            self.assertAlmostEqual(v, getattr(film, k), msg=k)
        self.assertEqual(set(said), {"A", "B", "P", "TOE", "STEEP", "SOFT"})


if __name__ == "__main__":
    unittest.main()
