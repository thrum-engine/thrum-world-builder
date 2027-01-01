"""What a face does beyond Google's numbers, learned from films (thrum_pipeline/sculpt/joint/dense.py), checked on a made-up face whose habits are known.

The made-up films lie the way real ones do: none knows what happens along its own line of sight, tracks slip, one begins in the middle of a laugh.
"""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from thrum_pipeline.sculpt.joint import dense, expressions

FACE_JS = Path(__file__).resolve().parents[1] / "web/lab/face.js"
AHEAD = {0: (0, 0, -1), 40: (-np.sin(np.radians(40)), 0, -np.cos(np.radians(40)))}


class Toy(dense.Shape):
    """A curved piece of face in millimetres: skin with two lips that touch, what lines the mouth 4 mm behind them, the edge of a lid at the top."""

    def __init__(self) -> None:
        sheets, quads, n = [], [], 0
        for u, v, back in ((np.arange(-60, 61, 5.0), np.r_[np.arange(-48, -1, 3.0), -0.4], 0), (np.arange(-60, 61, 5.0), np.r_[0.4, np.arange(3, 49, 3.0)], 0), (np.arange(-25, 26, 5.0), np.arange(-12, 13, 3.0), 4)):
            U, V = np.meshgrid(u, v, indexing="ij")
            sheets.append(np.stack([U, V, 10 - (U**2 + V**2) / 300 - back], -1).reshape(-1, 3))
            k = np.arange(U.size).reshape(U.shape) + n
            quads.append(np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4))
            n += U.size
        x, self.quads = np.concatenate(sheets), np.concatenate(quads)
        u, v, back = np.abs(x[:, 0]), x[:, 1], np.arange(n) >= n - sheets[2].shape[0]
        red = (u < 22) & (np.abs(v) < 7) & ~back
        self.lids = (v >= 45) & (u >= 10) & (u <= 40)
        self.inside = (back | self.lids).astype(float)
        self.lining = self.inside > 0.5
        self.red, self.upper, self.lower = red.astype(float), red & (v > 0), red & (v < 0)
        self.regions = {"round upper lip": (u < 30) & (v >= 7) & (v < 15), "round lower lip": (u < 30) & (v <= -7) & (v > -15), "chin": (u < 30) & (v <= -15), "nose": (u < 30) & (v >= 15) & (v < 30),
                        "cheeks": (u >= 30) & (u < 55) & (v < 25), "cheekbones": (u >= 30) & (u < 55) & (v >= 25) & (v < 40), "by the ear": u == 55, "ears": u >= 60}
        self.regions = {k: m & ~back for k, m in self.regions.items()}
        self.tris = np.concatenate([self.quads[:, [0, 1, 2]], self.quads[:, [0, 2, 3]]])
        self.device, self.points, self.back = "cpu", np.arange(n), back
        self.cover = torch.as_tensor(self.tris)
        self.x = torch.as_tensor(1e-3 * x, dtype=torch.float32)
        self._sheet(1e-3 * x)
        rng = np.random.default_rng(1)
        self.E = torch.zeros(383, n, 3)
        self.E[200:264] = torch.as_tensor(1e-3 * self.bumps(rng, 64), dtype=torch.float32)
        self.pick = torch.zeros(112, 383)
        self.pick[torch.arange(112), torch.as_tensor(dense.KEPT)] = 1

    def bumps(self, rng, count: int) -> np.ndarray:
        """Smooth movements of about a millimetre."""
        x = 1e3 * self.x.numpy()
        at = np.stack([rng.uniform(-50, 50, count), rng.uniform(-45, 45, count)], 1)
        return np.exp(-((x[None, :, :2] - at[:, None]) ** 2).sum(-1) / 2 / 18**2)[..., None] * rng.normal(size=(count, 1, 3))


class Learned(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.toy, rng = Toy(), np.random.default_rng(2)
        cls.habits = torch.as_tensor(1e-3 * cls.toy.bumps(rng, 3), dtype=torch.float32)  # goes with number 0, with number 1 only upwards, with number 2 only downwards

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        p = mock.patch.object(dense, "FILMS", Path(self.folder.name))
        p.start()
        self.addCleanup(p.stop)

    def beyond(self, n):
        """What this face really does beyond the numbers n (T, 64)."""
        return torch.einsum("tk,knc->tnc", torch.stack([n[:, 0], n[:, 1].clamp_min(0), n[:, 2].clamp_max(0)], 1), self.habits)

    def film(self, name: str, turn: int = 0, pictures: int = 240, seed: int = 0, slips: float = 0.0, laid=(0.7, 1.7)):
        rng = np.random.default_rng(seed)
        n = torch.zeros(pictures, 64)
        n[:, :8] = torch.as_tensor(rng.normal(size=(pictures, 8)), dtype=torch.float32)
        a = torch.tensor(AHEAD[turn], dtype=torch.float32)
        more = self.beyond(n)
        move = torch.einsum("tk,knc->tnc", n, self.toy.E[200:264]) + more - (more @ a)[..., None] * a  # along its line of sight a film shows nothing
        off = rng.random(move.shape[:2]) < slips
        move[torch.as_tensor(off)] += 8e-3 * torch.tensor([1.0, 0, 0])
        psi = np.zeros((pictures, 383), np.float32)
        psi[:, 200:264] = n
        camera = np.zeros((pictures, 12), np.float32)
        camera[:, 6:9] = a
        folder = Path(self.folder.name)
        np.savez(folder / f"{name}_clean.npz", psi=psi, rest=np.zeros(383, np.float32))
        np.savez(folder / f"{name}_dense.npz", points=self.toy.points, move=np.rint(move.numpy() / 1e-5).clip(-32767, 32767).astype(np.int16), unit=1e-5, sure=np.full(move.shape[:2], 255, np.uint8), camera=camera, laid=np.array(laid))
        os.utime(folder / f"{name}_clean.npz", (1e9, 1e9))
        return n

    def error(self, films: list[str], **how):
        """How far what the rule foretells for new numbers lies from the truth, as a share of it: across, up and forward."""
        play = dense.Playable(self.toy)
        for f in films:
            play.take(f)
        shapes, rule, _ = play.fit(films, **how)
        n = torch.zeros(200, 64)
        n[:, :8] = torch.as_tensor(np.random.default_rng(99).normal(size=(200, 8)), dtype=torch.float32)
        full = torch.zeros(200, 112)
        full[:, 48:] = n
        k = play.m > 0.99
        truth, said = self.beyond(n)[:, play.k][:, k], play.says(shapes, rule, play.features(full), most=9)[:, k]
        return ((said - truth).pow(2).mean((0, 1)).sqrt() / truth.pow(2).mean((0, 1)).sqrt()).numpy()

    def test_a_film_from_another_side_brings_the_depth(self):
        self.film("a_front", 0, seed=3, pictures=900)
        self.film("a_quarter", 40, seed=4, pictures=900)
        alone, both = self.error(["a_front"]), self.error(["a_front", "a_quarter"])
        self.assertLess(alone[:2].max(), 0.3)
        self.assertGreater(alone[2], 0.8)  # from the front alone nobody knows it
        self.assertLess(both.max(), 0.35)

    def test_slipped_tracks_hardly_count(self):
        self.film("a_front", 0, seed=3, pictures=900, slips=0.04)
        self.film("a_quarter", 40, seed=4, pictures=900, slips=0.04)
        plain, careful = self.error(["a_front", "a_quarter"], rounds=1), self.error(["a_front", "a_quarter"])
        self.assertLess(careful.max(), 0.4)
        self.assertLess(careful.mean(), plain.mean())

    def test_films_that_teach_the_wrong_thing_are_left_out(self):
        for name, laid in (("a_talk", (0.7, 1.7)), ("a_laugh_out", (3.2, 15.0)), ("a_unseen", (0.7, 1.7)), ("a_stale", (0.7, 1.7)), ("somebody_else", (0.7, 1.7))):
            self.film(name, pictures=8, laid=laid)
        late = Path(self.folder.name) / "a_stale_clean.npz"
        os.utime(late, (4e9, 4e9))  # its numbers were read again since
        self.assertEqual(dense.ready("a"), ["a_talk"])

    def test_a_person_without_films(self):
        self.film("somebody_else", pictures=8)
        self.assertIsNone(dense.learn(self.toy, "a-v1", log=lambda *a, **k: None))
        dense.page("a-v1")
        self.assertTrue(dense.judge([], "a-v1"))

    def test_a_film_is_followed_once(self):
        self.film("a_talk", pictures=8)
        film, read_again = Path("a_talk.mp4"), Path(self.folder.name) / "a_talk_clean.npz"
        self.assertFalse(dense.due(film))
        os.utime(read_again, (4e9, 4e9))
        self.assertTrue(dense.due(film))
        self.assertFalse(dense.due(Path("a_never_read.mp4")))

    def test_reading_says_when_the_normals_are_gone(self):
        self.film("a_talk", pictures=8)
        with self.assertRaisesRegex(FileNotFoundError, "a_talk_seen.npz is missing.*film_reader see"):
            dense.Film(Path("a_talk.mp4"), self.toy)

    def test_only_what_is_in_a_face_is_read_from_it(self):
        rng = np.random.default_rng(3)
        A = rng.normal(size=(6, 24)) * np.array([1, 0.5, 2, 1, 1, 1])[:, None]
        A[5] = 0.8 * A[0] + 0.6 * A[5] * np.linalg.norm(A[0]) / np.linalg.norm(A[5])  # two that look alike
        got = dense.explained(0.7 * A, A)
        np.testing.assert_allclose(got.diagonal(), 0.7, atol=0.16)  # each one whole, the small one nearly
        self.assertLess((got - np.diag(got.diagonal())).max(), 0.05)
        shaken = dense.explained(0.8 * A[:1] + 0.5 * rng.normal(size=(200, 24)), A)
        self.assertGreater(shaken[:, 0].mean(), 0.6)
        self.assertLess(shaken[:, 1:].sum(1).mean(), 0.25)  # what trembles is no expression
        # the page reckons the same
        code = """import fs from 'node:fs';const [path,q]=[process.argv[1],JSON.parse(process.argv[2])];
const body=fs.readFileSync(path,'utf8').match(/\\n  explain\\(shares,number\\)\\{\\n([\\s\\S]*?)\\n  \\}\\n/)[1],A=q.A,n=A[0].length,G=A.map(a=>A.map(b=>a.reduce((s,v,k)=>s+v*b[k],0)));
const me={corrected:true,kinds:A.length,sides:[{row:0,n,A,G,calm:.015*Math.max(...G.map((g,m)=>g[m]))}]},w=[new Float32Array(A.length)],f=new Function('shares','number',body);
for(let i=0;i<8;i++)f.call(me,w,k=>q.face[k]);console.log(JSON.stringify([...w[0]]))"""
        face = 0.8 * A[0] + 0.3 * A[2] + 0.2 * rng.normal(size=24)
        r = subprocess.run(["node", "--input-type=module", "-e", code, str(FACE_JS), json.dumps(dict(A=A.tolist(), face=face.tolist()))], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        np.testing.assert_allclose(json.loads(r.stdout), dense.explained(face[None], A)[0], atol=2e-3)

    def test_judge_measures_the_page_on_the_skin(self):
        n = self.film("a_talk", turn=0, pictures=120, seed=7).numpy()
        z = np.load(Path(self.folder.name) / "a_talk_dense.npz")
        hers, high = 1e-5 * z["move"], np.argsort(-z["move"][..., 1].std(0))
        lively, calm = tuple(self.toy.points[high[:4]].tolist()), tuple(self.toy.points[high[-4:]].tolist())
        page, said = {}, []

        def poses(name, want):
            out = np.repeat(self.toy.x.numpy()[None].astype(np.float64), len(want), 0)
            for o, w in zip(out, want):
                if "raw" in w:
                    o += page["size"] * hers[np.abs(n - np.asarray(w["raw"])[200:264]).sum(1).argmin()]
            return out

        with mock.patch.object(dense, "on_page", lambda points: np.arange(len(points))), mock.patch.object(dense, "PLACES", {"cheeks": lively, "ears": calm}), mock.patch("thrum_pipeline.sculpt.joint.folds.poses", poses):
            for size, good in ((1.0, True), (0.9, True), (0.5, False), (1.5, False), (-1.0, False)):
                page["size"] = size
                self.assertEqual(dense.judge(["a_talk", "a_never_read"], "a", log=lambda line, **k: said.append(line)), good, size)
        self.assertIn("cheeks 1.00 x1.00, ears hardly moves", said[0])
        self.assertIn("never followed", said[1])

    def test_lips_stay_where_their_outline_is(self):
        toy = self.toy
        out, along = dense.lower_face(toy)
        u, v = np.abs(1e3 * toy.x[:, 0].numpy()), 1e3 * toy.x[:, 1].numpy()
        touching = (np.abs(v) < 1) & (u < 20) & ~toy.back
        self.assertEqual(out[touching].max(), 0)
        red = (toy.red > 0.5) & (np.abs(v) > 5)
        self.assertEqual(along[toy.red > 0.5].max(), 0)
        self.assertGreater(out[red].min(), 0.3)  # outwards it goes along, or its edge would stand as a crease
        self.assertEqual(out[toy.regions["ears"] | toy.lids].max(), 0)
        np.testing.assert_allclose(out[toy.regions["cheeks"] & (v < 20) & (u < 50) & (np.abs(v) > 8)], 1)

    def test_from_films_to_the_page_and_back(self):
        """learn writes what page puts into the face file, and what face.js makes of it is what was learned."""
        toy = self.toy
        self.film("a_front", 0, seed=3)
        self.film("a_quarter", 40, seed=4)
        home = Path(self.folder.name) / "web"
        pack = expressions.Pack()
        before = {"rest_left": np.arange(12, dtype=np.float32).reshape(4, 3), "lid_slot": np.arange(7, dtype=np.uint16)}
        for k, a in before.items():
            pack.add(k, a)
        pack.write(home / "a" / "face", {"kinds": ["Smile"]})
        with mock.patch.object(dense, "on_page", lambda points: np.r_[np.arange(len(points)), -1]), mock.patch.object(expressions, "HOME", home):
            dense.learn(toy, "a", log=lambda *a, **k: None)
            dense.page("a")
        about, raw = json.loads((home / "a/face.json").read_text()), (home / "a/face.bin").read_bytes()
        get = lambda k: np.frombuffer(raw, (q := about["arrays"][k])["type"], int(np.prod(q["shape"])), q["at"]).reshape(q["shape"])
        for k, a in before.items():
            np.testing.assert_array_equal(get(k), a)
        self.assertEqual((about["kinds"], about["film_from"]), (["Smile"], ["a_front", "a_quarter"]))
        film, rule = get("film"), get("film_rule")
        self.assertEqual((film.dtype, film.shape[1:], rule.dtype, rule.shape[1]), (np.int16, (len(toy.x) + 1, 3), np.float32, 192))
        self.assertLessEqual(len(film), 32)
        self.assertEqual(np.abs(film[:, -1]).max(), 0)  # a vertex of the page that is none of ours

        inner, front, share = dense.behind(toy)
        whole = share > 0.999
        self.assertGreater(whole.sum(), 20)
        np.testing.assert_array_equal(film[:, inner[whole]], film[:, front[whole]])  # what lines the mouth never comes through the skin

        numbers = np.random.default_rng(5).normal(size=112).astype(np.float32)
        code = """import fs from 'node:fs';const [path,q]=[process.argv[1],JSON.parse(process.argv[2])];
const body=fs.readFileSync(path,'utf8').match(/\\n  habit\\(\\)\\{\\n([\\s\\S]*?)\\n  \\}\\n/)[1],clamp=(v,a,b)=>Math.min(Math.max(v,a),b);
const me={own:{film_rule:Float32Array.from(q.rule),about:{film_most:q.most}},filmed:Float32Array.from(q.numbers),habits:new Float32Array(q.shapes),corrected:true,spans:[[0,0,24],[100,24,24],[200,48,64]]};
new Function('clamp',`return function(){${body}}`)(clamp).call(me);console.log(JSON.stringify([...me.habits]))"""
        r = subprocess.run(["node", "--input-type=module", "-e", code, str(FACE_JS), json.dumps(dict(rule=rule.ravel().tolist(), most=about["film_most"], numbers=numbers.tolist(), shapes=len(film)))], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        f = dense.Playable(toy).features(torch.as_tensor(numbers)[None])[0].numpy()
        np.testing.assert_allclose(json.loads(r.stdout), np.clip(rule @ f, -about["film_most"], about["film_most"]), atol=1e-4)


if __name__ == "__main__":
    unittest.main()
