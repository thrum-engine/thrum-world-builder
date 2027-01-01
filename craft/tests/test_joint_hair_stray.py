"""Loose hairs: what a picture says about them must not depend on its size, and what is made from the numbers must give the numbers back."""

import tempfile
import io
import contextlib
import json
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from thrum_pipeline.sculpt.joint import hair
from thrum_pipeline.sculpt.joint import hair_stray as s

ROOT = Path(__file__).resolve().parents[1]


def picture(mm: float, wide: float = 0.3, dark: float = 0.4) -> s.Veil:
    """A block of brown hair on white with six hairs over it that rise 8 mm, `wide` mm wide and `dark` as dark as the block."""
    h, w = int(80 / mm), int(120 / mm)
    y, x = (np.mgrid[0:h, 0:w] + 0.5) * mm
    part = np.where(y > 45, s.HAIR, 0).astype(np.uint8)
    much = (y > 45).astype(float)
    for k in range(6):
        up = 47 - 10 * np.cos((x - 12 - 19 * k) / 8 * np.pi / 2)
        slope = np.hypot(1, 10 * np.pi / 16 * np.sin((x - 12 - 19 * k) / 8 * np.pi / 2))
        line = dark * np.clip((wide / 2 + mm / 2 - np.abs(y - up) / slope) / mm, 0, min(1, wide / mm))
        much = np.maximum(much, np.where(np.abs(x - 12 - 19 * k) < 8, line, 0))
    im = 255 * (1 - much[..., None] * [0.5, 0.7, 0.8])
    return s.ready(im.round().astype(np.uint8), part, mm)


class HairStrayTests(unittest.TestCase):
    def test_hairs_are_found_and_counted(self) -> None:
        v = picture(0.2)
        lines = s.hairs(v)
        self.assertEqual(len(lines), 6)
        r = s.whole(s.rings(v, lines, np.zeros(v.dark.shape, np.uint8)))
        self.assertAlmostEqual(r["cross"][0], 1.0, delta=0.15)  # two crossings each, over 12 centimetres
        self.assertAlmostEqual(r["cross"][1], 1.0, delta=0.15)
        self.assertEqual(r["cross"][2], 0)

    def test_darkness_does_not_depend_on_the_size_of_the_picture(self) -> None:
        inks = [np.median([r["ink"] for r in s.ink(v, s.hairs(v)) if "ink" in r]) for v in (picture(0.12), picture(0.35))]
        for got in inks:
            self.assertAlmostEqual(got, 0.3 * 0.4, delta=0.025)

    def test_hairs_made_from_counts_give_the_counts_back(self) -> None:
        there = np.zeros((len(s.TALL), *s.CHART))
        there[3], there[5] = 0.2, 0.05
        counts = np.einsum("dh,htu->dtu", s.crossings(), there)
        again = np.einsum("dh,htu->dtu", s.crossings(), s.grown(counts))
        self.assertLess(np.abs(again - counts)[2:].max(), 0.2 * counts[2:].max())

    def test_strength_is_put_right_where_it_is_wrong(self) -> None:
        r = np.random.default_rng(1)
        on = (r.random(400), 0.45 * r.random(400))
        hers = 0.02 * np.where(on[0] < 0.5, 2.0, 1.0)[:, None] * [0.8, 1, 1.2]
        k = s.stronger((on, hers), (on, np.full((400, 3), 0.02) * [0.8, 1, 1.2]))
        self.assertAlmostEqual(k[4, 1], 2, delta=0.2)
        self.assertAlmostEqual(k[12, 1], 1, delta=0.15)

    def test_the_check_names_what_is_off(self) -> None:
        hers, none = {q: [3.0, 2.5, 0.8, 0.3] for q in (*s.PLACES, "all")}, {q: [2.0, 1.0, 0.0, 0.0] for q in (*s.PLACES, "all")}
        beside = lambda much: {n: {"hers": {"cross": hers}, "without": {"cross": none}, "ours": {"cross": much}} for n in ("front", "side")}
        times = lambda k: {q: [k * v for v in row] for q, row in hers.items()}
        self.assertEqual(s.judged(beside(times(1.2))), [])
        self.assertEqual(len(s.judged(beside(none))), 2 + 2)  # both portraits, and 5 and 10 mm outside
        self.assertTrue(any("10 mm" in f for f in s.judged(beside(times(1.6)))))

    @unittest.skipUnless(shutil.which("node"), "needs node")
    def test_the_worker_hangs_each_hair_where_it_was_laid(self) -> None:
        # Straight locks side by side on a ball: a point put back from the axes of its lock is the point that was laid.
        js = """import('./web/lab/hair/stray_lay.js').then(({work})=>{
          const K=40,n=400,wide=K,P=new Float32Array(4*K*2048),S=new Float32Array(4*K*2048),whole=new Float32Array(n).fill(.2),own=new Float32Array(n).fill(4),said=JSON.parse(process.argv[1]);
          for(let c=0;c<n;c++)for(let k=0;k<K;k++){const a=6.283*c/n,t=.1+2.*k/(K-1),r=.1+.004*(c%3),i=4*(c*K+k);P.set([r*Math.sin(t)*Math.sin(a),r*Math.cos(t),r*Math.sin(t)*Math.cos(a),1],i);S.set([Math.cos(a),0,-Math.sin(a),0],i)}
          const J={P,S,wide,whole,own,points:K,count:n,head:[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],middle:[0,0,0],field:{data:new Uint16Array(8).fill(0x2e66),low:[-.2,-.2,-.2],span:[.4,.4,.4],size:[2,2,2]},said,share:1,make:[24,1024,4]},o=work(J);
          let worst=0;const get=(a,c,k)=>[0,1,2].map(q=>a[4*(c*K+k)+q]),unit=a=>{const l=Math.hypot(...a);return a.map(v=>v/l)},mix=(a,b,f)=>a.map((v,q)=>v+(b[q]-v)*f),lies=(c,k)=>get(P,c,Math.min(k+5,K-1)).map((v,q)=>v-get(P,c,Math.max(k-5,0))[q]);
          for(let h=0;h<o.count;h++)for(let k=0;k<24;k++){
            const b=4*(2*Math.floor(h/1024)+(h%1024)*2*o.cols),c=o.book[b],x=Math.min(o.book[b+1]+o.book[b+2]*k,K-1.001),i=Math.floor(x),f=x-i,way=unit(mix(lies(c,i),lies(c,i+1),f)),s=mix(get(S,c,i),get(S,c,i+1),f),d=s.reduce((t,v,q)=>t+v*way[q],0),side=unit(s.map((v,q)=>v-way[q]*d)),up=[way[1]*side[2]-way[2]*side[1],way[2]*side[0]-way[0]*side[2],way[0]*side[1]-way[1]*side[0]],q=4*(Math.floor(h/1024)*24+k+(h%1024)*24*o.cols),p=mix(get(P,c,i),get(P,c,i+1),f);
            for(let e=0;e<3;e++)worst=Math.max(worst,Math.abs(1e3*(p[e]+way[e]*o.keep[q]+side[e]*o.keep[q+1]+up[e]*o.keep[q+2])-o.points[3*(24*h+k)+e]))}
          console.log(JSON.stringify([o.count,worst]))})"""
        flat = lambda v: [v] * (s.CHART[0] * s.CHART[1])
        said = {"chart": list(s.CHART), "reach": list(s.TALL), "density": [flat(0.2)] * len(s.TALL), "ink": {"reach": [40], "shares": [0.5], "of": [[0.02]]}, "dark": flat(1), "times": 5, "free": 0.25, "wild": [0.6] * 3, "least_mm": 14, "most_mm": 130}
        count, worst = json.loads(subprocess.run(["node", "-e", js, json.dumps(said)], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
        self.assertGreater(count, 50)
        self.assertLess(worst, 0.05)  # millimetres

    @unittest.skipUnless(shutil.which("node"), "needs node")
    def test_page_and_pictures_name_places_alike(self) -> None:
        p = [[10, 90, 20], [-80, 10, 5], [60, -100, -30], [5, -250, 40]]
        js = f"import('./web/lab/hair/stray_lay.js').then(m=>console.log(JSON.stringify({json.dumps(p)}.map(q=>m.chart(...q,-200)))))"
        got = np.array(json.loads(subprocess.run(["node", "-e", js], cwd=ROOT, capture_output=True, text=True, check=True).stdout))
        np.testing.assert_allclose(np.c_[got[:, 0] % 1, got[:, 1]], np.stack(s.chart(np.array(p), -200), 1), atol=1e-9)


class Tufted(unittest.TestCase):
    """Curly hair stands off in tufts of its own; no single hairs are laid over it."""

    def test_curly_hair_gets_no_layer_of_single_hairs_and_the_page_holds_the_same_limit(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(hair, "OUT", Path(d)):
            for who, curls in (("curly", 0.89), ("straight", 0.0)):
                (Path(d) / who).mkdir()
                (Path(d) / who / "hair.json").write_text(json.dumps({"scalp": {"curls": curls}}))
            self.assertFalse(s.tufted("straight"))
            with mock.patch("sys.argv", ["hair_stray", "curly", "--beside"]), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(s.main(), 0)
            self.assertTrue(json.loads((Path(d) / "curly-stray/stray.json").read_text())["tufted"])
        self.assertIn(f"curls??0)<={s.CURLY:g}", (ROOT / "web/lab/hair.js").read_text().replace(" ", "").replace("<=.5", "<=0.5"))
        # Nor may the page lay its own loose hairs over curls: by the thousand they hide every one of them.
        self.assertIn(f"this.curls=(about.curls??0)>{s.CURLY:g}", (ROOT / "web/lab/hair/long.js").read_text().replace(">.5", ">0.5"))


if __name__ == "__main__":
    unittest.main()
