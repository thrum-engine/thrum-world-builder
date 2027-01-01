"""Choose a base picture: even its skin colour, save it under its plain name, and open the queue to everything that is built on it.

    approve <candidate> <stands for> [--tone] [--heal x,y,rx,ry] [--spot x,y,rx,ry]            a head from the front, for instance juna_neutral_s2 juna_neutral --tone
    approve <candidate> <stands for> --scalp "x,y x,y ..." --ref x0,y0,x1,y1                   a turned head, where the scalp has to be outlined by hand (shares of the picture)

--tone brings the skin back to the person's own portrait: the model makes it redder with every edit. --heal rebuilds a speck on the outline, --spot fills a small mark.
"""
import json
import sys

import cv2
import numpy as np
from PIL import Image

from . import PICTURES, crops
from . import queue_ as q


def main() -> None:
    cand, name = sys.argv[1:3]
    person = name.split("_")[0]
    if cand == name:  # keep the untouched file, so that a correction can be done again
        raw = PICTURES / person / f"{cand}_raw.png"
        if not raw.is_file():
            (PICTURES / person / f"{cand}.png").rename(raw)
        source = raw
    else:
        source = PICTURES / person / f"{cand}.png"
    rgb = np.asarray(Image.open(source).convert("RGB")).copy()
    if "--heal" in sys.argv:
        x, y, rx, ry = [int(v) for v in sys.argv[sys.argv.index("--heal") + 1].split(",")]
        # bridge the outline: rows y-ry..y+ry are rebuilt from the clean row above and the clean row below, slid so their edges meet
        lo, hi = y - ry, y + ry
        edge = lambda r: np.flatnonzero(rgb[r, x - 6 * rx: x + 6 * rx].min(1) < 236)[-1] + x - 6 * rx
        e0, e1 = int(np.median([edge(r) for r in range(lo - 12, lo)])), int(np.median([edge(r) for r in range(hi, hi + 12)]))
        top, low = rgb[lo - 8: lo].mean(0), rgb[hi: hi + 8].mean(0)
        grain = rgb[lo: hi, x - 14 * rx: x - 8 * rx].astype(np.float32)
        grain -= cv2.GaussianBlur(grain, (0, 0), 6)
        xs = np.arange(x - 5 * rx, x + 5 * rx)
        for r in range(lo, hi):
            t = (r - lo) / (hi - lo)
            e = e0 + (e1 - e0) * t
            f = lambda row, at: np.stack([np.interp(xs - e + at, np.arange(rgb.shape[1]), row[:, c]) for c in range(3)], -1)
            new = (1 - t) * f(top, e0) + t * f(low, e1)
            new += grain[r - lo][np.arange(len(xs)) % grain.shape[1]] * (new.min(1, keepdims=True) < 236)
            keep = np.clip((xs - xs[0]) / (2.0 * rx), 0, 1)[:, None]
            rgb[r, xs] = np.clip(keep * new + (1 - keep) * rgb[r, xs], 0, 255)
    if "--spot" in sys.argv:  # x,y,rx,ry in pixels of the full-size file: fill a small mark from its surroundings, with grain from beside it
        x, y, rx, ry = [int(v) for v in sys.argv[sys.argv.index("--spot") + 1].split(",")]
        a, b, c, d = y - 4 * ry, y + 4 * ry, x - 4 * rx, x + 4 * rx
        R = rgb[a:b, c:d].copy()
        m = np.zeros(R.shape[:2], np.uint8)
        cv2.ellipse(m, (4 * rx, 4 * ry), (rx, ry), 0, 0, 360, 255, -1)
        small = cv2.resize(R, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
        low = cv2.inpaint(small, cv2.dilate(cv2.resize(m, small.shape[1::-1], interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8)), 5, cv2.INPAINT_TELEA)
        low = cv2.GaussianBlur(cv2.resize(low, R.shape[1::-1], interpolation=cv2.INTER_CUBIC).astype(np.float32), (0, 0), 5)
        side = np.roll(R, 2 * rx + rx // 2, 1).astype(np.float32)
        new = low + side - cv2.GaussianBlur(side, (0, 0), 8)
        w = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), max(4, min(rx, ry) / 4))[..., None]
        rgb[a:b, c:d] = np.clip(w * new + (1 - w) * R, 0, 255)
    if "--tone" in sys.argv:  # the model makes skin redder with every edit; bring it back to the person's own portrait
        want = json.loads((PICTURES / person / "refs/refs.json").read_text())["portrait"]["skin"]
        rgb = crops.recolour(rgb, crops.skin(rgb), want, .5)
    turned = "--scalp" in sys.argv  # --scalp "x,y x,y …" --ref x0,y0,x1,y1   for a head that is not frontal
    if turned:
        arg = lambda k: sys.argv[sys.argv.index(k) + 1]
        rgb = crops.even_region(rgb, [[float(v) for v in xy.split(",")] for xy in arg("--scalp").split()], [float(v) for v in arg("--ref").split(",")])
    else:
        rgb = crops.even_skin(rgb)
    im = Image.fromarray(rgb)
    im.save(PICTURES / person / f"{name}.png")
    im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(PICTURES / person / f"{name}_half.png")
    e = next(dict(p) for p in q.read(q.INDEX, {})["pictures"] if p["name"] == cand)
    e.update(name=name, file=f"{person}/{name}.png", half=f"{person}/{name}_half.png", chosen_from=cand, skin=None if turned else crops.skin(rgb), retouched=("scalp" if turned else "scalp and rim") + " colour evened to the forehead" + (", skin colour set to the portrait's" if "--tone" in sys.argv else "") + (", one speck on the outline healed" if "--heal" in sys.argv else "") + (", one small dark mark filled" if "--spot" in sys.argv else ""))
    q.record(e)
    q.pick(name, name)
    print(name, "=", cand, e["skin"])


if __name__ == "__main__":
    main()
