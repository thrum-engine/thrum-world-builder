"""Pores, fine lines and shine of a person's face, from their own pictures. One command for anybody:

    python -m thrum_pipeline.sculpt.joint.pores workspace/studies/pictures/ciara --sculpt workspace/joint/ciara2/v8

Reads master/second/face.png with its freckle map and skin map, and the lamp pictures in master/lamps/face: an even one (`even`, or `cross` where there is
none), one or more lamps (`left`, `above`, `right`; those that index.json says are not to be trusted are left out), and `parallel` for the shine. `--sculpt`
makes the normals anew from that sculpt; without it, those of the last time are used.

Writes master/second/face_height.npz in the frame of face.png:

    height   millimetres, plus is outward, along the skin's own direction; nothing broader than 3 mm
    trust    0 to 1. 1: read from a lamp picture. 0.9: the pattern of skin nearby. Fades to 0 where skin ends and where it turns away from the camera
    rough    how much rougher than usual at that place of a face, 1 = usual
    shine    the same for how strongly it shines
    mm       millimetres a pixel

and with `--look <folder>` two pictures: the portrait beside the same face with its fine light and shade thrown by this relief alone.
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from ..relief import STEP, Lamp, blur, even, sized, unit
from . import method as m

BORROWED = 0.9  # trust in the pattern of skin nearby. The page multiplies the depth by it, so this is no lower than it has to be
RIM_MM = 2.0  # from no relief at the rim of the skin to all of it, so that nobody sees where it ends
STEEP = (0.22, 0.45)  # how much of its size the camera must see of skin that slants: none of the relief below the first, all above the second


class Face:
    """The pictures of one face, cut to where its skin is."""

    def __init__(self, pictures: Path) -> None:
        self.second, self.lamps = pictures / "master/second", pictures / "master/lamps/face"
        s = np.load(self.second / "face_shape.npz")
        self.mm, face = float(s["mm"]), s["lay"].astype(np.float32)
        ys, xs = np.nonzero(face > 0.02)
        g = int(6 / self.mm / STEP)
        y0, y1, x0, x1 = max(0, ys.min() - g), min(face.shape[0], ys.max() + g), max(0, xs.min() - g), min(face.shape[1], xs.max() + g)
        self.small, self.big = np.s_[y0:y1, x0:x1], np.s_[y0 * STEP : y1 * STEP, x0 * STEP : x1 * STEP]
        self.whole = (face.shape[0] * STEP, face.shape[1] * STEP)
        n, seen = np.nan_to_num(s["normal"].astype(np.float32))[self.small], s["seen"].astype(np.float32)[self.small]
        self.skin = face[self.small]
        has = ((np.linalg.norm(n, axis=2) > 0.9) & (seen > 0.05)).astype(np.float32)
        self.n = unit(np.where(has[..., None] > 0, n, even(n, has + 1e-6, 4 / self.mm / STEP))).astype(np.float32)
        s_ = self.mm * STEP
        # Where the shape is good enough to read light from: well seen, and a little off lashes, brows, lips and hair, which reach over their edges.
        self.bare = s["face"].astype(np.float32)[self.small]
        self.known = cv2.erode(((self.bare > 0.5) & (seen > 0.12)).astype(np.uint8), m.disk(0.8 / s_)).astype(np.float32)
        far = cv2.distanceTransform(cv2.copyMakeBorder((self.skin > 0.5).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1] * s_
        self.rim = blur(m.ease(far, 0.0, RIM_MM) * m.ease(self.n[..., 2], *STEEP), 0.3 / s_)
        self.spots = {k[3:]: s[k] for k in s.files if k.startswith("at_")}

    def read(self, file: Path) -> np.ndarray:
        a = cv2.imread(str(file), cv2.IMREAD_UNCHANGED)
        if a is None or a.shape[:2] != self.whole:
            raise SystemExit(f"{file}: missing, or not {self.whole[1]} x {self.whole[0]} like the shape")
        return a[self.big][..., ::-1].copy() if a.ndim == 3 else a[self.big].copy()

    def full(self, a: np.ndarray, empty: float, kind=np.float16) -> np.ndarray:
        out = np.full(self.whole, empty, kind)
        out[self.big] = a
        return out


def lamp_files(folder: Path) -> tuple[str, dict[str, Path]]:
    index = json.loads((folder / "index.json").read_text()) if (folder / "index.json").is_file() else {}
    bad = index.get("use_for", {}).get("pictures_not_to_trust", {})
    base = next((k for k in ("even", "cross") if (folder / f"{k}.png").is_file()), None)
    if base is None:
        raise SystemExit(f"{folder}: no evenly lit picture without shine (even.png or cross.png)")
    return base, {k: folder / f"{k}.png" for k in (base, "left", "above", "right", "below") if (folder / f"{k}.png").is_file() and k not in bad}


def takes(light: np.ndarray, marks: np.ndarray, known: np.ndarray, mm: float) -> np.ndarray:
    """What one unit of the freckle map takes from red, green and blue in this very portrait."""
    f = lambda a: a - blur(a, 1.5 / mm)
    x, on = f(marks), (known > 0.9) & (marks > 0.05)
    if on.sum() < 500:
        return np.float32([1.0, 2.2, 3.4])  # hardly any marks: the usual brown, and it matters to nobody
    return np.float32([-float((f(light[..., c])[on] * x[on]).sum() / (x[on] ** 2).sum()) for c in range(3)])


def relief_of(pictures: Path, look: Path | None, say) -> dict[str, np.ndarray]:
    F = Face(pictures)
    mm, n, skin, known, small = F.mm, F.n, F.skin, F.known, F.skin.shape
    base, files = lamp_files(F.lamps)
    say(f"{float((skin > 0.5).sum()) * (STEP * mm) ** 2 / 100:.0f} cm2 of skin at {mm:.4f} mm a pixel; even light: {base}, lamps: {', '.join(k for k in files if k != base)}")
    shots = {k: F.read(p) for k, p in files.items()}
    z, sure, freckles = m.lamp_pattern(shots, base, n, known, mm, say)
    shape = z.shape
    z = m.borrowed(z, sure, skin, n, mm)
    say(f"pattern read from the lamps on {100 * (sure > 0.5).sum() / (skin > 0.5).sum():.0f}% of the skin, borrowed from nearby on the rest")
    plain = shots[base]
    del shots
    portrait = F.read(F.second / "face.png")
    marks = F.read(F.second / "face_pigment.png").astype(np.float32) / 65535 * 1.2
    light, K = np.log(np.maximum(m.linear(portrait), 1e-4)), sized(known, shape)
    brown = takes(light, marks, K, mm)
    light += marks[..., None] * brown
    free = K * (cv2.dilate((marks > 0.04).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
    lamp, shine = m.soft_lamp(light[..., 0], n, known, mm), m.mirrored(portrait, plain, known, mm)
    say(f"the portrait's light: {lamp.angles()[0]:+.0f} degrees to the right, {lamp.angles()[1]:+.0f} up, {100 * lamp.around:.0f}% from the room; {100 * float(np.median(shine[known > 0.9])):.0f}% of it mirrored")
    S = sized(skin, shape)
    z, _ = m.set_depth(z, light[..., 1], free, S, n, lamp, mm, shine, say)
    h = z * np.maximum(sized(n, shape)[..., 2], 0.2)
    painted, _ = m.numbered((marks > 0.06) & (S > 0.5), mm)  # the freckles the page paints are the portrait's, not those of the lamp pictures
    for _ in range(5):
        h = m.level_spots(m.level_spots(h, freckles, mm), painted, mm)
    h = m.within(h, S, small, mm)
    R, ok = m.per_cm2(h, S, mm)
    say(f"from the highest to the lowest point: {1000 * R[ok].mean():.0f} um on average, {1000 * R[ok].max():.1f} at most in a square centimetre (measured skin {1000 * m.RZ_MM:.1f})")
    off = 1000 * np.abs(np.concatenate([m.stands(h, w, mm)[1:] for w in (freckles, painted)]))
    say(f"{len(off)} freckles: none stands more than {off.max() if len(off) else 0:.1f} um above or below the skin round it")
    g = m.gloss(F.read(F.lamps / "parallel.png"), plain, h, n, known, mm, say) if (F.lamps / "parallel.png").is_file() else {k: np.ones(shape, np.float32) for k in ("rough", "shine")}
    out = {"height": F.full(h * S, 0, np.float32), "trust": F.full(S * sized(F.rim * (BORROWED + (1 - BORROWED) * sure), shape), 0)}
    out |= {k: F.full(1 + (g[k] - 1) * S, 1) for k in ("rough", "shine")} | {"mm": np.float32(mm)}
    if look:
        pictures_of(F, portrait, light, marks, brown, h, lamp, shine, look)
    return out


def pictures_of(F: Face, portrait: np.ndarray, light: np.ndarray, marks: np.ndarray, brown: np.ndarray, h: np.ndarray, lamp: Lamp, shine: np.ndarray, to: Path) -> None:
    """The portrait beside the same face relit: its broad light and colour, the freckle map, and light and shade from the relief. Nothing else finer than 3 mm."""
    mm, shape = F.mm, h.shape
    S, nz = sized(F.bare, shape), np.maximum(sized(F.n, shape)[..., 2], 0.2)
    broad = np.dstack([even(light[..., c], S + 1e-4, m.CUT * 3.0 / mm) for c in range(3)])
    add = m.shown(h / nz, F.n, lamp, mm, shine) * sized(m.film(sized(broad[..., 1], F.skin.shape)), shape)[..., None]
    lit, w = np.exp(broad - marks[..., None] * brown + add), blur(S, 0.4 / mm)[..., None]
    lit = np.clip(m.linear(portrait) * (1 - w) + lit * w, 0, 1)
    lit = np.clip(np.rint(255 * np.where(lit <= 0.0031308, 12.92 * lit, 1.055 * lit ** (1 / 2.4) - 0.055)), 0, 255).astype(np.uint8)
    gy, gx = np.gradient(h / nz, mm)
    way = np.dstack([np.clip(128 - gx / 0.25 * 127, 0, 255), np.clip(128 + gy / 0.25 * 127, 0, 255), np.full(shape, 235.0)]).astype(np.uint8)

    def named(a: np.ndarray, text: str) -> np.ndarray:
        a = np.ascontiguousarray(a)
        cv2.rectangle(a, (0, 0), (a.shape[1], 34), (20, 20, 20), -1)
        cv2.putText(a, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        return a

    to.mkdir(parents=True, exist_ok=True)
    k = 1300 / shape[0]
    cv2.imwrite(str(to / "soft_face.jpg"), np.hstack([named(cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), t) for a, t in ((portrait, "portrait"), (lit, "broad light + freckle map + relief"))])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
    side, rows = int(9.5 / mm), []
    for name in ("cheek_left", "cheek_right", "nose", "forehead", "jaw_right"):
        x, y = (F.spots[name] - [F.big[1].start, F.big[0].start]).astype(int)
        y, x = np.clip(y, side, shape[0] - side), np.clip(x, side, shape[1] - side)
        q = np.s_[y - side : y + side, x - side : x + side]
        rows.append(np.hstack([named(cv2.resize(a[q], (620, 620), interpolation=cv2.INTER_CUBIC), t) for a, t in ((portrait, f"{name}, 19 mm: portrait"), (lit, "relit"), (way, "normals"))]))
    cv2.imwrite(str(to / "soft_close.jpg"), np.vstack(rows)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("pictures", type=Path)
    a.add_argument("--sculpt", type=Path)
    a.add_argument("--look", type=Path)
    a, t = a.parse_args(), time.monotonic()
    cv2.setNumThreads(2)
    most = lambda *who: max(resource.getrusage(k).ru_maxrss for k in who) / (1e9 if sys.platform == "darwin" else 1e6)
    say = lambda s: print(f"[relief] {a.pictures.name} {time.monotonic() - t:3.0f} s, {most(resource.RUSAGE_SELF):.1f} GB: {s}", flush=True)
    kept = a.pictures / "master/second/face_shape.npz"
    if a.sculpt:
        subprocess.run([sys.executable, "-W", "ignore", "-m", "thrum_pipeline.sculpt.joint.pores.shape", str(a.pictures), str(a.sculpt)], check=True)  # by itself, so that its memory is free again
        say(f"shape from {a.sculpt}, for which {most(resource.RUSAGE_CHILDREN):.1f} GB were needed")
    elif not kept.is_file():
        raise SystemExit(f"{kept} is missing: name a sculpt with --sculpt")
    out = relief_of(a.pictures, a.look, say)
    np.savez_compressed(a.pictures / "master/second/face_height.npz", **out)
    say("written")


if __name__ == "__main__":
    main()
