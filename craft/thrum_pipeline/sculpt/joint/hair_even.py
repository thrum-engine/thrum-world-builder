"""Whether a finished character's hair looks like the hair in the person's photograph, through the same camera and in the same light.

    python -m thrum_pipeline.sculpt.joint.hair_even ciara-v8 [--photo hair_front hair_front_west hair_front_east] [--out workspace/filmed/hair]
    python -m thrum_pipeline.sculpt.joint.hair_even photo.png ours.png

Five things are told apart, because each has a different cause:

    outline   how far the hair reaches, all round the head
    line      where the hair begins on the forehead and temples, and how light it is just behind that line
    colour    lightness, red and yellow by depth from the outer edge, where hair is thin, to 4 cm inside
    strands   how strongly it changes from place to place in six sizes, .25 to 16 mm, and which way the strands run
    stray     how many single hairs fly 2, 5, 10, 15 and 25 mm outside it (hair_stray.py), for each centimetre of the outline

Which pixel is hair is asked of Meta's part finder in both pictures, so any colour of hair will do. It ends with 1 if something lies outside `LIMITS`. How wide they are: two photographs of the
first person, taken by different cameras, agreed in lightness to 3 by depth (8 at most) and to 5 behind the hairline (18 at most), and differed in red and yellow by 5 (11 at most). Outline and
hairline mean something only through the same camera. Look at the pictures as well.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HAIR, FACE = 4, 3  # the part finder's numbers
DEPTHS = (1.0, 4.0, 8.0, 15.0, 25.0, 40.0)  # mm from the outer edge
BANDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)  # wave lengths in mm
BEHIND = (2.0, 5.0, 10.0, 20.0)  # mm behind the hairline
TURNS = tuple(range(-75, 76, 15))  # degrees from straight up, seen from between the brows; plus is the picture's right
FACE_MM = 177.0  # from the top of the forehead to the chin (points 10 and 152): unlike the distance of the pupils it stays the same when a face is seen from the side
LIMITS = dict(stray=1 / 3, outline=6.0, line=5.0, light=9.0, tone=7.0, strands=(0.75, 1.35), way=16.0)


def which(pictures: list[np.ndarray]) -> list[np.ndarray]:
    """What every pixel is, by the part finder."""
    import torch
    import transformers
    from huggingface_hub import snapshot_download

    from .filmed import SEG, SEG_HERE

    device = "cuda" if torch.cuda.is_available() else "mps"
    name, revision = SEG if device == "cuda" else SEG_HERE
    path = snapshot_download(name, revision=revision, local_files_only=device != "cuda", allow_patterns=["*.json", "model*.safetensors*"])
    net = transformers.Sapiens2ForSemanticSegmentation.from_pretrained(path, dtype=torch.float16, local_files_only=True).to(device).eval()
    mean, std = (torch.tensor(v, device=device)[None, :, None, None] for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    out = []
    for im in pictures:
        h, w = im.shape[:2]
        H, W = max(h, round(w * 4 / 3)), max(w, round(h * 3 / 4))  # three to four, as the pictures it learned from
        top, left = (H - h) // 2, (W - w) // 2
        full = cv2.copyMakeBorder(im, top, H - h - top, left, W - w - left, cv2.BORDER_REPLICATE)
        x = torch.from_numpy(cv2.resize(full, (768, 1024), interpolation=cv2.INTER_AREA)).to(device).permute(2, 0, 1)[None].float() / 255
        with torch.inference_mode():
            y = net(pixel_values=((x - mean) / std).half()).logits.float()
        y = torch.nn.functional.interpolate(y, size=(H, W), mode="bilinear", align_corners=False)[0].argmax(0).byte().cpu().numpy()
        out.append(y[top : top + h, left : left + w])
    return out


def lab(im: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def solid(part: np.ndarray, mm: float) -> np.ndarray:
    """The hair without flying strands and without holes smaller than half a centimetre."""
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, int(r / mm)) + 1,) * 2)
    return cv2.morphologyEx(cv2.morphologyEx((part == HAIR).astype(np.uint8), cv2.MORPH_CLOSE, k(2.5)), cv2.MORPH_OPEN, k(1.5))


def depth(part: np.ndarray, hair: np.ndarray, mm: float) -> np.ndarray:
    """How deep a point lies in the hair, counted from the ground behind her, not from her face, ears or clothes."""
    return cv2.distanceTransform(((part != 0) | (hair > 0)).astype(np.uint8), cv2.DIST_L2, 5) * mm


def side_of(shape: tuple[int, int], q: np.ndarray) -> np.ndarray:
    """0: above the brows; 1 and 2: below them, on the picture's left and right."""
    y, x = np.mgrid[0 : shape[0], 0 : shape[1]]
    up = q[10][:2] - q[152][:2]
    up = up / np.linalg.norm(up)
    a, b = x - q[9][0], y - q[9][1]
    return np.where(a * up[0] + b * up[1] > 0, 0, np.where(a * -up[1] + b * up[0] < 0, 1, 2)).astype(np.uint8)


def ways(light: np.ndarray, mm: float, wide: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Which way strands run, as a doubled angle, and how clearly."""
    s = cv2.GaussianBlur(light, (0, 0), max(0.6, 0.2 / mm))
    gx, gy = cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1)
    b = lambda a: cv2.GaussianBlur(a, (0, 0), wide / mm)
    xx, yy, xy = b(gx * gx), b(gy * gy), b(gx * gy)
    return np.stack([yy - xx, -2 * xy], -1), np.hypot(yy - xx, 2 * xy) / np.maximum(xx + yy, 1e-9)


def strays(im: np.ndarray, part: np.ndarray, q: np.ndarray, mm: float) -> dict:
    """Single hairs that cross the lines so many millimetres outside the packed hair, for each centimetre of them: above the eyes, beside the face, below the chin, and all together."""
    from . import hair_stray as s

    high, eyes = q[10] - q[152], q[[33, 133, 362, 263]].mean(0)
    v = s.ready(im, part, min(mm, FACE_MM / np.linalg.norm(high)))
    r = s.rings(v, s.hairs(v), s.told_apart((high / np.linalg.norm(high), eyes, q[152]), im.shape))
    return {k: x["cross"] for k, x in (r | {"all": s.whole(r)}).items()}


def of(im: np.ndarray, part: np.ndarray, q: np.ndarray, mm: float) -> dict:
    """All that is compared, from one picture. q: the face finder's points, in pixels; mm: how large a pixel is."""
    hair, colour, q = solid(part, mm), lab(im), q[:, :2]
    deep, side = depth(part, hair, mm), side_of(im.shape[:2], q)
    up = q[10] - q[152]
    up /= np.linalg.norm(up)
    right = np.array([-up[1], up[0]])
    out = {"reach": {}, "line": {}, "behind": {}, "colour": {}, "strands": {}, "stray": strays(im, part, q, mm)}
    walk = lambda turn, r: q[9] + (up * np.cos(np.radians(turn)) + right * np.sin(np.radians(turn))) * (r / mm)[:, None]

    def pick(a, at):
        x = np.rint(at).astype(int)
        inside = (x[:, 0] >= 0) & (x[:, 1] >= 0) & (x[:, 0] < a.shape[1]) & (x[:, 1] < a.shape[0])
        got = np.zeros((len(x), *a.shape[2:]), np.float32)
        got[inside] = a[x[inside, 1], x[inside, 0]]
        return got, inside

    for t in range(-120, 121, 10):  # the outer edge
        r = np.arange(20, 260, 0.5)
        on, inside = pick(hair, walk(t, r))
        if on.any() and inside[np.flatnonzero(on)[-1] + 1 :][:4].all():
            out["reach"][t] = float(r[np.flatnonzero(on)[-1]])
    soft = cv2.GaussianBlur(colour, (0, 0), 0.7 / mm)
    for t in TURNS:  # where hair begins, and what it looks like behind
        r = np.arange(20, 130, 0.25)
        rows = [pick(np.dstack([hair.astype(np.float32), (part == FACE).astype(np.float32), soft]), walk(t, r) + np.array([-np.cos(np.radians(t)) * up[1] - np.sin(np.radians(t)) * right[1], np.cos(np.radians(t)) * up[0] + np.sin(np.radians(t)) * right[0]]) * w / mm)[0] for w in np.linspace(-3, 3, 7)]
        row = np.mean(rows, 0)
        k = int(np.argmax(row[:, 0] > 0.5))
        if row[k, 0] > 0.5 and row[: max(k, 1), 1].mean() > 0.6:  # skin all the way up to it
            out["line"][t] = float(r[k])
            out["behind"][t] = [row[min(k + int(b / 0.25), len(row) - 1), 2:].tolist() for b in BEHIND]
    for n, name in enumerate(("above", "left", "right")):
        rows = []
        for a, b in zip(DEPTHS, DEPTHS[1:]):
            m = (hair > 0) & (side == n) & (deep >= a) & (deep < b)
            rows.append(colour[m].mean(0).tolist() if m.sum() * mm * mm > 40 else None)
        out["colour"][name] = rows
    light = np.log(np.maximum(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, 0.02))
    m = (hair > 0).astype(np.float32)
    blur = [cv2.GaussianBlur(light * m, (0, 0), b / 2 / mm) / np.maximum(cv2.GaussianBlur(m, (0, 0), b / 2 / mm), 1e-3) for b in BANDS]
    inner = cv2.erode(hair, np.ones((3, 3), np.uint8), iterations=max(1, int(3 / mm)))
    for n, name in enumerate(("above", "left", "right")):
        k = (inner > 0) & (side == n)
        out["strands"][name] = [float(np.abs(a - b)[k].mean()) if k.sum() * mm * mm > 200 else None for a, b in zip(blur, blur[1:])]
    out["way"], out["clear"] = ways(light, mm)
    out["hair"] = inner
    return out


def compare(photo: dict, ours: dict) -> dict:
    """Ours less hers, or as a share of hers."""
    out = {"outline": {t: ours["reach"][t] - v for t, v in photo["reach"].items() if t in ours["reach"]}, "line": {t: ours["line"][t] - v for t, v in photo["line"].items() if t in ours["line"]}}
    out["behind"] = {t: (np.array(ours["behind"][t]) - np.array(v)).round(1).tolist() for t, v in photo["behind"].items() if t in ours["behind"]}
    out["colour"] = {n: [None if a is None or b is None else (np.array(b) - np.array(a)).round(1).tolist() for a, b in zip(rows, ours["colour"][n])] for n, rows in photo["colour"].items()}
    out["strands"] = {n: [None if a is None or b is None else b / max(a, 1e-6) for a, b in zip(rows, ours["strands"][n])] for n, rows in photo["strands"].items()}
    out["stray"] = {n: [None if a is None or b is None else (a, b) for a, b in zip(rows, ours["stray"][n])] for n, rows in photo["stray"].items()}
    m = (photo["hair"] > 0) & (ours["hair"] > 0) & (photo["clear"] > 0.35) & (ours["clear"] > 0.35)
    a, b = photo["way"][m], ours["way"][m]
    off = np.degrees(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))) / 2
    out["way"] = float(np.median(off)) if len(off) else None
    return out


def judged(off: dict, limits: dict = LIMITS) -> list[str]:
    said = []
    v = np.abs(list(off["outline"].values()))
    if len(v) and np.median(v) > limits["outline"]:
        said.append(f"outline: {np.median(v):.0f} mm off in the middle, allowed {limits['outline']:g}")
    for t, d in off["line"].items():
        if abs(d) > limits["line"]:
            said.append(f"hairline at {t:+d} degrees: {abs(d):.0f} mm too {'high, forehead too large' if d > 0 else 'low'}")
    for i, b in enumerate(BEHIND[:3]):
        d = [r[i][0] for r in off["behind"].values()]
        if len(d) > 2 and abs(np.median(d)) > limits["light"]:
            said.append(f"{b:g} mm behind the hairline: {abs(np.median(d)):.0f} too {'light' if np.median(d) > 0 else 'dark'}")
    for n, rows in off["colour"].items():
        for a, b, r in zip(DEPTHS, DEPTHS[1:], rows):
            if r and abs(r[0]) > limits["light"]:
                said.append(f"{n}, {a:g} to {b:g} mm deep: {abs(r[0]):.0f} too {'light' if r[0] > 0 else 'dark'}")
            for k, word in ((1, "red"), (2, "yellow")):
                if r and abs(r[k]) > limits["tone"]:
                    said.append(f"{n}, {a:g} to {b:g} mm deep: {abs(r[k]):.0f} too {'much' if r[k] > 0 else 'little'} {word}")
    low, high = limits["strands"]
    for n, rows in off["strands"].items():
        for a, b, r in zip(BANDS, BANDS[1:], rows):
            if r is not None and not low <= r <= high:
                said.append(f"{n}, strands of {a:g} to {b:g} mm: {r:.0%} of the photograph's contrast")
    from .hair_stray import RINGS

    for d, r in zip(RINGS, off["stray"]["all"]):  # below one hair in five centimetres it is chance
        if r and max(r) > 0.2 and abs(r[1] - r[0]) > limits["stray"] * r[0]:
            said.append(f"loose hairs {d:g} mm outside the outline: {r[1]:.2f} to the centimetre, in the photograph {r[0]:.2f}")
    if off["way"] is not None and off["way"] > limits["way"]:
        said.append(f"strands run {off['way']:.0f} degrees off, allowed {limits['way']:g}")
    return said


def told(off: dict) -> str:
    n = lambda v, f="{:+5.0f}": "    -" if v is None else f.format(v)
    rows = ["outline, mm:   " + " ".join(f"{t:+d}:{v:+.0f}" for t, v in off["outline"].items()), "hairline, mm:  " + " ".join(f"{t:+d}:{v:+.0f}" for t, v in off["line"].items())]
    rows += [f"behind it, L a b at {'/'.join(f'{b:g}' for b in BEHIND)} mm:"] + [f"  {t:+4d}  " + " | ".join("{:+4.0f}{:+4.0f}{:+4.0f}".format(*v) for v in r) for t, r in off["behind"].items()]
    rows += [f"by depth, L a b at {', '.join(f'{a:g}-{b:g}' for a, b in zip(DEPTHS, DEPTHS[1:]))} mm:"] + [f"  {k:6s}" + " | ".join("     -      " if v is None else "{:+4.0f}{:+4.0f}{:+4.0f}".format(*v) for v in r) for k, r in off["colour"].items()]
    rows += [f"strands, % of hers at {', '.join(f'{a:g}-{b:g}' for a, b in zip(BANDS, BANDS[1:]))} mm:"] + [f"  {k:6s}" + " ".join(n(None if v is None else 100 * v, "{:5.0f}") for v in r) for k, r in off["strands"].items()]
    rows += ["loose hairs to the centimetre at 2, 5, 10, 15, 25 mm, hers/ours:"] + [f"  {k:6s}" + "  ".join("    -    " if v is None else f"{v[0]:.2f}/{v[1]:.2f}" for v in r) for k, r in off["stray"].items()]
    return "\n".join(rows + [f"strands run {n(off['way'], '{:.0f}')} degrees off in the middle"])


def main() -> int:
    from .finished import scale, shoot
    from .likeness import points
    from .skin import _faces

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", nargs="+", help="a finished character, or a photograph and our picture through the same camera")
    a.add_argument("--photo", nargs="+", default=["hair_front", "hair_front_west", "hair_front_east"])
    a.add_argument("--high", type=int, default=1200)
    a.add_argument("--out", type=Path, default=Path("workspace/filmed/hair"))
    o = a.parse_args()
    if len(o.what) == 1:
        shoot(o.what[0], o.photo, o.out, high=o.high)
        pairs = {n: [o.out / f"{n}_{k}.png" for k in ("photo", "ours")] for n in o.photo}
    else:
        pairs = {Path(o.what[0]).stem: [Path(f) for f in o.what[:2]]}
    pictures = {n: [np.asarray(Image.open(f).convert("RGB")) for f in two] for n, two in pairs.items()}
    parts = which([im for two in pictures.values() for im in two])
    finder, faults, report = _faces()[1], 0, {}
    for i, (name, (photo, ours)) in enumerate(pictures.items()):
        p, r = points(photo, finder), points(ours, finder)
        if p is None or r is None:
            print(f"{name}: no face found")
            faults += 1
            continue
        mm = scale(p)
        off = compare(of(photo, parts[2 * i], p, mm), of(ours, parts[2 * i + 1], r, mm))
        said = judged(off)
        faults += len(said)
        report[name] = off
        print(f"== {name}", told(off), *said, sep="\n")
    if len(o.what) == 1:
        (o.out / "hair_even.json").write_text(json.dumps(report, indent=1))
    print("the hair looks like the photographs'" if not faults else f"{faults} things outside the limits")
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
