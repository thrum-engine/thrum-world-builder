"""Her portrait without hair, drawn once for a casting sheet and then the face reference of the first sheet.

The first sheet used to shave her head and turn it ten ways in one step, from a portrait with hair. Ten sheets of one head (Ciara, 1 January 2027) say what that costs: the face lay 2.6 % off
where a face of her own, shaved first, lay 1.4 % off (medians of five). SFace finds the shaved portrait itself .72 to .74 like her, so that is the most a shaved head can reach.

The portrait is cut down to head and neck on white: nothing she wears, or does not wear, goes into the sheet.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import checks as K, identity
from .parts import IS
from .sheets import LCM, Order, spoken

SIZE = (4096, 4096)
TAKES = {"head": 3, "profile": 2}  # how many of each are drawn; the nearest to her stays
WORDS = ("<Picture 1> is a studio photograph of <Subject 1>.\nThe target image is the same photograph of <Subject 1>, with the head shaved bald and in a plain grey T-shirt. "
         "The face, the skin with all its freckles, the direction, the size and the light are those of <Picture 1>. Plain white background.")


def orders(cast: dict, frame: str | None, seed: int, folder: Path) -> list[Order]:
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, many in TAKES.items():
        if name not in cast:
            continue
        sent = folder / f"from_{name}.png"
        im = Image.open(cast[name]).convert("RGB")
        im.thumbnail((3072, 3072), Image.LANCZOS)
        im.save(sent)
        out += [Order("shave", f"{name}_{k + 1}", *SIZE, seed + k, spoken(WORDS, frame), [{"label": "her head" if name == "head" else "her profile", "path": str(sent), "why": "whose hair is taken off"}], dict(LCM)) for k in range(many)]
    return out


def alone(rgb: np.ndarray) -> np.ndarray:
    """Head and neck on white."""
    k = 1024 / max(rgb.shape[:2])
    parts = K.reader().read(cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
    on = np.isin(parts, [IS["face_neck"], IS["hair"], *K.LIPS]).astype(np.uint8)
    n, label, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)))
    if n < 2:
        raise RuntimeError("No head is found in the shaved portrait.")
    on = (label == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.float32)
    soft = cv2.GaussianBlur(cv2.resize(on, rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR), (0, 0), .8 / k)[..., None].clip(0, 1)
    return (255 - (255 - rgb.astype(np.float32)) * soft + .5).astype(np.uint8)


def hairy(rgb: np.ndarray) -> float:
    """How much of the head still looks like long hair: of another colour than the skin beside it."""
    k = 768 / max(rgb.shape[:2])
    im = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    parts, lab = K.reader().read(im, fine=False), K.lab(im)
    face, head = parts == IS["face_neck"], np.isin(parts, [IS["hair"], IS["face_neck"]])
    if not face.any():
        return 1.0
    return float(((parts == IS["hair"]) & (np.linalg.norm(lab - np.median(lab[face], 0), axis=2) > 30)).sum() / max(head.sum(), 1))


def choose(folder: Path, cast: dict) -> dict:
    """The take whose face is nearest to hers; of the profiles, whose face no program reads, the one whose skin is nearest in colour."""
    her, out = K.face(K.load(cast["head"])), {}
    if her is None:
        raise RuntimeError("No face is found in the portrait of the casting sheet.")
    for name in TAKES:
        seen = []
        for p in sorted(folder.glob(f"{name}_[0-9].png")):
            rgb = K.load(p)
            row = {"picture": p.name, "hair": round(hairy(rgb), 3)}
            if name == "head":
                f = K.face(rgb)
                row |= {"face": round(float(f["who"] @ her["who"]), 3), "shape": round(identity.apart(f["points"], her["points"]), 2)} if f else {"face": 0.0, "shape": 99.0}
                row["off"] = row["shape"] + 10 * max(0, .75 - row["face"])
            else:
                tone = lambda im: np.median(K.lab(im)[(K.reader().read(im, fine=False) == IS["face_neck"])], 0)
                small = lambda im: cv2.resize(im, (768, 768 * im.shape[0] // im.shape[1]), interpolation=cv2.INTER_AREA)
                row["off"] = round(float(np.linalg.norm(tone(small(rgb)) - tone(small(K.load(cast[name]))))), 2)
            row["off"] = round(row["off"] + 50 * max(0, row["hair"] - .10), 2)
            seen.append(row)
        if seen:
            best = min(seen, key=lambda r: r["off"])
            Image.fromarray(alone(K.load(folder / best["picture"]))).resize((2048, 2048), Image.LANCZOS).save(folder / f"{name}.png")
            out[name] = {"chosen": best["picture"], "takes": seen}
    (folder / "shaved.json").write_text(json.dumps(out, indent=1))
    return out
