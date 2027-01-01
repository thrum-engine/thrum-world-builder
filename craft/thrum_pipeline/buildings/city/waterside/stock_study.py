"""Private, offline finish study from a tightly cropped photo or generated timber swatch.

The span measures the *image width* in metres. The three maps of each cut are
sRGB base colour, tangent normal and linear glTF occlusion/roughness/metallic.
These files never enter the catalogue. Production builds bind approved stock.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from ....receipts import atomic_write_json, sha256_file
from .grain import Grain, board, channels


def study(source, out, *, span_m, length_m=2.4, face_m=.16, paint=None, age_years=17,
          shelter=.28, seed=284):
    if not (.3 <= length_m <= 6 and .06 <= face_m <= min(.5, length_m)):
        raise ValueError("Use 0.3–6 m of stock with a 0.06–0.5 m face")
    if not (0 <= age_years <= 120 and 0 <= shelter <= 1 and type(seed) is int and 0 <= seed < 2**32):
        raise ValueError("Use 0–120 years, 0–1 shelter and an unsigned 32-bit seed")
    if paint is not None and not re.fullmatch(r"[a-fA-F0-9]{6}", paint):
        raise ValueError("Paint takes a six-digit sRGB colour, e.g. 245365")
    grain = Grain.read(source, span_m)
    colour = tuple(bytes.fromhex(paint)) if paint is not None else grain.median_rgb
    size = length_m, face_m
    rate = min(720, 2048 / length_m)
    shape = round(face_m * rate), round(length_m * rate)
    record = dict(scope="private", rights="reference-only", source=grain.measures(), seed=seed,
                  board_m=list(size), age_years=age_years, shelter=shelter, paint=paint, maps={})
    out.mkdir(parents=True, exist_ok=False)
    for variant, age in (("fresh", 0), ("aged", age_years)):
        base, height, rough = board(grain, seed, size, shape, colour, age=age, shelter=shelter,
                                    painted=paint is not None, nails=True)
        normal, orm = channels(height, rough, size)
        # The stock atlas maps row zero to the lower lip. Standalone maps
        # use row zero at the top, so reverse both V and its tangent axis.
        normal[..., 1] *= -1
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        normal = ((normal + 1) * 127.5).round().astype("uint8")
        for layer, pixels in (("base", base), ("normal", normal), ("orm", (orm * 255).round().astype("uint8"))):
            path = out / f"{variant}-{layer}.png"
            Image.fromarray(pixels[::-1]).save(path)
            record["maps"][path.name] = sha256_file(path)
    atomic_write_json(out / "study.json", record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--span-m", type=float, required=True, help="Real width represented by the cropped source")
    parser.add_argument("--length-m", type=float, default=2.4)
    parser.add_argument("--face-m", type=float, default=.16)
    parser.add_argument("--paint", help="Six sRGB hex digits. Omit for a natural finish using the measured median.")
    parser.add_argument("--age-years", type=float, default=17)
    parser.add_argument("--shelter", type=float, default=.28)
    parser.add_argument("--seed", type=int, default=284)
    print(json.dumps(study(**vars(parser.parse_args())), indent=2))
