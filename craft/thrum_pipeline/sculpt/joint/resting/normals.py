"""Which way the skin of a sharp portrait points, read by the normal model with only a few centimetres of skin in its view.

    python -m thrum_pipeline.sculpt.joint.resting.normals <out.npz> <mm a pixel> <picture> [mm in view ...]

Shown a whole head the model smooths over a smile line and the trough under an eye; shown six centimetres it draws them. It knows the shape on both sides of a line, which a single lamp does not
say. What it has no idea of is how a small piece lies as a whole, so only what is finer than a centimetre or two is taken from it (solve.py). For a graphics card: a second for six pieces."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


def read(rgb: np.ndarray, mm: float, view: float, net) -> np.ndarray:
    """Normals (x right, y up, z to the camera), half as fine as the picture. view: mm of skin from the top to the bottom of a piece."""
    from ..estimate import add_crop

    h, w = rgb.shape[:2]
    c = view / mm
    spots = lambda b, n: np.linspace(0, max(0, b - n), max(1, int(np.ceil((b - n) / (0.5 * n))) + 1))
    acc, wsum = np.zeros((h // 2, w // 2, 3), np.float32), np.full((h // 2, w // 2), 1e-6, np.float32)
    for y in spots(h + 0.3 * c, c) - 0.15 * c:
        for x in spots(w + 0.3 * c, 0.75 * c) - 0.15 * c:
            n, m = net.crop(rgb, float(x), float(y), float(c))
            half = np.array([[0.5, 0, -0.25], [0, 0.5, -0.25], [0, 0, 1]], np.float64) @ np.vstack([m, [0, 0, 1]])
            add_crop(acc, wsum, n, half[:2].astype(np.float32))
    return acc / np.maximum(np.linalg.norm(acc, axis=2, keepdims=True), 1e-6)


def main() -> None:
    from ..estimate import Sapiens

    out, mm, picture, *views = sys.argv[1:]
    rgb = cv2.imread(picture)[..., ::-1].copy()
    net = Sapiens("normal", "1b")
    found = {f"view_{float(v):.0f}": read(rgb, float(mm), float(v), net).astype(np.float16) for v in views or (60, 120)}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, mm=2 * float(mm), **found)
    print(f"{out}: normals of {picture} from pieces of {', '.join(v[5:] for v in found)} mm")


if __name__ == "__main__":
    main()
