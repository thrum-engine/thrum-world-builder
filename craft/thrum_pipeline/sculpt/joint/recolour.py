"""Take over a colour correction made to the photographs after the sculpt was fitted to them.

    python -m thrum_pipeline.sculpt.joint.recolour workspace/joint/ciara2 workspace/playground/cohort_ciara

The sculpt and its texture hang on the exact pixels they were made from. A corrected photograph that shows the same
pixels in another colour is taken as it is. One that was drawn again shows a slightly different body, so its old
photograph is kept and given the change of colour the others agree on. The result goes to `views_colour/`, which the
texture prefers; `views/` stays as it was.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .model import VIEW_ORDER
from .texture import to_linear, to_srgb

SAME = 0.97  # how closely the fine structure of two pictures must match to be the same picture


def likeness(a: np.ndarray, b: np.ndarray, on: np.ndarray) -> float:
    """Do two pictures show the same thing, whatever its colour? The correlation of everything finer than broad shading."""
    def fine(im):
        g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.5)
        return (g - cv2.GaussianBlur(g, (0, 0), 12))[on]
    return float(np.corrcoef(fine(a), fine(b))[0, 1])


def learn(old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """A gain and a curve for each channel, as slope and offset between logarithms of linear light."""
    x, y = (np.log(np.maximum(to_linear(c.astype(np.float64)), 2e-3)) for c in (old, new))
    out = []
    for c in range(3):
        w = np.ones(len(x))
        for _ in range(4):
            fit = np.polyfit(x[:, c], y[:, c], 1, w=np.sqrt(w))
            w = 1 / (1 + ((np.polyval(fit, x[:, c]) - y[:, c]) / 0.03) ** 2)
        out.append(fit)
    return np.array(out)


def apply(rgb: np.ndarray, mask: np.ndarray, change: np.ndarray) -> np.ndarray:
    lin = np.log(np.maximum(to_linear(rgb.astype(np.float64)), 2e-3))
    done = to_srgb(np.exp(lin * change[:, 0] + change[:, 1])) * 255
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)[..., None]
    return np.clip(rgb * (1 - soft) + done * soft + 0.5, 0, 255).astype(np.uint8)


def recolour(ws: Path, corrected: dict[str, Path], log=print) -> dict:
    read = lambda f: np.asarray(Image.open(f).convert("RGB"))
    old = {v: read(ws / "views" / f"{v}.png") for v in VIEW_ORDER}
    mask = {v: np.asarray(Image.open(ws / "maps" / f"{v}_mask.png").convert("L")) > 127 for v in VIEW_ORDER}
    new, like, pairs = {}, {}, []
    for v in VIEW_ORDER:
        a = read(corrected[v])
        h, w = old[v].shape[:2]
        a = a if a.shape == old[v].shape else cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
        inside = cv2.erode(cv2.resize(mask[v].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST), np.ones((9, 9), np.uint8)) > 0
        like[v] = round(likeness(old[v], a, inside), 3)
        if like[v] >= SAME:
            new[v] = a
            pairs.append((old[v][inside][::40], a[inside][::40]))
    if not pairs:
        raise RuntimeError("every corrected photograph shows a different picture, so there is no change of colour to learn; make the sculpt again from them")
    change = learn(*(np.concatenate(q) for q in zip(*pairs)))
    out = ws / "views_colour"
    out.mkdir(exist_ok=True)
    for v in VIEW_ORDER:
        h, w = old[v].shape[:2]
        m = cv2.resize(mask[v].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        Image.fromarray(new[v] if v in new else apply(old[v], m, change)).save(out / f"{v}.png")
        log(f"[recolour] {v:11s} {'taken as it is' if v in new else 'drawn again, so the old one is recoloured'} (match {like[v]:.3f})")
    rep = {"match": like, "taken": sorted(new), "change": np.round(change, 4).tolist()}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    return rep


def chosen(project: Path) -> dict[str, Path]:
    """The pictures a playground project has settled on, by view."""
    d = json.loads((project / "project.json").read_text())
    made = d["generations"].values() if isinstance(d["generations"], dict) else d["generations"]
    where = {g["id"]: g["image_relpath"] for g in made}
    return {v: project / where[d["turnaround_slots"][v]] for v in VIEW_ORDER}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("project", type=Path)
    a = ap.parse_args()
    print(recolour(a.workspace, chosen(a.project))["change"])
