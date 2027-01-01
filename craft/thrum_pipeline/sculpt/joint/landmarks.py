"""GNM face landmarks in the front and front-oblique photographs.

    python -m thrum_pipeline.sculpt.joint.landmarks workspace/joint/<person>      find them anew (Mac: the finder's model is not on the rented machines)
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from scripts.build_mara_gnm_multires_stage0 import _build_glr_to_body_index_map
from thrum_pipeline.sculpt.joint.model import Skin

FACE_VIEWS = ("front", "front_west", "front_east", "above", "below")


def detect(skin: Skin, ws: Path, views=FACE_VIEWS) -> dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """View name to (skin vertex index, uv as a fraction of the image, weight). A missed face is an error."""
    from thrum_pipeline.verify.likeness.metrics import detect_glr_landmarks

    slots, body = _build_glr_to_body_index_map(skin.adapter, "vit_large")
    remap = np.full(skin.adapter.num_vertices, -1)
    remap[skin.index] = np.arange(len(skin.index))
    idx = remap[body]
    keep = idx >= 0
    slots, idx = slots[keep], idx[keep]
    out = {}
    for name in (v for v in views if (ws / "views" / f"{v}.png").is_file()):
        rgb = np.asarray(Image.open(ws / "views" / f"{name}.png").convert("RGB"))
        mask = np.asarray(Image.open(ws / "maps" / f"{name}_mask.png")) > 127
        ys = np.flatnonzero(mask.any(1))
        H = ys[-1] - ys[0]
        cx = np.median(np.nonzero(mask[ys[0] : ys[0] + H // 9])[1])
        half = 0.105 * H
        x0, x1 = int(max(0, cx - half)), int(min(rgb.shape[1], cx + half))
        y0, y1 = int(max(0, ys[0] - 0.03 * H)), int(ys[0] + 0.18 * H)
        crop = rgb[y0:y1, x0:x1]
        s = 512 / max(crop.shape[:2])
        im = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        uv, sig, _ = detect_glr_landmarks(im, preset="vit_large")
        if uv is None:
            raise RuntimeError(f"{ws.name}/{name}: no face landmarks found")
        p = uv[slots] / s + [x0, y0]
        sg = sig[slots]
        w = np.where(sg > 6.0, 0.0, np.clip(2.0 / np.maximum(sg, 1.2), 0.1, 1.0))
        w[skin.groups["forehead_region"][idx] > 0.5] = 0
        print(f"[landmarks {ws.name}/{name}] {int((w > 0).sum())}/{len(w)} used, sigma p50 {np.median(sg):.1f}px", flush=True)
        ok = w > 0
        out[name] = (torch.as_tensor(idx[ok]), torch.as_tensor(p[ok] / [rgb.shape[1], rgb.shape[0]]).float(), torch.as_tensor(w[ok]).float())
    return out


def main() -> None:
    ws = Path(sys.argv[1])
    torch.save(detect(Skin(), ws), ws / "landmarks.pt")
    (ws / "hand_marks.pt").unlink(missing_ok=True)  # found in the same photographs: run.py finds them again


if __name__ == "__main__":
    main()
