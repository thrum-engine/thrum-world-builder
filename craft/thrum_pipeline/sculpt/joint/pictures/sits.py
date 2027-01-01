"""How exactly the flat map of a head sits on the face: the map drawn on the resting face through the camera of each portrait, and held beside the portrait.

    sits <folder with wrap.npz> <skin, such as anna-v1> [out.jpg] --person <name> --ws <workspace> --tag <tag>

The close portrait `face` has its freckles in a map of their own (`master/second/face_pigment.png`). Those are the same freckles as in the flat map, so window by
window over the face it can be said how far the map lies from the portrait, in millimetres. out.jpg is for the eye: portrait, map, and both in turn as a
chequerboard, for `face`, `head` and `hair_front`."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import CRAFT, JOINT, PICTURES
from .. import wrap as W
from ..detail import Fine
from ..model import Skin
from ..texture import fine_uv
from ...sparse_multires import CameraModel, rasterize_triangle_id_and_depth

Image.MAX_IMAGE_PIXELS = None
cv2.setNumThreads(2)
MM = 5.0  # pixels to a millimetre of the pictures compared


def drawn(maps: list[np.ndarray], x: np.ndarray, tris: np.ndarray, corner: np.ndarray, cam: CameraModel) -> tuple[list[np.ndarray], np.ndarray]:
    """Flat maps as this camera sees them on the face, and where there is any."""
    tid, _ = rasterize_triangle_id_and_depth(x, tris, cam)
    hit = tid >= 0
    ys, xs = np.nonzero(hit)
    t = tris[tid[hit]]
    p, far = cam.project(x)
    a, b, c = (p[t[:, i]] for i in range(3))
    q = np.column_stack([xs, ys]) + 0.0
    cross = lambda v, w: v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]
    area = cross(b - a, c - a)
    u = np.column_stack([cross(b - q, c - q), cross(c - q, a - q), cross(a - q, b - q)]) / np.where(np.abs(area) < 1e-9, 1, area)[:, None] / far[t]  # nearer corners count for more
    u /= u.sum(1, keepdims=True)
    at = np.einsum("nk,nkc->nc", u, corner[tid[hit]])
    left, top, side = W.WINDOW
    at = np.column_stack([(at[:, 0] - left) / side, (1 - at[:, 1] - top) / side])
    out = []
    for m in maps:
        m = m.reshape(*m.shape[:2], -1).astype(np.float32)
        v = np.zeros((*tid.shape, m.shape[2]), np.float32)
        v[hit] = W.pull(m, at.astype(np.float32), 0.0).reshape(len(at), -1)
        out.append(v)
    return out, hit & True


def apart(a: np.ndarray, b: np.ndarray, reach: int) -> tuple[float, float, float]:
    """How far b's drawing lies from a's, in pixels to the right and down, and how alike they are once it is moved back."""
    t = b[reach:-reach, reach:-reach]
    r = cv2.matchTemplate(a, t, cv2.TM_CCOEFF_NORMED)
    j, i = np.unravel_index(r.argmax(), r.shape)
    best = float(r[j, i])
    if not (0 < j < r.shape[0] - 1 and 0 < i < r.shape[1] - 1):
        return np.nan, np.nan, 0.0
    fine = lambda l, m, n: 0.5 * (l - n) / (l - 2 * m + n) if abs(l - 2 * m + n) > 1e-9 else 0.0
    return reach - i - fine(r[j, i - 1], best, r[j, i + 1]), reach - j - fine(r[j - 1, i], best, r[j + 1, i]), best


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("skin")
    a.add_argument("out", nargs="?")
    a.add_argument("--person", required=True)
    a.add_argument("--ws", required=True, help="a folder, or its name in workspace/joint")
    a.add_argument("--tag", required=True)
    a = a.parse_args()
    ws = Path(a.ws) if Path(a.ws).is_dir() else JOINT / a.ws
    skin = Skin()
    fine = Fine(skin)
    x = np.load(ws / a.tag / "detail_rest.npy").astype(np.float64)
    x = x + W.resting(ws, a.tag, skin, fine)
    uv, q = fine_uv(skin, fine), fine.quads
    tris, corner = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), np.vstack([uv[:, [0, 1, 2]], uv[:, [0, 2, 3]]])
    d = np.load(a.folder / "wrap.npz")
    lips = np.max([fine.P @ np.asarray(skin.groups[n], float) for n in ("upper_lip", "lower_lip")], 0) > 0.5
    here = CRAFT / "web/public/actors" / a.skin
    book, sheets = json.loads((here / "targets.json").read_text()), []
    for name in ("face", "head", "hair_front"):
        if name not in book:
            continue
        im, cam = np.asarray(Image.open(here / book[name]["picture"]).convert("RGB")), book[name]["camera"]
        right, up, back, eye = (np.array(cam[k]) for k in ("right", "up", "back", "position"))
        k = MM * 1000 * float((eye - x[lips].mean(0)) @ back) / (im.shape[0] / 2 / np.tan(np.radians(cam["fov_y_deg"] / 2)))
        h, w = round(im.shape[0] * k), round(im.shape[1] * k)
        view = CameraModel(cam_pos=eye, right=right, up=up, fwd=-back, width=w, height=h, camera_mode="pinhole", fx=h / 2 / np.tan(np.radians(cam["fov_y_deg"] / 2)), cx=w / 2, cy=h / 2)
        (colour, lost, trust), hit = drawn([d["colour"], d["lost"], d["trust"]], x, tris, corner, view)
        spots = PICTURES / a.person / f"master/second/{name}_pigment.png"
        if spots.is_file():
            truth = cv2.resize(cv2.imread(str(spots), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535 * 1.2, (w, h), interpolation=cv2.INTER_AREA)
            size, reach, found = round(22 * MM), round(3 * MM), []
            for j in range(0, h - size, size // 2):
                for i in range(0, w - size, size // 2):
                    cut = np.s_[j : j + size, i : i + size]
                    if (hit[cut] & (trust[cut][..., 0] > 0.5)).mean() < 0.95 or (truth[cut] > 0.1).mean() < 0.004:
                        continue
                    dx, dy, like = apart(cv2.GaussianBlur(truth[cut], (0, 0), 0.15 * MM), cv2.GaussianBlur(lost[cut][..., 0], (0, 0), 0.15 * MM), reach)
                    if like > 0.4:
                        found.append((dx / MM, -dy / MM, like, (i + size / 2 - w / 2) / MM, (h / 2 - j - size / 2) / MM))
            f = np.array(found)
            if len(f):
                far = np.hypot(f[:, 0], f[:, 1])
                bad = f[far.argmax()]
                print(f"{name}: the map lies {np.median(f[:, 0]):+.2f} mm to the right of the portrait and {np.median(f[:, 1]):+.2f} mm above it; {len(f)} windows, half of them within {np.median(far):.2f} mm, nine in ten within {np.percentile(far, 90):.2f}, "
                      f"the worst {far.max():.2f} at {bad[3]:+.0f} mm right, {bad[4]:+.0f} mm up from the middle; likeness {np.median(f[:, 2]):.2f}")
            else:
                print(f"{name}: too few freckles to tell")
        paint = lambda v: np.clip(np.exp(v) ** (1 / 2.2) * 255, 0, 255)
        photo = np.log(np.maximum((cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC).astype(np.float32) / 255) ** 2.2, 2e-3))
        ours, there = colour - lost * W.TAKES, trust[..., 0]
        o = np.where(hit[..., None], paint(ours + np.median((photo - ours)[there > 0.9], 0)), 235).astype(np.uint8)
        yy, xx = np.mgrid[:h, :w]
        turn = ((yy // round(12 * MM) + xx // round(12 * MM)) % 2).astype(bool)[..., None]
        c = view.project(x[lips].mean(0)[None])[0][0]
        cut = np.s_[max(int(c[1] - 100 * MM), 0) : int(c[1] + 35 * MM), max(int(c[0] - 65 * MM), 0) : int(c[0] + 65 * MM)]
        p = paint(photo).astype(np.uint8)
        sheets.append(np.hstack([p[cut], o[cut], np.where(turn, p, o)[cut]]))
    if a.out and sheets:
        wide = max(s.shape[1] for s in sheets)
        Image.fromarray(np.vstack([np.pad(s, ((0, 0), (0, wide - s.shape[1]), (0, 0)), constant_values=235) for s in sheets])).save(a.out, quality=93)


if __name__ == "__main__":
    main()
