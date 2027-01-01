"""Give a finished face the last few millimetres of the person in their portraits.

    python -m thrum_pipeline.sculpt.joint.likeness workspace/joint/ciara2 --tag v9 --drawn ciara-v8 --body v8 [--dry]

The ten views a sculpt is made from and the portraits somebody is known by are different drawings of the same person, and a picture maker never draws a face
twice in exactly the same way: a nose ends two millimetres lower, a lip is fuller, a jaw narrower. What all portraits say alike is the person; what one says
alone is chance. So the sculpt is photographed through the camera of each portrait (`<ws>/<tag>/likeness/<name>_ours.png` beside `_photo.png`), the same
finders look for the same points in both, and one smooth shift of the face is found that brings all portraits closer together.

A finder may read a photograph and a render of the very same head differently. How it does is seen on CONTROL pictures, which the sculpt was made from: what
is off there is not news about the person, and it is taken away from what the portraits say.

It never acts on what a face does rather than is: how far eyes and lips are open is left out. The shift fades out before ears, hair and neck, is never
larger than MOST_MM, and has to pass a test: each portrait in turn is left out and must be explained better by the shift the others ask for.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.linalg import solve as linear
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

WEB = Path(__file__).resolve().parents[3] / "web/public/actors"
WEIGHTS = {"head": 1.0, "hair_front": 1.0, "hair_front_west": 0.8, "hair_front_east": 0.8}
CONTROL = {"head": "bald_front", "hair_front": "bald_front", "hair_front_west": "bald_front_west", "hair_front_east": "bald_front_east"}
MOST_MM, REACH_MM, APART_MM, CAP_MM = 3.5, 7.0, 5.0, 4.0
# Points of the 478 that say how a face is held at this moment (lids, inner lips), or slide along an outline.
LIDS = {33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466}
CORNERS = {33, 133, 263, 362}
INNER = {78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191}
OVAL = {10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109}
DENSE = 1000  # the numbers of the body model's own points begin here
REGIONS = {
    "brows": (70, 63, 105, 66, 107, 300, 293, 334, 296, 336),
    "corners of the eyes": (33, 133, 362, 263),
    "bridge of the nose": (6, 197, 195, 5),
    "tip of the nose": (1, 4, 45, 275, 44, 274),
    "base of the nose": (2, 94, 97, 326, 141, 370),
    "wings of the nose": (48, 64, 98, 278, 294, 327),
    "upper lip": (0, 37, 39, 267, 269),
    "corners of the mouth": (61, 291),
    "lower lip": (17, 84, 314, 181, 405),
    "chin": (152, 148, 377, 175, 199),
    "jaw on her right": (172, 136, 58),
    "jaw on her left": (397, 365, 288),
    "cheeks": (50, 280, 205, 425),
}


def points(rgb: np.ndarray, finder) -> np.ndarray | None:
    """Where the finder sees its 478 points, the mean of a few slightly shifted looks, because one look trembles by a pixel."""
    import mediapipe as mp

    out = []
    for dx, dy in ((0, 0), (5, 2), (-4, 5), (2, -5), (-5, -3), (4, 4), (-2, -6)):
        r = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.roll(rgb, (dy, dx), (0, 1)).copy())).face_landmarks
        if r:
            out.append(np.array([(p.x * rgb.shape[1], p.y * rgb.shape[0]) for p in r[0]]) - [dx, dy])
    return np.mean(out, 0) if out else None


def dense(photo: np.ndarray, ours: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The body model's own points in both pictures, from the same cut, and how unsure they are."""
    from thrum_pipeline.verify.likeness.metrics import detect_glr_landmarks

    x0, y0, x1, y1 = box.astype(int)
    s = 512 / max(x1 - x0, y1 - y0)
    a, b = [], []
    for k in (0, 9, -9):
        cut = lambda im: cv2.resize(im[y0 + k : y1 + k, x0 + k : x1 + k], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ua, sa, _ = detect_glr_landmarks(cut(photo), preset="vit_large")
        ub, sb, _ = detect_glr_landmarks(cut(ours), preset="vit_large")
        a.append((ua / s + [x0 + k, y0 + k], sa / s)), b.append((ub / s + [x0 + k, y0 + k], sb / s))
    return np.mean([q[0] for q in a], 0), np.mean([q[0] for q in b], 0), np.maximum(np.mean([q[1] for q in a], 0), np.mean([q[1] for q in b], 0))


class Lens:
    """The camera of a portrait, with the seven small corrections that a changed face may ask of it."""

    def __init__(self, cam: dict, size: tuple[int, int], middle: np.ndarray) -> None:
        self.w, self.h = size
        self.R = np.stack([np.array(cam["right"]), np.array(cam["up"]), np.array(cam["back"])])
        self.at, self.f, self.middle = np.array(cam["position"]), self.h / 2 / np.tan(np.radians(cam["fov_y_deg"] / 2)), middle

    def see(self, x: np.ndarray, q: np.ndarray = np.zeros(7)) -> np.ndarray:
        x = (x - self.middle) @ cv2.Rodrigues(q[:3])[0].T + self.middle + q[3:6] / 1000
        p = (x - self.at) @ self.R.T
        return np.column_stack([self.w / 2 + self.f * np.exp(q[6]) * p[:, 0] / -p[:, 2], self.h / 2 - self.f * np.exp(q[6]) * p[:, 1] / -p[:, 2]])

    def model(self):
        from ..sparse_multires import CameraModel

        return CameraModel(cam_pos=self.at, right=self.R[0], up=self.R[1], fwd=-self.R[2], width=self.w, height=self.h, camera_mode="pinhole", fx=self.f, cx=self.w / 2, cy=self.h / 2)


def pairs(name: str, folder: Path, cam: dict, x: np.ndarray, tris: np.ndarray, near: np.ndarray, middle: np.ndarray, finder) -> dict:
    """What both finders saw in one portrait: places on the skin, where our picture has them, and where the portrait has them."""
    from ..sparse_multires import rasterize_triangle_id_and_depth

    photo, ours = (np.asarray(Image.open(folder / f"{name}_{k}.png").convert("RGB")) for k in ("photo", "ours"))
    lens = Lens(cam, (ours.shape[1], ours.shape[0]), middle)
    a, b = points(photo, finder), points(ours, finder)
    c = np.vstack([a, b])
    mid, half = (c.min(0) + c.max(0)) / 2, 0.62 * np.ptp(c, axis=0).max()
    box = np.array([max(12, mid[0] - half), max(12, mid[1] - half), min(ours.shape[1] - 12, mid[0] + half), min(ours.shape[0] - 12, mid[1] + half)])
    da, db, unsure = dense(photo, ours, box)
    use = near[tris].all(1)
    tid, _ = rasterize_triangle_id_and_depth(x, tris[use], lens.model())
    hit = np.argwhere(tid >= 0)
    tree = cKDTree(hit[:, ::-1])
    mm = 1000 * np.linalg.norm(lens.at - middle) / lens.f  # one pixel at the face
    out = {"id": [], "spot": [], "from": [], "to": [], "w": []}
    held = np.array([0.0 if k in INNER or (k in LIDS and k not in CORNERS) else 0.35 if k in OVAL else 1.0 for k in range(len(a))])
    for first, ours_at, photo_at, w in ((0, b, a, held), (DENSE, db, da, np.clip(1.2 / np.maximum(unsure * mm, 0.6), 0, 1) * 0.6 * (unsure * mm < 3))):
        far, j = tree.query(ours_at)
        t = tris[use][tid[hit[j, 0], hit[j, 1]]]
        out["id"].append(first + np.arange(len(ours_at))), out["spot"].append(x[t].mean(1)), out["from"].append(ours_at), out["to"].append(photo_at), out["w"].append(w * (far * mm < 3))
    return {k: np.concatenate(v) for k, v in out.items()} | {"mm": mm}


def kernel(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    d2 = ((x[:, None] - c[None]) ** 2).sum(2) * 1e6
    k = np.exp(-0.5 * d2 / REACH_MM**2)
    return k / np.maximum(k.sum(1, keepdims=True), 0.05)


def camera(s: dict, d: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The camera settles on the changed face: seven numbers, kept small."""
    y, g = s["spot"] + s["K"] @ d / 1000, s["mm"] * np.sqrt(s["w"])[:, None]
    return least_squares(lambda v: np.append(((s["lens"].see(y, v) - s["aim"]) * g).ravel(), v * [20, 20, 20, 0.3, 0.3, 0.02, 30]), q, loss="soft_l1", f_scale=1.0, max_nfev=15).x


def off(s: dict, d: np.ndarray, q: np.ndarray) -> np.ndarray:
    """How far each point of the portrait lies from our face, in millimetres: to the right and up in the picture."""
    return (s["aim"] - s["lens"].see(s["spot"] + s["K"] @ d / 1000, q)) * s["mm"] * [1, -1]


def solve(sets: list[dict], c: np.ndarray, may: np.ndarray, *, stiff: float, small: float, rounds: int = 5) -> np.ndarray:
    """The shift of the face at the points `c`, in millimetres. may: how far a point may move, 0 to 1."""
    n = len(c)
    d, q = np.zeros((n, 3)), [np.zeros(7) for _ in sets]
    near = cKDTree(c).query(c, k=7)[1][:, 1:]
    L = np.zeros((6 * n, n))
    L[np.arange(6 * n), np.repeat(np.arange(n), 6)], L[np.arange(6 * n), near.ravel()] = 1, -1
    many = sum((s["w"] * s["say"]).sum() for s in sets) / n
    hold = many * (stiff**2 * L.T @ L + np.diag((small + 4.0 * (1 - may)) ** 2))
    for _ in range(rounds):
        H, g = np.kron(np.eye(3), hold), -(hold @ d).T.ravel()
        for i, s in enumerate(sets):
            q[i] = camera(s, d, q[i])
            y = s["spot"] + s["K"] @ d / 1000
            at = s["lens"].see(y, q[i])
            J = np.stack([(s["lens"].see(y + e / 1000, q[i]) - at) * s["mm"] for e in np.eye(3)], 2)  # mm in the picture for each mm in space
            r = (s["aim"] - at) * s["mm"]
            w = s["w"] * s["say"] / (1 + (np.linalg.norm(r, axis=1) / 2.5) ** 2)
            for a in range(3):
                g[a * n : (a + 1) * n] += s["K"].T @ (w * (J[:, :, a] * r).sum(1))
                for b in range(3):
                    H[a * n : (a + 1) * n, b * n : (b + 1) * n] += (s["K"] * (w * (J[:, :, a] * J[:, :, b]).sum(1))[:, None]).T @ s["K"]
        d = d + linear(H, g, assume_a="pos").reshape(3, n).T
        d = d * np.minimum(1, MOST_MM / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6))
    return d


def miss(s: dict, d: np.ndarray) -> float:
    """How far a portrait still lies from our face once its camera has settled, in millimetres: the root of the mean square, no point counting for more than CAP_MM."""
    e = np.linalg.norm(off(s, d, camera(s, d, np.zeros(7))), axis=1)
    return float(np.sqrt(np.average(np.minimum(e, CAP_MM) ** 2, weights=s["w"])))


def by_region(s: dict, d: np.ndarray) -> dict[str, np.ndarray]:
    e = off(s, d, camera(s, d, np.zeros(7)))
    out = {}
    for k, ids in REGIONS.items():
        m = np.isin(s["id"], ids) & (s["w"] > 0)
        if m.any():
            out[k] = np.average(e[m], axis=0, weights=s["w"][m])
    return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ws", type=Path)
    a.add_argument("--tag", required=True, help="the version whose face is shifted")
    a.add_argument("--body", help="the version that stood for the pictures, if another one")
    a.add_argument("--drawn", required=True, help="the published character that was photographed")
    a.add_argument("--strength", type=float, default=1.0)
    a.add_argument("--dry", action="store_true")
    o = a.parse_args()
    from .detail import Fine
    from .model import Skin
    from .skin import _faces

    skin = Skin()
    fine, out = Fine(skin), o.ws / o.tag
    rest = lambda tag: np.load(o.ws / tag / "detail_rest.npy").astype(np.float64)
    x, finder = rest(o.body or o.tag), None
    of = lambda *names: np.clip(fine.P @ np.clip(sum(np.asarray(skin.groups[k], float) for k in names), 0, 1), 0, 1)
    face, ears = of("hockey_mask", "chin_region", "left_parotid_region", "right_parotid_region"), of("ears")
    eye = x[of("left_orbital_region", "right_orbital_region") > 0.5].mean(0)
    near = np.linalg.norm(x - eye, axis=1) < 0.20
    middle = x[face > 0.5].mean(0)
    folder = out / "likeness"
    book = {}
    for f in ("controls.json", "targets.json"):
        if (WEB / o.drawn / f).is_file():
            book |= json.loads((WEB / o.drawn / f).read_text())
    # Where the face may move: everywhere on it, less and less towards ears, hair and throat.
    to_ear = cKDTree(x[ears > 0.5]).query(x)[0] * 1000
    skull = np.clip((x[:, 1] - eye[1] - 0.045) / 0.030, 0, 1)
    throat = np.clip((eye[1] - 0.135 - x[:, 1]) / 0.030, 0, 1)
    back = np.clip((eye[2] - 0.055 - x[:, 2]) / 0.030, 0, 1)
    may = np.clip(face * 1.5, 0, 1) * np.clip((to_ear - 12) / 18, 0, 1) * (1 - skull) * (1 - throat) * (1 - back) * near
    some = np.flatnonzero((may > 0.02) & (np.arange(len(x)) < len(skin.index)))
    c, keep = np.empty((0, 3)), []
    for i in some[np.argsort(-may[some])]:  # evenly spread points on the face
        if not len(c) or np.min(((c - x[i]) ** 2).sum(1)) * 1e6 > APART_MM**2:
            c, keep = np.vstack([c, x[i]]), [*keep, i]
    m = may[keep]
    zero = np.zeros_like(c)

    def load(name: str) -> dict:
        nonlocal finder
        kept, ours = folder / f"{name}_pairs.npz", folder / f"{name}_ours.png"
        if not kept.is_file() or kept.stat().st_mtime < ours.stat().st_mtime or "id" not in np.load(kept).files:
            finder = finder or _faces()[1]
            np.savez(kept, **pairs(name, folder, book[name]["camera"], x, fine.tris, near, middle, finder))
        z = np.load(kept)
        s = {k: z[k] for k in ("id", "spot", "from", "to", "w")}
        on = s["w"] > 0.02
        s = {k: v[on] for k, v in s.items()} | {"mm": float(z["mm"]), "name": name, "lens": Lens(book[name]["camera"], Image.open(ours).size, middle), "say": WEIGHTS.get(name, 0.0)}
        s["aim"] = s["to"] - s["from"] + s["lens"].see(s["spot"])  # only what differs between the two pictures counts
        return s | {"K": kernel(s["spot"], c)}

    sets = [load(n) for n in WEIGHTS if (folder / f"{n}_ours.png").is_file()]
    controls = {n: load(n) for n in sorted(set(CONTROL.values())) if (folder / f"{n}_ours.png").is_file()}
    before = {s["name"]: by_region(s, zero) for s in [*sets, *controls.values()]}
    for s in sets:  # take away what the finders also see where there is nothing to see
        habit = controls.get(CONTROL.get(s["name"], ""))
        if habit is None:
            print(f"{s['name']}: no control picture")
            continue
        e = off(habit, zero, camera(habit, zero, np.zeros(7)))
        at = {k: v for k, v in zip(habit["id"], e)}
        known = np.array([k in at for k in s["id"]])
        s["w"] = s["w"] * known
        s["aim"] = s["aim"] - np.array([at.get(k, (0.0, 0.0)) for k in s["id"]]) * [1, -1] / s["mm"]
    print(f"{len(c)} points on the face. Millimetres to the picture's right and up by which the photograph lies beside our picture:")
    names = [*(s["name"] for s in sets), *controls]
    print(" " * 22 + "".join(f"{n:>17}" for n in names))
    for k in REGIONS:
        print(f"{k:<22}" + "".join(f"{'%+.1f %+.1f' % tuple(before[n][k]):>17}" if k in before[n] else " " * 17 for n in names))
    # How stiff the face is, and how unwilling to move at all, is decided by what explains a portrait best that had no say in it.
    start, best, others = float(np.mean([miss(s, zero) for s in sets])), None, {}
    for stiff, small in ((1.2, 0.30), (0.6, 0.20), (0.4, 0.10), (0.25, 0.08), (0.15, 0.05), (0.08, 0.04), (0.04, 0.03)):
        shifts = [solve(sets[:i] + sets[i + 1 :], c, m, stiff=stiff, small=small) for i in range(len(sets))]
        far = float(np.mean([miss(s, e) for s, e in zip(sets, shifts)]))
        print(f"stiffness {stiff}, reluctance {small}: a portrait that had no say lies {far:.3f} mm off instead of {start:.3f}", flush=True)
        if best is None or far < best[0]:
            best, others = (far, stiff, small), {s["name"]: e for s, e in zip(sets, shifts)}
    d = solve(sets, c, m, stiff=best[1], small=best[2])
    report, left = {}, {s["name"]: by_region(s, others[s["name"]]) for s in sets}
    for s in sets:
        r = report[s["name"]] = {"before": round(miss(s, zero), 3), "after": round(miss(s, d), 3), "left_out": round(miss(s, others[s["name"]]), 3)}
        print(f"{s['name']}: {r['before']:.2f} mm off before, {r['after']:.2f} after; {r['left_out']:.2f} with the shift the other portraits ask for")
    print("The same regions with the finders' habit taken away: before, and with the shift the other portraits ask for")
    for k in REGIONS:
        print(f"{k:<22}" + "".join(f"{'%+.1f %+.1f' % tuple(by_region(s, zero)[k]) + ' > ' + '%+.1f %+.1f' % tuple(left[s['name']][k]):>25}" if k in left[s["name"]] else " " * 25 for s in sets))
    good = [r["left_out"] < r["before"] for r in report.values()]
    y = np.load(out / "before_likeness.npy").astype(np.float64) if (out / "before_likeness.npy").is_file() else rest(o.tag)
    move, on = np.zeros_like(y), np.flatnonzero(may > 0)
    for part in np.array_split(on, 60):
        move[part] = kernel(x[part], c) @ d * may[part, None] ** 0.5
    move = move * o.strength
    far = np.linalg.norm(move, axis=1)
    print(f"skin moves by {np.round(np.percentile(far[may > 0.5], [50, 90, 100]), 2)} mm; {sum(good)} of {len(good)} portraits agree with the others")
    (folder / "report.json").write_text(json.dumps({"portraits": report, "moves_mm": np.round(np.percentile(far[may > 0.5], [50, 90, 100]), 2).tolist(), "strength": o.strength, "stiff": best[1], "small": best[2]}, indent=1))
    np.savez(folder / "shift.npz", at=c, move=d, may=m)
    if o.dry:
        return
    if not all(good):
        raise SystemExit("the portraits do not agree; the face stays as it is")
    if not (out / "before_likeness.npy").is_file():
        np.save(out / "before_likeness.npy", y)
    np.save(out / "detail_rest.npy", (y + move / 1000).astype(np.load(out / "detail_rest.npy", mmap_mode="r").dtype))


if __name__ == "__main__":
    main()
