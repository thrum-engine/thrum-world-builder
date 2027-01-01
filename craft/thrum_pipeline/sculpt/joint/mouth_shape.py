"""The shape of a person's closed lips and of the skin round them, from the way they face in their portraits.

    python -m thrum_pipeline.sculpt.joint.mouth_shape ciara-v8 [--photos face,head,hair_front_west,hair_front_east]
    ... --facts | --sit | --read | --fit          one step at a time: the page (3.5 GB, a minute), two face finders (3 GB), the reader (a graphics card), the sum (seconds)

A sculpt that is right to half a millimetre can still have a lower lip that turns under two millimetres too early. Then the shade that belongs on the skin
below the lip lies on the red, and the lip looks drawn with a pencil. Portraits know better: the reader the sculpt was made with says for each of their pixels
which way the skin there faces. So the points round the mouth are moved, as little and as evenly as possible, until every triangle faces the way the portraits
have it, all of them at once, each through its own camera. The line where the lips meet stays where it is, and so does everything 2 cm away.

Before that the mouth as a whole is put where it belongs. Cameras are found from the whole face, so a mouth that sits too low hides: nose and chin come out a
little too high instead. Two finders look at every portrait from the front and at the finished page's picture of it, the camera is found once more from the
parts of a face that do not move, and as far as the lips then lie too low between nose and chin the mouth is lifted (`lift`). Only the whole page will do for
that: without brows and lashes a finder puts eyes and nose elsewhere.

How well it works is known without looking: each portrait is left out once, the others make the shape, and the one left out is asked how far it still is off.

Goes into web/public/lab/mouth/<id>/portrait.json (`shape`). Run after portrait.py, and mouth_portrait.py after it. Lips opening, pressing and speaking start from it.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ...contract import ROOT
from .viewer_page import beside

LAB, READ, ACTORS = (ROOT / p for p in ("web/public/lab/mouth", "workspace/studies/mouth/real", "web/public/actors"))
UNIT = 2e-7  # metres of a step in the file
FINE = 0.9  # millimetres over which the portraits' normals are evened: creases are drawn, not modelled
QUIET = 0.0012  # metres from the line within which a portrait shows shade, not shape
EVEN, STAY = 1.0, 0.15  # how much a bend in the movement costs, and the movement itself, against a triangle that faces the wrong way: where the portrait left out is met best
LIPS = 0.011  # metres from the line within which everything is lip
HIGH = 1500  # pixels of the pictures that the finders look at
HERE = (0.017, 0.0215)  # metres from the line in which the sculpt takes over again
BAND = 0.006  # metres on both sides of the lower lip's lower edge that are looked at by themselves
SLIDE = 1.0  # millimetres a picture may lie beside the page's, besides the lift: its camera was found with the mouth where the sculpt had it


def facts(who: str, photos: list[str], out: Path) -> dict:
    """What web/lab/mouth/shape.js finds on the finished page, and every portrait from the front beside the page's picture of it."""
    from playwright.sync_api import sync_playwright

    exe = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)
    every = [n for n in json.loads((ACTORS / who / "targets.json").read_text())]
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, executable_path=str(exe) if exe else None, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        page = b.new_page(viewport={"width": 900, "height": 700}, device_scale_factor=1)
        page.goto(f"{beside()}?c={who}&photo={photos[0]}&light=Photograph&high={HIGH}&keep=1", wait_until="domcontentloaded")
        page.wait_for_function("document.title.endsWith('beside the photograph')", timeout=240_000)
        got = page.evaluate(f"async()=>{{const m=beside.stage.others.mouth,q={{...m.data.portrait}};delete q.shape;q.lift=0;m.wear(q);beside.settle(.5);return (await import('/lab/mouth/shape.js?'+Date.now())).facts(beside,{json.dumps(photos)},{json.dumps(every)})}}")
        b.close()
    for name, v in got["seen"].items():
        for k in ("hers", "ours"):
            (out / f"{name}_{k}.png").write_bytes(base64.b64decode(v.pop(k).split(",")[1]))
    return got


def through(m: list[float], x: np.ndarray) -> np.ndarray:
    """Points through a 4 x 4 matrix as three.js writes it down, still with their fourth number."""
    return np.c_[x, np.ones(len(x))] @ np.array(m).reshape(4, 4)


def place(view: dict, x: np.ndarray) -> np.ndarray:
    """Where points lie in the picture, as shares of its width and height."""
    q = through(view["project"], x)
    return np.c_[(q[:, 0] / q[:, 3] + 1) / 2, (1 - q[:, 1] / q[:, 3]) / 2]


# The face finder's points: what does not move, and the parts of the lower face that are laid against each other. The other finder has other points, each belongs
# to the part that it lies next to.
STILL = (33, 133, 362, 263, 168, 6, 197, 195, 5, 4, 1, 2, 98, 327, 129, 358, 48, 278, 9, 8, 10, 151, 67, 297, 54, 284, 103, 332, 193, 417, 122, 351, 196, 419, 3, 51, 281, 45, 275, 220, 440, 115, 344, 131, 360, 49, 279, 234, 454, 127, 356, 162, 389)
PARTS = {"nose": (1, 4, 45, 275, 44, 274, 2, 94, 97, 326, 141, 370), "upper lip": (0, 37, 39, 267, 269), "lower lip": (17, 84, 314, 181, 405), "corners": (61, 291), "chin": (152, 148, 377, 175, 199)}
NEXT = 0.005  # metres from a part's points within which the other finder's points belong to it


def sit(about: dict, out: Path) -> float:
    """How many metres the mouth has to go up to lie between nose and chin as it does in the portraits."""
    from PIL import Image
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation

    from .likeness import dense, points
    from .skin import _faces

    finder, X, all_ = _faces()[1], np.array(about["head"]).reshape(-1, 3), []
    for name, view in about["seen"].items():
        if abs(np.array(view["view"]).reshape(4, 4)[2, 0]) > 0.35:  # one from the side
            continue
        hers, ours = (np.asarray(Image.open(out / f"{name}_{k}.png").convert("RGB")).copy() for k in ("hers", "ours"))
        size = np.array(ours.shape[1::-1], float)
        F, O = points(hers, finder)[:468], points(ours, finder)[:468]
        c = np.vstack([F, O])
        mid, half = (c.min(0) + c.max(0)) / 2, 0.62 * np.ptp(c, axis=0).max()
        box = np.r_[np.maximum(mid - half, 12), np.minimum(mid + half, size - 12)]
        dF, dO, unsure = dense(hers, ours, box)
        uv, near = place(view, X) * size, -through(view["view"], X)[:, 2]
        mm = float(np.median(np.abs((place(view, X[:200] + [0, 0.01, 0]) - place(view, X[:200])) * size)[:, 1])) / 10
        F, O, w = np.vstack([F, dF]), np.vstack([O, dO]), np.r_[np.ones(468), np.clip(1.2 / np.maximum(unsure / mm, 0.6), 0, 1) * (unsure < 3 * mm)]
        P = np.full((len(O), 3), np.nan)
        for i in range(len(O)):  # the finders' points in our picture, carried onto the skin
            d = np.hypot(*(uv - O[i]).T)
            k = np.flatnonzero(d < 1.6 * mm)
            if len(k) and w[i] > 0.05:
                k = k[near[k] < near[k].min() + 0.004]
                q = np.exp(-((d[k] / mm) ** 2)) + 1e-9
                P[i] = q @ X[k] / q.sum()
        body, there = np.arange(len(O)) >= 468, np.isfinite(P[:, 0])
        lower = P[:, 1] < np.nanmean(P[[2, 0]], 0)[1]  # below the middle between nose and lip: what may lie wrong does not choose the camera
        aside = np.abs(P[:, 0] - P[4, 0]) > 0.075
        ok = np.flatnonzero(there & ~lower & ~(body & aside) & (body | np.isin(np.arange(len(O)), STILL)))
        by = np.sqrt(np.where(body, w * 0.6, 1.0))[ok, None] / mm

        def seen(v, x):
            T, m = Rotation.from_rotvec(v[:3]).as_matrix(), P[168]
            return place(view, ((x - m) @ T.T) * np.exp(v[5]) + m + [v[3], v[4], 0]) * size

        v = least_squares(lambda v: np.r_[((seen(v, P[ok]) - F[ok]) * by).ravel(), v[:3] * 2, v[3:5] * 30, v[5] * 5], np.zeros(6), loss="soft_l1").x
        low = (seen(v, P) - F)[:, 1] / mm  # how much lower than hers
        part = {}
        for k, ids in PARTS.items():
            q = [low[list(ids)][there[list(ids)]].mean()]
            by_ = np.flatnonzero(there & body & (np.min(np.linalg.norm(P[:, None] - P[list(ids)][None], axis=2), 1) < NEXT))
            q += [np.median(low[by_])] if len(by_) > 2 else []
            part[k] = float(np.mean(q))
        mouth, round_ = np.mean([part[k] for k in ("upper lip", "lower lip", "corners")]), (2 * part["nose"] + part["chin"]) / 3
        all_.append(mouth - round_)
        print(f"[lips] {name}: the mouth sits {all_[-1]:+.2f} mm lower between nose and chin than hers (all in mm lower than hers: {', '.join(f'{k} {q:+.2f}' for k, q in part.items())})", flush=True)
    return 1e-3 * float(np.median(all_)) if all_ else 0.0


def read(who: str, about: dict, out: Path) -> None:
    """The portraits' normals round the mouth. Broad shape from crops with the whole face in view, small shape from nearer ones, everything also seen in a mirror."""
    from .estimate import Sapiens, add_crop

    net, mouth, unit = Sapiens("normal", "1b"), np.array(about["mouth"]), lambda n: n / np.maximum(1e-6, np.linalg.norm(n, axis=-1, keepdims=True))
    for name, view in about["views"].items():
        rgb = cv2.imread(str(ACTORS / who / "targets" / f"{name}.jpg"))[..., ::-1].astype(np.float32).copy()
        h, w = rgb.shape[:2]
        q = place(view, mouth) * (w, h)
        cx, cy = (q.min(0) + q.max(0)) / 2
        mm = np.linalg.norm(place(view, mouth[16:17] + [0, 0.01, 0]) * (w, h) - place(view, mouth[16:17]) * (w, h)) / 10
        layers = []
        for size, up in ((230 * mm, 30 * mm), (170 * mm, 10 * mm), (95 * mm, 0)):
            acc, wsum = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
            for dx, dy in ((0, 0), (0.06, 0.05), (-0.06, -0.05)):
                x, y = cx + dx * size - 0.375 * size, cy - up + dy * size - 0.5 * size
                p, M = net.crop(rgb, x, y, size)
                add_crop(acc, wsum, p, M)
                p, M = net.crop(rgb[:, ::-1].copy(), w - x - 0.75 * size, y, size)
                p, M = p[:, ::-1] * np.array([-1, 1, 1], np.float32), M.copy()
                M[0, 2] = x + 0.5 * M[0, 0] - 0.5
                add_crop(acc, wsum, p, M)
            layers.append(unit(acc / np.maximum(wsum, 1e-3)[..., None]))
        x0, x1, y0, y1 = (int(np.clip(v, 0, m)) for v, m in ((cx - 45 * mm, w), (cx + 45 * mm, w), (cy - 40 * mm, h), (cy + 40 * mm, h)))
        a, b, c = (n[y0:y1, x0:x1] for n in layers)
        low = lambda n: cv2.GaussianBlur(n, (0, 0), 9 * mm)
        broad = unit(a + b)
        np.savez_compressed(out / f"{name}_normal.npz", normal=unit(broad + c - low(c) - broad + low(broad)).astype(np.float16), box=np.array([x0 / w, y0 / h, x1 / w, y1 / h]), mm=mm)
        print(f"[lips] {name}: {mm:.1f} pixels a millimetre")


class Fit:
    def __init__(self, about: dict, folder: Path):
        self.about, self.x0, self.lift = about, np.array(about["pos"]).reshape(-1, 3), about.get("lift", 0.0)
        self.tri, self.line = np.array(about["tri"]).reshape(-1, 3), np.array(about["line"])
        t = np.clip((self.line - LIPS) / (HERE[1] - LIPS), 0, 1)  # the lips go up as they are, the skin above and below makes room
        self.up = np.c_[0 * t, self.lift * (1 - t * t * (3 - 2 * t)), 0 * t]
        self.x0 = self.x0 + self.up
        self.views = {}
        for name, v in about["views"].items():
            z = np.load(folder / f"{name}_normal.npz")
            n = cv2.GaussianBlur(z["normal"].astype(np.float32), (0, 0), FINE * float(z["mm"]) / 2)
            self.views[name] = v | {"n": n, "box": z["box"], "turn": np.array(v["view"]).reshape(4, 4)[:3, :3].T, "mm": float(z["mm"])}
        e = np.unique(np.sort(np.r_[self.tri[:, :2], self.tri[:, 1:], self.tri[:, ::2]], 1), axis=0)
        m = len(self.x0)
        A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (m, m)).tocsr()
        self.L = sparse.diags(1 / np.maximum(1, A.sum(1).A1)) @ A - sparse.eye(m)
        self.size = np.median(np.linalg.norm(self.x0[e[:, 0]] - self.x0[e[:, 1]], axis=1))
        fixed = np.zeros(m)
        fixed[about["anchor"]] = 1
        fixed[about["inner"]] = 1
        far = np.clip((self.line - HERE[0]) / (HERE[1] - HERE[0]), 0, 1)
        self.fixed = np.where((fixed > 0) | (far >= 1), 30.0, STAY + (1 - STAY) * far**2)
        past, up = np.array(about["past"])[self.tri].mean(1), np.array(about["up"])[self.tri].mean(1)
        self.under = (up < 0.5) & (np.abs(past) < BAND)
        self.lay()

    def lay(self):
        """A camera is found to a third of a millimetre or so. Each picture is slid to where everything but the lower lip's edge, which is asked about, fits best."""
        for name, v in self.views.items():
            box, (H, W) = v["box"].copy(), v["n"].shape[:2]
            step, best = 0.25 * v["mm"] * np.array([(box[2] - box[0]) / W, (box[3] - box[1]) / H]), None
            reach, up = round(SLIDE / 0.25), round(1e3 * self.lift / 0.25)
            for i in range(-reach, reach + 1):
                for j in range(-reach - max(up, 0), reach + 1 - min(up, 0)):
                    v["box"] = box + np.tile(step * (i, j), 2)
                    n, k, own, area = self.asked(name, self.x0)
                    k = k * ~self.under
                    n, _ = self.turned(n, k, own, area)
                    a = np.degrees(np.arccos(np.clip((n * own).sum(1), -1, 1)))
                    miss = float((np.minimum(a, 25) * k * area).sum() / (k * area).sum())
                    if best is None or miss < best[0]:
                        best = miss, i, j
            v["box"], v["slid"] = box + np.tile(step * best[1:], 2), (0.25 * best[1], 0.25 * best[2])

    def normals(self, x):
        a, b, c = (x[self.tri[:, k]] for k in range(3))
        n = np.cross(b - a, c - a)
        area = np.linalg.norm(n, axis=1)
        return n / np.maximum(area, 1e-12)[:, None], area / 2

    def asked(self, name, x):
        """What a portrait says about each triangle: which way it should face, in the body's axes, and how much that counts."""
        v, mid = self.views[name], x[self.tri].mean(1)
        T = v["turn"]
        p = place(v, mid)
        H, W = v["n"].shape[:2]
        b = v["box"]
        u, w = (p[:, 0] - b[0]) / (b[2] - b[0]) * W - 0.5, (p[:, 1] - b[1]) / (b[3] - b[1]) * H - 0.5
        n = cv2.remap(v["n"], u.astype(np.float32)[None], w.astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0]
        n = n / np.maximum(1e-6, np.linalg.norm(n, axis=1, keepdims=True))
        own, area = self.normals(x)
        facing = (own @ T.T)[:, 2]
        near = self.line[self.tri].min(1)
        k = np.clip((facing - 0.15) / 0.35, 0, 1) * np.clip((n[:, 2] - 0.05) / 0.25, 0, 1) * np.clip((near - QUIET) / 0.0012, 0, 1) * (u > 2) * (w > 2) * (u < W - 3) * (w < H - 3)
        return n @ T, k, own, area

    def turned(self, n, k, own, area):
        """A camera found to a degree or three turns everything it sees by as much. That is not the lips' shape and comes off."""
        U, _, Vt = np.linalg.svd((n * (k * area)[:, None]).T @ own)
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        return n @ R, float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))

    def solve(self, names, rounds=6):
        x, m = self.x0.copy(), len(self.x0)
        for _ in range(rounds):
            H, g = sparse.csc_matrix((3 * m, 3 * m)), np.zeros(3 * m)
            for name in names:
                n, k, own, area = self.asked(name, x)
                n, _ = self.turned(n, k, own, area)
                w = np.sqrt(k * area / area.mean() / len(names))
                for a, b in ((0, 1), (1, 2), (2, 0)):
                    i, j = self.tri[:, a], self.tri[:, b]
                    r = np.arange(len(i))
                    s = w / self.size
                    J = sparse.coo_matrix((np.r_[(n * s[:, None]).ravel(), (-n * s[:, None]).ravel()], (np.tile(np.repeat(r, 3), 2), np.r_[(3 * j[:, None] + np.arange(3)).ravel(), (3 * i[:, None] + np.arange(3)).ravel()])), (len(i), 3 * m)).tocsr()
                    y = -((self.x0[j] - self.x0[i]) * n).sum(1) * s
                    H = H + J.T @ J
                    g += J.T @ y
            Q = (self.L.T @ self.L) * (EVEN / self.size) ** 2 + sparse.diags((self.fixed / self.size) ** 2)
            d = splu((H + sparse.kron(Q, sparse.eye(3))).tocsc()).solve(g).reshape(-1, 3)
            x = self.x0 + d
        return x

    def off(self, name, x):
        """Degrees between a portrait and the shape: all that counts, and the band round the lower edge of the lower lip."""
        n, k, own, area = self.asked(name, x)
        n, turn = self.turned(n, k, own, area)
        a, w = np.degrees(np.arccos(np.clip((n * own).sum(1), -1, 1))), k * area
        mean = lambda s: float((a * w)[s].sum() / max(w[s].sum(), 1e-12))
        return mean(slice(None)), mean(self.under), turn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    ap.add_argument("--photos", default="face,head,hair_front_west,hair_front_east")
    for step in ("facts", "sit", "read", "fit"):
        ap.add_argument(f"--{step}", action="store_true")
    ap.add_argument("--dry", action="store_true", help="say how good it is, write nothing")
    a = ap.parse_args()
    every, out = not (a.facts or a.sit or a.read or a.fit), READ / a.id / "shape"
    out.mkdir(parents=True, exist_ok=True)
    have = json.loads((ACTORS / a.id / "targets.json").read_text())
    photos = [p for p in a.photos.split(",") if p in have]
    if every or a.facts:
        (out / "facts.json").write_text(json.dumps(facts(a.id, photos, out)))
    about = json.loads((out / "facts.json").read_text())
    if every or a.sit:
        about["lift"] = round(sit(about, out), 5)
        (out / "facts.json").write_text(json.dumps(about))
        print(f"[lips] the mouth goes up {1e3 * about['lift']:.2f} mm")
    if every or a.read:
        read(a.id, about, out)
    if every or a.fit:
        f = Fit(about, out)
        names = list(f.views)
        x = f.solve(names)
        for name in names:
            was, now, alone = f.off(name, f.x0), f.off(name, x), f.off(name, f.solve([n for n in names if n != name]))
            print(f"[lips] {name}: off by {was[0]:.1f} degrees, {was[1]:.1f} round the lower lip's edge; now {now[0]:.1f} and {now[1]:.1f}; made without it {alone[0]:.1f} and {alone[1]:.1f}; camera turned {was[2]:.1f}, slid {f.views[name]['slid']} mm")
        d = x - f.x0
        far = 1e3 * np.linalg.norm(d, axis=1)
        print(f"[lips] {len(d)} points moved {np.median(far):.2f} mm, nine in ten less than {np.percentile(far, 90):.2f}, at most {far.max():.2f}")
        np.save(out / "move.npy", d)
        if not a.dry:
            move, file = np.zeros((about["all"], 3)), LAB / a.id / "portrait.json"
            move[about["own"]] = d + f.up * (1 - np.array(about["goes"]))[:, None]  # what follows the lips' edges is lifted with them (lips.js), here only the rest
            kept = json.loads(file.read_text()) if file.exists() else {}
            kept["lift"] = f.lift
            from .mouth_binding import bind, write
            if "vertex" not in about or "body" not in about or about["id"] != a.id:
                raise ValueError("Recollect mouth_shape facts for this character before fitting the lips")
            shape = {"count": about["all"], "unit": UNIT,
                     "move": base64.b64encode(np.round(move / UNIT).astype("<i2").tobytes()).decode()}
            kept["shape"] = bind(shape, a.id, about["body"], about["vertex"])
            write(file, kept)
            print(f"[lips] {file}")


if __name__ == "__main__":
    main()
