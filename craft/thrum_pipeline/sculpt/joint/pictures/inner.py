"""The inner side of the lower legs, from just above the knee to the ankle, as one sees it with the other leg out of the way.

The side cameras of a turnaround see the outside of one leg and nothing of the other. So the leg behind is drawn alone, through the camera that is there already:
the left leg's inner side through the camera on the person's right, and the other way round. A picture made here fits the body without a camera of its own.

    inner <person> draw --tag <tag> [--ws <workspace>] [--seeds 0,1] [--priority 1]        start pictures from the sculpt in the light of that photograph, and the jobs. 1 minute, 3 GB: through turn.py
    inner <person> keep left=<draft> right=<draft>                                         the chosen ones, slid onto the sculpt: <person>/master/inner/leg_<side>.png and index.json

A frame begins 130 mm above the knee joint, where the other pictures of the legs begin, and ends at the ankle.
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
from PIL import Image

from . import JOINT, PICTURES, ask, copy, crops, people, pigment, sharpen
from . import queue_ as q
from .ways import LONG, SHOWN

ABOVE, BELOW, SIZE, FINE = 130.0, 12.0, LONG, 2.4  # mm above the knee joint, mm below the ankle joint, the finished picture, pixels to a mm of the start picture
CAMERA = {"left": "east", "right": "west"}


class Legs:
    """The sculpt as the turnaround's side cameras see it, one leg at a time."""

    def __init__(self, ws: str, tag: str) -> None:
        import torch
        from ..detail import Fine
        from ..fit import State
        from ..model import Skin, load_views

        torch.set_num_threads(2)
        self.ws, self.skin = JOINT / ws, Skin()
        self.fine, self.st = Fine(self.skin), State.load(self.ws / tag / "surface.npz")
        self.x = np.load(self.ws / tag / "detail_rest.npy").astype(np.float64)
        self.views = {v.name: (k, v) for k, v in enumerate(load_views(self.ws, 1248))}
        self.rest, self.joints = (a.numpy() for a in self.skin.rest(self.st.beta))

    def of(self, side: str) -> np.ndarray:
        """Which points of the fine skin belong to this leg, 0 or 1."""
        s = self.skin
        mine = [s.joint[f"{side}_{n}"] for n in ("leg", "knee", "foot", "toe_base")]
        return self.fine.P @ (s.lbs_w.numpy() * np.isin(s.lbs_idx.numpy(), mine)).sum(1).astype(np.float64) > .5

    def stand(self, view: str) -> dict:
        """The posed skin before one camera: points as projected, normals along right, up and towards it, and the camera in edges of the full photograph."""
        from ..detail import pose_fine
        from ..fit import _freeze, camera, through_lens
        from ...sparse_multires import compute_vertex_normals

        k, v = self.views[view]
        cam = _freeze(camera(self.st, v, k))
        y = pose_fine(self.skin, self.fine, self.st, self.x, k)
        n = compute_vertex_normals(y, self.fine.tris)
        tall = Image.open(self.ws / "views" / f"{view}.png").size[1]
        return {"y": through_lens(y, cam, v, float(self.st.lens)), "n": n @ np.stack(cam[:3], 1), "cam": cam, "up": tall / v.height, "ppm": cam[3] * tall / v.height}

    def look(self, s: dict, tris: np.ndarray, box: list[float], w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Triangle, depth and (for every point) place in a crop of the photograph: `box` in its pixels, `w` pixels wide."""
        from ..model import raster

        r, u, t, ppm, cx, cy = s["cam"]
        l, t_, r_, b = (v / s["up"] for v in box)
        f = w / (r_ - l)
        shot, (tid, z) = raster(s["y"], tris, r, u, t, ppm * f, (cx + .5 - l) * f - .5, (cy + .5 - t_) * f - .5, w, round((b - t_) * f))
        px, _ = shot.project(s["y"])
        return tid, z, px

    def frame(self, s: dict, side: str) -> list[float]:
        """The crop, in pixels of the photograph: from just above the knee to the ankle, the leg in the middle."""
        r, u, t, ppm, cx, cy = s["cam"]
        P, y = self.fine.P, s["y"]
        at = lambda joint: np.linalg.norm(self.rest - self.joints[self.skin.joint[f"{side}_{joint}"]], axis=1)
        ring = lambda joint: P @ (at(joint) < .07).astype(float) > .5
        high = lambda m: float(np.median(cy - y[m] @ u * ppm)) * s["up"]
        mm = s["ppm"] / 1000
        top, low = high(ring("knee")) - ABOVE * mm, high(ring("foot")) + BELOW * mm
        leg = self.of(side)
        yy, xx = (cy - y[leg] @ u * ppm) * s["up"], (cx + y[leg] @ r * ppm) * s["up"]
        inside = (yy > top) & (yy < low)
        mid, tall = (np.percentile(xx[inside], 1) + np.percentile(xx[inside], 99)) / 2, low - top
        return [mid - tall * SIZE[0] / SIZE[1] / 2, top, mid + tall * SIZE[0] / SIZE[1] / 2, low]


LUMA = np.array([.2126, .7152, .0722])
logs = lambda im: np.log(np.maximum((im.astype(np.float64) / 255) ** 2.2, 2e-3))


def shade_like(photo: np.ndarray, n: np.ndarray, on: np.ndarray) -> np.ndarray:
    """How bright the skin of a photograph is, in log linear light, by the way it faces: nine slow waves on the sphere. Its tint is left out: that drifts from photograph to photograph."""
    a, g, d = waves(n[on]), np.ones(int(on.sum())), logs(photo[on]) @ LUMA
    for _ in range(8):
        c = np.linalg.solve((a * g[:, None]).T @ a + 1e-3 * len(g) * np.diag([0, 1, 1, 1, 2, 2, 2, 2, 2]), (a * g[:, None]).T @ d)
        g = 1 / (1 + ((d - a @ c) / .15) ** 2)
    return c


def skin_tone(person: str) -> np.ndarray | None:
    """The colour of the lower legs from the front, in the photograph the person starts from, drawn sharp: log linear light. One for both legs."""
    got = []
    for side in CAMERA:
        f = PICTURES / person / "master/second" / f"leg_{side}_half.png"
        if f.is_file():
            im = cv2.resize(np.asarray(Image.open(f).convert("RGB")), None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
            px = json.loads((f.parent / "index.json").read_text())["parts"][f"leg_{side}"]["px_per_mm"] / 8
            on = cv2.erode((pigment.skin(im, px) > .7).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            got.append(np.median(logs(im[on]), 0))
    return np.mean(got, 0) if got else None


def waves(n: np.ndarray) -> np.ndarray:
    x, y, z = n[:, 0], n[:, 1], n[:, 2]
    return np.stack([np.ones(len(n)), x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1], 1)


def begin(person: str, legs: Legs, side: str) -> dict:
    """The start picture of one leg: its own form, in the light and the skin colour that the photograph from this camera has on the other leg."""
    view = CAMERA[side]
    s, other = legs.stand(view), {"left": "right", "right": "left"}[side]
    box = legs.frame(s, side)
    w = round((box[2] - box[0]) / s["ppm"] * 1000 * FINE)
    tris = legs.fine.tris
    photo = np.asarray(Image.open(legs.ws / "views" / f"{view}.png").convert("RGB"))
    M = np.float32([[w / (box[2] - box[0]), 0, 0], [0, w / (box[2] - box[0]), 0]])
    M[:, 2] = -M[0, 0] * np.array(box[:2]) + (M[0, 0] - 1) / 2
    n = s["n"].astype(np.float32)

    def normals(tid: np.ndarray, t: np.ndarray) -> np.ndarray:
        m = np.zeros((*tid.shape, 3), np.float32)
        hit = tid >= 0
        m[hit] = n[t[tid[hit]]].mean(1)
        m = cv2.GaussianBlur(m, (0, 0), 1.2) / np.maximum(cv2.GaussianBlur(hit.astype(np.float32), (0, 0), 1.2), 1e-3)[..., None]
        return m / np.maximum(np.linalg.norm(m, axis=2, keepdims=True), 1e-6)

    tid, _, _ = legs.look(s, tris, box, w)
    near = legs.of(other)
    there = cv2.warpAffine(photo, M, (tid.shape[1], tid.shape[0]), flags=cv2.INTER_CUBIC, borderValue=(250, 250, 250))
    on = np.zeros(tid.shape, np.uint8)
    on[tid >= 0] = near[tris[tid[tid >= 0]]].all(1)
    on = cv2.erode(on, np.ones((7, 7), np.uint8)) > 0
    light = shade_like(there, normals(tid, tris), on)
    mine = tris[legs.of(side)[tris].all(1)]
    tid, _, _ = legs.look(s, mine, box, w)
    m = normals(tid, mine)
    y = (waves(m.reshape(-1, 3).astype(np.float64)) @ light).reshape(m.shape[:2])
    tone = skin_tone(person)
    own = np.median(logs(there[on]), 0) if tone is None else tone
    im = np.exp(y[..., None] - np.median(y[tid >= 0]) + own) ** (1 / 2.2) * 255
    cover = cv2.GaussianBlur((tid >= 0).astype(np.float32), (0, 0), 1.0)[..., None]
    im = (im * cover + 250 * (1 - cover)).round().clip(0, 255).astype(np.uint8)
    if tone is None and (c := sharpen.colour(person, view)):
        im = crops.recolour(im, *c, .5)
    f = PICTURES / person / "master/inner/start" / f"leg_{side}.png"
    f.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(im).save(f)
    print(f"{side} leg through {view}: {im.shape[1]} x {im.shape[0]}, light from {int(on.sum())} pixels of the {other} leg", flush=True)
    return {"file": str(f.relative_to(PICTURES)), "box": [round(v, 2) for v in box], "view": view}


def words(person: str, side: str) -> str:
    w = people.Words("inner")[person]
    return (f"<Picture 1> is a soft photograph, without fine detail, of <Subject 1>: the bare {side} leg of {w['who']}, standing upright, from just above the knee down to the ankle, seen exactly from its inner side, in front of a plain white background.\n"
            f"The target image is the very same photograph in perfect focus and at very high resolution: a single sharp unretouched colour photograph at the same instant from the same camera, framed exactly as <Picture 1>. The outline, the pose, every proportion, the light and the position and size of the leg in the frame are exactly those of <Picture 1>.\n"
            f"What the sharper lens reveals is the real surface. {w['skin'].format(more=w['more'])}. The soft hollow beside the kneecap, the long round of the calf muscle, the smooth inner edge of the shin, the fine grain of the skin.\n"
            "Taken by an experienced photographer on a medium-format camera with a 120 mm macro lens at f/16, everything in sharp focus from edge to edge, straight from the camera and not retouched. Natural colour.")


def draw(person: str, ws: str, tag: str, seeds: list[int], priority: int) -> None:
    legs, made = Legs(ws, tag), []
    for side in CAMERA:
        e = begin(person, legs, side)
        for n in seeds:
            made.append({"name": f"{person}_inner_leg_{side}" + (f"_s{n + 1}" if n else ""), "person": person, "folder": f"{person}/master/inner/drafts", "study": "inner", "answers": f"inner/leg_{side}", "priority": priority, "order": n, "seed": ask.seed(f"{person}_inner_{side}", n), "base": None, "face": False,
                         "prompt": words(person, side), "size": SIZE, "sources": [{"file": e["file"], "as_it_is": True}], "how": dict(SHOWN), "side": side, "view": e["view"], "box": e["box"], "made_on": f"{ws}/{tag}"})
    print(q.add(made), "added:", *[m["name"] for m in made])


def keep(person: str, chosen: dict[str, str]) -> None:
    """The chosen pictures with what `wrap_limbs.py` needs to lay them down. They come out on the sculpt's own outline within a millimetre, so nothing is bent; one
    that does not is refused. (Sliding them onto the start picture was tried and made them worse: on plain skin there is nothing to hold on to.)"""
    folder, jobs = PICTURES / person / "master/inner", q.read(q.JOBS, {})
    f = folder / "index.json"
    ix = json.loads(f.read_text()) if f.is_file() else {}
    ix["about"] = ("The inner side of the lower legs. `box`: left, top, right, bottom in pixels of the turnaround photograph from the camera `view`; that photograph itself shows the other leg there. "
                   "So lay it down with this leg alone (`alone`): the camera is right, but the other leg would stand in the way. No photograph shows this skin; it was drawn over the form of the sculpt named in `made_on`.")
    square = lambda im: cv2.copyMakeBorder(im, 0, 0, (d := im.shape[0] - im.shape[1]) // 2, d - d // 2, cv2.BORDER_REPLICATE)
    for side, name in chosen.items():
        j = jobs[name]
        draft = PICTURES / j["folder"] / f"{name}_half.png"
        made, start = (np.asarray(Image.open(p).convert("RGB")) for p in (draft, PICTURES / j["sources"][0]["file"]))
        tall, mm = j["box"][3] - j["box"][1], edges_to_a_mm(jobs, j)
        fit = sharpen.moved(cv2.resize(square(start), (640, 640), interpolation=cv2.INTER_AREA), square(made), 640 / tall * mm).get("outline_mm")
        print(side, name, "outline off by", fit, "mm (half of it, one in twenty)", flush=True)
        if fit is None or fit[1] > 2.5:
            print(f"   not kept: draw another one")
            continue
        for tail in ("", "_half"):
            copy(draft.with_name(f"{name}{tail}.png"), folder / f"leg_{side}{tail}.png")
        ix.setdefault("parts", {})[f"inner_{side}"] = {"file": f"{person}/master/inner/leg_{side}.png", "view": j["view"], "alone": side, "box": j["box"], "px_per_mm": round(Image.open(folder / f"leg_{side}.png").height / tall * mm, 2), "made_as": name, "seed": j["seed"],
                                                       "made_on": j["made_on"], "outline_mm": fit}
    f.write_text(json.dumps(ix, indent=1))


def edges_to_a_mm(jobs: dict, j: dict) -> float:
    """Pixels of the turnaround photograph to a millimetre, as the sharp close-ups from the same camera know it."""
    return float(np.median([k["px_per_mm"] for k in jobs.values() if k.get("study") == "sharp" and k["person"] == j["person"] and k.get("view") == j["view"]]))


def main() -> None:
    a = sys.argv[1:]
    opt = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}
    person, what = a[:2]
    if what == "draw":
        draw(person, opt.get("--ws", people.workspace(person)), opt["--tag"], [int(s) for s in opt.get("--seeds", "0,1").split(",")], int(opt.get("--priority", 1)))
    elif what == "keep":
        keep(person, dict(v.split("=", 1) for v in a[2:]))


if __name__ == "__main__":
    main()
