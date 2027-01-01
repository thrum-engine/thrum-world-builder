"""Play a film of somebody on their own character, and look at both side by side.

    python -m thrum_pipeline.sculpt.joint.replay look ciara-v8 workspace/joint/ciara2/v8 film.mp4 --read film.npz --frames 12,40,61 --out sheet.jpg

A film is read once (face_reader.py, or the speech study's film.py): for every picture the 383 numbers of the face, how the head lies, and where the found points
are. Here these numbers go into the finished page (web/lab/beside.html on port 5173), seen through that very picture's camera, in the light of the person's
neutral photograph. So whatever still looks different is the fault of the face, and not of the words, the timing or the light.

A film counts from its own rest: the first pictures of it, where the mouth is closed and nothing is said yet.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ...contract import ROOT
from . import face_reader
from .rest_pose import Page

SIDE = 1024


def film(file: Path) -> dict:
    """A reading of a film, whichever of the two programs wrote it: psi, turn, place, gaze, focal, size, points, unsure, index, beta, fps."""
    z = dict(np.load(file, allow_pickle=False))
    if "psi" in z:
        return z
    k = float(np.exp(z["lens"]))  # the speech study fits at the finder's own size
    head = face_reader.Head(z["index"])
    scale = min(1.0, 448 / np.ptp(z["at"][:, head.rigid & (head.eye < 0)], axis=1).max())
    a = z["numbers"]
    return dict(psi=a[:, :383], turn=z["turn"], place=a[:, 386:389], gaze=a[:, 389:393].reshape(-1, 2, 2), focal=k / scale, size=z["size"], points=z["at"], unsure=z["unsure"], index=z["index"], beta=z["beta"], fps=float(z["fps"]))


def rest_of(f: dict) -> np.ndarray:
    """The pictures at the beginning in which nothing happens yet, as numbers: the middle of those that lie close to each other."""
    first = f["psi"][1 : max(4, round(0.4 * float(f["fps"])))]
    far = np.linalg.norm(first - np.median(first, 0), axis=1)
    return np.median(first[far <= np.median(far) * 1.5 + 1e-9], 0)


def frame_of(ws: Path, f: dict, rest: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """From the head that the reading found to the resting body of the character: size, turn, place."""
    from .folds import similar
    from .model import Skin

    skin = Skin()
    d = np.load(face_reader.HEAD, allow_pickle=True)
    mean, shape, face, W = (d[k].astype(np.float64) for k in ("template_vertex_positions", "vertex_identity_basis", "expression_basis", "skinning_weights"))
    head, body = skin.adapter.compute_head_correspondence()
    to = np.full(skin.adapter.num_vertices, -1)
    to[skin.index] = np.arange(len(skin.index))
    ok = (to[body] >= 0) & ((W[1] + W[2] + W[3])[head] > 0.97)
    x = np.load(ws / "detail_rest.npy")[: len(skin.index)][to[body[ok]]].astype(np.float64)
    h = (mean + np.tensordot(f["beta"], shape, 1) + np.tensordot(rest, face, 1))[head[ok]]
    front = (x[:, 2] > np.quantile(x[:, 2], 0.45)).astype(float)
    w = front + 1e-9
    for _ in range(12):
        k, Q, t = similar(h, x, w)
        w = front / (1 + (np.linalg.norm(k * h @ Q.T + t - x, axis=1) / 0.0025) ** 2) ** 2 + 1e-9
    return k, Q, t


def cameras(f: dict, frame: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Turn and place of every picture's camera, seen from the character's resting body."""
    k, Q, t = frame
    R = f["turn"] @ Q.T
    return R, k * f["place"] - R @ t


class Player(Page):
    """The finished person on the page, moved by the numbers of a film."""

    def __init__(self, who: str, lamp: str) -> None:
        super().__init__(who, lamp)
        self.lamp = lamp
        self.bald()

    def bald(self) -> None:
        """Her films show no hair, and hair hides cheeks and ears."""
        self.page.evaluate("()=>beside.features.list.get('hair')?.part?.long?.show?.(false)")

    @staticmethod
    def lens(turn: np.ndarray, place: np.ndarray, focal: float, size: float, window=(0.0, 0.0, 1.0, 1.0)) -> dict:
        return {"position": (-turn.T @ place).tolist(), "right": turn[0].tolist(), "up": (-turn[1]).tolist(), "back": (-turn[2]).tolist(), "fov_y_deg": float(np.degrees(2 * np.arctan(size / 2 / focal))), "aspect": 1.0,
                "window": [float(v) for v in window], "lens_mm": 0, "metres_away": float(place[2]), "face_mm": [0, 0]}

    def open(self, camera: dict) -> None:
        self.page.evaluate("async([lamp,camera])=>{beside.book.film={...beside.book[lamp],camera,pupils:null,bald:true};await beside.show('film');beside.hold(true)}", [self.lamp, camera])
        self.bald()

    def act(self, psi: np.ndarray, camera: dict, seconds: float, rate: float = 24, side: int = SIDE, quality: float = 0.93, aside: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
        """One picture: these 383 numbers beyond her rest, seen by this camera, after so much time. aside: how far she looks past the lens, in degrees to her left and up."""
        url = self.page.evaluate(
            """([all,camera,seconds,rate,side,q,aside])=>{
              const {expressions:x,eyes}=beside.stage.others,deg=180/Math.PI
              x.raw('film').set(x.pick(all))
              Object.assign(beside.book.film.camera,camera)
              if(eyes?.gaze){ // into the lens, but for what the film shows her looking aside; not where she would look by herself
                const at=[0,1,2].map(k=>camera.position[k]-eyes.forms.reduce((s,e)=>s+e.centre[k]/eyes.forms.length,0)),far=Math.hypot(...at)
                Object.assign(eyes.gaze,{on:true,yaw:Math.atan2(at[0],at[2])*deg+aside[0],pitch:Math.asin(at[1]/far)*deg+aside[1]})
                x.face.looked=eyes.gaze.pitch/deg // the numbers of the film have the lids where they followed the eyes already
              }
              beside.settle(seconds,rate)
              return beside.pair(side).ours.toDataURL('image/jpeg',q)
            }""",
            [psi.tolist(), camera, seconds, rate, side, quality, [float(v) for v in aside]],
        )
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGB"))


    def shine(self, lamp: dict | None) -> None:
        """The light of a film, if it has been worked out (skin_light_page.py)."""
        if lamp:
            self.page.evaluate("async lamp=>{const L=beside.stage.light;beside.book.film.lamp=lamp;L.borrow(lamp);await L.ready;L.place()}", lamp)


def lights_of(who: str, clip: Path) -> list[tuple[int, dict]]:
    """The light in pictures of a film, seen from her head, which turns under lamps that stay. A film nobody has worked out has that of another one: they are all of the same room."""
    book = ROOT / "web" / "public" / "actors" / who / "filmed.json"
    films: dict[str, list] = {}
    for q in json.loads(book.read_text()).values() if book.exists() else []:
        films.setdefault(Path(q["clip"]).stem, []).append((int(q["frame"]), q["lamp"]))
    return films.get(clip.stem) or [min(q, key=lambda v: v[0]) for q in list(films.values())[:1]]


def lamp_of(who: str) -> str:
    book = json.loads((ROOT / "web" / "public" / "actors" / who / "targets.json").read_text())
    return next((k for k in book if k.endswith("_neutral")), next(iter(book)))


PARTS = {"face": (0.0, 1.0), "mouth": (0.62, 0.52), "eyes": (-0.3, 0.55)}  # how far below the middle of the face, and how large, in shares of its half height


def box_of(f: dict, i: int, part: str = "face") -> tuple[float, float, float]:
    """A square in one picture round the face or a part of it: left, top, side."""
    head = f.setdefault("head", face_reader.Head(f["index"]))
    p = f["points"][i][head.rigid]
    lo, hi = p.min(0), p.max(0)
    half, (down, big) = (hi[1] - lo[1]) / 2, PARTS[part]
    c, h = (lo + hi) / 2 + [0, down * half], 1.06 * big * half
    return c[0] - h, c[1] - h, 2 * h


def look(who: str, ws: Path, clip: Path, read: Path, frames: list[int], out: Path, *, high: int = 560, columns: int = 2, part: str = "face", tweak: str = "", log=print) -> None:
    f = film(read)
    rest = rest_of(f)
    R, T = cameras(f, frame_of(ws, f, rest))
    pictures, _ = face_reader.frames([clip])
    size, t0 = float(f["size"][0]), time.monotonic()
    page = Player(who, lamp_of(who))
    rows = []
    try:
        lens = lambda i: page.lens(R[i], T[i], float(f["focal"]), size)
        page.open(lens(0))
        if tweak:
            page.page.evaluate(f"()=>{{const face=beside.stage.others.expressions.face;{tweak}}}")
        lights = lights_of(who, clip)
        page.act(np.zeros(383), lens(0), 1.5)
        for i in frames:
            page.shine(min(lights, key=lambda v: abs(v[0] - i))[1] if lights else None)
            ours = page.act(f["psi"][i] - rest, lens(i), 0.5, side=2 * SIDE if part != "face" else SIDE, aside=f["aside"][i] if "aside" in f else (0, 0))
            x, y, s = box_of(f, i, part)
            cut = lambda a: Image.fromarray(a).crop([round(v * a.shape[0] / size) for v in (x, y, x + s, y + s)]).resize((high, high), Image.LANCZOS)
            rows.append(np.concatenate([np.asarray(cut(pictures[i])), np.asarray(cut(ours))], 1))
        for error in dict.fromkeys(page.said):
            log(f"[replay] page: {error}")
        if page.off:
            log(f"[replay] not on: {'; '.join(page.off)}")
    finally:
        page.close()
    while len(rows) % columns:
        rows.append(np.full_like(rows[0], 40))
    out.parent.mkdir(parents=True, exist_ok=True)
    gap = np.full((high, 8, 3), 40, np.uint8)
    lines = [np.concatenate([q for r in rows[k : k + columns] for q in (r, gap)][:-1], 1) for k in range(0, len(rows), columns)]
    Image.fromarray(np.concatenate(lines, 0)).save(out, quality=90)
    log(f"[replay] {out}: {len(frames)} pictures in {time.monotonic() - t0:.0f}s")


def eyes_of(rgb: np.ndarray, middles: np.ndarray, turn: np.ndarray, place: np.ndarray, focal: float, centre=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Both eyes close up, level with the head: the pictures, the pupils, and the edges of the lids (film_reader.py), in mm from the middles of the eyeballs.
    focal: of this picture, in its pixels. centre: where in it the lens looks straight ahead, if that is not its middle."""
    from .film_reader import level, lid_edges

    close, c = [], np.array([rgb.shape[1], rgb.shape[0]]) / 2 if centre is None else np.asarray(centre)
    for m in middles:
        a, b = (q @ turn.T + place for q in (m, m + [0.01, 0, 0]))
        u, v = (focal * q[:2] / q[2] + c for q in (a, b))
        close.append(level(rgb, u, v - u, focal / a[2] / 1e3))
    pupils, edges = zip(*map(lid_edges, close))
    return np.stack(close), np.stack(pupils), np.stack(edges)


def measure(who: str, ws: Path, films: list[tuple[Path, Path]], out: Path, *, step: int = 6, tweak: str = "", high: int = 900, log=print) -> dict[str, dict]:
    """The same finder on a film and on our replay of it, for every step-th picture. Writes <out>/<film>.npz (frames, film, ours: points in mm, ours laid over the
    film by what never moves) and says how far lids, brows, lips and corners go in both. tweak: something to try, as code that gets `face` (web/lab/face.js)."""
    from .rest_pose import Finder, lids_and_brows, onto

    find, told = Finder(), {}
    find.few = True
    page = Player(who, lamp_of(who))
    out.mkdir(parents=True, exist_ok=True)
    try:
        for clip, read in films:
            f, t0 = film(read), time.monotonic()
            rest = rest_of(f)
            R, T = cameras(f, frame_of(ws, f, rest))
            pictures, _ = face_reader.frames([clip])
            size = float(f["size"][0])
            lens = lambda i: page.lens(R[i], T[i], float(f["focal"]), size)
            page.open(lens(0))
            if tweak:
                page.page.evaluate(f"()=>{{const face=beside.stage.others.expressions.face;{tweak}}}")
            page.act(np.zeros(383), lens(0), 1.0)
            at = list(range(1, len(f["psi"]), step))
            aside = f["aside"] if "aside" in f else np.zeros((len(f["psi"]), 2))
            a_, b_, eyes, middles = [], [], [], page.middles()
            for i in at:
                ours = page.act(f["psi"][i] - rest, lens(i), 0.34, rate=12, side=2 * SIDE, aside=aside[i])
                x, y, s = box_of(f, i)
                cut = lambda a: np.asarray(Image.fromarray(a).crop([round(v * a.shape[0] / size) for v in (x, y, x + s, y + s)]).resize((high, high), Image.LANCZOS))
                mm = 1e3 * T[i][2] / float(f["focal"]) * s / high
                both = [find(cut(q)) for q in (pictures[i], ours)]
                a, b = (q * mm for q in both)
                a_.append(a), b_.append(onto(a, b))
                eyes.append([eyes_of(q, middles, R[i], T[i], float(f["focal"]) * q.shape[0] / size) for q in (pictures[i], ours)])
            name = clip.stem.removeprefix("ciara_").removeprefix("clip_")
            F, O = np.array(a_), np.array(b_)
            close, pupils, lids = (np.array([[e[k] for e in two] for two in eyes]) for k in range(3))  # picture, film or ours, her right or left
            np.savez_compressed(out / f"{name}.npz", frames=np.array(at), film=F, ours=O, eyes=close, pupils=pupils, lids=lids)
            told[name] = table(name, F, O, lids_and_brows, log)
            log(f"by their colour, in mm: {'':1s} film: rest, always | ours less film: rest, always | worst tenth | goes: film, ours | alike")
            for s, side in enumerate(("right", "left")):
                for k, v in {"pupil": pupils[..., 1], "upper lid": np.nanmean(lids[..., 0], -1), "lower lid": np.nanmean(lids[..., 1], -1)}.items():
                    if k != "pupil":  # only places that are seen in both
                        q = lids[:, :, s, :, 0 if k == "upper lid" else 1]
                        q = np.where(np.isfinite(q).all(1, keepdims=True), q, np.nan)
                        x, y = np.nanmean(q, -1).T
                    else:
                        x, y = v[:, :, s].T
                    ok = np.isfinite(x) & np.isfinite(y)
                    d, first = (y - x)[ok], slice(0, max(1, round(8 / step)))
                    log(f"{k + ' ' + side:16s} {np.median(x[ok][first]):+5.2f} {np.median(x[ok]):+5.2f} | {np.median(d[first]):+5.2f} {np.median(d):+5.2f} | {np.percentile(np.abs(d - np.median(d)), 90):4.2f} | {x[ok].std():4.2f} {y[ok].std():4.2f} | {np.corrcoef(x[ok], y[ok])[0, 1]:5.2f}")
            log(f"[replay] {name}: {len(at)} pictures in {time.monotonic() - t0:.0f}s")
        for error in dict.fromkeys(page.said):
            log(f"[replay] page: {error}")
    finally:
        page.close()
    return told


def table(name: str, F: np.ndarray, O: np.ndarray, parts, log=print) -> dict:
    """How far each distance goes in the film and in ours, in mm: spread, likeness of the course, gain, and how far ours lies off, at rest and always."""
    up_of = lambda p: (p[168] - p[2]) / np.linalg.norm(p[168] - p[2])

    def more(p):
        up = up_of(p)
        side = np.array([-up[1], up[0]]) * np.sign(-up[1])
        at = lambda k: ((p[k] - p[2]) @ side, (p[k] - p[2]) @ up)
        gap = lambda a, b: float(np.linalg.norm(p[a] - p[b]))
        return {"mouth, wide": gap(61, 291), "mouth, open": gap(13, 14), "upper lip": at(0)[1], "lower lip": at(17)[1], "corners, up": (at(61)[1] + at(291)[1]) / 2, "chin": at(152)[1], "nose wings": gap(98, 327)}

    row = lambda p: {**{k: v for k, (v, _) in parts(p).items()}, **more(p)}
    a, b = ([row(p) for p in q] for q in (F, O))
    log(f"{name}: {len(F)} pictures\n{'':22s} film  ours | alike  gain | off: always  worst tenth")
    out = {}
    for k in a[0]:
        x, y = (np.array([r[k] for r in q]) for q in (a, b))
        d, dx, dy = y - x, x - np.median(x), y - np.median(y)
        out[k] = d
        log(f"{k:22s} {x.std():4.2f}  {y.std():4.2f} | {np.corrcoef(x, y)[0, 1]:5.2f} {dx @ dy / (dx @ dx + 1e-9):5.2f} | {np.median(d):+6.2f}  {np.percentile(np.abs(d - np.median(d)), 90):5.2f}")
    far = np.linalg.norm(F[:, :468] - O[:, :468], axis=2)
    log(f"{'all points':22s} half within {np.median(far):.2f} mm, nine in ten within {np.percentile(far, 90):.2f}; {100 * (far < 1).mean():.0f}% within 1 mm")
    return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("look", "measure"))
    a.add_argument("id", help="the published person")
    a.add_argument("ws", type=Path, help="their build, with detail_rest.npy in it")
    a.add_argument("clip", type=Path, nargs="+")
    a.add_argument("--read", type=Path, help="the reading of the film; by itself the clean one of film_reader.py")
    a.add_argument("--frames", default="", help="which pictures of the film, by number")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--high", type=int, default=560)
    a.add_argument("--columns", type=int, default=2)
    a.add_argument("--part", choices=tuple(PARTS), default="face")
    a.add_argument("--step", type=int, default=6, help="measure: every how many pictures")
    a.add_argument("--tweak", default="", help="something to try, as code that gets the page's face")
    o = a.parse_args()
    clean = lambda c: next(p for p in (ROOT / "workspace" / "filmed" / f"{c.stem}{k}.npz" for k in ("_clean", "")) if p.is_file())
    if o.what == "measure":
        measure(o.id, o.ws, [(c, clean(c)) for c in o.clip], o.out, step=o.step, tweak=o.tweak)
        return
    o.clip = o.clip[0]
    look(o.id, o.ws, o.clip, o.read or clean(o.clip), [int(v) for v in o.frames.split(",")], o.out, high=o.high, columns=o.columns, part=o.part, tweak=o.tweak)


if __name__ == "__main__":
    main()
