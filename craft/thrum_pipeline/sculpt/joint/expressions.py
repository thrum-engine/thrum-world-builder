"""What a character's face needs to move in the viewer: one set of movements shared by everybody, and a small file per character.

    python -m thrum_pipeline.sculpt.joint.expressions space
    python -m thrum_pipeline.sculpt.joint.expressions build workspace/joint/ciara2 --tag v6 --name ciara --pictures workspace/studies/pictures/ciara

The shared file holds how each of Google's face numbers moves the skin, cut down to the numbers that matter, and the named expressions.
The character's file holds what depends on this face: where its lids run, how they close on its own eyeballs, how its lower teeth turn, and
its own expressions as far as there are pictures of them (<anything>_neutral.png, _smile_teeth.png and so on, see expression_library.PICTURED).
Both are read by web/lab/face.js. Nothing in either is set by hand for one character.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.interpolate import CubicSpline

from ...contract import ROOT
from . import form
from ..sparse_multires import catmull_clark_operator
from . import eyes as eye_parts
from . import face_reader
from .actor import split_corners
from .detail import Fine
from .expression_library import ALSO, CHANNELS, JAW_MM, PICTURED, READS, Fitted, Places, library, natural_drop, own, picture_of
from .fit import State
from .model import Skin
from .texture import fine_uv

HOME = ROOT / "web" / "public" / "lab" / "expressions"
# Google's numbers are sorted by how much they move, so the first of each region carry nearly everything: the worst point of a face
# is off by 0.2 mm around the eyes and 0.5 mm around the mouth. Region: first number, how many are kept, how many there are.
REGIONS = {"left": (0, 24, 100), "right": (100, 24, 100), "low": (200, 64, 150)}
KEEP = np.concatenate([np.arange(a, a + k) for a, k, _ in REGIONS.values()])
KNOTS = 9  # places along each lid; the two corners are shared by both lids, so an eye has 16


class Pack:
    """Arrays in one binary file, described in a JSON file beside it."""

    def __init__(self) -> None:
        self.parts, self.index, self.size = [], {}, 0

    def add(self, name: str, a: np.ndarray) -> None:
        a = np.ascontiguousarray(a)
        self.index[name] = {"type": a.dtype.name, "shape": list(a.shape), "at": self.size}
        raw = a.tobytes()
        raw += b"\0" * (-len(raw) % 8)
        self.parts.append(raw)
        self.size += len(raw)

    def write(self, base: Path, about: dict) -> None:
        base.parent.mkdir(parents=True, exist_ok=True)
        base.with_suffix(".bin").write_bytes(b"".join(self.parts))
        base.with_suffix(".json").write_text(json.dumps({**about, "arrays": self.index}, separators=(",", ":")))


def body_vertices(skin: Skin, fine: Fine):
    """The animated body's own vertex list, exactly as the character build makes it: which refined point each vertex is, and the refined quads."""
    op, quads1 = catmull_clark_operator(len(skin.index), skin.quads)
    src, _, _ = split_corners(quads1, fine_uv(skin, fine, 1))
    return fine.P[: op.shape[0]], quads1, src


def cross_neighbours(quads: np.ndarray, count: int) -> np.ndarray:
    """Four neighbours a, b, c, d of each point such that (a - c) x (b - d) is the surface's normal there."""
    after: list[dict] = [{} for _ in range(count)]
    for q in quads:
        for k in range(4):
            after[q[k]][int(q[(k + 1) % 4])] = int(q[(k + 3) % 4])
    out = np.zeros((count, 4), np.int64)
    for v, step in enumerate(after):
        start = next((k for k in step if k not in step.values()), next(iter(step), v))
        ring, at = [], start
        while at is not None and at not in ring:
            ring.append(at)
            at = step.get(at)
        n = len(ring)
        out[v] = ring if n == 4 else [ring[1], ring[2], ring[0], ring[0]] if n == 3 else [ring[round(i * n / 4) % n] for i in range(4)] if n > 4 else [v] * 4
    return out


def cut_down(basis: np.ndarray) -> np.ndarray:
    """All of Google's numbers to the ones kept here. Those that are left out hand what they can to those that stay."""
    pick, row = np.zeros((len(KEEP), basis.shape[0])), 0
    for a, k, n in REGIONS.values():
        A, B = basis[a : a + k].reshape(k, -1), basis[a : a + n].reshape(n, -1)
        pick[row : row + k, a : a + n] = np.linalg.solve(A @ A.T, A @ B.T)
        row += k
    return pick


def halves(basis: np.ndarray, x: np.ndarray, shapes: np.ndarray) -> np.ndarray:
    """The left half of each shape's lower face, channel by channel, so that one side may move more than the other. basis: the kept numbers of the lower
    face (n, V, 3), x: sideways place of those points in metres, shapes: (S, channels, numbers)."""
    t = np.clip(x / 0.012 * 0.5 + 0.5, 0, 1)
    side = t * t * (3 - 2 * t)
    B = basis.reshape(len(basis), -1)
    G = B @ B.T
    H = (basis * side[:, None]).reshape(len(basis), -1) @ B.T  # what the half asks for, in the same numbers
    return (np.linalg.solve(G + 1e-4 * np.trace(G) / len(G) * np.eye(len(G)), H) @ shapes[:, 2:, -len(basis) :].reshape(-1, len(basis)).T).T.reshape(len(shapes), -1, len(basis)).astype(np.float32)


def read_pictures(folder: Path, log=print) -> dict:
    """What this person's pictures say about their face, whichever body they have. Read again only when a picture is new."""
    more = [k + tail for k in PICTURED for tail in ("_34", "_34r", "_right45", *(f"{view}_s{i}" for view in ("", "_34", "_34r") for i in range(1, 6)))]
    found = [next(iter(sorted(folder.glob(f"*_{k}_half.png")) or sorted(folder.glob(f"*_{k}.png"))), None) for k in (*ALSO, *PICTURED, *more)]
    found, out = [f for f in found if f], READS / f"{folder.name}.npz"
    if not found:
        raise ValueError(f"No expression pictures in {folder}")
    if out.exists():
        old = dict(np.load(out))
        if "miss_mm" in old and [str(n) for n in old["names"]] == [f.stem for f in found] and out.stat().st_mtime > max(f.stat().st_mtime for f in found):
            return old
    out.parent.mkdir(parents=True, exist_ok=True)
    got = face_reader.read(found, log)
    np.savez_compressed(out, **got)
    return got


def small_pictures(folder: Path, name: str, read: dict, shown: list[str]) -> None:
    """The heads the expressions were read from, small, so a page can show them beside the character."""
    out = HOME / name / "pictures"
    out.mkdir(parents=True, exist_ok=True)
    want = {"Calm": "neutral"} | {e: k for k, e in PICTURED.items() if e in shown}
    for expression, key in want.items():
        if (i := picture_of(read["names"], key)) is None:
            continue
        picture = cv2.imread(str(folder / f"{read['names'][i]}.png"))
        points = read["points"][i] * max(picture.shape) / max(read["size"])
        (x0, y0), (x1, y1) = points.min(0), points.max(0)
        half, cx, cy = 0.42 * max(y1 - y0, x1 - x0), (x0 + x1) / 2, 0.56 * y0 + 0.44 * y1
        a, b = max(0, int(cy - half)), max(0, int(cx - half))
        cv2.imwrite(str(out / f"{expression}.jpg"), cv2.resize(picture[a : int(cy + half), b : int(cx + half)], (640, 640), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])


def space(log=print) -> dict:
    """Write the movements and named expressions every character shares."""
    t = time.monotonic()
    skin = Skin()
    fine = Fine(skin)
    up, quads1, src = body_vertices(skin, fine)
    basis = skin.adapter.expression_basis[:, skin.index]
    pick = cut_down(basis)
    pack, scales = Pack(), []
    where = np.full((len(src), 3), -1, np.int32)
    touched = np.zeros(up.shape[0], bool)
    row = 0
    for r, (name, (a, k, _)) in enumerate(REGIONS.items()):
        E = np.stack([up @ basis[a + i] for i in range(k)])
        on = np.flatnonzero(np.sqrt((E**2).sum((0, 2))) > 4e-6)
        slot = np.full(up.shape[0], -1, np.int64)
        slot[on] = np.arange(len(on))
        where[:, r] = slot[src]
        touched[on] = True
        scale = np.abs(E[:, on]).max((1, 2)) / 32767
        pack.add(name, np.rint(E[:, on] / scale[:, None, None]).astype(np.int16))
        scales += scale.tolist()
        row += k
    first = np.full(up.shape[0], -1, np.int64)
    first[src[::-1]] = np.arange(len(src))[::-1]
    face = np.flatnonzero(touched[src])
    pack.add("face", face.astype(np.uint32))
    pack.add("where", where[face])
    ring = first[cross_neighbours(quads1, up.shape[0])[src[face]]]
    pack.add("ring", ring.astype(np.uint32))
    pack.add("pick", pick.astype(np.float32))
    places, _, named = library(skin)
    table = np.stack([[pick @ e[c] for c in CHANNELS] for e in named.values()]).astype(np.float32)
    pack.add("shapes", table)
    lower = KEEP[-REGIONS["low"][1] :]
    pack.add("halves", halves(basis[lower], places.mean[skin.index][:, 0], table))
    # What an expression does, in mm, at the places people read a face by.
    measures = {
        "brow raise": [("browMid", "y", 1)], "brow draw": [("browIn", "x", -1), ("browIn", "y", -1)], "lid gap": [("lidUp", "y", 1), ("lidLow", "y", -1)], "cheek raise": [("cheek", "y", 1)],
        "corner raise": [("mouth", "y", 1)], "corner out": [("mouth", "x", 1)], "nose raise": [("alar", "y", 1)],
    }
    rows, names = [], []
    for m, terms in measures.items():
        for S, k in (("Left", 1), ("Right", -1)):
            rows.append(sum(w * (k if a == "x" else 1) * places.rows([(p + S, a)])[0] for p, a, w in terms))
            names.append(f"{m} {S.lower()}")
    middle = lambda a, b: sum(places.rows([(f"{a}{i}", "y")])[0] for i in b) / len(b)
    for m, v in {"lip gap": middle("rimUp", (2, 3, 4)) - middle("rimLow", (2, 3, 4)), "lips forward": (places.rows([("lipTop", "z")])[0] + places.rows([("lipBottom", "z")])[0]) / 2, "jaw drop": -places.rows([("tooth", "y")])[0]}.items():
        rows.append(v)
        names.append(m)
    pack.add("measures", (np.array(rows)[:, KEEP]).astype(np.float32))
    about = {"vertices": len(src), "numbers": KEEP.tolist(), "regions": {k: [int(v[1])] for k, v in REGIONS.items()}, "scale": scales, "shapes": list(named), "channels": list(CHANNELS), "measures": names, "jaw_mm": JAW_MM,
             "opening_mm": round(float(np.linalg.norm(places.mean[places.at["lidUpLeft"]] - places.mean[places.at["lidLowLeft"]])) * 1e3, 3),
             "places": {k: int(first[np.flatnonzero(skin.index == v)[0]]) for k, v in places.at.items() if v in skin.index}}
    pack.write(HOME / "space", about)
    log(f"[expressions] shared file {pack.size / 1e6:.1f} MB, {len(face)} moving vertices, {len(named)} shapes, {time.monotonic() - t:.0f}s")
    return about


def _cardinal(t: np.ndarray) -> np.ndarray:
    """Weights that carry a movement known at the knots smoothly to any place `t` along a lid."""
    return CubicSpline(np.linspace(0, 1, KNOTS), np.eye(KNOTS), bc_type="natural")(np.clip(t, 0, 1))


def handles(upper_t: np.ndarray, lower_t: np.ndarray, upper_share: np.ndarray | float = 1.0) -> np.ndarray:
    """The 16 places of an eye: inner corner, seven on the upper lid, outer corner, seven on the lower."""
    u, w = _cardinal(upper_t) * np.asarray(upper_share)[..., None], _cardinal(lower_t) * (1 - np.asarray(upper_share))[..., None]
    return np.concatenate([u[..., :1] + w[..., :1], u[..., 1:-1], u[..., -1:] + w[..., -1:], w[..., 1:-1]], -1)


def build(ws: Path, tag: str, name: str, pictures: Path | None = None, log=print) -> dict:
    """Write one character's file."""
    t0 = time.monotonic()
    skin, st = Skin(), State.load(ws / tag / "surface.npz")
    fine = Fine(skin)
    up, _, src = body_vertices(skin, fine)
    x, n0 = np.load(form.shown(ws / tag)), len(skin.index)
    full = np.zeros(len(skin.adapter.identity_names))
    full[skin.identity] = st.beta.numpy()
    pieces = skin.adapter.split_parts(full)
    basis = skin.adapter.expression_basis
    seated, spreads = eye_parts.seat_pair(skin, x[:n0], pieces), {}
    for e in seated:
        spreads[e.side] = eye_parts.Spread(skin, x[:n0], np.r_[e.upper, e.lower])
        x = x + fine.P @ eye_parts.rest_on(e, x[:n0], spreads[e.side])
    x0 = x[:n0]
    pack, eyes, lids, weights = Pack(), {}, np.full(len(src), -1, np.int64), []
    knots = np.linspace(0, 1, KNOTS)
    for r, e in enumerate(seated):
        first, count, _ = REGIONS[e.side]
        E = basis[first : first + count][:, skin.index]
        along = [eye_parts.along(x0[k]) for k in (e.upper, e.lower)]
        order = lambda a, b: np.concatenate([a[:1], a[1:-1], a[-1:], b[1:-1]])
        rest = order(eye_parts.at(x0[e.upper], knots), eye_parts.at(x0[e.lower], knots))
        on = lambda v, t: np.stack([np.interp(knots, t, v[:, c]) for c in range(3)], 1)
        motion = np.stack([order(on(d[e.upper], along[0]), on(d[e.lower], along[1])) for d in E])
        # How far each skin point goes along when one of the 16 places moves.
        W0 = np.zeros((n0, 16))
        edge = {}
        for k, share in ((e.lower, 0.0), (e.upper, 1.0)):
            edge |= dict(zip(k.tolist(), handles(eye_parts.along(x0[k]), eye_parts.along(x0[k]), np.full(len(k), share))))
        for c in range(0, 16, 3):
            move = np.zeros((n0, 3))
            for v, w in edge.items():
                move[v, : min(3, 16 - c)] = w[c : c + 3]
            W0[:, c : c + 3] = spreads[e.side](move)[:, : min(3, 16 - c)]
        shown = np.zeros(n0)
        f = np.r_[spreads[e.side].shown, spreads[e.side].held]
        shown[f[(x0[f, 2] > e.centre[2] + 0.2 * e.radius) & (np.linalg.norm(x0[f] - e.centre, axis=1) > e.radius)]] = 1
        W1, F1 = up @ W0, up @ shown
        near = np.flatnonzero((np.abs(W1).max(1) > 2e-3) | (F1 > 0.01))
        slot = np.full(up.shape[0], -1, np.int64)
        slot[near] = np.arange(len(near)) + sum(map(len, weights))
        mine = slot[src] >= 0
        lids[mine] = slot[src][mine] * 2 + r
        weights.append(W1[near])
        # How far the eye's front stands out above the ball, every 5 degrees from its middle. Lids ride over it wherever the eye looks.
        q = e.dome - e.centre
        far = np.linalg.norm(q, axis=1)
        off = np.degrees(np.arccos(q[:, 2] / far))
        order_ = np.argsort(off)
        rise = np.interp(np.arange(0, 95, 5), off[order_], far[order_] - e.radius)
        opening = np.linalg.norm(rest[4] - rest[12])
        eyes[e.side] = {"centre": e.centre.tolist(), "radius": e.radius, "rise_mm": np.round(rise * 1e3, 3).tolist(), "opening_mm": round(float(opening) * 1e3, 2)}
        pack.add(f"rest_{e.side}", rest.astype(np.float32))
        pack.add(f"motion_{e.side}", motion.astype(np.float32))
        # Water line and pink corner hang on the same 16 places.
        T = np.linspace(0.04, 0.985, 72)
        tears = np.concatenate([np.repeat(handles(T, T, np.full(72, s)), 5, 0) for s in (0.0, 1.0)])
        u = np.clip(np.linspace(-0.15, 1.15, 20), 0, 1) * 0.26
        pack.add(f"tears_{e.side}", tears.astype(np.float32))
        pack.add(f"caruncle_{e.side}", np.repeat(handles(u, u, np.full(20, 0.5)), 16, 0).astype(np.float32))
    body = np.flatnonzero(lids >= 0)
    pack.add("lid_vertex", body.astype(np.uint32))
    pack.add("lid_slot", lids[body].astype(np.int32))
    W = np.concatenate(weights)
    pack.add("lid_weight", np.rint(np.clip(W, -1.99, 1.99) * 16384).astype(np.int16))
    # The lower teeth's motion under each mouth number, as the affine movement nearest to it about the jaw's hinge.
    lower = np.flatnonzero(skin.adapter.vertex_groups["lower_teeth_and_gums"] > 0.5)
    v = skin.adapter.evaluate_neutral(full)[0]
    g = skin.groups
    lips = ((g["upper_lip"] > 0.5) | (g["lower_lip"] > 0.5)) & ~skin.cavity
    shift = np.median((x0 - fine.P[:n0] @ v[skin.index])[lips], axis=0)
    hinge = skin.adapter.build_89_joint_rig(full).jaw_pivot.astype(np.float64)
    a, k, _ = REGIONS["low"]
    M = np.c_[v[lower] + shift - hinge, np.ones(len(lower))]
    pack.add("teeth", np.stack([np.linalg.lstsq(M, basis[a + i, lower], rcond=None)[0] for i in range(k)]).astype(np.float32))
    mine = {}
    if pictures:
        places = Places.find(skin)
        read = read_pictures(pictures, log)
        mine = own(places, Fitted(skin, places), natural_drop(places), read, log)
        small_pictures(pictures, name, read, list(mine))
        pick = cut_down(basis[:, skin.index])
        table = np.stack([[pick @ e[c] for c in CHANNELS] for e in mine.values()]).astype(np.float32)
        pack.add("shapes", table)
        pack.add("halves", halves(basis[KEEP[-REGIONS["low"][1] :]][:, skin.index], x0[:, 0], table))
    about = {"character": name, "source": f"{ws.name}/{tag}", "vertices": len(src), "eyes": eyes, "hinge": hinge.tolist(), "own": list(mine), "own_from": str(pictures) if mine else ""}
    pack.write(HOME / name / "face", about)
    from . import lips_in

    about = lips_in.build(ws, tag, name, log)  # lips that can be pressed until their red is gone
    if mine:  # folds and full cheeks, for which the normals of the pictures are needed
        from . import folds

        folds.read(pictures, pictures.name, folds.wanted(read["names"], mine), log)
        if sides := folds.from_sides(pictures, log):
            folds.read(pictures, sides, None, log)
        about = folds.build(ws, tag, name, pictures, log=log)
    log(f"[expressions] {name}: {pack.size / 1e6:.2f} MB, {len(body)} lid vertices, eyes {({s: q['opening_mm'] for s, q in eyes.items()})} mm open, {time.monotonic() - t0:.1f}s")
    return about


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    jobs = ap.add_subparsers(dest="job", required=True)
    jobs.add_parser("space", help="Write what every character shares")
    b = jobs.add_parser("build", help="Write one character's file")
    b.add_argument("workspace", type=Path)
    b.add_argument("--tag", default="v1")
    b.add_argument("--name", required=True, help="The character's id in the viewer")
    b.add_argument("--pictures", type=Path, help="A folder with pictures of this person making faces")
    a = ap.parse_args()
    torch.set_num_threads(2)
    if a.job == "space":
        space()
    else:
        build(a.workspace, a.tag, a.name, a.pictures)
