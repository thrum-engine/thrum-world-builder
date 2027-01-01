"""Put a cut garment together around its owner: lay the pieces out, close the seams, let the cloth fall.

The physics is `web/lab/clothing/cloth.rs`, run by Node. The body is first drawn in towards its bones, so the pieces can
be sewn round it without catching, and is then let out to its true size inside the finished garment.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from ....contract import ROOT
from . import body as B
from . import mesh
from .body import Form
from .pattern import Cut

LAB = ROOT / "web/lab/clothing"
TOUCH = np.dtype([("v", "<u4"), ("s", "<u4"), ("mask", "<u4"), ("gap", "<f4")])
PIN = np.dtype([("v", "<u4"), ("s", "<u4", 3), ("share", "<f4", 3), ("high", "<f4")])
WEB = np.dtype([("v", "<u4"), ("side", "<f4")])
# What the points of a panel hold on to: a part, and for some a second one, because a crease lies between the two. A skirt goes round both legs.
RESTS = {"trunk": (B.TRUNK, 0, 0), "arm_l": (B.ARM_L, 0, 0), "arm_r": (B.ARM_R, 0, 0), "leg_l": (B.HIPS, B.LEG_L, 0), "leg_r": (B.HIPS, B.LEG_R, 0), "skirt": (B.HIPS, B.LEG_L, B.LEG_R)}


BROAD = 80  # rounds of evening out, over points 10 to 15 mm apart


class Skin:
    """The part of the body clothes can touch, as the solver wants it: the body model's own points, 10 to 15 mm apart.

    They lie on the drawn surface, and the soft body has the same ones, so contact needs no translation between the two.
    """

    def __init__(self, form: Form, band: float = 0.035) -> None:
        self.form = form
        quads = form.top["base_quads"]
        n = int(quads.max()) + 1
        self.x, self.n, self.mask = form.x[:n], form.n[:n], form.mask[:n]
        self.use = np.flatnonzero(self.mask > 0)
        back = np.full(n, -1)
        back[self.use] = np.arange(len(self.use))
        ring = B.bridge(self.x, self.n, B.rings(quads, n, np.ones(n, bool)), self.mask)[self.use]
        q = quads[(self.mask[quads] > 0).all(1)]
        x, area = self.x, np.zeros(n)
        big = 0.5 * np.linalg.norm(np.cross(x[q[:, 2]] - x[q[:, 0]], x[q[:, 3]] - x[q[:, 1]]), axis=1)
        for k in range(4):
            np.add.at(area, q[:, k], big / 4)
        w = form.weight[self.use] / form.weight[self.use].sum(1, keepdims=True)
        # Which way is broadly outwards: the skin's direction evened out over a hand's breadth. Where a pose folds the skin, as belly
        # on thigh, skin that has turned away from this lies inside the fold and touches no cloth.
        broad = self.n[self.use]
        for _ in range(BROAD):
            broad = 0.5 * broad + 0.5 * broad[back[ring]].mean(1)
        broad /= np.linalg.norm(broad, axis=1, keepdims=True) + 1e-12
        self.tables = {
            "skinRest": four(x[self.use]), "skinBone": form.bone[self.use].astype("<u4"), "skinWeight": w.astype("<f4"), "skinRing": back[ring].astype("<u4"),
            "skinFace": back[q].astype("<u4"), "skinMask": self.mask[self.use].astype("<u4"), "skinSoft": form.softness(band)[self.use].astype("<f4"),
            "skinArea": np.maximum(area[self.use], 1e-6).astype("<f4"), "skinBroad": four(broad), "skinSlim": four(form.slim()[self.use]),
        }
        self.trees: dict[int, tuple] = {}

    def hold(self, p: np.ndarray, bits: np.ndarray) -> np.ndarray:
        """The nearest skin point each cloth point may rest on, as a row of the tables."""
        out = np.zeros(len(p), np.int64)
        for b in np.unique(bits).tolist():
            if b not in self.trees:
                ids = np.flatnonzero(self.mask[self.use] & b)
                self.trees[b] = ids, cKDTree(self.x[self.use[ids]])
            ids, tree = self.trees[b]
            m = bits == b
            out[m] = ids[tree.query(p[m])[1]]
        return out


def four(p: np.ndarray, w: float | np.ndarray = 0.0) -> np.ndarray:
    return np.column_stack([p, np.broadcast_to(w, len(p))]).astype("<f4")


def lay(form: Form, p: mesh.Pieces) -> np.ndarray:
    """Where every piece lies before sewing, already bent round the part it is for, so most seams start nearly closed."""
    out = np.zeros((len(p.uv), 3))
    for i, name in enumerate(p.names):
        here, place = p.panel == i, p.cut.panels[name].place
        out[here] = {"torso": _torso, "leg": _leg, "wrap": _sleeve, "ring": _ring, "hang": _hang}[place["how"]](form, p, name, p.uv[here], place)
    ids, at = hung(p)
    out[ids] = at
    return out


def hung(p: mesh.Pieces) -> tuple[np.ndarray, np.ndarray]:
    """The points along the tops that are sewn to something worn already, and where that is on the resting body."""
    ids, at = [], []
    for name, line in p.cut.lines.items():
        run = np.concatenate([p.runs[f"{name}.{e.name}"] for e in p.cut.panels[name].edges if e.name.partition(".")[0] == "top"])
        run = run[np.r_[True, np.diff(run) != 0]]
        s, far = (np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))] for q in (p.uv[run], line))
        ids.append(run)
        at.append(np.column_stack([np.interp(s / s[-1], far / far[-1], line[:, k]) for k in range(3)]))
    return (np.concatenate(ids), np.concatenate(at)) if ids else (np.zeros(0, np.int64), np.zeros((0, 3)))


def pins(skin: "Skin", v: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Holds each of these cloth points at its place over the skin, wherever that goes: a mix of three skin points, and a height."""
    out = np.zeros(len(v), PIN)
    if not len(v):
        return out
    row = np.full(len(skin.x), -1)
    row[skin.use] = np.arange(len(skin.use))
    q = skin.form.top["base_quads"]
    T = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    T = T[(row[T] >= 0).all(1)]
    near = cKDTree(skin.x[T].mean(1)).query(at, k=16)[1]
    best = np.full(len(v), np.inf)
    for k in range(near.shape[1]):
        t = T[near[:, k]]
        x, n = skin.x[t], skin.n[t]
        w = np.full((len(v), 3), 1 / 3)
        for _ in range(6):  # down to the triangle along the skin's own direction there, which is a mix as well
            up = np.einsum("nk,nkj->nj", w, n)
            up /= np.linalg.norm(up, axis=1, keepdims=True)
            m = np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], up], 2)
            s = np.linalg.solve(m, (at - x[:, 0])[:, :, None])[:, :, 0]
            w = np.column_stack([1 - s[:, 0] - s[:, 1], s[:, 0], s[:, 1]]).clip(-0.5, 1.5)
        miss = np.maximum(0, -w.min(1)) + 0.1 * np.abs(s[:, 2])
        ok = miss < best
        w = w.clip(0)
        best[ok], out["v"][ok], out["s"][ok], out["share"][ok], out["high"][ok] = miss[ok], v[ok], row[t[ok]], (w / w.sum(1, keepdims=True))[ok], s[ok, 2]
    return out


def _across(p: mesh.Pieces, name: str, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The outline's leftmost and rightmost u at each height, between its hem and its top edge."""
    edges = p.cut.panels[name].edges
    q = np.concatenate([e.evenly(40)[:-1] for e in edges if not e.name.startswith("dart")]) / 1000  # across a dart as if it were closed
    ends = lambda k: np.array([(e.a[1], e.b[1]) for e in edges if e.name.startswith(k)]) / 1000
    top = ends("top").min() if len(ends("top")) else q[:, 1].max()
    v = np.clip(v, ends("hem").max() + 1e-6, top - 1e-6)
    lo, hi = np.full(len(v), np.inf), np.full(len(v), -np.inf)
    for (u0, v0), (u1, v1) in zip(q, np.roll(q, -1, 0)):
        if v0 == v1:
            continue
        on = (v >= min(v0, v1)) & (v <= max(v0, v1))
        u = u0 + (u1 - u0) * (v[on] - v0) / (v1 - v0)
        lo[on], hi[on] = np.minimum(lo[on], u), np.maximum(hi[on], u)
    return lo, hi


def _levels(form: Form, y0: float, y1: float, keep: np.ndarray) -> dict[str, np.ndarray]:
    """How wide and deep the body is at each height, smoothed: half width, front and back."""
    ys = np.arange(y0, y1 + 0.02, 0.01)
    rows = []
    for y in ys:
        q = form.x[keep & (abs(form.x[:, 1] - y) < 0.009)]
        rows.append((abs(q[:, 0]).max(), q[:, 2].max(), q[:, 2].min()) if len(q) else (np.nan,) * 3)
    r = np.array(rows)
    out = {"y": ys}
    for k, name in enumerate(("wide", "front", "back")):
        a, ok = r[:, k], np.isfinite(r[:, k])
        a = np.interp(ys, ys[ok], a[ok])
        out[name] = np.convolve(np.pad(a, 4, "edge"), np.ones(9) / 9, "valid")
    return out


def _leg(form: Form, p: mesh.Pieces, name: str, uv: np.ndarray, place: dict) -> np.ndarray:
    """Half a leg tube: an arc from the middle of the body, or the inside of the leg, round to the outside."""
    u, v = uv.T
    side = 1.0 if form.joint(place["bone"])[0] > 0 else -1.0
    y = place["y"] / 1000 + v
    body = _levels(form, y.min() - 0.02, y.max() + 0.02, form.arms < 0.5)
    rows = np.arange(v.min() - 0.02, v.max() + 0.02, 0.01)
    at = lambda k: np.interp(place["y"] / 1000 + rows, body["y"], body[k])
    wide, mid = at("wide") + 0.02, (at("front") + at("back")) / 2
    halves = [k for k, q in p.cut.panels.items() if q.place["how"] == "leg" and q.place["bone"] == place["bone"]]
    cloth, round_, own = 0.0, 0.0, None
    for k in halves:
        front = p.cut.panels[k].place["side"] == "front"
        flip = 1 if front == (side > 0) else -1  # the outside of the leg is at +u on this panel, or at -u
        lo, hi = _across(p, k, rows)
        inner, outer = (lo, hi) if flip > 0 else (-hi, -lo)
        rise = p.cut.panels[k].edge("rise").evenly(8) / 1000
        g = np.where(rows < rise[:, 1].min(), 0.0, np.clip(1 + inner / max(1e-6, -(rise[:, 0] * flip).min()), 0, 1))  # 1 where it starts at the middle of the body
        deep = (at("front") - mid if front else mid - at("back")) + 0.02
        centre, a, start = wide * (1 - g) / 2, wide * (1 + g) / 2, np.arccos((1 - g) / (1 + g))
        cloth, round_ = cloth + outer - inner, round_ + (np.pi - start) * np.sqrt((a**2 + deep**2) / 2)
        if k == name:
            own = flip, front, inner, outer, deep, centre, a, start
    # As much larger than the body as the cloth is, the same for front and back so that their seams meet.
    size = np.convolve(np.pad(np.clip(cloth / round_, 0.9, 1.8), 4, "edge"), np.ones(9) / 9, "valid")
    flip, front, *rest = own
    inner, outer, deep, centre, a, start, size, mid = (np.interp(v, rows, r) for r in (*rest, size, mid))
    turn = start + np.clip((u * flip - inner) / (outer - inner), 0, 1) * (np.pi - start)
    return np.column_stack([side * (centre - a * np.cos(turn)) * size, y, mid + (1 if front else -1) * deep * np.sin(turn) * size])


def _torso(form: Form, p: mesh.Pieces, name: str, uv: np.ndarray, place: dict) -> np.ndarray:
    """Front or back of a top: round the trunk below the arms, and leaning in to the shoulder line above them."""
    u, v = uv.T
    front = place["side"] == "front"
    y = place["y"] / 1000 + v
    edges = {e.name: e for e in p.cut.panels[name].edges}
    under = max(max(e.a[1], e.b[1]) for k, e in edges.items() if k.startswith("side")) / 1000
    a, b = sorted((edges["shoulder.a"].a / 1000, edges["shoulder.a"].b / 1000), key=lambda q: abs(q[0]))
    ridge_v = np.interp(abs(u), [abs(a[0]), abs(b[0])], [a[1], b[1]])
    body = _levels(form, y.min() - 0.02, y.max() + 0.02, form.arms < 0.5)
    rows = np.arange(v.min() - 0.02, under + 0.011, 0.01)
    at = lambda k: np.interp(place["y"] / 1000 + rows, body["y"], body[k])
    lo, hi = _across(p, name, np.minimum(rows, under - 1e-4))
    half, mid, wide = (hi - lo) / 2, (at("front") + at("back")) / 2, at("wide") + 0.03
    ahead, behind = at("front") - mid + 0.025, mid - at("back") + 0.025
    size = np.convolve(np.pad(np.clip(half / (np.pi / 2 * np.sqrt((wide**2 + (ahead**2 + behind**2) / 2) / 2)), 0.9, 1.6), 4, "edge"), np.ones(9) / 9, "valid")
    low = np.minimum(v, under)
    half, mid, wide, deep, size = (np.interp(low, rows, r) for r in (half, mid, wide, ahead if front else behind, size))
    x = wide * size * np.sin(np.clip(u / half, -1, 1) * np.pi / 2)
    z = deep * size * np.cos(np.clip(u / half, -1, 1) * np.pi / 2)
    # Above the arms: flat across, sinking to the shoulder line, and the armhole runs round the arm, before it and behind it.
    t = np.clip((v - under) / (ridge_v - under), 0, 1)
    edge = np.maximum(_across(p, name, np.minimum(v, a[1] - 1e-4))[1], 1e-3)
    round_arm = (form.m["arm"] / (2 * np.pi) + 0.012) * np.sin(np.pi * np.clip((v - under) / (b[1] - under), 0, 1)) ** 0.6
    high = deep * size * np.cos(t * np.pi / 2) ** 0.7
    above = np.maximum(high, round_arm) + (round_arm - np.maximum(high, round_arm)) * np.clip(abs(u) / edge, 0, 1) ** 2.5 + 0.004
    lean = np.clip(4 * t, 0, 1)
    x, z = x + (u - x) * lean, np.where(v > under, z + (above - z) * lean, z)
    mid = mid + (float(form.joint("LeftArm")[2]) - mid) * np.clip(2 * t, 0, 1)
    return np.column_stack([x if front else -x, y, mid + (z if front else -z)])


def _hang(form: Form, p: mesh.Pieces, name: str, uv: np.ndarray, place: dict) -> np.ndarray:
    """A gore under the line its top is sewn to: spread evenly round the body with the others, clear of it, as wide as the cloth is there."""
    if not hasattr(p, "bell"):  # the same for all of them
        ends = np.concatenate(list(p.cut.lines.values()))
        mid, top = (ends.min(0) + ends.max(0)) / 2, float(ends[:, 1].mean())
        deep = np.arange(0, -float(p.uv[:, 1].min()) + 0.03, 0.01)
        dirs = np.arange(0, 2 * np.pi, np.pi / 36)
        x = form.x[form.arms < 0.5] - [mid[0], 0, mid[2]]
        turn, far = np.arctan2(x[:, 0], x[:, 2]), np.hypot(x[:, 0], x[:, 2])
        r = np.array([[far[(abs(x[:, 1] - top + d) < 0.012) & (np.cos(turn - a) > 0.99)].max(initial=0.05) for a in dirs] for d in deep])
        r = np.maximum.accumulate(r, 0)  # past the widest place it hangs clear
        r = (np.roll(r, 1, 1) + 2 * r + np.roll(r, -1, 1)) / 4 + 0.015 * np.clip(deep / 0.05, 0, 1)[:, None]
        round_ = np.linalg.norm(np.diff(np.stack([r * np.sin(dirs), r * np.cos(dirs)], 2), axis=1, append=np.stack([r * np.sin(dirs), r * np.cos(dirs)], 2)[:, :1]), axis=2).sum(1)
        wide = sum(b - a for a, b in (_across(p, k, -deep) for k in p.cut.lines))
        r *= np.maximum.accumulate(np.maximum(1, wide / round_))[:, None]
        down = np.vstack([np.zeros(len(dirs)), np.cumsum(np.sqrt(np.maximum(0.05 * 1e-4, 1e-4 - np.diff(r, axis=0) ** 2)), 0)])
        p.bell = mid, top, deep, np.r_[dirs, 2 * np.pi], np.column_stack([r, r[:, 0]]), np.column_stack([down, down[:, 0]])
    mid, top, deep, dirs, r, down = p.bell
    line = p.cut.lines[name]
    turn = np.unwrap(np.arctan2(line[:, 0] - mid[0], line[:, 2] - mid[2]))
    lo, hi = _across(p, name, uv[:, 1])
    a = np.interp(np.clip((hi - uv[:, 0]) / (hi - lo), 0, 1), np.linspace(0, 1, len(turn)), turn)
    at = np.column_stack([-uv[:, 1], a % (2 * np.pi)])
    look = lambda v: RegularGridInterpolator((deep, dirs), v, bounds_error=False, fill_value=None)(at)
    far = look(r)
    return np.column_stack([mid[0] + far * np.sin(a), top - look(down), mid[2] + far * np.cos(a)])


def _sleeve(form: Form, p: mesh.Pieces, name: str, uv: np.ndarray, place: dict) -> np.ndarray:
    u, v = uv.T
    a, b = form.joint(place["bone"][0]), form.joint(place["bone"][1])
    up = (a - b) / np.linalg.norm(a - b)
    face = np.array([np.sign(a[0]), 1.0, 0.0])
    face -= up * (face @ up)
    face /= np.linalg.norm(face)
    turn = np.cross(up, face)
    r = np.ptp(u) / (2 * np.pi) * 1.0
    return a - up * place["out"] / 1000 + up * v[:, None] + r * (np.cos(u / r)[:, None] * face + np.sin(u / r)[:, None] * turn)


def _ring(form: Form, p: mesh.Pieces, name: str, uv: np.ndarray, place: dict) -> np.ndarray:
    """On the path a tape would take."""
    u, v = uv.T
    x = form.x
    y, tilt = place["y"] / 1000, place.get("tilt", 0.0)
    neck = y > form.m["shoulder_y"]
    keep = (form.held("Neck", "Head", "Spine2", "Shoulder") > 0.6) & (abs(x[:, 0]) < 0.12) if neck else None
    path = form.girth(y, keep=keep, tilt=tilt)[2]
    if np.cross(path[1] - path[0], path[2] - path[1])[1] < 0:
        path = path[::-1]
    path = np.roll(path, -int(np.argmax(path[:, 2])), 0)  # from the middle of the front towards the wearer's left
    path = np.vstack([path, path[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    at = u / np.ptp(u) % 1.0
    q = np.column_stack([np.interp(at * s[-1], s, path[:, k]) for k in range(3)])
    away = (q - path[:-1].mean(0)) * [1, 0, 1]
    return q + away / np.linalg.norm(away, axis=1, keepdims=True) * 0.006 + np.column_stack([0 * v, v, 0 * v])


def run(tables: dict[str, np.ndarray], stages: list[dict], knobs: dict, joints: int, limb_joints: list[int] | None = None, arms: list[dict] | None = None, leg_joints: list[int] | None = None) -> tuple[dict[str, np.ndarray], list]:
    head = {"arrays": {}, "stages": stages, "knobs": knobs, "joints": joints, "limbJoints": limb_joints or [], "legJoints": leg_joints or [], "arms": arms or []}
    raw = bytearray()
    for k, a in tables.items():
        b = np.ascontiguousarray(a).tobytes()
        head["arrays"][k] = {"type": "f4" if a.dtype == np.dtype("<f4") else "u4", "offset": len(raw), "count": len(b) // 4}
        raw += b
    with tempfile.TemporaryDirectory(prefix="thrum-clothing-") as tmp:
        t = Path(tmp)
        (t / "job.json").write_text(json.dumps(head))
        (t / "job.bin").write_bytes(raw)
        done = subprocess.run(["node", str(LAB / "sew.mjs"), *(str(t / f) for f in ("job.json", "job.bin", "out.json", "out.bin"))], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"The solver stopped: {done.stderr[-2000:]}")
        got = json.loads((t / "out.json").read_text())
        blob = (t / "out.bin").read_bytes()
    wide = {"at": 4, "speed": 4, "touch": 4, "layer": 4, "skinAt": 4, "skinFaces": 4, "film": 4, "joints": 16}
    out = {k: np.frombuffer(blob, "<" + a["type"], a["count"], a["offset"]).reshape(-1, *([wide[k]] if k in wide else [])) for k, a in got["arrays"].items()}
    return out, got["report"]


def matrices(R: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Column-major, as three.js and the solver read them."""
    m = np.zeros((len(R), 4, 4))
    m[:, :3, :3], m[:, :3, 3], m[:, 3, 3] = R, T, 1
    return m.transpose(0, 2, 1).reshape(-1).astype("<f4")


def poses(form: Form, clip: str | None = None, frames: int = 60, at: int = 0) -> np.ndarray:
    """Joint matrices easing from the rest pose into one frame of a movement, or through all of it."""
    rig = form.rig
    if clip is None:
        return matrices(*rig.pose(np.tile([0, 0, 0, 1.0], (len(rig.names), 1)), rig.offset))
    q, t = rig.clip(clip)
    if frames == 0:
        return np.concatenate([matrices(*rig.pose(a, b)) for a, b in zip(q, t)])
    out = []
    ways = [Slerp([0, 1], Rotation.from_quat([[0, 0, 0, 1.0], q[at, j]])) for j in range(len(rig.names))]
    for f in range(1, frames + 1):
        u = f / frames
        u = u * u * (3 - 2 * u)
        out.append(matrices(*rig.pose(np.stack([w(u).as_quat() for w in ways]), rig.offset + (t[at] - rig.offset) * u)))
    return np.concatenate(out)


def holds(skin: Skin, at: np.ndarray, bits: np.ndarray, gap: np.ndarray) -> np.ndarray:
    """One row for each part a point holds on to. `bits` has a column for each hold; 0 is none."""
    out = []
    for b in np.atleast_2d(bits.T):
        v = np.flatnonzero(b)
        t = np.zeros(len(v), TOUCH)
        t["v"], t["mask"], t["gap"] = v, b[v], gap[v]
        t["s"] = skin.hold(at[v], b[v])
        out.append(t)
    return np.concatenate(out)


def sleeved(form: Form, at: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """`bits`, but where a sleeve has left the shoulder it holds on to the arm alone. The fold before the armpit goes with the arm as well. Cloth that had walked over
    to it would be held by the chest, and an arm that swings forward would come out through its sleeve."""
    bits = bits.copy()
    for S, arm, own in (("Left", B.ARM_L, B.OWN_L), ("Right", B.ARM_R, B.OWN_R)):
        a, d = form.joint(S + "Arm"), form.joint(S + "ForeArm") - form.joint(S + "Arm")
        bits[(bits[:, 0] == arm) & ((at - a) @ d > 0.3 * (d @ d)), 0] = own
    return bits


class SeamOpen(RuntimeError):
    def __init__(self, text: str, state: dict, pieces: mesh.Pieces) -> None:
        super().__init__(text)
        self.state, self.pieces = state, pieces


def cloth_of(tables: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: tables[k] for k in ("light", "weigh", "heft", "grip", "tri", "taut", "fold", "far")}


@dataclass
class Sewn:
    """A garment on its body in the rest pose, one point for each closed notch."""

    pieces: mesh.Pieces
    tables: dict[str, np.ndarray]
    at: np.ndarray
    bits: np.ndarray
    report: list
    pins: np.ndarray
    film: np.ndarray | None = None


def together(form: Form, skin: Skin, cut: Cut, h: float, *, over: "Sewn | None" = None, film: int = 0) -> Sewn:
    """Sew one garment in the rest pose. `over`: a garment already worn, which this one goes on top of."""
    p = mesh.lay_out(cut, h)
    bits = np.array([RESTS[cut.panels[k].rests] for k in p.names])[p.panel]
    seam = np.zeros((int(p.joined.max()) + 1, 3), np.int64)
    np.bitwise_or.at(seam, p.joined, bits)
    bits = seam[p.joined]  # notches that meet may rest on whatever either of them may
    apart = mesh.cloth(p, sewn=False)
    at = lay(form, p)
    # What is worn below makes the body thicker for the time of sewing.
    base = dict(skin.tables)
    if over is not None:
        base["skinRest"] = four(skin.x[skin.use] + skin.n[skin.use] * bulk(skin, over)[:, None])
    s = apart["stitch"]
    s["gap"] = np.linalg.norm(at[s["a"]] - at[s["b"]], axis=1)
    # Pulled round the hips, and pushed out as the body grows, a shirt would ride up and stay up. So its hem is weighted while it is made.
    lead = 1 + 6 * np.exp(-((from_hem(p) / 0.10) ** 2))
    still = {"poses": poses(form)}
    common = {"rub": 0.3, "drag": 5.0, "topSpeed": 3.0, "pace": 14, "airPush": 0.3, "floor": -1}
    touch = holds(skin, at, bits, apart["gap"])
    sewn_to = pins(skin, *hung(p))
    slim = 0 if len(sewn_to) else 1  # what hangs from something worn already is laid out clear of the body
    first, r1 = run(base | still | cloth_of(apart) | {"weigh": (apart["weigh"] * lead).astype("<f4"), "at": four(at), "stitch": s, "pin": sewn_to, "touch": touch, "touchRing": around(touch, mesh.neighbours(p.tris, len(at))[0])},
                    [{"name": "close the seams", "seconds": 0.9, "knobs": {"sew": [1, 0], "thin": slim, "gravity": 3.0, "drag": 60}, "keep": film},
                     {"name": "pull them tight", "seconds": 0.3, "knobs": {"sew": 0, "thin": slim, "gravity": 3.0, "drag": 60}, "keep": film}], common, len(form.rig.names))
    wide = np.linalg.norm(first["at"][s["a"], :3] - first["at"][s["b"], :3], axis=1) * 1000
    if not wide.max() < 30:
        row = np.repeat(np.arange(len(cut.seams)), [len(p.runs[a]) for a, _ in cut.seams])
        worst = {" to ".join(cut.seams[k]): round(float(wide[row == k].max()), 1) for k in np.unique(row[~(wide < 30)])}
        raise SeamOpen(f"{cut.name}: seams still open, in millimetres: {worst}", first, p)
    whole = mesh.cloth(p, sewn=True)
    name = p.joined
    n = int(name.max()) + 1
    pos, count = np.zeros((n, 3)), np.zeros(n)
    np.add.at(pos, name, first["at"][:, :3])
    np.add.at(count, name, 1)
    pos /= count[:, None]
    touch = holds(skin, pos, seam, whole["gap"])
    heavy = np.ones(n)
    np.maximum.at(heavy, name, lead)
    sewn_to = sewn_to[np.unique(name[sewn_to["v"].astype(np.int64)], return_index=True)[1]]
    sewn_to["v"] = name[sewn_to["v"].astype(np.int64)]
    second, r2 = run(base | still | cloth_of(whole) | {"weigh": (whole["weigh"] * heavy).astype("<f4"), "at": four(pos), "pin": sewn_to, "touch": touch, "touchRing": around(touch, mesh.neighbours(name[p.tris], n)[0])},
                     [{"name": "let the body out", "seconds": 0.7, "knobs": {"thin": [slim, 0], "gravity": 3.0, "drag": 40}, "keep": film},
                      {"name": "hang", "seconds": 1.6, "knobs": {"thin": 0, "gravity": [3.0, 5.0], "drag": [12.0, 4.0], "rub": [0.3, 1.0]}, "keep": film}], common, len(form.rig.names))
    return Sewn(p, whole, second["at"][:, :3].astype(float), seam, r1 + r2, sewn_to, None if not film else (first["film"], second["film"], name))


def from_hem(p: mesh.Pieces) -> np.ndarray:
    """How far each cut point is from its panel's hem, on the table, in metres. Panels without one are far from it."""
    d = np.full(len(p.uv), 9.0)
    for ref in p.cut.hems:
        i = p.names.index(ref.partition(".")[0])
        here = p.panel == i
        d[here] = np.minimum(d[here], cKDTree(p.uv[p.runs[ref]]).query(p.uv[here])[0])
    return d


def bulk(skin: Skin, worn: Sewn, spare: float = 0.004, most: float = 0.008) -> np.ndarray:
    """How far a garment already worn stands off each skin point, smoothed, plus a little. A loose hem is not counted in full: it will be tucked in."""
    x, n = skin.x[skin.use], skin.n[skin.use]
    d, j = cKDTree(worn.at).query(x, k=6)
    off = ((worn.at[j] - x[:, None]) * n[:, None]).sum(2).max(1)
    near = d[:, 0] < np.maximum(0.02, 1.5 * abs(off))
    out = np.where(near, np.clip(off, 0, most) + spare, 0.0)
    ring = skin.tables["skinRing"].astype(int)
    for _ in range(6):
        out = np.maximum(out * 0.999, out[ring].mean(1))
    return out


def nearest(skin: Skin, g: Sewn) -> np.ndarray:
    """The skin point each cloth point lies closest to, among the parts it holds on to."""
    best, out = np.full(len(g.at), np.inf), np.zeros(len(g.at), np.int64)
    for b in g.bits.T:
        v = np.flatnonzero(b)
        s = skin.use[skin.hold(g.at[v], b[v])]
        d = np.linalg.norm(g.at[v] - skin.x[s], axis=1)
        k = d < best[v]
        best[v[k]], out[v[k]] = d[k], s[k]
    return out


def tuck(skin: Skin, under: Sewn, over: Sewn, gap: float = 0.004) -> np.ndarray:
    """Points of the garment below, moved in towards the skin wherever they stand outside the garment above."""
    hold = nearest(skin, under)
    s, n = skin.x[hold], skin.n[hold]
    high = ((under.at - s) * n).sum(1)
    tree = cKDTree(over.at)
    out = under.at.copy()
    for _ in range(2):
        high = ((out - s) * n).sum(1)
        d, j = tree.query(out, k=24, distance_upper_bound=0.12)
        ok = np.isfinite(d)
        q = over.at[np.where(ok, j, 0)] - out[:, None]
        along = (q * n[:, None]).sum(2)
        aside = np.where(ok, np.linalg.norm(q - along[:, :, None] * n[:, None], axis=2), np.inf)
        best = np.argsort(aside, axis=1)[:, :3]
        w = 1 / (np.take_along_axis(aside, best, 1) + 1e-3)
        w = np.where(np.take_along_axis(aside, best, 1) < 0.02, w, 0)
        roof = high + (np.take_along_axis(along, best, 1) * w).sum(1) / np.maximum(w.sum(1), 1e-9)
        low = (w.sum(1) > 0) & (high > roof - gap)
        to = np.maximum(roof - gap, under.tables["gap"])
        out[low] += n[low] * (to - high)[low, None]
    return out


LAYER = np.dtype([("v", "<u4"), ("s", "<u4"), ("gap", "<f4"), ("back", "<u4")])  # v: on the garment above, s: on the one below


@dataclass
class Worn:
    """Several garments on one body, inner ones first, in one set of tables for the solver."""

    garments: list[Sewn]
    start: np.ndarray  # where each garment's points begin, and the total
    tables: dict[str, np.ndarray]
    state: dict[str, np.ndarray]
    limbs: list[dict]
    legs: list[dict]
    arms: list[dict]
    pose: np.ndarray  # the joints it hangs on: the body as drawn, before the solver turns its arms clear
    report: list


def limbs(form: Form) -> list[dict]:
    """Arms and hands as rounded cones, measured from the skin, for cloth they brush against, and then both shoulders, inside her, from the root of the collarbone
    to the arm: a sleeve stays on them when it slides up a raised arm. Ends are in the rest pose."""
    out, roots = [], []
    for S, bit in (("Left", 0), ("Right", 1)):
        for a, b, name in (("Arm", "ForeArm", "Arm"), ("ForeArm", "Hand", "ForeArm"), ("Hand", "HandMiddle2", "Hand")):
            t, off = form.along(S + a, S + b)
            r = np.linalg.norm(off, axis=1)
            mine = form.held(S + name, exact=True) > 0.5 if name != "Hand" else form.held(S + "Hand") > 0.5
            near, far = (float(np.percentile(r[mine & (t > lo) & (t < hi)], 55)) for lo, hi in ((0.0, 0.35), (0.65, 1.0)))
            out.append({"joint": form.rig.names.index(S + name), "name": S + name, "a": form.joint(S + a).tolist(), "b": form.joint(S + b).tolist(), "ra": near, "rb": far, "side": bit})
        # As thick as the arm where it begins, but nowhere thicker than she is.
        t, off = form.along(S + "Shoulder", S + "Arm")
        thick = min(out[-3]["ra"], float(np.linalg.norm(off[(t > 0) & (t < 1)], axis=1).min()))
        roots.append({"joint": form.rig.names.index(S + "Shoulder"), "name": S + "Shoulder", "a": form.joint(S + "Shoulder").tolist(), "b": form.joint(S + "Arm").tolist(), "ra": thick, "rb": thick, "side": bit})
    return out + roots


def thighs(form: Form) -> list[dict]:
    """Both thighs as rounded cones from the crotch to the knee, for what goes round both legs: the solver keeps it from getting in between. Each is a straight
    line through the middles of nine slices, and as thick as those are."""
    out = []
    for S, side in (("Left", 1), ("Right", -1)):
        mine, rows = (form.x[:, 0] * side > 0) & (form.arms < 0.1), []
        for y in np.linspace(form.m["crotch_y"] - 0.03, form.joint(S + "Leg")[1] + 0.04, 9):
            p = form.x[mine & (abs(form.x[:, 1] - y) < 0.012)][:, [0, 2]]
            mid = (p.min(0) + p.max(0)) / 2
            rows.append([y, *mid, np.linalg.norm(p - mid, axis=1).mean()])
        y, *rest = np.array(rows).T
        a, b = (np.array([np.polyval(np.polyfit(y, v, 1), h) for v in rest]) for h in (y[0], y[-1]))
        out.append({"joint": form.rig.names.index(S + "UpLeg"), "name": S + "UpLeg", "a": [float(a[0]), float(y[0]), float(a[1])], "b": [float(b[0]), float(y[-1]), float(b[1])], "ra": float(a[2]), "rb": float(b[2])})
    return out


def web(form: Form, legs: list[dict], g: Sewn) -> np.ndarray:
    """The points of a garment that goes round both legs that hang before the gap between the thighs, side 1, or behind it, -1, from the crotch down. Not those
    further out: in a stride the gap lies aslant, and cloth beside a leg is then on the other side of it."""
    if not len(g.pins):
        return np.zeros(0, WEB)
    x, z = (np.stack([np.interp(g.at[:, 1], [l["b"][1], l["a"][1]], [l["b"][k], l["a"][k]]) for l in legs]) for k in (0, 2))
    v = np.flatnonzero((g.at[:, 1] < form.m["crotch_y"]) & (g.at[:, 0] < x[0]) & (g.at[:, 0] > x[1]))
    row = np.zeros(len(v), WEB)
    row["v"], row["side"] = v, np.where(g.at[v, 2] > z.mean(0)[v], 1.0, -1.0)
    return row


def aside(form: Form, skin: Skin, ls: list[dict], apart: float = 0.035) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """For `web/lab/clothing/clear.js`, which keeps the arms out of the trunk: rows of the skin that stand for trunk and thighs, the way out of
    each, and where each arm is felt."""
    x, n = skin.x[skin.use], skin.n[skin.use]
    ok = (form.arms[skin.use] < 0.02) & (x[:, 1] < form.m["neck_side_y"] - 0.04) & (x[:, 1] > form.joint("LeftLeg")[1] + 0.05) & (skin.mask[skin.use] & (B.TRUNK | B.HIPS | B.LEG_L | B.LEG_R) > 0)
    ok &= (skin.tables["skinBroad"][:, 0] * np.sign(x[:, 0]) > -0.2) | (abs(x[:, 0]) < 0.05)  # not the insides of the thighs
    left, rows = np.flatnonzero(ok), []
    d = np.full(len(left), np.inf)
    k = int(np.argmax(x[left, 1]))
    while True:  # always the one furthest from all that are taken
        rows.append(left[k])
        d = np.minimum(d, np.linalg.norm(x[left] - x[left[k]], axis=1))
        k = int(d.argmax())
        if d[k] < apart:
            break
    out = np.stack([n[near].sum(0) for near in (left[k] for k in cKDTree(x[left]).query_ball_point(x[rows], 0.045))])  # evened out over the trunk alone
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    names, parent, arms = form.rig.names, form.rig.parent, []
    for S in ("Left", "Right"):
        root, family = names.index(S + "Arm"), []
        for i in range(len(names)):
            j = i
            while j >= 0 and j != root:
                j = parent[j]
            if j == root:
                family.append(i)
        feel = []
        for l in ls:
            if l["name"].startswith(S):
                for t in {"Arm": (0.45, 0.55, 0.7, 0.85, 1.0), "ForeArm": (0.35, 0.65, 0.95), "Hand": (0.4, 1.0)}[l["name"][len(S) :]]:
                    feel.append({"joint": l["joint"], "at": [round(a + (b - a) * t, 5) for a, b in zip(l["a"], l["b"])], "r": round(l["ra"] + (l["rb"] - l["ra"]) * t, 5)})
        arms.append({"joint": root, "at": form.joint(S + "Arm").tolist(), "joints": family, "feel": feel})
    return np.array(rows, "<u4"), out.astype("<f4"), arms


def limb_table(ls: list[dict]) -> np.ndarray:
    return np.array([[*l["a"], l["ra"], *l["b"], l["rb"]] for l in ls], "<f4")


def wear(form: Form, skin: Skin, garments: list[Sewn], film: int = 0) -> Worn:
    """Put finished garments together, let tight ones press in, and lower the arms into the first frame of standing still."""
    start = np.r_[0, np.cumsum([len(g.at) for g in garments])]
    n = int(start[-1])
    parts: dict[str, list] = {k: [] for k in ("tri", "taut", "fold", "far", "light", "weigh", "heft", "grip", "stick", "clothRing", "rim", "touch", "layer", "tag", "pin", "web")}
    ls, legs = limbs(form), thighs(form)
    for i, g in enumerate(garments):
        o, t = int(start[i]), g.tables
        for k in ("light", "weigh", "heft", "grip", "stick"):
            parts[k].append(t[k])
        tri, taut, fold, far = (t[k].copy() for k in ("tri", "taut", "fold", "far"))
        tri["v"] += o
        taut["tri"]["v"] += o
        fold["v"] += o
        far["a"] += o
        far["b"] += o
        whole = np.concatenate([t["tri"]["v"], t["taut"]["tri"]["v"]]).astype(np.int64)
        ring, rim = mesh.neighbours(whole, len(g.at))
        for k, a in (("tri", tri), ("taut", taut), ("fold", fold), ("far", far), ("clothRing", ring + o), ("rim", rim.astype("<u4"))):
            parts[k].append(a.astype(a.dtype))
        # Clothes worn on top stand off the skin by the thickness of what is below.
        parts["touch"].append(offset(holds(skin, g.at, sleeved(form, g.at, g.bits), t["gap"]), o))
        parts["touch"].append(offset(beside(form, skin, g), o))
        parts["pin"].append(offset(g.pins, o))
        parts["web"].append(offset(web(form, legs, g), o))
        tag = np.zeros(len(g.at), "<u4")
        for j, l in enumerate(ls[:6]):  # not the shoulders: what an arm wears minds them, see Limb in cloth.rs
            side = 1 if l["side"] == 0 else -1
            free = g.bits[:, 0] & (B.ARM_L if l["side"] == 0 else B.ARM_R) == 0 if l["name"].endswith("Arm") else np.ones(len(g.at), bool)
            tag |= np.where(free & (g.at[:, 0] * side > 0.02), 1 << j, 0).astype("<u4")
        parts["tag"].append(tag)
        for k in range(i):  # each point above looks for the cloth beneath it, and each point below for the cloth above
            under = garments[k]
            reach = under.at[:, 1].max() + 0.10
            v = np.flatnonzero(g.at[:, 1] < reach)
            row = np.zeros(len(v), LAYER)
            row["v"], row["s"] = v + o, cKDTree(under.at).query(g.at[v])[1] + start[k]
            row["gap"] = 0.5 * (g.tables["gap"][v] + 0.003)
            parts["layer"].append(row)
            s = np.flatnonzero(under.at[:, 1] > g.at[:, 1].min() - 0.10)
            row = np.zeros(len(s), LAYER)
            v = cKDTree(g.at).query(under.at[s])[1]
            row["v"], row["s"], row["back"], row["gap"] = v + o, s + start[k], 1, 0.5 * (g.tables["gap"][v] + 0.003)
            parts["layer"].append(row)
    tables = {"layer": np.zeros(0, LAYER)} | {k: np.concatenate(a) for k, a in parts.items() if a}
    tables["grip"] = np.r_[tables["grip"], tables.pop("stick")]
    tables["limb"] = limb_table(ls)
    if len(tables["web"]):
        tables["legs"] = limb_table(legs)
    tables["touchRing"] = around(tables["touch"], tables["clothRing"])
    at = np.concatenate([g.at for g in garments])
    for i, g in enumerate(garments):
        for over in garments[i + 1 :]:
            at[start[i] : start[i + 1]] = tuck(skin, g, over)
    tables["patch"] = patch(form, skin, garments)
    knobs = {"pace": 14, "airPush": 0.4, "topSpeed": 6.0, "floor": -1}
    down = poses(form, "Idle", frames=75)
    tables["side"], tables["sideOut"], arms = aside(form, skin, ls[:6])
    got, report = run(skin.tables | tables | {"at": four(at), "poses": np.concatenate([poses(form), down])},
                      # Nobody leaves clothes as they went on: they are pulled straight, so at first they slide.
                      [{"name": "settle together", "seconds": 1.2, "knobs": {"drag": [4.0, 2.0], "rub": [0.05, 1.0]}, "poses": [0, 0], "keep": film},
                       {"name": "arms down", "seconds": 1.25, "knobs": {"drag": 2.0}, "poses": [1, 75], "keep": film},
                       {"name": "stand", "seconds": 2.0, "knobs": {"drag": [2.0, 1.5]}, "poses": [75, 75], "keep": film}], knobs, len(form.rig.names), limb_joints=[l["joint"] for l in ls], arms=arms, leg_joints=[l["joint"] for l in legs] if len(tables["web"]) else None)
    return Worn(garments, start, tables, got, ls, legs, arms, down[-16 * len(form.rig.names) :], report)


def offset(t: np.ndarray, by: int) -> np.ndarray:
    t = t.copy()
    t["v"] += by
    return t


BESIDE = 1 << 31  # a part the cloth hangs beside and not on: it keeps the cloth out, and does not say which way is out


def around(touch: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """For every hold, the holds the neighbouring cloth points have on the same part."""
    n = len(ring)
    out = np.tile(np.arange(len(touch))[:, None], (1, 8))
    order = np.argsort(touch["v"], kind="stable")
    first = np.searchsorted(touch["v"][order], np.arange(n + 1))
    most = int((first[1:] - first[:-1]).max())
    row = np.full((n, most), -1)
    for k in range(most):
        ok = first[:-1] + k < first[1:]
        row[ok, k] = order[first[:-1][ok] + k]
    near = row[ring[touch["v"]].astype(np.int64)]  # (holds, 8, most)
    part = touch["mask"] & (BESIDE - 1)
    same = (near >= 0) & (part[near] & part[:, None, None] > 0)
    at = same.argmax(2)
    good = same.any(2)
    return np.where(good, np.take_along_axis(near, at[:, :, None], 2)[:, :, 0], out).astype("<u4")


def beside(form: Form, skin: Skin, g: Sewn) -> np.ndarray:
    """More holds where one part of the body swings against cloth that hangs on another: an arm at the ribs, thigh against thigh."""
    x, m, out = g.at, form.m, np.zeros((len(g.at), 2), np.int64)
    arm = B.ARM_L | B.ARM_R
    sleeve = (g.bits[:, 0] & arm > 0) & (g.bits[:, 0] & B.TRUNK == 0)
    out[sleeve, 0] = B.SIDE
    for k, (own, leg, other) in enumerate(((B.UNDER_L, B.LEG_L, B.INNER_R), (B.UNDER_R, B.LEG_R, B.INNER_L))):
        side = 1 if k == 0 else -1
        ids = np.flatnonzero(skin.mask[skin.use] & own)
        near = cKDTree(skin.x[skin.use[ids]]).query(x)[0] < 0.10
        out[(g.bits[:, 0] & B.TRUNK > 0) & (g.bits[:, 0] & arm == 0) & near & (x[:, 0] * side > 0) & (x[:, 1] < m["armpit_y"] + 0.05), 0] = own
        out[(g.bits[:, 1] == leg) & (g.bits[:, 2] == 0) & (x[:, 0] * side < 0.07) & (x[:, 1] < m["crotch_y"] + 0.03), 1] = other
    t = holds(skin, x, out, g.tables["gap"])
    t["mask"] |= BESIDE
    return t


def patch(form: Form, skin: Skin, garments: list[Sewn], reach: float = 0.075) -> np.ndarray:
    """Skin points near anything that is worn stretched: the ones that may be dented."""
    tight = [g.at[np.unique(g.tables["taut"]["tri"]["v"])] for g in garments if len(g.tables["taut"])]
    if not tight:
        return np.zeros(0, "<u4")
    d, _ = cKDTree(np.concatenate(tight)).query(skin.x[skin.use])
    return np.flatnonzero(d < reach).astype("<u4")
