"""Movements that every outfit has to survive before it goes to the page: standing, walking, running, arms raised, reaching and turning.

A film of the character is used where there is one (web/public/lab/motion/<id>); the rest is worked out from the body's own joints, so
it runs on anybody. All of it at 60 poses a second, as matrices from the resting body to the world.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Turn

from .body import Form
from .sew import matrices

MOTION = Path(__file__).resolve().parents[4] / "web/public/lab/motion"
RATE = 60


class Stage:
    """A body that takes local turns, with its helper bones worked out from the limbs as the page does."""

    def __init__(self, form: Form):
        self.form, self.rig, d = form, form.rig, form.rig.g.doc
        self.help = {}
        for i, j in enumerate(self.rig.joints):
            twist = d["nodes"][j].get("extras", {}).get("twist")
            if twist:
                self.help[i] = np.array(twist[:3]), twist[3]
        self.at = {n: i for i, n in enumerate(self.rig.names)}

    def pose(self, turns: dict[str, np.ndarray], root: np.ndarray) -> np.ndarray:
        """`turns`: a quaternion a frame for each bone that moves. `root`: how far the hips are from where they rest."""
        n = len(root)
        q = np.tile([0, 0, 0, 1.0], (n, len(self.rig.names), 1))
        for name, t in turns.items():
            q[:, self.at[name]] = t
        for i, (axis, add) in self.help.items():
            p = q[:, self.rig.parent[i]]
            a = 2 * np.arctan2(p[:, :3] @ axis, p[:, 3])
            q[:, i] = Turn.from_rotvec(np.outer(add * (a - 2 * np.pi * np.round(a / (2 * np.pi))), axis)).as_quat()
        t = np.tile(self.rig.offset, (n, 1, 1))
        t[:, self.at["Hips"]] += root
        return np.concatenate([matrices(*self.rig.pose(a, b)) for a, b in zip(q, t)]).reshape(n, -1)

    def clip(self, name: str) -> tuple[dict, np.ndarray]:
        """One of the body's own movements, brought to 60 a second."""
        q, t = self.rig.clip(name)
        a = next(a for a in self.rig.g.doc["animations"] if a["name"] == name)
        s = self.rig.g.read(a["samplers"][0]["input"]).reshape(-1)
        at = np.arange(0, s[-1], 1 / RATE)
        k = np.clip(np.searchsorted(s, at, "right") - 1, 0, len(s) - 2)
        u = ((at - s[k]) / (s[k + 1] - s[k]))[:, None]
        out = {}
        for i, n in enumerate(self.rig.names):
            if i not in self.help and np.ptp(q[:, i], axis=0).max() + abs(q[:, i, :3]).max() > 1e-6:
                b = q[k + 1, i] * np.sign((q[k, i] * q[k + 1, i]).sum(1))[:, None]
                v = q[k, i] * (1 - u) + b * u
                out[n] = v / np.linalg.norm(v, axis=1, keepdims=True)
        h = t[:, self.at["Hips"]] - self.rig.offset[self.at["Hips"]]
        return out, h[k] * (1 - u) + h[k + 1] * u

    def filmed(self, who: str) -> dict[str, tuple[dict, np.ndarray, dict]]:
        out = {}
        f = MOTION / who / "clips.json"
        for row in json.loads(f.read_text()) if f.is_file() else []:
            raw, n, m = (f.parent / row["file"]).read_bytes(), row["samples"], len(row["bones"])
            q = np.frombuffer(raw, "<i2", 4 * n * m).reshape(n, m, 4).astype(float)
            q /= np.linalg.norm(q, axis=2, keepdims=True)
            root = np.frombuffer(raw, "<f4", 3 * n, 8 * n * m).reshape(n, 3) - self.rig.offset[self.at["Hips"]]
            out[row["name"]] = {b: q[:, i] for i, b in enumerate(row["bones"])}, root, row
        return out

    # ---- made up from the joints ------------------------------------------------------------------------------------------------

    def toward(self, side: str, to: np.ndarray) -> dict[str, np.ndarray]:
        """An arm pointed along `to` (a direction a frame). The collar bone comes along with whatever is above the horizontal."""
        s = "Left" if side == "L" else "Right"
        own = self.rig.offset[self.at[s + "ForeArm"]]
        own = own / np.linalg.norm(own)
        to = to / np.linalg.norm(to, axis=1, keepdims=True)
        up = np.degrees(np.arcsin(np.clip(to[:, 1], -1, 1)))
        lift = np.where(up > 0, up / 3, 0) * (1 if s == "Left" else -1)
        collar = Turn.from_euler("z", lift[:, None], degrees=True)
        here = collar.inv().apply(to)
        axis = np.cross(own, here)
        size = np.linalg.norm(axis, axis=1, keepdims=True)
        angle = np.arctan2(size[:, 0], here @ own)
        return {s + "Shoulder": collar.as_quat(), s + "Arm": Turn.from_rotvec(axis / np.maximum(size, 1e-9) * angle[:, None]).as_quat()}


def ease(x: np.ndarray, a: float, b: float) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def blend(a: dict, b: dict, u: np.ndarray) -> dict:
    """From one set of turns to another, a share a frame."""
    out = {}
    one = np.array([0, 0, 0, 1.0])
    for n in {*a, *b}:
        p, q = (np.broadcast_to(np.atleast_2d(s.get(n, one)), (len(u), 4)) for s in (a, b))
        v = p * (1 - u)[:, None] + q * (u * np.sign((p * q).sum(1) + 1e-12))[:, None]
        out[n] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return out


def speeds(who: str) -> dict[str, float]:
    """How fast the floor goes by in the films that repeat, metres a second. They are played on the spot, so the air has to come to the clothes instead."""
    f = MOTION / who / "clips.json"
    return {r["name"].lower(): float(r.get("speed") or 0) for r in json.loads(f.read_text()) if r.get("loop")} if f.is_file() else {}


def grounds(who: str) -> dict[str, dict]:
    """What is under her in each film, for those where it matters: `seat`, the block she sits on, and `floor`, how fast the floor goes by in each frame while she sets
    off or stops, from standing into it and back, as `all_moves` has it."""
    f, out = MOTION / who / "clips.json", {}
    for r in json.loads(f.read_text()) if f.is_file() else []:
        about = {"seat": {k: r["seat"][k] for k in ("high", "front", "x", "wide", "deep")}} if r.get("seat") else {}
        if r.get("pace"):
            n = r["samples"]
            v = np.frombuffer((f.parent / r["file"]).read_bytes(), "<f4", 2 * n, 8 * n * len(r["bones"]) + 12 * n).reshape(n, 2)
            v = v[into(n)[0]] * into(n)[1][:, None]
            about["floor"] = np.round(v, 3).tolist()
        if about:
            out[r["name"].lower()] = about
    return out


def into(n: int, m: int = 21) -> tuple[np.ndarray, np.ndarray]:
    """From standing into a film of n frames, and out of it back to standing, as fast as the page fades: which frame, and how much of it."""
    return np.r_[np.zeros(m, int), np.arange(n), np.full(m, n - 1)], np.r_[np.linspace(0, 1, m), np.ones(n), np.linspace(1, 0, m)]


def all_moves(form: Form, who: str) -> dict[str, np.ndarray]:
    """name: poses, 60 a second. `walk` and `run` repeat; the others begin and end standing."""
    s = Stage(form)
    still, h0 = s.clip("Idle")
    first = lambda d, k=0: {n: v[k : k + 1] for n, v in d.items()}
    stand, base = first(still), h0[:1]
    film = s.filmed(who)
    walk, root = film["Walk"][:2] if "Walk" in film else s.clip("Walk")
    out = {"stand": s.pose(still, h0), "walk": s.pose(walk, root)}
    if "Walk" in film:
        out["plain walk"] = s.pose(*s.clip("Walk"))
    for n, (q, r, row) in film.items():
        if n == "Walk":
            continue
        if not row.get("loop"):
            k, u = into(len(r))
            q, r = blend(stand, {b: v[k] for b, v in q.items()}, u), base * (1 - u)[:, None] + r[k] * u[:, None]
        out[n.lower()] = s.pose(q, r)
    if "run" not in out:  # the walk at a running pace: thighs at 500 to 700 degrees a second, bent elbows, a bounce with every step
        n = len(root)
        k = np.arange(0, n, 1.4).astype(int) % n
        more = {b: Turn.from_rotvec(np.clip(Turn.from_quat(v[k]).as_rotvec() * (1.15 if "Leg" in b or "Foot" in b else 1.0), -2.2, 2.2)).as_quat() for b, v in walk.items()}
        for S, other, side in (("Left", "Right", 1), ("Right", "Left", -1)):
            thigh = Turn.from_quat(more[other + "UpLeg"]).apply(s.rig.offset[s.at[other + "Leg"]])[:, 2]  # an arm goes with the leg of the other side
            thigh = thigh - thigh.mean()
            swing = np.radians(28) * thigh / abs(thigh).max() - np.radians(8)
            more |= s.toward(S[0], np.column_stack([np.full(len(k), 0.24 * side), -np.cos(swing), np.sin(swing)]))
            own = s.rig.offset[s.at[S + "Hand"]]
            bend = np.cross(own, [0, 0, 1.0])
            more[S + "ForeArm"] = np.tile(Turn.from_rotvec(bend / np.linalg.norm(bend) * np.radians(85)).as_quat(), (len(k), 1))
        strides = max(1, int(((thigh[:-1] < 0) & (thigh[1:] >= 0)).sum() + (thigh[-1] < 0 <= thigh[0])))
        beat = 2 * np.pi * np.arange(len(k)) / len(k) * strides
        out["run"] = s.pose(more, root[k] + np.column_stack([0 * beat, 0.030 * np.cos(2 * beat), 0 * beat]))
    # Arms up, held, a stretch to either side, and down again.
    t = np.arange(0, 6, 1 / RATE)
    u, low = ease(t, 0.4, 1.5) * (1 - ease(t, 4.3, 5.5)), np.array([0.32, -0.94, 0.05])
    path = lambda top, side: np.column_stack([(low[0] * (1 - u) + (top[0] + 0.75 * np.sin(np.pi * u)) * u) * side, low[1] * (1 - u) + top[1] * u, low[2] * (1 - u) + top[2] * u])
    up = s.toward("L", path((0.22, 0.95, 0.10), 1)) | s.toward("R", path((0.22, 0.95, 0.10), -1))
    lean = np.radians(9) * np.sin(2 * np.pi * ease(t, 1.6, 4.2)) * u
    bend = {b: Turn.from_euler("z", lean[:, None]).as_quat() for b in ("Spine", "Spine1", "Spine2")}
    mix = ease(t, 0, 0.4) * (1 - ease(t, 5.5, 6.0))
    out["arms up"] = s.pose(blend(stand, up | bend, mix), np.repeat(base, len(t), 0))
    # Reaching across the chest with one arm, the other back as far as a shoulder goes, while the trunk turns; then the other way round.
    t = np.arange(0, 5, 1 / RATE)
    w = np.sin(2 * np.pi * t / 2.5) * ease(t, 0, 0.8) * (1 - ease(t, 4.2, 5))
    turn = {b: Turn.from_euler("y", (np.radians(13) * w)[:, None]).as_quat() for b in ("Spine", "Spine1", "Spine2")}
    mix = lambda to, u: np.array([0.32, -0.94, 0.05]) * (1 - u[:, None]) + np.array(to) * u[:, None]
    arm = lambda side: np.where((w * side > 0)[:, None], mix((-0.25, 0.0, 0.9), abs(w)), mix((0.35, -0.75, -0.55), abs(w))) * [side, 1, 1]
    reach = s.toward("L", arm(1)) | s.toward("R", arm(-1))
    out["reach"] = s.pose(blend(stand, reach | turn, ease(t, 0, 0.4) * (1 - ease(t, 4.6, 5))), np.repeat(base, len(t), 0))
    return {n: v.astype("<f4") for n, v in out.items()}
