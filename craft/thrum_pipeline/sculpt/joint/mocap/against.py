"""A finished clip against its film, in the film's own pictures.

By how many degrees each part of the body points another way in the picture than in the film, and how far joints, finger joints and face are from where the
film has them, in millimetres at the person's distance (hips on hips, one size for the whole clip, because our character's build is not quite the actor's).
What the film shows is taken from the detectors, which err by about a centimetre themselves. The same for the pose that was read from the film, before it
became a clip on our own lengths. Written beside the clip as <Clip>_against.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .clip import Take, turned
from .follow import Follow, Found
from .rig import Body
from .solve import GROW, Camera, D

PAIRS = {"upper arm": ((11, 13), (12, 14)), "forearm": ((13, 15), (14, 16)), "thigh": ((23, 25), (24, 26)), "shin": ((25, 27), (26, 28)), "foot": ((29, 31), (30, 32))}
JOINTS = {"shoulders": (11, 12), "elbows": (13, 14), "wrists": (15, 16), "knees": (25, 26), "ankles": (27, 28), "feet": (29, 30, 31, 32), "head": (0, 2, 5, 7, 8)}


def back(clip: Take, info: dict, now: Found, lo: int, way: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The clip's pose in each picture of the film, where the film's camera is."""
    fps = info["fps"]
    first, last = int(np.ceil(info["from"])), int(np.floor(info["to"]))
    k = np.arange(first, min(last, lo + len(now.th) - 1) + 1)
    s = (k - info["from"]) / fps / info["rate"] * clip.fps
    if "clock" in info:  # a film whose pace was not even
        s = np.interp(k, info["clock"], np.arange(len(info["clock"]))) * clip.fps / 60
    n = len(clip.th)
    i = np.floor(s).astype(int)
    a, b = clip.th[i % n if clip.loop else np.minimum(i, n - 1)], clip.th[(i + 1) % n if clip.loop else np.minimum(i + 1, n - 1)]
    th = a + (s - i)[:, None] * (b - a)
    th = turned(th, info["head"])
    own = now.th.numpy()[k - lo]
    if clip.loop:
        th[:, [0, 2]] += own[:, [0, 2]].mean(0) - th[:, [0, 2]].mean(0)
    else:
        th[:, [0, 2]] += own[0, [0, 2]] - th[0, [0, 2]]
        if way is not None:  # the floor as it moves under a camera that goes along
            th[:, [0, 2]] += way[k - lo] - way[k[0] - lo]
    th[:, 3] += 2 * np.pi * np.round((own[:, 3] - th[:, 3]) / 2 / np.pi)
    return k, th


def compare(f: Follow, k: np.ndarray, th: np.ndarray, now: Found, grow: torch.Tensor) -> dict:
    """Marks and finger joints as the film's camera sees them, against the film's."""
    m, seen, F = f.m, f.seen, len(k)
    p, cam = m.pose(torch.as_tensor(th), grow), Camera(f.size, now.cam)
    see = lambda x, j: cam.see(m.rows(p, torch.arange(F)[:, None].expand(-1, len(j)), x[None].expand(F, -1, -1), j[None, :, None].expand(F, -1, 1), torch.ones(F, len(j), 1, dtype=D))[0]).numpy()
    ours = np.full((F, 33, 2), np.nan)
    ours[:, f.marks] = see(f.mark_at + now.marks, f.mark_bone)
    film, sure = seen["pose"][k, :, :2], seen["pose"][k, :, 2]
    ok = (sure > 0.5) & (film[..., 0] != 0) & np.isfinite(ours[..., 0])
    hip = lambda q: q[:, 23:25].mean(1, keepdims=True)
    u, v = film - hip(film), ours - hip(ours)
    w = ok & (np.arange(33) > 10)
    size = (u[w] * v[w]).sum() / (v[w] ** 2).sum()
    mm = 1000 * float(-now.th[:, 2].mean() / cam.long)
    off = np.linalg.norm(u - size * v, axis=2) * mm
    out = {"size": round(float(size), 3), "mm": {n: round(float(off[:, list(i)][ok[:, list(i)]].mean()), 1) for n, i in JOINTS.items() if ok[:, list(i)].any()}}
    out["mm"]["all"] = round(float(off[:, 11:][ok[:, 11:]].mean()), 1)
    turn = {}
    for n, two in PAIRS.items():
        e = []
        for a, b in two:
            d0, d1 = film[:, b] - film[:, a], ours[:, b] - ours[:, a]
            long = np.linalg.norm(d1, axis=1)
            g = ok[:, a] & ok[:, b] & (long > 0.35 * long.max())
            x = np.degrees(np.arctan2(d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0], (d0 * d1).sum(1)))[g]
            if len(x) > F // 5:
                e.append(x)
        if e:
            turn[n] = [round(float(np.abs(q).mean()), 1) for q in e]
            turn[n + ", without its middle"] = [round(float(np.abs(q - np.median(q)).mean()), 1) for q in e]
    d0, d1 = (q[:, 11:13].mean(1) - q[:, 23:25].mean(1) for q in (film, ours))
    turn["trunk"] = [round(float(np.abs(np.degrees(np.arctan2(d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0], (d0 * d1).sum(1)))).mean()), 1)]
    out["degrees"] = turn
    out["degrees"]["all"] = round(float(np.mean([v for n, q in turn.items() if "," not in n and n != "all" for v in q])), 1)
    hand = np.nan_to_num(seen["hand"][k].reshape(F, 42, 3))
    h = see(m.pivot[f.hand_bone.reshape(-1)], f.hand_bone.reshape(-1))
    fingers = []
    for s in (0, 1):
        at = slice(21 * s, 21 * s + 21)
        on = hand[:, at, 2].min(1) > 0
        if on.sum() > F // 5:
            a, b = hand[on, at, :2] - hand[on, 21 * s][:, None, :2], h[on, at] - h[on, 21 * s][:, None]
            fingers.append(round(float(np.linalg.norm(a - size * b, axis=2)[:, 1:].mean() * mm), 1))
    out["mm"]["finger joints, from the wrist"] = fingers
    return out


def against(own: Path, body: Body, name: str, clip: Take, log=print) -> dict:
    d, now, info = np.load(own / "found.npz"), Found.load(own / "found.npz"), json.loads((own / f"{name}.json").read_text())
    f = Follow(body, dict(np.load(own.parent / "seen.npz")), belt=bool(np.linalg.norm(d["belt"]) > 0.1), log=lambda *a: None)
    f.start(np.load(own.parent / "floor.npy", allow_pickle=True).item())
    lo = int(d["lo"])
    k, th = back(clip, info, now, lo, d["way"] if "way" in d.files else None)
    read = now.th.numpy()[k - lo]
    out = {"film": own.parent.name, "who": body.who, "clip": name, "pictures": len(k), "clip against film": compare(f, k, th, now, torch.zeros(len(GROW), dtype=D)), "read from the film": compare(f, k, read, now, now.grow)}
    e, names = np.degrees(th - read)[:, 3:], f.m.names[3:]
    group = lambda *w: [i for i, n in enumerate(names) if any(q in n for q in w)]
    parts = {"hips": group("yaw", "pitch", "roll"), "trunk and head": group("Spine", "Neck", "Head"), "arms": group("Shoulder", "Arm"), "hands": group("Hand ", "Thumb", "Index", "Middle", "Ring", "Pinky"), "legs": group("Leg", "Foot", "Toe"), "all": list(range(len(names)))}
    out["clip against what was read, degrees"] = {g: round(float(np.sqrt((e[:, i] ** 2).mean())), 1) for g, i in parts.items()}
    out |= {a: clip.notes.get(a) for a in ("feet", "arms", "weight", "kick_g", "tremble_mm", "seam")}
    (own / f"{name}_against.json").write_text(json.dumps(out, indent=1))
    c, r = out["clip against film"], out["read from the film"]
    log(f"[against] {name} of {body.who} against {own.parent.name}: parts of the body {c['degrees']['all']} degrees off, joints {c['mm']['all']} mm (as read from the film {r['degrees']['all']} and {r['mm']['all']}); feet creep {clip.notes['feet']['creep_mm']} mm")
    return out
