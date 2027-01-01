"""The files the page loads: one table file shared by every character, one for each. web/lab/softbody/solver.js opens them."""

from __future__ import annotations

import gzip
import json
import os
import zlib
from pathlib import Path

import numpy as np

from . import rig, shapes
from .anatomy import KINDS, Chart, Layers
from .blade import blades
from .cords import cords
from .core import CRAFT
from .mound import mound, sizes
from .subject import SIDES, topology

PUBLIC = CRAFT / "web/public/lab/softbody"
FORM = 5  # count up when the tables change, here and in web/lab/softbody/solver.js, which refuses files of any other form
# Places the checks press on, as (part, along, degrees round).
SPOTS = dict(belly=("torso", 0.22, 14), seat=("torso", 0.02, 140), thigh=("thigh", 0.5, 0), calf=("shank", 1.3, 180), forearm=("fore", 1.35, 0), shin=("shank", 1.4, -35), kneecap=("thigh", 1.0, 0), breastbone=("torso", 0.8, 2))

# The smallest difference kept, one number a table or one a column. 0 keeps every bit.
STEPS = dict(
    rest=2e-6, bind_weight=1 / 8192, along=1 / 127, muscle=(1, 1 / 255, 1, 1 / 255), shape_move=2e-5,  # metres; shares; metres
    cord_off=1 / 32, cord_high=1 / 64, cord_gap=1 / 32, blade_high=2e-5,  # half widths; mm; half widths; metres
    flesh=(1e-7, 1e-8, 1e-9, 1e-9, 2e-6, 1 / 255, 1, 1),  # kg, m², m/Pa, m/Pa, m, share, Pa, yes or no
    hang=(1e-5, 1e-5, 1e-4, 1 / 255), sway=2e-7,  # metres, and a share; m/Pa
)
WIDE = dict(rest=3, along=3, muscle=4, flesh=8, shape_move=3, near=4, quad=4, hang=4)


def pack(path: Path, tables: dict[str, np.ndarray], about: dict) -> int:
    """Whole numbers of the smallest step, one column after another, as the difference to the row before where that is smaller, low bytes first; zipped.

    Written whole under other names first, so that a page that opens now never reads half a file."""
    at, blobs, index = 0, [], {}

    def put(raw: bytes) -> int:
        nonlocal at
        raw += bytes(-len(raw) % 16)
        blobs.append(raw)
        at += len(raw)
        return at - len(raw)

    for k, v in tables.items():
        v = np.ascontiguousarray(v)
        kind = v.dtype.kind + str(v.dtype.itemsize)
        step = STEPS.get(k, 0)
        if v.dtype.kind == "f" and not step or k in ("limb", "driver", "blade"):
            index[k] = dict(type=kind, count=int(v.size), at=put(v.tobytes()))
            continue
        rows, columns = v.reshape(-1, WIDE.get(k, 1)), []
        steps = np.broadcast_to(np.asarray(step or 1, float), rows.shape[1])
        for c, s in zip(rows.T, steps):
            q = np.rint(c.astype(float) / s).astype(np.int64) if v.dtype.kind == "f" else c.astype(np.int64)
            tries = []
            for delta in (0, 1):
                z = np.diff(q, prepend=0) if delta else q
                z = np.where(z < 0, -2 * z - 1, 2 * z)
                planes = max(1, (int(z.max(initial=0)).bit_length() + 7) // 8)
                raw = b"".join((z >> 8 * p & 255).astype(np.uint8).tobytes() for p in range(planes))
                tries.append((len(zlib.compress(raw, 6)), delta, planes, raw))
            _, delta, planes, raw = min(tries, key=lambda t: t[0])
            columns.append([put(raw), planes, delta, float(s) if v.dtype.kind == "f" else 1])
        index[k] = dict(type=kind, count=len(rows), columns=columns)
    data = gzip.compress(b"".join(blobs), 9, mtime=0)
    head = json.dumps(about | dict(version=FORM, bytes=len(data), tables=index), separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    for end, content in ((".bin", data), (".json", head)):
        path.with_suffix(end + ".new").write_bytes(content)
    for end in (".bin", ".json"):
        os.replace(path.with_suffix(end + ".new"), path.with_suffix(end))
    return len(data)


def unpack(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    """The tables of a file that `pack` wrote, and what it says about them."""
    head = json.loads(path.with_suffix(".json").read_text())
    data = np.frombuffer(gzip.decompress(path.with_suffix(".bin").read_bytes()), np.uint8)
    out = {}
    for k, t in head["tables"].items():
        kind = np.dtype(t["type"])
        if "columns" not in t:
            out[k] = np.frombuffer(data, kind, t["count"], t["at"]).copy()
            continue
        columns = []
        for at, planes, delta, step in t["columns"]:
            z = sum(data[at + p * t["count"] : at + (p + 1) * t["count"]].astype(np.int64) << 8 * p for p in range(planes))
            q = np.where(z % 2, -(z + 1) // 2, z // 2)
            columns.append((np.cumsum(q) if delta else q) * step)
        out[k] = (columns[0] if len(columns) == 1 else np.column_stack(columns)).astype(kind)
    return out, head


def shared() -> None:
    """How the drawn body hangs on the skin points. The same for everyone."""
    top = topology()
    idx, w = top.hang
    near = np.where(w > 0, idx, 65535)[top.source].astype(np.uint16)
    first = np.full(top.fine, -1, np.int64)
    first[top.source[::-1]] = np.arange(len(top.source))[::-1]
    pack(PUBLIC / "body", dict(near=near, first=first[: top.count].astype(np.uint32), quad=top.quads.astype(np.uint32)), dict(points=top.count, vertices=len(top.source)))


def solved(name: str, ch: Chart) -> bool:
    """Whether the file that is there holds joints solved for this very trunk and these limbs. Ears, nails and toes may have been worked on since."""
    path, top = PUBLIC / name / "flesh", ch.top
    if not path.with_suffix(".json").is_file():
        return False
    head = json.loads(path.with_suffix(".json").read_text())
    if head.get("solved") != shapes.key() or head["points"] != top.count:
        return False
    ends = [n for n in top.names if "ToeBase" in n or "Hand" in n and not n.endswith("Hand")]
    here = (top.carried("Head", "Jaw", "EyeLeft", "EyeRight") < 0.5) & (top.carried(*ends) < 0.25)  # skin between the toes changes with work on the toes, and a solved joint carries it along whatever its exact shape
    return bool(np.abs(unpack(path)[0]["rest"] - ch.sub.x)[here].max() < 0.001)


def again(name: str, ch: Chart, lay: Layers) -> Path:
    """The same character with new live flesh and the solved joints of the file that is there."""
    old, head = unpack(PUBLIC / name / "flesh")
    if head["version"] < 5:  # from before fingers and toes ended on their last bone
        old |= rig.seated(ch, old)
        old["shape_move"] = old["shape_move"] * (1 - rig.ends(ch)[0][old["shape_point"], None]).astype(np.float32)
    keep = ("shape_start", "shape_point", "shape_move", "driver", "driver_data", "bind_start", "bind_joint", "bind_weight")
    return character(name, ch, lay, dict(tables={k: old[k] for k in keep}, about=head["shapes"]))


def character(name: str, ch: Chart, lay: Layers, joints: dict | None = None) -> Path:
    sub, top = ch.sub, ch.top
    t = rig.tables(ch, lay)
    t.pop("quad")
    t["rest"], t["along"] = t["rest"][:, :3], t["along"][:, :3]
    if joints:
        t |= joints["tables"]
    c = cords(ch, lay)
    # Both the interactive viewer and a baked actor use this exact
    # fitted geometry. Re-use the tendon paths through the whole build.
    from .response import publish
    publish(ch, lay, routes=c)
    t |= dict(cord_vertex=c["vertices"].astype(np.uint32), cord_off=c["off"].astype(np.float32), cord_high=c["amp"].astype(np.float32), cord_gap=c["gap"].astype(np.float32), cord_which=c["who"].astype(np.uint8))
    t |= blades(ch, lay)
    hinge = {s + k: rig.hinge(ch, s, k)[0].round(5).tolist() for s in SIDES for k in ("ForeArm", "Leg")}
    about = dict(
        name=name, sha256=sub.sha256, points=top.count, vertices=len(top.source), live=int(t["flesh"][:, 7].sum()), names=list(top.names), parent=top.parent.tolist(),
        pivot=sub.pivot.round(8).tolist(), given=sub.given.round(8).tolist(), hinge=hinge, front={k: v.round(5).tolist() for k, v in ch.front.items()},
        muscles=list(KINDS), size={k: round(float(v), 4) for k, v in lay.size.items()}, shapes=(joints or {}).get("about", []), cords=c["names"],
        solved=shapes.key(), breast=sizes(ch, mound(ch, lay)[0]),
        spots={k: ch.find(part, "Left", s, a) for k, (part, s, a) in SPOTS.items()},
    )
    out = PUBLIC / name / "flesh"
    pack(out, t, about)
    return out
