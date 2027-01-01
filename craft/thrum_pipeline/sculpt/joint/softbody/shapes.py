"""Run the offline solves for one body, keep them, and pack what the page needs."""

from __future__ import annotations

import hashlib
import inspect
import json
import time
from pathlib import Path

import numpy as np

from . import anatomy, bake, poses, rig
from .anatomy import KINDS, Chart, Layers, smooth
from .bake import Solid
from .core import record
from .fair import Fair
from .poses import Book, mix
from .subject import SIDES

SHORTEN = 0.22  # how much of its belly a muscle at full effort takes up by stretching its tendons and pressing on its neighbours. G; tendons stretch 4 to 6 percent (P)
# Muscles that can be worked in the same solve because they do not touch.
TEAMS = (("Quadriceps", "Biceps", "Pectoral", "Spinal", "Calf"), ("Hamstrings", "Triceps", "Abdominals", "Shin", "Trapezius"), ("Gluteus", "Deltoid", "Flexors", "Obliques"), ("Adductors", "Back", "Extensors", "NeckSide"), ("HipSide",))


def key(sha: str = "") -> str:
    """Stands for the sculpt and for the code that solves it; without a sculpt for the code alone."""
    code = b"".join(Path(m.__file__).read_bytes() for m in (anatomy, bake)) + Path(bake.__file__).with_name("solve.rs").read_bytes()
    code += "".join(inspect.getsource(f) for f in (rig.hinge, rig.arc, rig.limbs, rig.bind)).encode()  # the rest of rig.py is about the live flesh
    return hashlib.sha256(sha.encode() + code).hexdigest()[:12]


def named(store: Path, name: str, turns: np.ndarray) -> Path:
    """Where a solved pose is kept. The pose itself is part of the name, so changing one leaves the others standing."""
    return store / f"{name.replace(', ', '_').replace(' ', '_').replace('/', '-')}.{hashlib.sha256(np.round(turns, 5).astype(np.float32).tobytes()).hexdigest()[:6]}.npz"


def solve(ch: Chart, lay: Layers, store: Path, seconds: float = float("inf"), say=print) -> bool:
    """Solve what is not in `store` yet. Returns True once everything is there; stops early after `seconds`."""
    store.mkdir(parents=True, exist_ok=True)
    began = time.time()
    body = Solid(ch, lay)
    book = Book(body)
    by_name = {n: a for n, a, _, _ in book.plan()}
    todo = [("pose", n, a, start) for n, a, _, start in book.plan()] + [("work", "work " + " ".join(t), t, None) for t in TEAMS]
    for kind, name, what, start in todo:
        turns = book.turns(what if kind == "pose" else {})
        f = named(store, name, turns)
        if f.is_file():
            continue
        if time.time() - began > seconds:
            return False
        if kind == "pose":
            first = np.load(named(store, start, book.turns(by_name[start])))["offset"].astype(float) if start else None
            r = body.solve(turns, start=first)
        else:
            work = np.zeros(2 * len(KINDS))
            for m in what:
                work[[KINDS.index(m), KINDS.index(m) + len(KINDS)]] = SHORTEN
            r = body.solve(turns, work=work)
        np.savez(f, offset=r.offset.astype(np.float32), turns=turns, place=body.skin.place[:, :3], facts=np.array([r.inside_out, r.least, r.moved, r.seconds]))
        say(f"  {name}: {r.seconds:.0f}s, largest offset {1000 * np.linalg.norm(r.offset, axis=1).max():.0f} mm, inside out {r.inside_out}, last change {r.moved:.2f} mm")
    return True


def pack(ch: Chart, lay: Layers, store: Path) -> dict:
    """Shapes and the numbers that mix them, as tables for flesh.rs."""
    body = Solid.__new__(Solid)  # the poses need the body's rig, not its tetrahedra
    body.ch, body.lay = ch, lay
    book, fair = Book(body), Fair(ch, lay)
    top, n = ch.top, len(ch.sub.x)
    load = lambda name, local={}: np.load(named(store, name, book.turns(local)))
    for d in book.drivers.values():
        d.points, d.shapes, d.labels = [book.feel(d, book.turns({}))], [], ["rest"]
    facts = []
    for name, local, who, _ in book.plan():
        z = load(name, local)
        off = fair(z["offset"].astype(float), z["turns"])
        facts.append((name, *z["facts"]))
        # Take away what other joints in this pose already explain.
        for d in book.drivers.values():
            if d.name in who or len(d.shapes) == 0:
                continue
            w = weigh(d, book.feel(d, z["turns"]))
            for s, k in zip(d.shapes, w[1:]):
                if abs(k) > 1e-3:
                    off = off - k * s
        for k in who:
            d = book.drivers[k]
            p = book.feel(d, z["turns"])
            if min(np.linalg.norm(p - q) for q in d.points) < poses.NEAR and d.name.endswith(("Arm", "UpLeg")) and not d.name.endswith("ForeArm"):
                continue
            d.points.append(p)
            d.shapes.append(off * book.masks[k][:, None])
            d.labels.append(name)
    rows, data, shapes, about = [], [], [], []
    at = 0
    for d in book.drivers.values():
        if not d.shapes:
            continue
        P = np.array(d.points)
        B = mix(P, d.round)
        rows.append(record([("u", [top.at[d.start], top.at[d.bone], len(P), at, len(shapes)]), ("f", [d.roll, d.round, d.side]), ("f", [*d.axis, 0]), ("f", d.middle)]))
        block = np.r_[P.ravel(), B.ravel()]
        data.append(block)
        at += len(block)
        for s, l in zip(d.shapes, d.labels[1:]):
            shapes.append(s)
            about.append(dict(joint=d.name, pose=l))
    for team in TEAMS:
        off = load("work " + " ".join(team))["offset"].astype(float)
        facts.append(("work " + " ".join(team), *load("work " + " ".join(team))["facts"]))
        # Each piece of skin goes with the muscle nearest to it.
        near = {}
        for m in team:
            for s in range(2):
                k = KINDS.index(m)
                near[m, s] = smooth(top, ((lay.kind == k) * lay.pull).sum(1) * ((ch.sub.x[:, 0] < 0) == bool(s)), 14) + 1e-7
        total = sum(near.values())
        for (m, s), v in near.items():
            shapes.append(off * (v / total)[:, None] * np.clip(total * 40, 0, 1)[:, None])
            about.append(dict(muscle=KINDS.index(m) + s * len(KINDS), name=("Left ", "Right ")[s] + m))
    start, points, moves, free = [0], [], [], 1 - rig.ends(ch)[0][:, None]
    for i, s in enumerate(shapes):
        s = smooth(top, s, 1, 0.6) * free
        big = np.linalg.norm(s, axis=1)
        use = np.flatnonzero(big > 1.2e-4)
        points.append(use)
        moves.append(s[use].astype(np.float32))
        start.append(start[-1] + len(use))
        about[i] |= dict(at=i, most_mm=round(1000 * float(big.max()), 1), points=len(use))
    tables = dict(shape_start=np.array(start, np.uint32), shape_point=np.concatenate(points).astype(np.uint16), shape_move=np.concatenate(moves), driver=np.array(rows), driver_data=np.concatenate(data).astype(np.float32))
    return dict(tables=tables, about=about, facts=facts)


def weigh(d, p: np.ndarray) -> np.ndarray:
    P = np.array(d.points)
    near = np.r_[np.sqrt(((P - p) ** 2).sum(1) + d.round**2), 1]
    return np.clip(mix(P, d.round) @ near, -0.35, 1.25)
