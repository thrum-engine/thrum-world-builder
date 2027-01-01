"""One film, from pictures to a body that follows it. The same steps for every film; nothing is set by hand for one of them.

What the film shows is kept in its folder (seen.npz, floor.npy), what follows for one character in a folder of that character inside it.
"""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import floor, gait, look
from .clip import cycle_length, natural_rate, runs
from .follow import RAD, THICK, Follow, Found
from .gait import SEEN
from .rig import FINGERS, SIDES, Body
from .recording import measurement, writing
from .solve import GROW


def see(path: Path, home: Path, log=print, **more) -> tuple[dict, dict]:
    """What the film shows and where its floor is, looked at once and kept."""
    home.mkdir(parents=True, exist_ok=True)
    seen, first = look.look(path, home / "seen.npz", log=log, **more), home / "floor.npy"
    known = np.load(first, allow_pickle=True).item() if first.is_file() else None
    source = str(seen["recording"])
    if known is not None and known.pop("recording", None) != source:
        known = None
    if known is None or "drift" not in known and shutil.which("ffmpeg"):
        rgb, _ = look.film(path)
        known = {**(known if known is not None else floor.read(rgb[0]) or {}), **floor.drift(rgb)}
        if measurement(path) != source:
            raise RuntimeError(f"{path.name} changed while the floor was being measured")
        with writing(first) as stream:
            np.save(stream, dict(known, recording=source), allow_pickle=True)
    return seen, known


def fingers(path: Path, home: Path, body: Body, *, belt: bool = False, log=print) -> None:
    """A film that has been read, once more for its fingers alone: everything else stays as it is."""
    own = home / body.who
    q, now = dict(np.load(own / "found.npz")), Found.load(own / "found.npz")
    seen, ground = see(path, home, log)
    f, lo = Follow(body, seen, belt=belt, log=log), int(q["lo"])
    f.start(ground)
    if lo or len(now.th) != f.F:
        f.trim(lo, lo + len(now.th))
    just = torch.tensor([any(k in n for k in FINGERS) for n in sorted(f.m.slot, key=f.m.slot.get)])
    was = now.th.clone()
    for _ in range(12):
        now, rep = f.step(now, hands=1.0, far=24, curl=1.0, just=just)
    log(f"[track] fingers: {rep['hands_px']:.2f} px, moved by {float((now.th - was)[:, just].abs().mean() / RAD):.0f} degrees, everything else by {float((now.th - was)[:, ~just].abs().max() / RAD):.3f}")
    np.savez(own / "found.npz", **{**q, "th": now.th.numpy()})
    sure = dict(np.load(own / "sure.npz"))
    new, i = f.step(now, hands=SEEN["hands"], curl=SEEN["curl"], only=True).H0.numpy().astype(np.float32), just.numpy()
    sure["own"][:, i, :], sure["own"][:, :, i] = new[:, i, :], new[:, :, i]
    np.savez(own / "sure.npz", **sure)


def track(path: Path, home: Path, body: Body, *, belt: bool = False, still: bool = False, lo: int = 0, hi: int | None = None, like: gait.Walked | None = None, log=print, stamp: str = "") -> tuple[Follow, Found]:
    """`like` is another film of the same person doing the same, already read: it tells what this one does not show."""
    own = home / body.who
    own.mkdir(parents=True, exist_ok=True)
    seen, ground = see(path, home, log)
    log("[track] floor:", {k: round(v, 2) if isinstance(v, float) else v for k, v in ground.items() if k != "drift"})
    f = Follow(body, seen, belt=belt, log=log)
    now, t0 = f.start(ground), time.time()
    if still:  # one picture shown for a while: nobody in it is falling, however short it is
        f.rate = 0.05

    def go(n, label, most=None, **k):
        nonlocal now
        for i in range(most or n):
            now, rep = f.step(now, **k)
            if i + 1 >= n and rep["step_deg"] < 0.7:
                break
        log(f"[track] {label} {time.time() - t0:.0f} s", {a: (round(b, 2) if isinstance(b, float) else b) for a, b in rep.items() if a != "cost"}, "cost", {a: round(b) for a, b in rep["cost"].items()})

    go(8, "joints in depth", deep=1.0, marks=0.3, free=1e-3, most=40)
    go(5, "joints", curl=1.0, deep=0.2, marks=1.0, hands=0.2, far=60, free=0.3, face=0.3)
    if not belt and not still:
        f.seat.find(f.grounded(f.m.pose(now.th, now.grow)), f.fps)
    go(4, "outline from afar", curl=1.0, deep=0.05, marks=0.6, outline=0.15, reach=45, soft=6, free=0.6, hands=0.3, far=40, face=0.6)
    go(5, "outline", curl=1.0, deep=0.02, marks=0.25, outline=0.25, reach=22, soft=4, free=1.0, hands=0.4, far=24, face=1.0, apart=0.3)
    now.save(own / "free.npz")
    if lo or hi:
        f.trim(lo, hi or f.F)
        now.th, now.size = (q[lo : hi or len(q)] for q in (now.th, now.size))
    def stand(level, last=False):
        if like:
            gait.lend(f, now, like, log)
            return
        log("[track]", f.plant(now, level, last))
        if not belt and not still and level is not None:
            log("[track]", f.seat.find(f.grounded(f.m.pose(now.th, now.grow)), f.fps) or "nobody sits here")
            f.balance.held = f.seat.carried(f.fps)
            if fall := f.balance.slow(f.grounded(f.m.pose(now.th, now.grow)), f.planted, f.fps):
                f.rate = fall["rate"]
                log("[track] she falls", fall)
        if still:  # and he stands on both his feet
            f.planted[:], f.when = True, np.ones_like(f.when)

    stand(None)
    if belt and not like:
        gait.unhide(f, now, log)
    go(6, "feet found", curl=1.0, deep=0.02, marks=0.2, outline=0.25, reach=20, soft=4, free=1.0, hands=1.0, face=1.0, apart=1.0, contact=0.05)
    stand(0.025)

    def pace():
        speed, long = float(now.belt.norm()), cycle_length(now.th.numpy()) / f.fps
        f.rate = natural_rate(speed, long, body.v[:, 1].max(), runs(f.planted))
        log(f"[track] {speed:.2f} m/s and {long:.2f} s a cycle: the film runs {f.rate:.2f} times too slow for somebody this tall who {'runs' if runs(f.planted) else 'walks'}")

    def strides():
        """Somebody who walks through the room: how much too slow the film runs, from the length and the time of her steps."""
        P = f.grounded(f.m.pose(now.th, now.grow))["P"].numpy()[:, :, [0, 2]]
        if like or still or np.linalg.norm(P[-1, body.at["Hips"]] - P[0, body.at["Hips"]]) < 0.2:
            return
        lands = sorted((int(t), i, P[t, body.at[s + "Foot"]]) for i, s in enumerate(SIDES) for t in np.flatnonzero(np.diff(f.planted[:, 3 * i : 3 * i + 3].any(1).astype(int)) == 1) + 1)
        steps = [(np.linalg.norm(b[2] - a[2]), (b[0] - a[0]) / f.fps) for a, b in zip(lands[:-1], lands[1:]) if a[1] != b[1] and np.linalg.norm(b[2] - a[2]) > 0.3]
        if steps:
            long, takes = np.median(steps, axis=0)
            f.rate = natural_rate(long / takes, 2 * takes, body.v[:, 1].max(), most=5.0)
            log(f"[track] she walks through the room: steps of {long:.2f} m in {takes:.2f} s, so the film runs {f.rate:.2f} times too slow")
            return
        # One step only: a foot is in the air for 0.43 s when somebody of this height sets off or comes to a stop.
        air = [(b - a) / f.fps for i in (0, 1) for c in [np.r_[1, f.planted[:, 3 * i : 3 * i + 3].any(1).astype(int), 1]] for a, b in zip(np.flatnonzero(np.diff(c) == -1), np.flatnonzero(np.diff(c) == 1)) if a > 0 and b < f.F and np.linalg.norm(P[b, body.at[SIDES[i] + "Foot"]] - P[a, body.at[SIDES[i] + "Foot"]]) > 0.25]
        if air:
            f.rate = float(np.clip(np.median(air) / (0.43 * (body.v[:, 1].max() / 1.66) ** 0.5), 1.0, 5.0))
            log(f"[track] she walks through the room: a foot is in the air for {np.median(air):.2f} s, so the film runs {f.rate:.2f} times too slow")

    if belt:
        pace()
    else:
        strides()
    go(5, "feet down", curl=1.0, deep=0.01, marks=0.1, outline=0.25, reach=16, soft=3, free=1.0, hands=1.0, face=1.0, apart=1.0, contact=0.5, balance=1.0 if belt else 5.0)
    stand(0.012, last=True)
    if belt:
        pace()
    else:
        strides()
    if not belt and not still and (found := f.touch.find(f.grounded(f.m.pose(now.th, now.grow)), f.fps)):
        log("[track] touches herself:", found)
    go(8, "feet still", curl=1.0, most=30 if f.F < 30 else 12, deep=0.01, marks=0.06, outline=0.25, reach=12, soft=3, free=1.0, hands=1.0, face=1.0, apart=1.0, contact=1.0, balance=3.0 if belt else 15.0)
    now.save(own / "found.npz", solution=stamp, recording=seen["recording"], lo=lo, planted=f.planted, stands=f.planted.astype(float) if like else f.when, rate=f.rate, pivot=body.pivot, build=body.build, sha=body.sha, way=np.zeros((f.F, 2)) if f.way is None else f.way.numpy(), **({"at": f.at} if like else {}), **({"seated": f.seat.on, "seat": f.seat.high} if f.seat.on is not None else {}))
    np.savez(own / "sure.npz", **f.evidence(now, **SEEN))
    c = now.cam.numpy()
    log(f"[track] camera {np.exp(c[0]):.0f} px long, {c[1]:.2f} m high, {c[2] / RAD:.1f} down, {c[3] / RAD:.2f} askew, body {-float(now.th[:, 2].mean()):.2f} m away; ground {now.belt.numpy().round(3)}; lengths", dict(zip(GROW, (now.grow.numpy() * 100).round(1).tolist())), "build and cloth, mm:", {k: round(float(v) * 1000) for k, v in zip(THICK, now.thick)})
    log("[track] weight:", f.balance.judge(f.grounded(f.m.pose(now.th, now.grow)), f.planted, f.fps * f.rate))
    for i, k in enumerate(f.feet.names):
        r = np.flatnonzero(np.diff(np.r_[0, f.planted[:, i].astype(int), 0]))
        log(f"[track] {k:10s} stands", " ".join(f"{a + lo}-{b + lo}" for a, b in zip(r[::2], r[1::2])))
    return f, now


if __name__ == "__main__":
    import sys

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    path, home, who = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    a = dict(x.split("=") for x in sys.argv[4:])
    track(path, home, Body(who), belt=a.get("belt") == "1", still=a.get("still") == "1", lo=int(a.get("lo", 0)), hi=int(a["hi"]) if "hi" in a else None)
