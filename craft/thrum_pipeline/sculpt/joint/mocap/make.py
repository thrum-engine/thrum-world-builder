"""Clips for the page.

    python -m thrum_pipeline.sculpt.joint.mocap.make <solved folder> <who> <Clip> kind=cycle [rate=1.1 cycles=3 also=<solved folder>,…]    from a film that `track` has solved,
                                                                                                                                          helped by others of the same movement
    python -m thrum_pipeline.sculpt.joint.mocap.make join <who> walk=<solved folder> [still=<solved picture>] [idle=<…/Idle.npz>]     standing, starting and stopping around a walk
"""

from __future__ import annotations

import json
import re
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from ....contract import ROOT
from . import bridge, gait
from .acting import face_of, filmed_smile
from .apart import Apart
from .balance import Balance, flights
from .clip import OUT, RAD, RATE, Take, cycle_length, judge, loop, natural_rate, once, paced, runs, settle, turned, write
from .feet import Feet
from .follow import Found
from .landing import able, airborne, land, lower
from .lay import Lay
from .rig import HOME, SIDES, Body
from .seat import Seat
from .solve import D, GROW, Camera, Moves
from .touch import Touch


def make(home: Path, body: Body, name: str, kind: str, *, rate: float | None = None, cycles: int | None = None, also: tuple[Path, ...] = (), hold: float = 0.0, log=print) -> Take:
    """A clip from a film that `track` has solved for this body (`home`: <film>/<character>).

    cycle   somebody who goes on and on: several steps of the film, cut where they close best, at the speed a person of this height has
    still   somebody who stays where she is, in a film that ends on its first picture: the whole film, round and round
    act     something with a beginning and an end; `hold` seconds more at its end, in which she only breathes
    """
    m = Moves(body)
    d, now = np.load(home / "found.npz"), Found.load(home / "found.npz")
    fps, size = float(np.load(home.parent / "seen.npz")["fps"]), [int(v) for v in np.load(home.parent / "seen.npz")["size"]]
    th, on, belt = now.th.numpy().copy(), d["planted"], now.belt.numpy()
    if "way" in d.files:  # the camera went along
        th[:, [0, 2]] -= d["way"]
    when = d["stands"] if "stands" in d.files else None
    feet, apart = Feet(body, m), Apart(body, m)
    weight = Balance(body, m, feet)
    F = len(th)
    free = Found.load(home / "free.npz") if (home / "free.npz").is_file() else now
    stir = weight.stir(m.pose(free.th, free.grow), fps)
    if kind == "cycle":
        th = gait.together([gait.Walked.load(h) for h in (home, *also)], body, m, feet.names, log=log)
        head, at = np.arctan2(-belt[0], -belt[1]), (th[:, 0].mean(), th[:, 2].mean())
        # Whoever goes on and on faces the way she goes. A film may draw her turned a little towards the camera while the ground runs straight past.
        aside = facing(m, turned(th, -head, at), on)
        log(f"[make] hips, chest and feet are turned {np.degrees(aside):.1f} degrees away from the way she goes in the film")
        head += aside
        w = turned(th, -head, at)
        T = cycle_length(w)
        speed = float(np.linalg.norm(belt))
        natural = natural_rate(speed, T / fps, body.v[:, 1].max(), runs(on))
        r = rate or natural
        weight.bounce(stir * r * r)
        log(f"[make] {T / fps:.2f} s a cycle at {speed:.2f} m/s in the film; natural for {speed * T / fps / 2:.2f} m steps would be {natural:.2f} times as fast; plays at {r:.2f}: {speed * r:.2f} m/s, {120 * r / (T / fps):.0f} steps a minute")
        one, stand, notes = loop(w, on, fps, r, cycles, when=when)
        one[:, 0] -= one[:, 0].mean()
        one[:, 2] -= one[:, 2].mean()
        take = Take(one, float(RATE), stand, np.array([0.0, -speed * r]), True, notes)
        got = settle(m, take, feet, apart, weight, log=log)
    else:
        got, notes, head, at, r, clock, touch = action(
            m, feet, apart, weight, th, on, fps, when, kind, rate, hold, d,
            m.pose(now.th, now.grow) if kind == "act" else None, log)
    got = finish_take(m, feet, apart, weight, got, touch if kind == "act" else None, log)
    keep(home, name, got)
    cam, R = Camera(size, now.cam), Rotation.from_euler("y", -head).as_matrix()
    g = lambda a: (R @ a.numpy()).tolist()
    lo = int(d["lo"]) + notes.get("from", 0.0)
    more = {"clock": clock.round(3).tolist()} if kind == "act" and clock is not None else {}
    (home / f"{name}.json").write_text(json.dumps(more | {"rate": r, "fps": fps, "head": float(head), "from": lo, "to": lo + notes.get("length", F - 1), "loop": got.loop, "notes": got.notes,
                                                   "camera": {"position": (R @ (cam.at.numpy() - [at[0], 0, at[1]])).tolist(), "right": g(cam.r), "up": g(cam.u), "back": g(-cam.f), "fov_y": float(np.degrees(2 * np.arctan(size[1] / 2 / float(cam.long)))), "aspect": size[0] / size[1]}}))
    log("[make]", got.notes)
    return got


def launch_clock(original, contact, share):
    """Shorten the corrected flights, preserving their positions on the exposure clock."""
    # The first pass has already taken out the camera's slow motion.
    # Work in the same 60 Hz samples for the ballistic estimate, height
    # adjustment and support, then map them back to capture exposures once.
    sample = paced(contact, RATE, 1., share)
    clock = np.interp(sample, np.arange(len(original)), original)
    return clock, contact[np.floor(sample + .5).astype(int)]


def action(m, feet, apart, weight, th, on, fps, when, kind, rate, hold, d, original, log):
    """Plan a standing loop or complete action from a time-aligned pose track.

    Shared by fixed-camera multi-view recordings and the earlier moving camera
    reader. Contact and touch constraints must survive either measurement path.
    """
    body, F = m.body, len(th)
    r = rate or (float(d["rate"]) if kind == "act" and flights(on) else 1.0)
    weight.leap = 0.08 if kind == "act" and flights(on) else 0.12
    clock = paced(on, fps, r) if kind == "act" and r > 1.35 and flights(on) else None
    of_film = lambda n: np.linspace(0, F - 1, n) if clock is None and not hold else np.minimum(np.arange(n) * fps * r / RATE, F - 1) if clock is None else np.r_[clock, np.full(max(0, n - len(clock)), F - 1.0)][:n]
    head = float(np.median(th[: max(1, F // 8), 3])) if kind == "act" else float(np.median(th[:, 3]))
    at = (float(np.median(th[: max(1, F // 8), 0])), float(np.median(th[: max(1, F // 8), 2])))
    w = turned(th, -head, at)
    if kind == "still":
        one, stand, notes = loop(w, on, fps, r, length=float(F - 1), when=when)
    else:
        if clock is not None:
            log(f"[make] the film shows her {r:.2f} times too slowly in the air: {(F - 1) / fps:.2f} s of it become {(len(clock) - 1) / RATE:.2f} s")
        one, stand, notes = once(w, on, fps, r, when, clock)
        if flights(stand):
            stand = airborne(m, weight, one, stand, float(RATE), 1 / fps / r, log)
        share = able(m, weight, one, stand, float(RATE)) if clock is not None else []
        if share and min(share) < 0.95 and len(share) == len(flights(stand)):
            clock, stand = launch_clock(clock, stand, share)
            one, _, notes = once(w, on, fps, r, when, clock)
            one = lower(m, weight, one, stand, float(RATE), share)
            notes["jumps_as_high_as_filmed"] = [round(q, 2) for q in share]
            log("[make] nobody jumps that high from there; of the height in the film stay", ", ".join(f"{q:.2f}" for q in share))
        if hold:
            n = int(hold * RATE)
            q = np.resize(quiet(body), (n, one.shape[1]))
            t = np.linspace(0, hold, n)[:, None].clip(0, 1)
            one = np.vstack([one, one[-1] + (q - q[0]) * t * t * (3 - 2 * t)])
            stand = np.vstack([stand, np.ones((n, stand.shape[1]), bool)])
    seated = None
    if "seated" in d:  # what carries her while she sits, at the height it has under our own body
        seated = np.interp(of_film(len(one)), np.arange(F), d["seated"].astype(float)) > 0.5
    take = Take(one, float(RATE), stand, np.zeros(2), kind == "still", notes, seated, 0.0 if seated is None else high(m, feet, one, seated, float(d["seat"]), log))
    touch = Touch(body, m)
    if kind == "act" and (found := touch.keep(original, of_film(len(one)), fps)):
        log("[make] touches herself:", found)
        notes["touches"] = found
    got = settle(m, take, feet, apart, weight, heavy=5.0 if kind == "still" else 2.0, touch=touch, log=log)
    return got, notes, head, at, r, clock, touch


def finish_take(m, feet, apart, weight, got, touch, log):
    if flights(got.planted, 3) and seated_never(got):
        got = land(m, weight, got, log)
        got.notes |= judge(m, got, feet, apart, weight)
    got = Lay(m.body, m)(got, {s: touch.on[s].copy() for s in SIDES} if touch is not None else None, log=log)
    return got


def facing(m: Moves, th: np.ndarray, on: np.ndarray) -> float:
    """Which way somebody faces over all her steps, as an angle from +z: hips, chest and the feet that stand."""
    p, at = m.pose(torch.as_tensor(th), torch.zeros(len(GROW), dtype=D)), m.body.at
    G, P = p["G"].numpy(), p["P"].numpy()
    ways = [G[:, at[b]][:, :, 2] for b in ("Hips", "Spine2")]
    feet = [(P[k, at[s + "ToeBase"]] - P[k, at[s + "Foot"]]).mean(0) for i, s in enumerate(("Left", "Right")) for k in [on[:, 3 * i + 1]] if k.any()]
    ways = [w.mean(0) for w in ways] + ([np.mean([f / np.linalg.norm(f) for f in feet], 0)] if feet else [])
    ways = [w[[0, 2]] / np.linalg.norm(w[[0, 2]]) for w in ways]
    return float(np.arctan2(*np.mean(ways, 0)))


def high(m: Moves, feet: Feet, th: np.ndarray, seated: np.ndarray, film: float, log=print) -> float:
    """How high a seat has to be for somebody of these lengths to sit on it as the person in the film did, thighs as level and feet on the floor. Metres."""
    if not np.any(seated):
        return film
    p, chair = m.pose(torch.as_tensor(th), torch.zeros(len(GROW), dtype=D)), Seat(m.body, m)
    chair.on = seated
    rests = chair.carried(RATE) > 0.98
    own = float(np.median((chair.joints(p) - feet.where(p)[..., 1].min(1).values.numpy())[rests])) - chair.under
    log(f"[make] the seat is {film * 100:.1f} cm high in the film and {own * 100:.1f} cm for legs of her own length")
    return own


def seated_never(take: Take) -> bool:
    return take.seated is None or not np.any(take.seated)


def sits(name: str) -> dict[str, dict]:
    """The three clips of a chair, and what the page has to know about each."""
    return {name: {"into": name + "Down", "outof": name + "Up"}, name + "Down": {"hidden": True, "then": name}, name + "Up": {"hidden": True, "then": "Idle"}}


def sit(body: Body, home: Path, name: str, whole: Take, log=print) -> dict[str, Take]:
    """Sitting down, sitting and standing up out of one film: the act before and after the quiet part as it was filmed, and between them a rest that breathes and never ends."""
    m = Moves(body)
    feet, apart, lay = Feet(body, m), Apart(body, m), Lay(body, m)
    weight = Balance(body, m, feet)
    fps, on = int(whole.fps), np.flatnonzero(whole.seated)
    # Quiet is where joints turn slowest, away from both ends of the sitting.
    turn = np.degrees(np.abs(np.gradient(whole.th[:, 3:], axis=0)) * fps).max(1)
    slow = np.convolve(turn, np.ones(fps // 2) / (fps // 2), "same")
    a, b = on[0] + fps // 4, on[-1] - fps // 4
    calm_ = np.flatnonzero(slow[a:b] < max(12.0, 1.6 * slow[a:b].min())) + a
    a, b = int(calm_[0]), int(calm_[-1])
    log(f"[make] sits from {on[0] / fps:.2f} to {on[-1] / fps:.2f} s, quietly from {a / fps:.2f} to {b / fps:.2f} s")
    breath = quiet(body)
    legs = [i for n, i in m.slot.items() if any(s in n for s in ("Leg", "Foot", "Toe"))]
    breath = breath - breath.mean(0)
    breath[:, [0, 1, 2, *legs]] = 0
    every, rest = 5, np.median(whole.th[a:b], 0)
    few = Take((rest + breath)[::every], fps / every, np.ones((len(breath[::every]), len(feet.names)), bool), np.zeros(2), True, {}, np.ones(len(breath[::every]), bool), whole.seat)
    # Arms and hands were laid in the whole film: trunk, legs and seat find their places here, and the arms come along as they were.
    lies, arms = lay.lying(whole), lay.gives > 0
    got = settle(m, few, feet, apart, weight, heavy=1.0, rounds=14, log=log)
    got.th[:, arms] = few.th[:, arms]
    n = len(got.th)
    still = Take(CubicSpline(np.arange(n + 1) * every, np.vstack([got.th, got.th[:1]]), bc_type="periodic")(np.arange(n * every)), whole.fps, np.ones((n * every, len(feet.names)), bool), np.zeros(2), True, got.notes, np.ones(n * every, bool), whole.seat)
    still = lay(still, {s: np.full(n * every, bool(lies[s][(a + b) // 2])) for s in SIDES}, laid=True, log=log)
    out = {name: still}
    w = int(0.8 * fps)
    ease = np.arange(w + 1)[:, None] / w
    ease = ease * ease * (3 - 2 * ease)
    # Nobody knows what came before the first picture or after the last, so there a film is read worst. Both acts begin and end where she stands still.
    P = m.pose(torch.as_tensor(whole.th), torch.zeros(len(GROW), dtype=D))["P"].numpy()
    fast = sum(k * np.linalg.norm(np.gradient(P[:, body.at[n]], 1 / fps, axis=0), axis=1) for n, k in (("Hips", 1.0), ("Head", 0.5), ("LeftHand", 0.15), ("RightHand", 0.15)))
    fast = np.convolve(np.pad(fast, fps // 6, mode="edge"), np.ones(2 * (fps // 6) + 1) / (2 * (fps // 6) + 1), "valid")
    s0, e0 = int(np.argmin(fast[: int(1.3 * fps)])), len(fast) - 1 - int(np.argmin(fast[::-1][: int(1.6 * fps)]))
    log(f"[make] stands still at {s0 / fps:.2f} and at {e0 / fps:.2f} of {len(fast) / fps:.2f} s, {fast[s0]:.3f} and {fast[e0]:.3f} m/s")
    way, soft = CubicSpline(np.arange(len(whole.th)), whole.th), 0.6 * fps
    for part, lo, hi, ends in ((name + "Down", s0, a, (False, True)), (name + "Up", b, e0, (True, False))):
        # Somebody who sits quietly comes to rest, and gets going again: there the film runs slower and slower, or picks up its speed.
        q = np.arange(int(np.ceil(hi - lo + soft / 2)) + 1.0)
        q = np.where(q < soft, soft * ((q / soft) ** 3 - (q / soft) ** 4 / 2), q - soft / 2).clip(0, hi - lo)
        at = hi - q[::-1] if ends[1] else lo + q
        cut, th = np.round(at).astype(int), way(at)
        if ends[1]:  # it ends in the very pose in which the rest begins
            th[-w - 1 :] += ease * (still.th[0] - th[-1])
        else:
            th[: w + 1] += ease[::-1] * (still.th[0] - th[0])
        t = Take(th, whole.fps, whole.planted[cut], np.zeros(2), False, {}, whole.seated[cut], whole.seat)
        t = settle(m, t, feet, apart, weight, heavy=2.0, ends=ends, log=log)
        t.th[:, arms] = th[:, arms]
        out[part] = lay(t, {s: lies[s][cut] for s in SIDES}, ends, laid=True, log=log)
    chair, place = Seat(body, m), []
    for t in out.values():  # one seat for all three
        chair.on = t.seated
        place.append(chair.block(m.pose(torch.as_tensor(t.th), torch.zeros(len(GROW), dtype=D)), t.seat))
    for k, t in out.items():
        t.notes["place"] = {"front": min(q["front"] for q in place), "x": place[0]["x"]}
        keep(home, k, t)
        log("[make]", k, f"{len(t.th) / fps:.2f} s", t.notes)
    return out


def keep(home: Path, name: str, take: Take) -> None:
    more = ({} if take.seated is None else {"seated": take.seated, "seat": take.seat}) | ({} if take.bare is None else {"bare": take.bare})
    take.notes.setdefault("press", 2)  # millimetres that the lowest skin of a standing foot is asked to lie under the floor
    np.savez(home / f"{name}.npz", th=take.th, planted=take.planted, ground=take.ground, loop=take.loop, fps=take.fps, notes=json.dumps(take.notes), **more)


def kept(home: Path, name: str) -> Take:
    d = np.load(home / f"{name}.npz")
    has = lambda k: d[k] if k in d.files else None
    return Take(d["th"], float(d["fps"]), d["planted"], d["ground"], bool(d["loop"]), json.loads(str(d["notes"])), has("seated"), float(d["seat"]) if "seat" in d.files else 0.0, has("bare"))


def quiet(body: Body, clip: str = "Idle") -> np.ndarray:
    """The angles of a clip that the character was published with (samples at 60 a second × unknowns)."""
    cache = HOME / "body" / f"{body.who}_{clip}.npz"
    if not cache.is_file() or str(np.load(cache)["sha"]) != body.sha:
        from ..motion_check import Glb, Mover

        g = Mover(Glb(ROOT / "web/public/actors" / body.who / "character.glb"))
        q, t = g.clip(clip)
        h = body.at["Hips"]
        np.savez(cache, sha=body.sha, th=np.column_stack([t[:, h], np.unwrap(Rotation.from_quat(q[:, h]).as_euler("YXZ"), axis=0), body.angles(q)])[:-1])
    return np.load(cache)["th"]


def stand(body: Body, m: Moves, feet: Feet, apart: Apart, weight: Balance, still: Path | None = None, every: int = 5, log=print) -> Take:
    """Somebody who stands: as a picture shows them (`still`, solved by `track … still=1`), with the breath and the small sway of the published clip."""
    th = quiet(body)
    if still:
        a = np.load(still / "found.npz")["th"].mean(0, keepdims=True)
        th = turned(a, -float(a[0, 3]), (float(a[0, 0]), float(a[0, 2]))) + th - th.mean(0)
    few = Take(th[::every], RATE / every, np.ones((len(th[::every]), len(feet.names)), bool), np.zeros(2), True, {})
    got = settle(m, few, feet, apart, weight, heavy=5.0, rounds=14, log=log)
    n = len(got.th)
    way = CubicSpline(np.arange(n + 1) * every, np.vstack([got.th, got.th[:1]]), bc_type="periodic")
    return Take(way(np.arange(n * every)), float(RATE), np.ones((n * every, len(feet.names)), bool), np.zeros(2), True, got.notes)


def join(body: Body, home: Path, walk: str = "Walk", idle: Path | None = None, still: Path | None = None, began: Path | None = None, ended: Path | None = None, log=print, *, shelf: list[dict] | None = None) -> dict[str, Take]:
    """Standing, the way into the walk and the way out of it, all on this body. `idle` is the file of a filmed one, `still` a solved picture; `began` and `ended` are solved films
    of this person getting going and coming to a stop, and without them both ways are planned."""
    m = Moves(body)
    feet, apart = Feet(body, m), Apart(body, m)
    weight = Balance(body, m, feet)
    lay = Lay(body, m)
    rest = kept(idle.parent, idle.stem) if idle else lay(stand(body, m, feet, apart, weight, still, log=log), log=log)
    w = bridge.Walk(kept(home, walk), feet.names)
    a, leave = bridge.begin(m, feet, apart, weight, rest.th[0], w, bridge.Filmed.load(began), log=log) if began else bridge.start(m, feet, apart, weight, rest.th[0], w, log=log)
    more = "" if walk == "Walk" else walk
    out = {} if idle else {"Idle": (rest, {})}
    films = {"Start" + more: began}
    out["Start" + more] = (lay(a, ends=(True, True), log=log), dict(hidden=True, leave=round(leave, 4), then=walk, blend=0.25))
    terminal = bridge.Filmed.load(ended) if ended else None
    for name, stride, meta in w.exits("Stop" + more):
        if terminal is None:
            b, enter = bridge.stop(m, feet, apart, weight, rest.th[0], stride, log=log)
        else:
            b, enter = bridge.end(m, feet, apart, weight, rest.th[0], stride, terminal, log=log)
        films[name] = ended
        out[name] = (lay(b, ends=(True, True), log=log), dict(hidden=True, enter=enter, then="Idle", blend=0.25, **meta))
    for name, (take, extra) in out.items():
        between(body, m, home, name, take, extra, f"out of {films[name].parent.name}, on into the clips of this person" if films.get(name) else "between the clips of this person" if extra else f"from a picture, {still.parent.name}" if still else "from the clip of the published character", shelf=shelf)
    return {k: v[0] for k, v in out.items()}


def between(body: Body, m: Moves, home: Path, name: str, take: Take, row: dict, how: str, *, shelf: list[dict] | None = None) -> None:
    """Keeps and publishes a clip that no film shows by itself, together with what the page has to know about it."""
    take.notes["row"], take.notes["made"] = row, how
    keep(home, name, take)
    write(body, m, take, name, {"made": how}, shelf=shelf, **row)


def gaits(body: Body, homes: dict[str, Path], only: tuple[str, ...] = (), log=print, *, shelf: list[dict] | None = None) -> None:
    """From every gait into every other, over three steps. `homes`: where the solved clip of each lies; `only`: those pairs in which one of these takes part."""
    m = Moves(body)
    feet, apart = Feet(body, m), Apart(body, m)
    lay = Lay(body, m)
    loops = {k: bridge.Walk(kept(h, k), feet.names) for k, h in homes.items() if (h / f"{k}.npz").is_file()}
    for a in loops:
        for b in loops:
            if a == b or only and not {a, b} & set(only):
                continue
            weight = Balance(body, m, feet)
            leaps = [bool(flights(loops[k].take.planted, 3)) for k in (a, b)]
            weight.bounce(0.7 if any(leaps) else 0.2)
            for name, stride, meta in loops[a].exits(f"{a}To{b}"):
                take, enter, leave = bridge.change(m, feet, apart, weight, stride, loops[b], log=log)
                if flights(take.planted, 3):
                    falls = [-loops[k].take.notes["landing"]["falls_m_s"] for k in (a, b) if "landing" in loops[k].take.notes]
                    take = land(m, weight, take, log, max(falls, default=None))
                    take.notes |= judge(m, take, feet, apart, weight)
                take = lay(take, ends=(True, True), log=log)
                between(body, m, homes[a], name, take, dict(hidden=True, enter=enter, leave=round(leave, 4), then=b, blend=0.2, **meta), "between two gaits of this person", shelf=shelf)
                log(f"[make] {a} to {b}: {len(take.th) / RATE:.2f} s", take.notes["speed"])


def spoken(film: str) -> dict:
    """For a film that was drawn to one of the page's own recordings: which line in which voice, and how many seconds of it pass before the recording begins. The
    page then plays it whenever that line is spoken, on the clock of the sound."""
    f = HOME.parent / "speech/say" / f"{re.sub(r'_s[0-9]+$', '', film)}.json"  # _s2: a second take of the same line
    if not f.is_file():
        return {}
    d = json.loads(f.read_text())
    return {"line": d["take"]["id"], "voice": d["take"]["voice"], "before": d["before"], "hidden": True}


def settles(body: Body, take: Take) -> float | None:
    """From when in a film of standing she goes over to one leg, seconds: somebody who has just come to a stand goes on from there. She begins in the middle, still."""
    m = Moves(body)
    P = m.pose(torch.as_tensor(take.th), torch.zeros(len(GROW), dtype=D))["P"].numpy()
    x = P[:, body.at["Hips"], 0] - 0.5 * (P[:, body.at["LeftFoot"], 0] + P[:, body.at["RightFoot"], 0])
    n = int(2 * take.fps)
    far = np.array([np.abs(x[i : i + n] - x[i]).max() if abs(x[i]) < 0.025 and abs(x[i + 6] - x[i]) < 0.003 else 0 for i in range(len(x) - 2 * n)])
    if far.size == 0 or far.max() < 0.03:  # less than three centimetres is no shift of weight
        return None
    return round(float(np.flatnonzero(far > 0.95 * far.max())[-1] / take.fps), 3)


def publish(home: Path, body: Body, name: str, film: str, *, performer: str | None = None, **more) -> dict:
    actor = re.sub(r"-v\d+$", "", body.who)
    performer = performer or actor
    info = json.loads((home / f"{name}.json").read_text())
    if actor == performer and not info.get("paired"):
        more = spoken(film) | more
    if more.get("ease") and (take := kept(home, name)).loop and (at := settles(body, take)) is not None:
        more["settle"] = at
    acting = more.pop("acting", None)
    if actor == performer and not info.get("paired") and (face := face_of(home, name)):
        (OUT / body.who).mkdir(parents=True, exist_ok=True)
        (OUT / body.who / face["row"]["file"]).write_bytes(face["data"])
        more["face"] = face["row"] | {"from": round(info["from"], 3), "rate": round(info["fps"] * info["rate"], 4)}
    elif acting == "smile":
        folder = ROOT / "web/public/lab/expressions" / body.who / "pictures"
        if smile := filmed_smile(home, folder, info):
            more["smile"] = smile
    m, take = Moves(body), kept(home, name)
    prop = more.pop("prop", None)
    if prop == "sphere" and info.get("paired"):
        from .sphere import pick_up

        take, more["ball"] = pick_up(m, take, info, HOME / performer / f"{film}.mp4")
    elif prop == "red_ball" and not info.get("paired"):
        from .ball import pick_up

        source = HOME / performer / f"{film}.mp4"
        take, more["ball"] = pick_up(m, take, info, source, home.parent / "seen.npz")
    elif prop is not None:
        raise ValueError(f"{name}: unknown prop {prop!r}")
    source = {"film": film, "performer": performer, "rate": round(info["rate"], 3)}
    if info.get("paired"):
        source.update(paired=True, views=len(info["cameras"]))
        if "track_sha256" in info:
            source["track_sha256"] = info["track_sha256"]
    return write(body, m, take, name, source, **more)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    a = dict(x.split("=") for x in sys.argv[3:] if "=" in x)
    if sys.argv[1] == "join":
        join(Body(sys.argv[2]), Path(a["walk"]), a.get("clip", "Walk"), Path(a["idle"]) if "idle" in a else None, Path(a["still"]) if "still" in a else None)
    else:
        make(Path(sys.argv[1]), Body(sys.argv[2]), sys.argv[3], a.get("kind", "cycle"), rate=float(a["rate"]) if "rate" in a else None, cycles=int(a["cycles"]) if "cycles" in a else None, also=tuple(Path(p) for p in a["also"].split(",")) if "also" in a else ())
