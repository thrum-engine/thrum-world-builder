"""Everything a character can do, from the films of the person it is. One command for any character:

    python -m thrum_pipeline.sculpt.joint.mocap.fit <actor id> [Clip …] [fresh | look | show]

The person is the id without its version. --performer NAME retargets body movement from another performer.
workspace/studies/motion/<performer>/takes.json lists calibrated multi-view recordings.
The legacy films.json says which older films there are of that person and what each is good
for. A film is read again when the character's body has changed since; `fresh` reads it again anyway. The clips go to the page at once, and what is wrong
with each against its film stands beside it. `look` only looks at the films (`look hands`: again, but only at the hands), which is what needs the detectors; workspace/studies/motion/tools/there.py does the rest
on another machine. `alone`: without the changes from gait to gait, when several gaits are being read at the same time. `show` solves nothing and puts on the page what has been solved.
`lay` reads nothing either: the hands of every clip there is are laid once more, which is what a character needs after her hands have changed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from . import faces, library
from .against import against
from .clip import OUT, listing, put, write
from .gait import Walked
from .lay import Lay
from .make import gaits, join, keep, kept, make, publish, quiet, sit, sits
from .rig import FINGERS, HOME, Body
from .recording import current, measurement, solution
from .seat import bears
from .solve import Moves
from .track import fingers, see, track


GAITS = ("Walk", "Jog", "Run")
ORDER = "Idle Stand Walk Jog Run Hop HopLight Talk SayBoxes SayLetters SayBack SayHelp SayTouch SayBrother SayGooseLaugh Sit".split()  # as the visitor finds them


def same(done: Path, body: Body) -> bool:
    """Was a film read with a body built like this one? New skin, folds or nails do not change what was read; other bones or another girth do. Joints of fingers may move by some
    millimetres: then her hands are laid once more, and no film has to be read again."""
    q = np.load(done)
    if "build" not in q:
        return str(q.get("sha", "")) == body.sha
    if q["pivot"].shape != body.pivot.shape:
        return False
    small = np.array([any(f"Hand{f}" in n for f in FINGERS) for n in body.names])
    return bool((np.abs(q["pivot"] - body.pivot).max(1) < np.where(small, 0.008, 0.001)).all() and np.abs(q["build"] - body.build).max() < 0.004)


def solved(film: Path, body: Body, how: dict, fresh: bool, first: Path | None = None, log=print, hands: bool = False) -> Path:
    """The film as this body does it: the folder that says so. `first` is the folder of another film of the same movement, which helps to read this one."""
    own = HOME / "solve" / film.stem / body.who
    done = own / "found.npz"
    source = measurement(film)
    stamp = solution(source, kind=how["kind"], lo=how.get("lo", 0), hi=how.get("hi"), first=first)
    old = (not (own / "sure.npz").is_file() or not current(done, "solution", stamp)
           or not current(own.parent / "seen.npz", "recording", source) or not same(done, body))
    if fresh or old:
        track(film, own.parent, body, belt=how["kind"] == "cycle", still=how["kind"] == "picture", lo=how.get("lo", 0), hi=how.get("hi"), like=Walked.load(first) if first else None, log=log, stamp=stamp)
    elif hands:
        fingers(film, own.parent, body, belt=how["kind"] == "cycle", log=log)
    return own


def ways(how: dict) -> dict:
    """What films.json says about a clip that the page has to know: `ease`, something small she does while she stands and waits; `hidden`, not in the visitor's list."""
    return {k: how[k] for k in ("ease", "hidden", "acting", "prop") if k in how}


def recordings(who: str, performer: str | None = None) -> tuple[str, dict]:
    """Separate the source of the movement from the rig that will perform it."""
    return library.recordings(HOME, who, performer)


def look(who: str, only: tuple[str, ...] = (), log=print, *, performer: str | None = None, **more) -> None:
    person, films = recordings(who, performer)
    body = Body(who)
    if any("track_sha256" not in row for key, row in films.items() if not only or key in only):
        faces.know(body, log)
    quiet(body)
    for clip, how in films.items():
        for name in (how["film"], *how.get("also", [])):
            if (not only or clip in only) and (HOME / person / f"{name}.mp4").is_file():
                movie = HOME / person / f"{name}.mp4"
                if "track_sha256" in how:
                    from .archive import replay
                    replay(movie, how["kind"], how["track_sha256"])
                    log(f"[fit] checked recording of {clip}, no retracking")
                elif how.get("paired"):
                    from . import plates
                    plates.read(movie, movie.with_suffix(".json"), HOME / "solve" / name, log, kind=how["kind"])
                else:
                    see(movie, HOME / "solve" / name, log, **more)


def _lay(job: tuple[Path, str, Path | None, Path | None]) -> str:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    f, who, first, last = job
    body, said = Body(who), []
    lay, take = Lay(body, Moves(body)), kept(f.parent, f.stem)
    take = lay.meet(replace(take, th=take.th if take.bare is None else take.bare), first and kept(first.parent, first.stem).th[0], last and kept(last.parent, last.stem).th[0])
    if f.stem.endswith("All"):  # a chair: its three clips come out of the whole act again
        keep(f.parent, f.stem, whole := lay(take, log=lambda *a: said.append(" ".join(map(str, a)))))
        sit(body, f.parent, f.stem[:-3], whole, log=lambda *a: None)
        return f"{f.stem} and its clips: " + " ".join(said)
    joined = not take.loop and ("To" in f.stem or (f.stem == "Start" or f.stem.startswith("Stop")))
    keep(f.parent, f.stem, lay(take, ends=(bool(first) or joined, bool(last) or joined), log=lambda *a: said.append(" ".join(map(str, a)))))
    return f"{f.stem}: " + " ".join(said or ["nothing to do"])


def lay(who: str, only: tuple[str, ...] = (), log=print, *, performer: str | None = None) -> None:
    """The hands of every clip that has been solved, once more: those that others begin or end with come first."""
    _, films = recordings(who, performer)
    Body(who)  # reads the character once, before several at a time want to
    files = {f.stem: f for own in dict.fromkeys(HOME / "solve" / how["film"] / who for how in films.values()) for f in sorted(own.glob("*.npz")) if "planted" in (d := np.load(f)).files and "loop" in d.files}
    files = {c: f for c, f in files.items() if not any(c in sits(a[:-3]) for a in files if a.endswith("All"))}
    joins = {"Start": ("Idle", None), "Stop": (None, "Idle")}
    n, t0 = max(1, (os.cpu_count() or 2) // (3 * int(os.environ.get("OMP_NUM_THREADS", 2)))), time.time()
    with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
        for late in (False, True):
            jobs = [(f, who, *(files.get(q) if q else None for q in joins.get(c, (None, None)))) for c, f in files.items() if (c in joins) == late and (not only or c in only)]
            for said in pool.map(_lay, jobs):
                log("[fit]", said)
    log(f"[fit] {who}: hands laid after {time.time() - t0:.0f} s, {n} clips at a time")
    show(who, log, performer=performer)


def show(who: str, log=print, *, performer: str | None = None) -> None:
    """Puts everything that has been solved for this character on the page once more, for example after several machines each brought back a part of it."""
    person, films = recordings(who, performer)
    body = Body(who)
    m = Moves(body)
    index = OUT / who / "clips.json"
    was = {r["name"]: r for r in json.loads(index.read_text())} if index.is_file() else {}
    new: list[dict] = []
    there = {clip: HOME / "solve" / how["film"] / who for clip, how in films.items()}
    for clip, own in there.items():
        if (own / f"{clip}.npz").is_file():
            if films[clip]["kind"] == "sit":
                for part, more in sits(clip).items():
                    write(body, m, kept(own, part), part, {"film": films[clip]["film"], "performer": person}, shelf=new, **more)
            else:
                publish(own, body, clip, films[clip]["film"], performer=person, shelf=new, **ways(films[clip]))
            log(f"[fit] {who} {clip} from {time.strftime('%H:%M', time.localtime((own / f'{clip}.npz').stat().st_mtime))} is on the page")
    for own in dict.fromkeys(there[c] for c in GAITS if c in there):  # what was made between the clips
        for f in sorted(own.glob("*.npz")):
            take = kept(own, f.stem) if f.stem in ("Idle", "Start") or f.stem.startswith("Stop") or "To" in f.stem else None
            r = was.get(f.stem, {})
            if take and ("row" in take.notes or r):
                write(body, m, take, f.stem, {"made": take.notes["made"]} if "made" in take.notes else r["source"], shelf=new, **take.notes.get("row", {k: r[k] for k in ("hidden", "leave", "enter", "then", "blend") if k in r}))
    bears(who, new, OUT, log)
    with listing(OUT / who) as rows:
        for r in new:
            put(rows, r)
        rows.sort(key=lambda r: (ORDER + [r["name"]]).index(r["name"]))


def fit(who: str, only: tuple[str, ...] = (), fresh: bool = False, alone: bool = False, log=print, hands: bool = False, *, performer: str | None = None) -> dict:
    person, films = recordings(who, performer)
    there = {clip: how for clip, how in films.items() if (HOME / person / f"{how['film']}.mp4").is_file()}
    if only and (missing := set(only) - there.keys()):
        raise ValueError(f"Missing motions for {person}: {', '.join(sorted(missing))}")
    body = Body(who)
    path = lambda name: HOME / person / f"{name}.mp4"
    if any("track_sha256" not in row for key, row in there.items() if not only or key in only):
        faces.know(body, log)
    # A complete calibrated library owns its transitions as well as the filmed
    # clips. Keep the last working index live until *all* replacements exist.
    # Explicit clip edits and distributed solves still merge by name.
    complete = not only and not alone and bool(there) and all(h.get("paired") for h in there.values())
    shelf: list[dict] | None = [] if complete else None
    out, t0 = {}, time.time()
    for clip, how in there.items():
        if only and clip not in only:
            continue
        if how.get("paired"):
            from . import stereo
            movie = path(how["film"])
            own = HOME / "solve" / movie.stem / body.who
            take = stereo.pack(body, movie, movie.with_suffix(".json"), own, clip, kind=how["kind"],
                               fresh=fresh or hands, rate=how.get("rate"), cycles=how.get("cycles"),
                               hold=how.get("hold", 0.), log=log, track_sha256=how.get("track_sha256"))
            publish(own, body, clip, how["film"], performer=person, shelf=shelf, **ways(how))
            out[clip] = take.notes
            log(f"[fit] {who} {clip} from synchronized views after {time.time() - t0:.0f} s")
            continue
        own = solved(path(how["film"]), body, how, fresh, log=log, hands=hands)
        if how["kind"] in ("picture", "start", "stop"):  # they show how the person stands, gets going and comes to a stop: see join()
            continue
        also = tuple(solved(path(n), body, {"kind": how["kind"]}, fresh, own, log, hands) for n in how.get("also", []) if path(n).is_file())
        if how["kind"] == "sit":  # one film, three clips
            whole = make(own, body, clip + "All", "act", log=log)
            if whole.seated is None:
                log(f"[fit] nobody sits in {how['film']}")
                continue
            new: list[dict] = []
            for part, take in sit(body, own, clip, whole, log=log).items():
                write(body, Moves(body), take, part, {"film": how["film"], "performer": person}, shelf=new, **sits(clip)[part])
            bears(who, new, OUT, log)
            with listing(OUT / who) as rows:
                for r in new:
                    put(rows, r)
            out[clip] = against(own, body, clip + "All", whole, log)
            log(f"[fit] {who} {clip} is on the page after {time.time() - t0:.0f} s")
            continue
        take = make(own, body, clip, how["kind"], rate=how.get("rate"), cycles=how.get("cycles"), also=also, hold=how.get("hold", 0.0), log=log)
        publish(own, body, clip, how["film"], performer=person, **ways(how))
        out[clip] = against(own, body, clip, take, log)
        log(f"[fit] {who} {clip} is on the page after {time.time() - t0:.0f} s")
    if "Walk" in there and (not only or {"Walk", "Pose", "Start", "Stop"} & set(only)):
        pose = HOME / "solve" / there["Pose"]["film"] / who if "Pose" in there else None
        way = {k: h for k in ("Start", "Stop") if k in there and ((h := HOME / "solve" / there[k]["film"] / who) / "found.npz").is_file()}
        join(body, HOME / "solve" / there["Walk"]["film"] / who, still=pose if pose and (pose / "found.npz").is_file() else None, began=way.get("Start"), ended=way.get("Stop"), log=log, shelf=shelf)
        log(f"[fit] {who} starts and stops after {time.time() - t0:.0f} s")
    if (moved := tuple(c for c in GAITS if c in there and (not only or c in only))) and not alone:
        gaits(body, {c: HOME / "solve" / there[c]["film"] / who for c in GAITS if c in there}, moved, log, shelf=shelf)
        log(f"[fit] {who} goes from each gait into the others after {time.time() - t0:.0f} s")
    if shelf is not None:
        # Range is built separately by span.py. Never inherit it from another rig.
        with listing(OUT / who) as rows:
            rows[:] = shelf + [r for r in rows if r["name"] == "Range" and r.get("body") == body.sha]
    return out


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor")
    parser.add_argument("actions", nargs="*")
    parser.add_argument("--performer", help="Use this performer's recorded movement on the actor's rig")
    args = parser.parse_intermixed_args()
    clips = tuple(a for a in args.actions if a not in ("fresh", "look", "show", "hands", "alone", "fingers", "lay"))
    if "look" in args.actions:
        look(args.actor, clips, only_hands="hands" in args.actions, performer=args.performer)
    elif "show" in args.actions:
        show(args.actor, performer=args.performer)
    elif "lay" in args.actions:
        lay(args.actor, clips, performer=args.performer)
    else:
        fit(args.actor, clips, "fresh" in args.actions, "alone" in args.actions, hands="fingers" in args.actions, performer=args.performer)
