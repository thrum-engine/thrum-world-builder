"""From the finished films of a person to what the page plays: reads every film that is new, both ways, and gives the lines their faces. One command for anybody.

    [THRUM_POD=pod2] python -m thrum_pipeline.sculpt.joint.speech films <who> [film,film] [--list] [--faces]

  1  first reading (filmed.py): points, camera, numbers        rented card, 30 s a film        workspace/filmed/<film>.npz
  2  which way the skin faces (film_reader see)                rented card, 1 min a film       workspace/filmed/<film>_seen.npz
  3  finer reading (film_reader read)                          this Mac, 2 min a film          workspace/filmed/<film>_second.npz, _clean.npz
  4  the lip and tooth edges of each performance (speech.aperture), then the faces of all lines and how they listen (speech film) on this Mac
  5  the rule for lines nobody filmed (speech faces), once a new film of speech is there, then 4 again

Read are <who>_say_*, _hear_* and _two_*.mp4 and, for the dense capture and the folds, films without a line of ours (an expression held while the head turns, laughs, other talk, single sounds): _turn_*, _clip_laugh*, _clip_talk* and _clip_sounds*.mp4, with 1 to 3.
The other clips of the first round (gaze, idle, range …) were made to look at. Whoever wants one read gives its name.
Films from the side (…_side) are left out: the finders need both eyes.
A film is new when its finer reading is missing or older than itself. One that somebody marked as failed (pictures' talk.py judge, listens.py) is left alone. A film whose reading fails is named, and the
others go on. --list only says what there is to do; --faces does 4 even if no film is new; it is also done when a line has no face yet, so somebody without any film gets theirs from the rule. Without a rented machine it stops after saying so: 1 and 2 need its card.
"""
from __future__ import annotations

import json
import os
import subprocess as sp
import sys
import time
from pathlib import Path

from ....contract import ROOT

F, P, PY = ROOT / "workspace/filmed", ROOT / "workspace/studies/pictures", str(ROOT / ".venv/bin/python")
AWAY, TURN = [PY, "thrum_pipeline/sculpt/joint/away.py"], ["python3", "thrum_pipeline/sculpt/joint/turn.py", "--name", "speech", "--gb"]
TALK, OTHER = ("say", "hear", "two"), ("turn", "clip_laugh", "clip_talk", "clip_sounds")  # films to our own sound tracks, and others that teach how a face moves
MODELS = [".cache/gnm/prediction_models", ".cache/gnm/gnm", ".cache/gnm/models"]
PACKAGES = "[ -d /root/speech_packages/jaxtyping ] || python -m pip install -q --no-deps --target /root/speech_packages etils jaxtyping typeguard"


def run(*a: str) -> int:
    p = sp.Popen([str(x) for x in a], cwd=ROOT, env={**os.environ, "OMP_NUM_THREADS": "2", "PYTHONPATH": "."}, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, errors="replace")
    for line in p.stdout:
        if not line.startswith(("INFO:", "WARNING: All log", "I0000", "W0000")):  # the finders talk to themselves
            print(line, end="", flush=True)
    return p.wait()


def speech(*a: str) -> int:
    return run(*TURN, "2.2", "--", "env", "THRUM_OFFLINE=1", PY, "-W", "ignore", "-m", "thrum_pipeline.sculpt.joint.speech", *a)


def unread(who: str, only: list[str]) -> tuple[list[Path], list[Path]]:
    """The films of a person that say something about talk or about how the face moves, and those among them that are new."""
    index = P / "index.json"
    marked = {p["name"]: p.get("verdict") for p in json.loads(index.read_text())["pictures"]} if index.is_file() else {}
    films = sorted(f for k in (*TALK, *OTHER) for f in (P / who).glob(f"{who}_{k}*.mp4")) if not only else [P / who / f"{n}.mp4" for n in only]
    films = [f for f in films if f.is_file() and (only or marked.get(f.stem) != "failed" and not f.stem.endswith("_side"))]  # both finders need to see both eyes
    return films, [f for f in films if not fresh(f, "_clean")]


def fresh(film: Path, kind: str) -> bool:
    return (g := F / f"{film.stem}{kind}.npz").is_file() and g.stat().st_mtime > film.stat().st_mtime


def capture(found: list[Path], takes: list[dict], new: list[Path]) -> tuple[list[Path], bool]:
    """Track a finished performance even when its face was read in a previous run.

    Recover missing labels locally only for clips in use. Unused early takes
    and pure listening films need no pass through the segmenter.
    """
    from . import aperture

    attached = {face["film"] for t in takes if (face := t.get("face")) and face.get("film")}
    missing = {face["film"] for t in takes if (face := t.get("face")) and face.get("film") and not face.get("mouth")}
    measure, unpacked = [], False
    for f in found:
        if f.stem.partition("_")[2].partition("_")[0] not in TALK or not fresh(f, "_clean"):
            continue
        if f.stem not in attached and f not in new and not fresh(f, "_seen"):
            continue
        if aperture.load(f, folder=F) is None:
            measure.append(f)
        if f.stem in missing:
            unpacked = True
    return measure, unpacked


def films(who: str, only: list[str] = (), look: bool = False, faces: bool = False) -> int:
    found, new = unread(who, list(only))
    absent = sorted(set(only) - {f.stem for f in found})
    if absent:
        print("No such films:", ", ".join(absent))
        return 1
    first, see = [f for f in new if not fresh(f, "")], [f for f in new if not fresh(f, "_seen")]
    print(f"{who}: {len(found)} films, {len(new)} new" + (": " + ", ".join(f.stem for f in new) if new else ""), flush=True)
    book = ROOT / f"web/public/lab/speech/{who}/speech.json"
    takes = json.loads(book.read_text())["takes"] if book.is_file() else []
    if look:
        measure, unpacked = capture(found, takes, [])
        if measure or unpacked:
            print(f"{len(measure)} lip tracks to read, faces to refresh")
        return 0
    at = lambda f: str(f.relative_to(ROOT))
    for i in range(0, len(first), 4):
        some = [at(f) for f in first[i : i + 4]]
        code = run(*AWAY, "--missing", *MODELS, "--with", *some, "--get", *[f"workspace/filmed/{Path(f).stem}.npz" for f in some], "--",
                   f"{PACKAGES}; PYTHONPATH=.:/root/speech_packages OMP_NUM_THREADS=8 python -W ignore -m thrum_pipeline.sculpt.joint.speech.films {' '.join(some)}")
        if code == 75:
            print("no rented machine is up: films are read on its card")
            return 75
    for f in see:  # the card is shared: what does not fit at once is tried again
        name, there = at(f), f"workspace/filmed/{f.stem}_seen.npz"
        run(*AWAY, "--missing", name, f"workspace/filmed/{f.stem}.npz", "--get", there, "--",
            f"for t in 1 2 3 4; do [ -f {there} ] && break; PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=. python -W ignore -m thrum_pipeline.sculpt.joint.film_reader see {name} 2>&1 | grep '^.film\\|rror'; done")
    for f in new:
        if (F / f"{f.stem}_seen.npz").is_file():
            run(*TURN, "1.6", "--", "env", "THRUM_OFFLINE=1", PY, "-W", "ignore", "-m", "thrum_pipeline.sculpt.joint.film_reader", "read", at(f))
    lost = [f.stem for f in new if not fresh(f, "_clean")]
    talk = [f for f in new if f.stem.partition("_")[2].partition("_")[0] in TALK and f.stem not in lost]
    measure, unpacked = capture(found, takes, talk)
    if measure:
        code = run(*TURN, "6", "--", "env", "THRUM_OFFLINE=1", PY, "-W", "ignore", "-m",
                   "thrum_pipeline.sculpt.joint.speech.aperture", "--recover", *map(at, measure))
        if code:
            return code
    if talk or measure or unpacked or any(not t.get("face") for t in takes) or faces:
        if code := speech("film", who):
            return code
    if any(f.stem.split("_")[1] != "hear" for f in talk):
        if code := speech("faces") or speech("film", who):
            return code
    if lost:
        print("not read:", ", ".join(lost))
    return len(lost) > 0


def first_reading(clips: list[str]) -> int:
    """On the rented card: several films at once, a program for each."""
    if len(clips) == 1:
        from ..filmed import reading

        r = reading(Path(clips[0]))
        print(Path(clips[0]).stem, len(r["psi"]), "pictures, off by", round(float(r["miss"].mean()), 2), "pixels", flush=True)
        return 0
    t0 = time.time()
    jobs = [sp.Popen([sys.executable, "-W", "ignore", "-m", __spec__.name, c], stderr=sp.DEVNULL) for c in clips]
    bad = sum(p.wait() != 0 for p in jobs)
    print(len(jobs), "films in", round(time.time() - t0), "s", flush=True)
    return bad


if __name__ == "__main__":
    sys.exit(first_reading(sys.argv[1:]))
