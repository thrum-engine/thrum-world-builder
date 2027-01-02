"""Build a speaking performance from a simultaneous multi-view film.

The source is immutable. A lossless front panel in workspace/filmed is for
segmentation only. GLR observations from every camera remain active during
the final fit. The normal viewer binary and speech index are produced last.

    python -m thrum_pipeline.sculpt.joint.speech.capture <person> <line> movie.mp4 slate.json [--preview]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from ..filmed import KEEP
from ..mocap.recording import current, digest, writing
from . import aperture, multiview, observations, perform


def panel(movie, slate, head, folder, *, cache=None):
    config = json.loads(slate.read_text())
    x,y,w,h = config["views"][0]["panel"]
    prefix = "paired_" + digest(head)[:24]
    front = folder / (prefix + ".mov")
    folder.mkdir(exist_ok=True,parents=True)
    label = (cache if cache is not None else KEEP) / (prefix + ".npz")
    if front.is_file() and label.is_file() and current(label,"capture",digest(head)):
        return front
    with np.load(head) as d, np.load(head.with_name(movie.stem+".glr.npz")) as data:
        if not np.array_equal(data["index"],d["index"]) or not np.array_equal(data["points"][0],d["points"]):
            raise ValueError("The multi-view fit uses different GLR observations")
        stored = dict(d, capture=digest(head), other_points=data["points"][1:], other_sigmas=data["unsure"][1:])
    if [h,w]!=stored["size"].tolist():
        raise ValueError("Panel geometry changed since calibration")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        target = Path(temp)/front.name
        subprocess.run(["ffmpeg","-nostdin","-y","-v","error","-threads","2","-i",str(movie),
                        "-filter_threads","1","-vf",f"crop={w}:{h}:{x}:{y}:exact=1",
                        "-an","-threads","2","-c:v","png","-pix_fmt","rgb24",str(target)],check=True)
        target.replace(front)
    with writing(label) as f:
        np.savez_compressed(f, **stored)
    return front


def safe(name: str) -> str:
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError(f"Expected a single recording name, got {name!r}")
    return name


def library(person: str, home: Path | None = None) -> Path:
    """Choose one complete actor archive for the entire animation build.

    Keep the old recording sessions intact. Freezing a reviewed master
    pair in from-master opts the actor into that source for fitting, the
    comparison films and playback. A partial replacement is an error.
    """
    base = perform.HOME if home is None else home
    folder = base / "from-master" / safe(person)
    if not folder.exists() and not folder.is_symlink():
        return base / "capture" / person
    manifest = folder / "takes.json"
    if folder.is_symlink() or not manifest.is_file() or manifest.is_symlink():
        raise ValueError(f"Missing master speech archive for {person}")
    data = json.loads(manifest.read_text())
    if (not isinstance(data, dict) or data.get("character") != person
            or data.get("format") != "multiview-1" or not data.get("master") or not data.get("lines")):
        raise ValueError(f"Expected a master pair for {person} in {manifest}")
    safe(data["master"])
    return folder


def catalogue(person: str, folder: Path | None = None):
    """Absence means an older library. An invalid or partial capture cannot fall back to a lone camera."""
    folder = folder if folder is not None else library(person)
    path = folder / "takes.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if data.get("format") != "multiview-1" or data.get("character") != person or not data.get("lines"):
        raise ValueError(f"Bad multi-view speech library in {path}")
    rows = {}
    for task, row in data["lines"].items():
        name = safe(row["film"])
        movie, slate = folder / (name + ".mp4"), folder / (name + ".json")
        if digest(movie) != row["movie_sha256"] or digest(slate) != row["slate_sha256"]:
            raise ValueError(f"{name} differs from the accepted capture")
        rows[safe(task)] = (movie, slate, safe(row["voice"]))
    return rows


def validate_guide(take, config, page, *, movie=None):
    """Regenerate the original guide bytes from the audio about to play, even on a clean build."""
    if take["text"] != config["line"] or Path(take["file"]).name != take["file"]:
        raise ValueError("Capture does not match the recorded words or filename")
    if "camera_audio" in take:
        from .camera_audio import validate
        return validate(take, config, page, movie)
    if config["before"] != perform.BEFORE or config["fps"] != perform.RATE:
        raise ValueError("Unexpected clock for this guide")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/"guide.wav"
        frames = perform.track(*perform.sound(page / take["file"]), path)
        if digest(path) != config["voice_sha256"]:
            raise ValueError("The live audio differs from the guide used for the film")
    return frames


def key_from_digests(movie: str, slate: str):
    if not all(isinstance(h, str) and re.fullmatch(r"[a-f0-9]{64}", h) for h in (movie, slate)):
        raise ValueError("A film and its calibration both need SHA256 fingerprints")
    return slate[:16] + "-" + movie[:16]


def key_for(movie, slate):
    return key_from_digests(digest(movie), digest(slate))


def measure(take, movie, slate, page, *, detail=True, log=print, measured_only=False):
    """Verify one exposure clock, track both views and label the frontal pixels.

    A cold queue reservation stops here. Only a complete, validated
    replay will bind these observations to a speaker and publish them.
    """
    safe(take["id"])
    safe(take["voice"])
    config = json.loads(slate.read_text())
    frames = validate_guide(take, config, page, movie=movie)
    key = key_for(movie, slate)
    source = observations.find(movie, slate) if detail else None
    cache = observations.root(KEEP, {"measurements":source.identity}) if source else KEEP
    base = cache / "capture" / key
    if source:
        source.restore(base)
        log(f"[speech] {movie.name}: checking recorded camera measurements")
    head = multiview.process(movie, slate, base, log=log, recorded=bool(source))
    with np.load(head) as h:
        if len(h["psi"]) != frames or h["fps"] != perform.RATE:
            raise ValueError("Unexpected count of exposures on the recorded line")
    front = panel(movie, slate, head, base, cache=cache)
    if source:
        source.labels(front, cache)
    elif detail:
        from .. import film_reader
        seen = KEEP / (front.stem+"_seen.npz")
        if not seen.is_file():
            if measured_only:
                raise RuntimeError(f"Segmentation cache changed for {movie.name}. Restart the build to reserve memory for this film.")
            film_reader.see(front,batch=1,log=log)
    return config, frames, base, head, front


def record(take, movie, slate, page, *, detail=True, skull=None, log=print, measured_only=False):
    """Fit one voice and return its entry. The caller publishes the index last."""
    task = safe(take["id"])
    config, frames, base, head, front = measure(
        take, movie, slate, page, detail=detail, log=log, measured_only=measured_only)
    cache = base.parent.parent
    recorded = cache != KEEP
    if detail:
        if not recorded:
            from .. import film_reader
            seen = KEEP / (front.stem+"_seen.npz")
            clean = KEEP / (front.stem+"_clean.npz")
            if not clean.exists() or clean.stat().st_mtime_ns < max(seen.stat().st_mtime_ns, Path(film_reader.__file__).stat().st_mtime_ns):
                film_reader.read(front,log=log)
        aperture.build(front, folder=cache, markers=base / (movie.stem + ".video.npz"))
    with tempfile.TemporaryDirectory(dir=page) as temp:
        pending = Path(temp)/"take.bin"
        data = perform.performance(front, take, pending, before=config["before"], log=log, skull=skull, camera_clock=True,
                                   markers=base / (movie.stem + ".video.npz"), folder=cache if recorded else None)
        # The collar is visible in the original frames. It has no dependency
        # on segmentation. A preview must not invent an arm gesture in its place.
        from . import torso
        try:
            data["shoulders"] = torso.measure(movie,config,head,base,log,recorded=recorded)
        except ValueError as exc:
            log(f"[pose] No reliable shoulder track for {task}: {exc}")
        path = page / f'{task}-{take["voice"]}.{digest(pending)[:12]}.face.bin'
        data.update(file=path.name, capture=dict(views=len(config["views"]), movie=movie.name,
                    source=base.name, clock="camera", registered=skull is not None, detail=bool(detail), timing=round(data["late"],4)))
        if recorded:
            data["capture"]["measurements"] = cache.name
        if "projection" in data:
            data["capture"]["projection"] = data.pop("projection")
        if detail and not data.get("mouth"):
            raise ValueError("The segmentation did not produce visible lip and tooth measurements")
        pending.replace(path)
    log(f"[capture] {task}, {frames} frames in {len(config['views'])} views")
    return data


def build(person, task, movie, slate, *, detail=True, output=None, rest=None, log=print, measured_only=False):
    """Update just the matching spoken take, preserving other takes and voices."""
    page = output if output is not None else perform.PAGE / safe(person)
    index = page / "speech.json"
    initial = digest(index)
    book = json.loads(index.read_text())
    if person != book["character"]:
        raise ValueError("Speech index is for a different speaker")
    guide = json.loads(slate.read_text())
    matches = []
    for t in book["takes"]:
        if t["id"] != task or t["text"] != guide["line"]:
            continue
        try:
            validate_guide(t,guide,page, movie=movie)
        except ValueError:
            continue
        matches.append(t)
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous recording for {task}")
    take = matches[0]
    from .posture import correspondences
    skull = correspondences(rest) if rest is not None else None
    take["face"] = record(take, movie, slate, page, detail=detail, skull=skull, log=log, measured_only=measured_only)
    if digest(index) != initial:
        raise ValueError("The speech index changed during rehearsal")
    with writing(index) as f:
        f.write(json.dumps(book, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode())
    return take["face"]


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("person")
    p.add_argument("line")
    p.add_argument("movie",type=Path)
    p.add_argument("slate",type=Path)
    p.add_argument("--measured-only",action="store_true",help="Require cached face segmentation. Never start the high-memory pass.")
    p.add_argument("--preview",action="store_true",help="Quick check without waiting for the detailed segmentation pass")
    p.add_argument("--output",type=Path,help="Existing speech directory of a private build")
    p.add_argument("--rest",type=Path,help="Fit the initial posture to this speaker's detail_rest.npy")
    a=p.parse_args()
    build(a.person,a.line,a.movie,a.slate,detail=not a.preview,output=a.output, rest=a.rest, measured_only=a.measured_only)


