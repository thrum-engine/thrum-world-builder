"""Rebuild speaking performances from accepted recordings and multi-camera films.

python -m thrum_pipeline.sculpt.joint.speech.replay PERSON --rest PATH

The archive contains an audio-only speech.json with its WAVs, plus takes.json
and a movie and calibration JSON per accepted take. A different reading of
the same words can share a performance. Different words always need a take.
No previous viewer assets, voice synthesis or remote providers are required.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from ..filmed import KEEP, REST
from ..mocap.recording import digest
from . import aperture, binding, capture, observations, perform


def files(person: str, folder: Path, manifest: dict):
    """Include any independently filmed second reading of a sentence."""
    if "measurements_sha256" in manifest:
        index = folder/"observations"/"index.json"
        if not index.is_file() or digest(index) != manifest["measurements_sha256"]:
            raise ValueError(f"Missing or changed camera measurements for {person}")
    selected = capture.catalogue(person, folder)
    if not selected:
        raise ValueError(f"No multi-camera speech for {person}")
    refs = {(k, v[2]): v[:2] for k, v in selected.items()}
    for line, entry in manifest["lines"].items():
        for other in entry.get("additional", []):
            key = (line, capture.safe(other["voice"]))
            if key in refs:
                raise ValueError(f"Duplicate capture for {key}")
            film = capture.safe(other["film"])
            m, s = folder / (film+".mp4"), folder / (film+".json")
            if digest(m) != other["movie_sha256"] or digest(s) != other["slate_sha256"]:
                raise ValueError(f"Changed additional film for {key}")
            refs[key] = (m, s)
    if "master" in manifest:
        from . import master

        master.archived(folder, manifest, (slate for _, slate in refs.values()))
    return refs


def pending(person: str, folder: Path, cache: Path) -> set[str] | None:
    """Return only missing pairs. None means the archive still needs validation."""
    index = {}
    try:
        index = json.loads((folder/"takes.json").read_text())
        movies = files(person, folder, index)
        result = set()
        for movie, slate in movies.values():
            if observations.find(movie, slate) is not None:
                continue
            key = capture.key_for(movie, slate)
            head = cache / "capture" / key / (movie.stem + ".head.npz")
            if not head.is_file() or not (cache/("paired_" + digest(head)[:24] + "_seen.npz")).is_file():
                result.add(key)
        return result if movies else None
    except (OSError, KeyError, TypeError, ValueError):
        if (folder / "observations").exists() or (isinstance(index, dict) and {"measurements_sha256", "master"} & index.keys()):
            # A broken recording must never request a fresh tracker run.
            raise
        return None


def measured(person: str, folder: Path, cache: Path) -> bool:
    """The small replay reservation can never start fresh segmentation."""
    return pending(person, folder, cache) == set()


def prepare(person: str, key: str, folder: Path | None = None, log=print):
    """Measure just one named camera pair in its own queue reservation."""
    person = capture.safe(person)
    folder = folder if folder is not None else perform.HOME/"capture"/person
    manifest = folder/"takes.json"
    initial = digest(manifest)
    info = json.loads(manifest.read_text())
    refs = files(person, folder, info)
    pairs = [(k, m, s) for k, (m, s) in refs.items() if capture.key_for(m, s) == key]
    if len(pairs) != 1:
        raise ValueError(f"Unknown or ambiguous camera pair {key}")
    which, movie, slate = pairs[0]
    source = folder/"speech.json"
    if digest(source) != info.get("recordings_sha256"):
        raise ValueError("The recorded words or timings have changed")
    book = json.loads(source.read_text())
    takes = [t for t in book["takes"] if (t["id"], t["voice"]) == which]
    if book.get("character") != person or len(takes) != 1 or which[1] not in book["voices"]:
        raise ValueError(f"Invalid recording for {which}")
    take = takes[0]
    name = take["file"]
    if Path(name).name != name or Path(name).suffix != ".wav" or digest(folder/name) != info["audio_sha256"].get(name):
        raise ValueError(f"Recording changed for {which}")
    capture.measure(take, movie, slate, folder, log=log)
    if (digest(manifest) != initial or capture.key_for(movie, slate) != key
            or digest(folder/name) != info["audio_sha256"][name] or digest(source) != info["recordings_sha256"]):
        raise ValueError("Inputs changed during camera measurement")
    log(f"[speech] {person}: measured {movie.name}")


def retime(source: dict, take: dict, page: Path, marks, *, skull=None, log=print) -> dict:
    """Resample once from measured exposures, before viewer quantisation.

    Eyes, jaw, head and lips must use the same time map. Attaching the
    lip trace alone would leave the jaw on the first speaker's clock.
    """
    from . import eyemotion, learn, posture

    a, b = map(np.asarray, marks)
    if min(len(a), len(b)) < 2 or a.shape != b.shape or not all(
        np.isfinite(t).all() and (np.diff(t)>0).all() for t in (a,b)
    ):
        raise ValueError("Invalid pair of speech clocks")
    ref = source["face"]
    cache = observations.root(KEEP, ref["capture"])
    track = cache / (capture.safe(ref["film"]) + "_clean.npz")
    with np.load(track) as f:
        data = dict(f)
    registered = posture.calibrated(data, *skull, log=log, travel=True) if skull is not None else None
    pose = registered[0] if registered else None
    movie = capture.safe(Path(ref["capture"]["movie"]).stem)
    markers = cache / "capture" / capture.safe(ref["capture"]["source"]) / (movie + ".video.npz")
    closure = []
    ids, at, psi, turns, late, shut = perform.timed_frames(
        data, source, ref["begins"], ref["until"], track.stem, log, registered=pose, camera_clock=True, markers=markers, closure=closure)
    t = learn.carry(at, b, a)
    if np.any(np.diff(t) <= 0):
        raise ValueError("Cannot match the second reading to the recorded movements")
    gaze = perform.eye_motion(data["gaze"], REST, [ids[i] for i in shut])
    relative = float((b[-1]-b[0])/(a[-1]-a[0]))
    with tempfile.TemporaryDirectory(dir=page) as temp:
        pending = Path(temp)/"take.bin"
        face = perform.store(
            t, psi, turns, take["seconds"], pending, film=ref["film"], pace=round(relative, 4),
            capture=dict(ref["capture"], from_voice=source["voice"]),
            blinks=[round(float(t[i]), 4) for i in shut],
            **eyemotion.pack(t, closure),
            **perform.gaze_track(t, gaze[ids] if gaze is not None else None))
        from . import torso
        face.update(aperture.transfer(ref, face, (a, b)))
        face.update(torso.transfer(ref, (a, b)))
        if registered:
            face["skull"] = posture.skull_path(registered[3], ids, t, turns)
        if not face.get("mouth"):
            raise ValueError("Missing filmed lip trace in second reading")
        path = page / f'{capture.safe(take["id"])}-{capture.safe(take["voice"])}.{digest(pending)[:12]}.face.bin'
        face["file"] = path.name
        pending.replace(path)
    return face


def apply(book, folder: Path, page: Path, *, only=None, skull=None, strict=True, log=print, measured_only=False):
    """Bind recordings by sentence and voice, independent of manifest order.

    Missing films in a partial study can be left to the existing preview
    path. A listed performance is never replaced with an unrelated film.
    """
    from .learn import same_words

    person = capture.safe(book["character"])
    manifest = json.loads((folder/"takes.json").read_text())
    refs = files(person, folder, manifest)
    takes = {}
    for t in book["takes"]:
        key = capture.safe(t["id"]), capture.safe(t["voice"])
        if key in takes or key[1] not in book["voices"]:
            raise ValueError(f"Unknown or ambiguous reading {key}")
        takes[key] = t
    if missing := set(refs) - set(takes):
        raise ValueError(f"Missing recordings for accepted performances {sorted(missing)}")
    if strict and (unknown := {k for k, _ in takes} - manifest["lines"].keys()):
        raise ValueError(f"No film evidence for {sorted(unknown)}")
    chosen = {k for k in takes if k[0] in manifest["lines"] and (not only or k[0] in only)}
    for k in sorted(chosen & refs.keys()):
        movie, slate = refs[k]
        takes[k]["face"] = capture.record(takes[k], movie, slate, page, skull=skull, log=log, measured_only=measured_only)
    for k in sorted(chosen - refs.keys()):
        row = takes[k]
        primary = takes[k[0], manifest["lines"][k[0]]["voice"]]
        marks = same_words(row, primary) if row["text"] == primary["text"] and row["sounds"] and primary["sounds"] else None
        if marks is None:
            raise ValueError(f"Another take is required for {k}. The words or sound landmarks differ.")
        row["face"] = retime(primary, row, page, marks, skull=skull, log=log)
    return chosen


def rebuild(person: str, rest: Path, folder: Path | None = None, page: Path | None = None, log=print, *, measured_only=False, actor: str | None = None):
    """Restore the signed recordings and publish a complete playable book last."""
    from .__main__ import recording
    from .posture import correspondences

    person = capture.safe(person)
    folder = folder if folder is not None else perform.HOME/"capture"/person
    key = binding.location(person, actor)
    page = page if page is not None else perform.PAGE/key
    manifest = folder/"takes.json"
    initial = digest(manifest)
    info = json.loads(manifest.read_text())
    source = folder/"speech.json"
    if digest(source) != info.get("recordings_sha256"):
        raise ValueError("The recorded words or timings have changed")
    book = json.loads(source.read_text())
    if book.get("character") != person or not book.get("takes") or not book.get("voices"):
        raise ValueError("The recordings refer to another speaker or are incomplete")
    if book.get("hears") or any(t.get("face") for t in book["takes"]):
        raise ValueError("A capture archive must be independent of previously fitted face tracks")
    if "binding" in book:
        raise ValueError("A capture archive cannot be bound to a previous rig")
    if actor:
        book["binding"] = dict(actor=key, rest_sha256=digest(rest))
    with recording(page) as stage:
        for t in book["takes"]:
            name = t["file"]
            if Path(name).name != name or Path(name).suffix != ".wav":
                raise ValueError("Expected a single local WAV per reading")
            shutil.copyfile(folder/name, stage/name)
            if digest(stage/name) != info["audio_sha256"].get(name):
                raise ValueError(f"Recording changed for {name}")
        skull = correspondences(rest)
        bound = apply(book, folder, stage, skull=skull, log=log, measured_only=measured_only)
        if len(bound) != len(book["takes"]) or digest(manifest) != initial:
            raise ValueError("The captured library is incomplete or changed during the build")
        if actor:
            binding.check(book, actor, rest)
        (stage/"speech.json").write_text(json.dumps(book, ensure_ascii=False, allow_nan=False, separators=(",",":")))
    log(f"[speech] {person}: {len(bound)} performances ready from the accepted films")
    return book


def tracks(person: str, page=None, *, with_projection=False, actor: str | None = None):
    """Expose the actual exposure tracks that support a dental cast, once each."""
    key = binding.location(person, actor)
    page = page if page is not None else perform.PAGE/key
    data = json.loads((page/"speech.json").read_text())
    if actor:
        binding.check(data, actor)
    if data["character"] != person:
        raise ValueError("The speaker and the dental cast must be the same person")
    observed = {}
    for t in data["takes"]:
        f = t.get("face", {})
        meta = f.get("capture", {})
        if not meta.get("detail") or meta.get("views", 0) < 2 or not f.get("mouth"):
            raise ValueError(f"No exposed-edge data for {t['id']}")
        stem = capture.safe(f["film"])
        path = observations.root(KEEP, meta)/(stem+"_clean.npz")
        with np.load(path) as a:
            if "capture" not in a or "paired_"+str(a["capture"])[:24] != stem:
                raise ValueError(f"Mismatched head observations for {stem}")
        entry = (path, meta.get("projection"))
        if stem in observed and observed[stem] != entry:
            raise ValueError(f"Different skull registrations for the same recording {stem}")
        observed[stem] = entry
    if not observed:
        raise ValueError("Empty performance library")
    ordered = [observed[k] for k in sorted(observed)]
    return dict(ordered) if with_projection else [p for p, _ in ordered]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("person")
    command = p.add_mutually_exclusive_group(required=True)
    command.add_argument("--rest", type=Path)
    command.add_argument("--measure", help="Measure the selected camera pair without publishing a face")
    p.add_argument("--actor", help="Bind to this rig version and retain other versions")
    p.add_argument("--archive", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--measured-only", action="store_true", help="Disallow a new segmentation pass in a smaller replay reservation")
    args = p.parse_args()
    if args.measure is not None:
        if args.measured_only or args.output or args.actor:
            p.error("--measure cannot publish or run in a replay reservation")
        prepare(args.person, args.measure, args.archive)
    else:
        rebuild(args.person, args.rest, args.archive, args.output, measured_only=args.measured_only, actor=args.actor)
