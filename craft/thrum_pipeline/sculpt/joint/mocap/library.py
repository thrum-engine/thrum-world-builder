"""Identify the body performances a rig can use before starting a build.

Keep this independent of the tracking runtime. Planning a build does not need
to import torch, run a detector or open the viewer.
"""
from __future__ import annotations

import json
import re
from pathlib import Path


def calibrated(home: Path, person: str) -> dict | None:
    """New capture libraries are self-contained. No implicit one-view fallback.

    Every entry describes *one* MP4 with at least two simultaneous panels and the
    first-pose camera JSON sharing its name. The old project-wide films.json
    remains readable for already-recorded performances.
    """
    folder = home / person
    manifest = folder / "takes.json"
    if not manifest.is_file():
        return None
    data = json.loads(manifest.read_text())
    if not isinstance(data, dict) or data.get("format") != "multiview-1" or not isinstance(data.get("clips"), dict):
        raise ValueError(f"{manifest}: expected multiview-1 clips")
    clips = {}
    seen = set()
    for name, row in data["clips"].items():
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", name) or not isinstance(row, dict):
            raise ValueError(f"{manifest}: invalid clip {name}")
        code = row.get("film")
        if not isinstance(code, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", code) or code in seen:
            raise ValueError(f"{name}: each calibrated capture needs its own movie name")
        seen.add(code)
        if row.get("paired") is False:
            raise ValueError(f"{name}: simultaneous views required")
        clips[name] = dict(row, paired=True)
    return clips


def check_pair(movie: Path, how: dict) -> None:
    if how.get("kind") not in {"cycle", "act", "still"}:
        raise ValueError(f"{movie.name}: unsupported multi-view kind")
    if "prop" in how and (how["prop"] != "sphere" or how["kind"] != "act"):
        raise ValueError(f"{movie.name}: only a marked sphere in a complete action is supported")
    extra = set(how) - {"film", "paired", "kind", "rate", "cycles", "ease", "hidden", "hold", "prop", "track_sha256"}
    if extra:
        raise ValueError(f"{movie.name}: unsupported multi-view options {sorted(extra)}")
    if how["kind"] != "cycle" and "cycles" in how or how["kind"] != "act" and "hold" in how:
        raise ValueError(f"{movie.name}: cycles is for gait and hold is for actions")
    if "track_sha256" in how:
        proof = how["track_sha256"]
        if not isinstance(proof, str) or not re.fullmatch(r"[a-f0-9]{64}", proof):
            raise ValueError(f"{movie.name}: invalid track fingerprint")
        if not movie.with_suffix(".performance.npz").is_file():
            raise ValueError(f"Missing measured track for {movie.name}")
    for p in (movie, movie.with_suffix(".json")):
        if not p.is_file():
            raise ValueError(f"Missing multi-view input {p}")


def recordings(home: Path, actor_id: str, performer: str | None = None) -> tuple[str, dict]:
    actor = re.sub(r"-v\d+$", "", actor_id)
    person = performer or actor
    if not re.fullmatch(r"[a-z0-9_]+(?:-[a-z0-9_]+)*", person):
        raise ValueError(f"Invalid performer {person}")
    films = calibrated(home, person)
    if films is None:
        index = home / "films.json"
        catalog = json.loads(index.read_text()) if index.is_file() else {}
        if person not in catalog:
            raise ValueError(f"No recorded motions for {person}. Provide a calibrated takes.json or choose from {', '.join(catalog)}.")
        films = catalog[person]
    if person != actor:
        # A spoken line belongs to the audio and face of a particular speaker.
        # Generic gestures (including Talk) have no connection to a soundtrack.
        films = {name: how for name, how in films.items()
                 if not (name.startswith("Say") or how.get("line"))}
    for how in films.values():
        if how.get("paired"):
            check_pair(home / person / (how["film"] + ".mp4"), how)
    return person, films


def available(home: Path, actor_id: str, performer: str | None = None) -> dict:
    """Optional second views and unfilmed actions can be absent, as in fit()."""
    person, catalog = recordings(home, actor_id, performer)
    films = {name: how for name, how in catalog.items()
             if (home / person / (how["film"] + ".mp4")).is_file()}
    if not any(how["kind"] not in ("picture", "start", "stop") for how in films.values()):
        raise ValueError(f"No usable motion for {actor_id} in {home / person}. Check films.json and the local recordings.")
    return films

