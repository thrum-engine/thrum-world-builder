"""Identify the exact fitted rig, independently of the recorded speaker."""
from __future__ import annotations

from pathlib import Path
import json
import re

from .capture import safe
from ..mocap.recording import digest


def family(actor: str) -> str:
    return safe(re.sub(r"-v\d+$", "", safe(actor)))


def location(person: str, actor: str | None) -> str:
    """A take is recorded once per speaker but fitted separately to each rig."""
    person = safe(person)
    if actor is None:
        return person
    if family(actor) != person or person == actor:
        raise ValueError(f"{actor} is not a version of {person}")
    return actor


def check(book: dict, actor: str, rest: Path | None = None) -> None:
    record = book.get("binding")
    if (not isinstance(record,dict) or record.get("actor") != actor
            or family(actor) != book.get("character")
            or not re.fullmatch(r"[a-f0-9]{64}", str(record.get("rest_sha256","")))):
        raise ValueError(f"Wrong speech binding for {actor}")
    if rest is not None and record["rest_sha256"] != digest(rest):
        raise ValueError(f"The fitted surface for {actor} changed. Rebuild speech.")


def incomplete(page: Path, actor: str, rest: Path, library: Path, cache: Path) -> str:
    """Check members named only inside the fitted index when resuming a build.

    Each retimed reading uses the same dental observations as its source.
    Only the original lossless panel, labels and cleaned track are required
    by later steps. The detector cache is disposable.
    """
    from . import observations

    index = page/"speech.json"
    try:
        book = json.loads(index.read_text())
        check(book, actor, rest)
        audio = json.loads((library/"takes.json").read_text())["audio_sha256"]
        if not book["takes"] or {t["file"] for t in book["takes"]} != set(audio):
            return f"Missing readings in {index}"
        for t in book["takes"]:
            face = t["face"]
            for name in (t["file"], face["file"]):
                if not isinstance(name, str) or Path(name).name != name or not (page/name).is_file():
                    return f"Missing file in {index}: {name}"
            if digest(page/t["file"]) != audio[t["file"]]:
                return f"Changed recording: {t['file']}"
            if not face["file"].endswith(f'.{digest(page/face["file"])[:12]}.face.bin'):
                return f"Changed motion: {face['file']}"
            view = face["capture"]
            stem = safe(face["film"])
            base = observations.root(cache, view)
            panel = base/"capture"/safe(view["source"])/(stem+".mov")
            for p in (panel, base/(stem+"_clean.npz"), base/(stem+"_seen.npz")):
                if not p.is_file():
                    return f"Missing dental reference: {p.name}"
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        return f"Cannot verify {index}: {exc}"
    return ""

