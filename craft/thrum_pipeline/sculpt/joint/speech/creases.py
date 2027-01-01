"""Observe the moving lines in the accepted films on this exact rig.

Use the original front panel and its cleaned measurements. An archived
solve and a fresh solve do not share a cache. Retimed readings of one
recording must not contribute the same observations more than once.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import binding, capture, replay


def sources(actor: str, page: Path) -> dict[Path, Path]:
    actor_tracks = replay.tracks(binding.family(actor), page=page, actor=actor)
    paths = {p.name.removesuffix("_clean.npz"): p for p in actor_tracks}
    book = json.loads((page / "speech.json").read_text())
    binding.check(book, actor)
    clips = {}
    for take in book["takes"]:
        face = take["face"]
        stem = capture.safe(face["film"])
        clean = paths[stem]
        folder = clean.parent / "capture" / capture.safe(face["capture"]["source"])
        clip = folder / (stem + ".mov")
        if not clip.is_file():
            raise ValueError(f"No original front panel for {stem}")
        if clips.setdefault(stem, (clip, clean)) != (clip, clean):
            raise ValueError(f"Different front panels for {stem}")
    return dict(clips[key] for key in sorted(clips))


def open_lids(points: np.ndarray) -> np.ndarray:
    """Relative aperture from colour boundaries on each measured eye.

    Missing lid detections can be caused by a blink. They cannot qualify
    an otherwise unknown exposure as a clear view of the eyelashes.
    """
    if points.ndim != 5 or points.shape[1] != 2 or points.shape[3:] != (2, 2):
        raise ValueError("Expected upper and lower lid positions for each eye")
    extent = np.linalg.norm(points[..., 1, :] - points[..., 0, :], axis=-1)
    visible = np.isfinite(extent)
    count = visible.sum(axis=-1)
    # Median across observed positions. Exclude the silhouette of the
    # other eye, and do not infer a maximum from one open eye alone.
    ordered = np.sort(np.where(visible, extent, np.inf), axis=-1)
    middle = np.maximum(0, count[..., None] - [1, 0]) // 2
    width = np.take_along_axis(ordered, middle, axis=-1).mean(axis=-1)
    width[count < 2] = 0.
    for eye in width.T:
        observed = eye[eye > 0]
        if len(observed):
            eye /= np.quantile(observed, .8)
    return width.min(axis=1)


def build(ws: Path, tag: str, actor: str) -> Path:
    from .. import folds

    if actor != f"{ws.name}-{tag}":
        raise ValueError("The rig and capture must use the same actor")
    readings = sources(actor, replay.perform.PAGE / actor)
    return folds.films(ws, tag, actor, list(readings), readings=readings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ws", type=Path)
    parser.add_argument("tag")
    parser.add_argument("actor")
    args = parser.parse_args()
    build(args.ws, args.tag, args.actor)
