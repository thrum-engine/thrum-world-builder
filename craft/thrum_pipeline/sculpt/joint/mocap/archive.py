"""Keep a measured body performance with its original film and camera sheet.

Run once after inspecting the source motion. A receiving character needs only
this library and its own calibrated body. Skin weights, hand contacts, root
motion in metres and the final clip are solved on the receiving character.
"""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import tempfile
from zipfile import BadZipFile

import numpy as np

from . import library
from .recording import digest


def validate(data: dict, views: int, kind: str) -> None:
    """Check the measured clock and support arrays before solving a new rig."""
    labels = data["channels"]
    if (labels.ndim != 1 or labels.dtype.kind != "U" or len(labels) < 4
            or labels[:3].tolist() != ["x", "y", "z"] or len(set(labels)) != len(labels)):
        raise ValueError("Invalid recorded joint channels")
    ticks, index = data["ticks"], data["index"]
    n = ticks.size
    if (n < 2 or any(a.shape != (n,) or a.dtype.kind not in "iu" for a in (ticks, index))
            or ticks[0] != 0 or ticks[-1] != n-1 or not np.isin(np.diff(ticks), [0,1,2]).all()
            or np.any((index < 0) | (index >= n))):
        raise ValueError("Invalid shared exposure clock")
    seen, first = np.unique(ticks, return_index=True)
    if not np.array_equal(index[seen], first):
        raise ValueError("Exposure index no longer corresponds to first observations")
    kept = data.setdefault("retained", np.arange(views))
    if (kept.ndim != 1 or kept.dtype.kind not in "iu" or len(set(kept)) < 2
            or len(set(kept)) != len(kept) or kept.min() < 0 or kept.max() >= views):
        raise ValueError("Invalid retained cameras")
    if "grasp" in data:
        from . import grip
        if kind != "act":
            raise ValueError("Grasp is only valid on a recorded action")
        grip.check(data["grasp"], ticks)
    planted = data["planted"]
    if planted.shape != (n,6) or planted.dtype.kind != "b" or not planted.any():
        raise ValueError("Invalid support measurements")
    # Earlier cycles and grounded actions did not have a flight clock.
    if "rate" not in data and (kind != "act" or planted.any(axis=1).all()):
        data["rate"] = np.array(1.)
    for k, shape in (("th",(n,len(labels))), ("belt",(2,)), ("stands",planted.shape),
                     ("fps",()), ("rate",()), ("leg",())):
        a = data.get(k)
        if (a is None or a.shape != shape or a.dtype.kind not in "fiu"
                or not np.isfinite(a).all() or (not shape and float(a) <= 0)):
            raise ValueError(f"Invalid measured {k}")


def replay(movie: Path, kind: str, track_sha256: str) -> dict:
    """Use a deliberate recording even if a different local solve exists."""
    from .plates import first

    track = movie.with_suffix(".performance.npz")
    payload = track.read_bytes()
    if hashlib.sha256(payload).hexdigest() != track_sha256:
        raise ValueError(f"Recorded joint track changed for {movie.name}")
    sheet = movie.with_suffix(".json")
    meta = first(sheet)
    try:
        with np.load(BytesIO(payload), allow_pickle=False) as saved:
            data = dict(saved)
        source = str(data["source"])
        # A previous solver revision is intentional. Preserve its identity,
        # verify the inputs, and never describe old measurements as a new fit.
        suffix = ":".join((kind, meta["model"], digest(sheet), digest(movie)))
        if not re.fullmatch(r"plate-(?:4|5(?::bands-[0-9]+)?|[6-8]:bands-[0-9]+):"+re.escape(suffix), source):
            raise ValueError(f"Recorded track does not match the kind, body, cameras or film of {movie.name}")
        if "target" in data or "scale" in data:
            raise ValueError("Archive the measured track before retargeting")
        validate(data, len(meta["cameras"]), kind)
        if "grasp" in data and (meta.get("prop") or {}).get("shape") != "sphere":
            raise ValueError("Recorded grasp has no calibrated sphere")
    except (KeyError, BadZipFile, EOFError) as e:
        raise ValueError(f"Incomplete joint recording for {movie.name}") from e
    data["source"] = f"recording-1:{track_sha256}:{source}"
    return data


def measured(movie: Path, folder: Path, kind: str) -> dict:
    """Resolve the original marked take once, before fitting other bodies."""
    from . import faces, paired, plates, projection, stereo
    from .rig import Body

    sheet = movie.with_suffix(".json")
    meta = plates.first(sheet)
    actor = meta.get("id", "")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", actor):
        raise ValueError(f"{movie.name}: expected a calibration actor")
    body = Body(actor)
    if body.sha != meta["model"]:
        raise ValueError(f"{movie.name}: restore the original calibration rig before measuring")
    faces.know(body)
    folder.mkdir(exist_ok=True, parents=True)
    stereo.measure(body, movie, sheet, folder, kind=kind, fresh=False, log=print)
    paired.observations(movie, folder, meta)
    # Check exactly the bytes to be archived. In-memory names and
    # camera lists have not necessarily been converted to arrays yet.
    payload = (folder/"performance.npz").read_bytes()
    with np.load(BytesIO(payload), allow_pickle=False) as saved:
        data = dict(saved)
    validate(data, len(meta["cameras"]), kind)
    if str(data["source"]) != stereo.fingerprint(sheet, movie, kind, body.sha):
        raise ValueError(f"{movie.name}: rig, views or solver changed")
    return projection.check(body, movie, sheet, folder, data, hashlib.sha256(payload).hexdigest())


def freeze(stage: Path, dest: Path, clips: tuple[str, ...] = (), *, measure: bool = False) -> dict:
    """Make an independent library. Never modify a source recording or an existing library."""
    if dest.exists():
        raise FileExistsError(dest)
    films = library.calibrated(stage.parent, stage.name)
    if not films or set(clips) - films.keys():
        raise ValueError("Select known clips in a calibrated motion library")
    dest.parent.mkdir(parents=True, exist_ok=True)
    published = {}
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        target = Path(tmp)/"library"
        target.mkdir()
        for name, row in films.items():
            if clips and name not in clips:
                continue
            movie = stage/(row["film"]+".mp4")
            library.check_pair(movie, row)
            track = stage.parent/"solve"/movie.stem/"performance.npz"
            report = None
            if measure:
                if "track_sha256" in row:
                    replay(movie, row["kind"], row["track_sha256"])
                report = measured(movie, track.parent, row["kind"])
            elif "track_sha256" in row:
                raise ValueError("Freeze the original calibrated library")
            if not track.is_file():
                raise ValueError(f"Missing measured track for {name}. Fit the original capture first.")
            new = target/movie.name
            shutil.copyfile(movie, new)
            shutil.copyfile(movie.with_suffix(".json"), new.with_suffix(".json"))
            copy = new.with_suffix(".performance.npz")
            if report is not None:
                shutil.copyfile(track, copy)
                if digest(copy) != report["track"]:
                    raise ValueError(f"{name}: measured track changed during review")
                new.with_suffix(".projection.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
            elif row.get("prop") == "sphere":
                from . import grip
                from .plates import first
                # Upgrade a previously measured performance from its original
                # observations. Never mutate the source solve or a frozen take.
                with np.load(track, allow_pickle=False) as f:
                    data = dict(f)
                meta = first(movie.with_suffix(".json"))
                data["grasp"] = grip.recorded(movie, meta, track.parent, data)
                np.savez(copy, **data)
            else:
                shutil.copyfile(track, copy)
            proof = digest(copy)
            replay(new, row["kind"], proof)
            published[name] = dict(row, track_sha256=proof)
        result = dict(format="multiview-1", clips=published)
        (target/"takes.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        if dest.exists():
            raise FileExistsError(dest)
        target.rename(dest)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path, help="Calibrated motion directory beside solve/")
    parser.add_argument("destination", type=Path, help="New motion directory to publish")
    parser.add_argument("clips", nargs="*", help="Only these reviewed clips, default all")
    parser.add_argument("--measure", action="store_true",
                        help="Measure the films on their original rig and check each camera before freezing")
    args = parser.parse_args()
    saved = freeze(args.stage, args.destination, tuple(args.clips), measure=args.measure)
    for name, row in saved["clips"].items():
        print(name, row["film"], row["track_sha256"])


if __name__ == "__main__":
    main()
