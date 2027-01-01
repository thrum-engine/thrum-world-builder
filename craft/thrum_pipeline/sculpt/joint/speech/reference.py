"""Private, silent references for the local showcase. Never part of a game export.

    python -m thrum_pipeline.sculpt.joint.speech.reference PERSON --out DIRECTORY

Only standalone recordings with a fitted face and an explicit film clock qualify.
The first and last samples and the nonlinear time warp are the ones used by the face.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from .perform import PAGE, RATE, timed_frames
from ..filmed import reading


def clock(frames, seconds):
    """Pairs of audio time and source time, with strictly increasing audio time."""
    if len(frames) < 2 or len(frames) != len(seconds):
        raise ValueError("A film needs at least two corresponding samples")
    pairs = np.column_stack((seconds, np.asarray(frames) / RATE)).round(6)
    if not np.isfinite(pairs).all() or pairs[0, 1] < 0 or np.any(np.diff(pairs, axis=0) <= 0):
        raise ValueError("The reference must advance with the recording")
    return pairs.tolist()


def other_clocks(take, rows, pairs):
    """Reuse the original film at the same phoneme times as each transferred performance."""
    from .learn import carry, same_words

    time, video = np.asarray(pairs).T
    result = []
    for row in rows:
        face = row.get("face") or {}
        if (row["id"] != take["id"] or row["voice"] == take["voice"] or
                face.get("film") != take["face"]["film"] or "pace" not in face or row["text"] != take["text"]):
            continue
        marks = same_words(row, take)
        if marks is None:
            continue
        other, first = marks
        # Preserve breakpoints of both linear maps. Only using a duration
        # ratio would put held vowels and pauses in the wrong places.
        knots = np.union1d(time, first[(first > time[0]) & (first < time[-1])])
        pairs_at_voice = clock(np.interp(knots, time, video) * RATE, carry(knots, first, other))
        result.append(dict(voice=row["voice"], clock=pairs_at_voice))
    return result


def field_height(track):
    """Approximate height of the filmed field at the face, in metres.

    Use a single distance over the performance. A moving head should still move
    in the picture, and an individual noisy detection must never make it zoom.
    """
    distance = np.median(np.linalg.norm(track["place"], axis=1))
    high = distance * float(track["size"][0]) / float(track["focal"])
    if not np.isfinite(high) or high <= 0:
        raise ValueError("Invalid scale for the filmed face")
    return round(float(high), 6)


def eye_frame(track):
    """Inter-pupil distance and eye level, in fractions of the frame height."""
    pupils = np.asarray(track["pupils"]) / track["size"][0]
    span = np.linalg.norm(pupils[:, 1] - pupils[:, 0], axis=1)
    y = pupils[:, :, 1].mean(axis=1)
    good = (span > 0) & (span < 1) & (y > 0) & (y < 1)
    if not np.any(good):
        return None
    return {"span": round(float(np.median(span[good])), 6), "y": round(float(np.median(y[good])), 6)}


def prepare(person: str, folder: Path, out: Path, lines: list[str]):
    from ..filmed import KEEP

    script = json.loads((PAGE / person / "speech.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    records = {}
    for take in script["takes"]:
        face = take.get("face") or {}
        line = take["id"]
        if line in records or line not in lines or "late" not in face or not re.fullmatch(r"[a-zA-Z0-9_-]+", line):
            continue
        stem = f"{person}_say_{line}"
        if face.get("film") != stem or "unseen" in stem:
            continue
        clip = folder / (stem + ".mp4")
        if not clip.is_file() or not (KEEP / (stem + "_clean.npz")).is_file():
            raise ValueError(f"{stem}: missing the film or its tracked face")
        track = reading(clip)
        frames, at, _, _, late, _ = timed_frames(track, take, face["begins"], face.get("until", 99), stem)
        if abs(late - face["late"]) > .002:
            raise ValueError(f"{stem}: face and film clocks differ, rebuild the performance")
        row = dict(clock=clock(frames, at), height=field_height(track), eyes=eye_frame(track),
                   voice=take["voice"], file=line + ".mp4")
        row["alternates"] = other_clocks(take, script["takes"], row["clock"])
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            video = Path(tmp) / row["file"]
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(clip),
                            "-map", "0:v:0", "-an", "-map_metadata", "-1",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-g", "8",
                            "-threads", "2", "-movflags", "+faststart", str(video)], check=True)
            os.replace(video, out / video.name)
        records[line] = row
    if missing := set(lines) - records.keys():
        raise ValueError(f"No timed performance for {sorted(missing)}")
    name = out / "index.json"
    name.with_suffix(".tmp").write_text(json.dumps(records))
    os.replace(name.with_suffix(".tmp"), name)
    print(f"{len(records)} private references in {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("person")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lines", nargs="+", required=True, help="Approved, clothed performances only")
    a = p.parse_args()
    prepare(a.person, Path("workspace/studies/pictures") / a.person, a.out, a.lines)
