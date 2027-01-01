"""Keep a spoken performance on the film clock when picture and dialogue were made together.

Review both panels, listen to every word and check the transcript before
using this import. Alignment checks timing and coverage, never the meaning.
The original recordings are untouched. The result is a fresh recording
directory suitable for speech.archive.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import tempfile
import wave

from ..mocap.recording import digest
from . import capture, perform


def extract(movie: Path, target: Path) -> int:
    """Preserve the exact leading silence. Never manufacture a guide or stretch the audio."""
    import cv2

    video = cv2.VideoCapture(str(movie))
    try:
        if not video.isOpened() or abs(video.get(cv2.CAP_PROP_FPS) - perform.RATE) > .001:
            raise ValueError("Camera audio needs a recording at the face sample rate")
        frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        video.release()
    # Use media timestamps. Leading silence in the recording is part
    # of the performance, irrespective of how long the actor waits.
    run = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "2",
                          "-i", str(movie), "-map", "0:a:0", "-vn", "-filter_threads", "1",
                          "-af", f"aresample={perform.HZ}:first_pts=0", "-ac", "1", "-f", "s16le", "-"],
                         capture_output=True)
    if run.returncode or not run.stdout or frames <= 0:
        raise ValueError("No readable speech track in the camera recording")
    samples = len(run.stdout) // 2
    expected = round(frames * perform.HZ / perform.RATE)
    # AAC can finish in a padded audio frame. Reject a missing exposure.
    if abs(samples - expected) > perform.HZ / perform.RATE:
        raise ValueError("Picture and spoken track end at different times")
    with wave.open(str(target), "wb") as w:
        w.setparams((1, 2, perform.HZ, 0, "NONE", ""))
        w.writeframes(run.stdout[:2 * expected])
    return frames


def validate(take: dict, config: dict, page: Path, movie: Path) -> int:
    """Bind the camera, selected waveform and exposure count on every rebuild."""
    identity = take["camera_audio"]
    if (config.get("before") != 0 or config.get("fps") != perform.RATE or "voice_sha256" in config
            or movie is None or digest(movie) != identity.get("movie_sha256")):
        raise ValueError("The camera clock or source film changed")
    with tempfile.TemporaryDirectory() as temp:
        sound = Path(temp)/"embedded.wav"
        frames = extract(movie, sound)
        if (frames != identity.get("frames")
                or digest(sound) != identity.get("wav_sha256")
                or digest(page/take["file"]) != identity["wav_sha256"]):
            raise ValueError("The camera audio does not match the live recording")
    return frames


def voice_window(x, hz):
    """Keep the original length. Suppress only the distant room tone for analysis.

    The feature extractor emphasises high frequencies. A small hiss in
    otherwise silent handles can beat the score of a short final syllable.
    Find the acoustic extent before that filter, leaving a pause on each side
    for stop closures and unvoiced consonants. Keep every interior pause.
    """
    import numpy as np
    from .align import SPOKEN
    from .takes import loudness, LOUD_HZ, PAUSE

    # Power windows are differences of cumulative sums. Use double precision
    # so a quiet word at the end of a long sentence remains measurable.
    y = np.array(x, dtype=np.float64, copy=True)
    if not len(y) or not np.isfinite(y).all() or not np.any(y):
        raise ValueError("No usable sound on the camera clock")
    level = loudness(y, hz)
    active = np.flatnonzero(level > -SPOKEN)
    if not active.size:
        raise ValueError("No speech energy on the camera clock")
    start = max(0, round((active[0] / LOUD_HZ - PAUSE) * hz))
    stop = min(len(y), round((active[-1] / LOUD_HZ + PAUSE) * hz))
    y[:start] = y[stop:] = 0.
    return y, (start / hz, stop / hz)


def aligned(wav: Path, text: str, voice: str):
    """Align the heard words on this clock, using the existing local speech model."""
    from .__main__ import MODEL
    from . import voices
    from .align import Speech, doubt
    from .takes import take

    model = pickle.loads(MODEL.read_bytes())
    x, hz = voices.sound(wav)
    x, bounds = voice_window(x, hz)
    sentence = {"text": text}
    spoken = Speech.of(x, hz, sentence, voice)
    model.fit_level(voice, [spoken])
    missing = []
    doubt(model, spoken, missing=missing)
    if missing:
        raise ValueError(f"Unresolved words on the camera clock: {missing}")
    reading = take(model, x, hz, sentence, voice, None)
    if not reading["words"] or len(reading["words"]) != len(spoken.words):
        raise ValueError("Camera recording did not align to every word")
    if any(b <= bounds[0] or a >= bounds[1] for _, _, a, b in reading["words"]):
        raise ValueError("A word was fitted into the room tone outside the line")
    return reading


def prepare(page: Path, movie: Path, slate: Path, line: str, transcript: str, dest: Path, *, voice: str | None = None):
    """Add an independently named reading of the same words, ready for replay on any existing voice."""
    if dest.exists():
        raise FileExistsError(f"Choose an unused recording directory: {dest}")
    book = json.loads((page / "speech.json").read_text())
    config = json.loads(slate.read_text())
    character, key = capture.safe(book["character"]), capture.safe(line)
    name = capture.safe(voice or (character + "-camera"))
    if (config.get("before") != 0 or config.get("fps") != perform.RATE or "voice_sha256" in config
            or len(config["views"]) < 2):
        raise ValueError("Expected synchronized camera audio, no external guide")
    matches = [t for t in book["takes"] if t["id"] == key]
    script = config.get("script")
    if script is not None:
        if (matches or script.get("character") != character or script.get("id") != key
                or type(script.get("frames")) is not int or script["frames"] <= 0):
            raise ValueError("This new line belongs to a different script or already exists")
    elif not any(t["text"] == transcript for t in matches):
        raise ValueError("Check the spoken words against the existing reading")
    if not transcript.strip() or transcript != config["line"]:
        raise ValueError("Check the spoken words against the script and calibration")
    if any(t["id"] == key and t["voice"] == name for t in book["takes"]):
        raise ValueError("That line and voice already exist")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp)/"recordings"
        stage.mkdir()
        for row in book["takes"]:
            file = row["file"]
            if Path(file).name != file or not file.endswith(".wav") or (page / file).is_symlink():
                raise ValueError("Expected a single local WAV per reading")
            shutil.copyfile(page / file, stage / file)
            row.pop("face", None)
        target = stage / f"{key}-{name}.wav"
        if target.exists():
            raise ValueError("Camera recording would replace another reading")
        frames = extract(movie, target)
        if script is not None and frames != script["frames"]:
            raise ValueError("The film has a different duration from its script")
        speech = aligned(target, transcript, name)
        row = dict(id=key, voice=name, mood="Calm", effort=1., feel={}, breaths=[], file=target.name,
                   camera_audio=dict(frames=frames, movie_sha256=digest(movie), wav_sha256=digest(target)), **speech)
        capture.validate_guide(row, config, stage, movie=movie)
        book["takes"].insert(0, row)
        book["voices"] = {name: {"name": "As filmed", "about": "Dialogue recorded with the performance"}, **book["voices"]}
        book["hears"] = []
        (stage/"speech.json").write_text(json.dumps(book, allow_nan=False, ensure_ascii=False))
        stage.rename(dest)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("recordings", "movie", "calibration", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--line", required=True)
    p.add_argument("--transcript", required=True, help="Heard and verified line, with the original script punctuation")
    p.add_argument("--voice")
    args = p.parse_args()
    row = prepare(args.recordings, args.movie, args.calibration, args.line, args.transcript, args.output, voice=args.voice)
    print(row["id"], row["voice"], len(row["words"]), "words on", row["camera_audio"]["frames"], "exposures")

