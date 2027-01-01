"""Prepare a multi-angle dialogue take locally. Does not rent a GPU.

    python -m thrum_pipeline.sculpt.joint.speech.direct \\
        SPEECH_DIRECTORY angles.png DIRECTIONS.json UNUSED_OUTPUT
    python -m thrum_pipeline.sculpt.joint.speech.direct \\
        --new CHARACTER angles.png DIRECTIONS.json UNUSED_OUTPUT

For existing recordings, specify a unique name, line id, voice and moment
for each take. The words and duration come from that reading in speech.json.
With --new, include text, seconds and camera audio instead of a voice.
The default "audio": "guide" locks the take to the WAV. "audio": "camera"
asks for a performance with its own sound and timing. Review the spoken
words and import with speech.camera_audio before archiving that version.
For a new line with no guide yet, omit voice and give "audio": "camera",
"text" and "seconds" including pauses. The returned slate identifies the
speaker, new line, text and exact exposure count for the reviewed import.
Repeated directions use the same seed unless one is specified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from . import capture, delivery, landmarks, perform
from ..mocap.recording import digest


def plate(path: Path):
    from PIL import Image

    meta = json.loads(path.with_suffix(".json").read_text())
    if path.suffix.lower() != ".png" or meta.get("first_sha256") != digest(path):
        raise ValueError("The opening plate differs from its calibration")
    with Image.open(path) as im:
        size = list(im.size)
        im.verify()
    views = landmarks.rectangles(size, meta)
    w, h = size
    if len(views) not in (2, 3) or w % len(views):
        raise ValueError("Expected two or three equal camera panels")
    span = w // len(views)
    if views != [[i * span, 0, span, h] for i in range(len(views))]:
        raise ValueError("Expected side-by-side cameras with equal framing")
    if len(views) == 3 and abs(meta["views"][2]["yaw"]) != 90:
        raise ValueError("The third camera must show a true profile")
    angle = meta["views"][1]["yaw"]
    if not isinstance(angle, (int,float)) or not (25 <= abs(angle) <= 60 or len(views) == 2 and abs(angle) == 90):
        raise ValueError("Use a three-quarter second view or a front and profile pair")
    return meta


def prepare(page: Path | None, image: Path, directions: list, dest: Path, *, character: str | None = None):
    """Package everything required by the existing film queue. Fail before publishing a partial set."""
    image, dest = image.resolve(), dest.resolve()
    if dest.exists():
        raise FileExistsError(f"Choose an unused rehearsal directory: {dest}")
    if not isinstance(directions, list) or not directions:
        raise ValueError("Supply at least one take")
    meta = plate(image)
    angle = meta["views"][1]["yaw"]
    if (page is None) == (character is None):
        raise ValueError("Choose an existing recording directory or a new character")
    book = (json.loads((page / "speech.json").read_text()) if page is not None
            else dict(character=character, takes=[], voices={}))
    actor = capture.safe(book["character"])
    jobs = {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp)/"takes"
        inputs = stage/"inputs"
        inputs.mkdir(parents=True)
        for reading in directions:
            name = capture.safe(reading["name"])
            if name in jobs or name == image.stem:
                raise ValueError(f"Choose a unique film name: {name}")
            key = capture.safe(reading["id"])
            style = reading.get("style", "close")
            audio = reading.get("audio", "guide")
            new_line = "text" in reading
            if new_line:
                line, duration = reading["text"], reading.get("seconds")
                if audio != "camera" or "voice" in reading or not isinstance(line, str) or not line.strip():
                    raise ValueError("A new line needs the camera voice and non-empty text")
                if any(t["id"] == key for t in book["takes"]):
                    raise ValueError(f"{key} exists. Select its recorded voice to preserve the words.")
                if type(duration) not in (int, float) or not 0. < duration < float("inf"):
                    raise ValueError("Specify a positive duration in seconds, including the pauses")
                voice = actor + "-camera"
            else:
                voice = capture.safe(reading["voice"])
                chosen = [t for t in book["takes"] if t["id"] == key and t["voice"] == voice]
                if len(chosen) != 1 or voice not in book["voices"]:
                    raise ValueError(f"Expected a single {voice} recording of {key}")
                take = chosen[0]
                line = take["text"]
                file = page/take["file"]
                if file.name != take["file"] or file.suffix.lower() != ".wav" or file.is_symlink():
                    raise ValueError("Expected a local recording in the speech directory")
                samples, hz = perform.sound(file)
                duration = perform.BEFORE + len(samples)/hz + perform.AFTER
                if "seconds" in reading:
                    if audio != "camera":
                        raise ValueError("The guide sets its own duration")
                    duration = reading["seconds"]
                    if type(duration) not in (int, float) or not 0. < duration < float("inf"):
                        raise ValueError("Specify a positive duration in seconds, including the pauses")
            prompt = delivery.direct(reading["moment"], line, style=style, angle=angle, audio=audio,
                                     profile=len(meta["views"]) == 3)
            if audio == "camera":
                frames = perform.pictures(duration)
                slate = dict(meta, before=0., fps=perform.RATE, line=line, source="unsegmented speech, H3 original clock")
                if new_line:
                    slate["script"] = dict(character=actor, id=key, frames=frames)
                sound = dict(sound=True)
            else:
                wav = inputs/(name+".wav")
                frames = perform.track(samples, hz, wav)
                slate = dict(meta, before=perform.BEFORE, fps=perform.RATE, line=line, voice_sha256=digest(wav))
                if capture.validate_guide(take,slate,page) != frames:
                    raise ValueError("The recording changed while preparing the guide")
                sound = dict(track=str(dest/"inputs"/wav.name), voice_sha256=slate["voice_sha256"])
            seed = reading.get("seed",int.from_bytes(hashlib.sha256((line+voice).encode()).digest()[:4],"big")%2147483647)
            if type(seed) is not int or not 0<=seed<2**32:
                raise ValueError("Use an unsigned 32-bit film seed")
            (inputs/(name+".json")).write_text(json.dumps(slate,ensure_ascii=False,indent=2)+"\n")
            jobs[name] = dict(name=name, person="takes", kind="film", size=meta["size"], frames=frames,
                              before=slate["before"], seed=seed, sources=[str(image)],
                              still_sha256=meta["first_sha256"], prompt=prompt, **sound)
        (stage/"directions.json").write_text(json.dumps(dict(character=actor, takes=directions),ensure_ascii=False,indent=2)+"\n")
        (stage/"audio_guides.json").write_text(json.dumps(jobs,ensure_ascii=False,indent=2)+"\n")
        stage.rename(dest)
    return jobs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("speech", type=Path, nargs="?")
    p.add_argument("--new", metavar="CHARACTER", help="First script for a speaker without recordings. Use camera audio.")
    p.add_argument("plate", type=Path)
    p.add_argument("directions", type=Path)
    p.add_argument("output", type=Path)
    o = p.parse_args()
    for name,row in prepare(o.speech, o.plate, json.loads(o.directions.read_text()), o.output, character=o.new).items():
        print(f'{name}   {row["frames"]} frames, seed {row["seed"]}\n{row["prompt"]}')

