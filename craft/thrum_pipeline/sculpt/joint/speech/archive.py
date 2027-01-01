"""Freeze a reviewed multiview performance library for a fresh build.

The source is a directory with recordings and their speech.json. A choice
is a list of {id, voice, movie, calibration}. Paths are relative to the
choice file. Include a second movie for another reading if the words differ.
Only lines that have been reviewed are included. Add --with-measurements
after the approved films have been measured on the source machine.

With --new CHARACTER the first script has camera audio. Select one
{id, movie, calibration, transcript} per line after listening to the film.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from . import capture
from ..mocap.recording import digest


def freeze(page: Path, choices: Path, dest: Path, *, with_measurements: bool = False, cast: Path | None = None):
    from .learn import same_words

    if dest.exists():
        raise FileExistsError(f"Choose an unused archive path. {dest} is already present.")
    source = json.loads((page/"speech.json").read_text())
    actor = capture.safe(source["character"])
    chosen = json.loads(choices.read_text())
    if not chosen or not isinstance(chosen, list):
        raise ValueError("Choose at least one approved calibration and film")
    rows = {(t["id"], t["voice"]): t for t in source["takes"]}
    if len(rows) != len(source["takes"]):
        raise ValueError("Duplicate reading in the recording index")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        output = Path(temp)/"archive"
        output.mkdir()
        entries, refs, audio = {}, {}, {}
        for plan in chosen:
            name, voice = capture.safe(plan["id"]), capture.safe(plan["voice"])
            key = name, voice
            if key not in rows or key in refs:
                raise ValueError(f"Unknown or duplicate choice {key}")
            movie, calibration = (choices.parent / plan[k] for k in ("movie", "calibration"))
            tag = capture.safe(movie.stem)
            if movie.suffix != ".mp4" or calibration.suffix != ".json":
                raise ValueError("Expected an MP4 and a JSON calibration")
            info = json.loads(calibration.read_text())
            if len(info.get("views", [])) < 2:
                raise ValueError("A speaking performance needs at least two recorded angles")
            capture.validate_guide(rows[key], info, page, movie=movie)
            ref = dict(film=tag, voice=voice)
            for path, suffix, field in ((movie, ".mp4", "movie_sha256"), (calibration, ".json", "slate_sha256")):
                new = output / (tag+suffix)
                if new.exists():
                    raise ValueError(f"Duplicate capture name {tag}")
                shutil.copyfile(path, new)
                ref[field] = digest(new)
            refs[key] = ref
            if name in entries:
                entries[name].setdefault("additional", []).append(ref)
            else:
                entries[name] = ref
        approved = []
        for key, t in rows.items():
            name, voice = key
            if name not in entries:
                continue
            if key not in refs:
                primary = rows[name, entries[name]["voice"]]
                if (primary["text"] != t["text"] or not primary["sounds"] or not t["sounds"]
                        or same_words(t, primary) is None):
                    raise ValueError(f"A different performance is needed for {key}")
            file = t["file"]
            if Path(file).name != file or Path(file).suffix != ".wav":
                raise ValueError("Expected a single WAV file")
            shutil.copyfile(page/file, output/file)
            audio[file] = digest(output/file)
            approved.append({k: v for k,v in t.items() if k != "face"})
        keep = {t["voice"] for t in approved}
        book = dict(source, takes=approved, hears=[], voices={k:v for k,v in source["voices"].items() if k in keep})
        book.pop("binding", None)
        (output/"speech.json").write_text(json.dumps(book, allow_nan=False, ensure_ascii=False))
        manifest = dict(format="multiview-1", character=actor, lines=entries, audio_sha256=audio,
                        recordings_sha256=digest(output/"speech.json"))
        if cast is not None:
            from . import master

            manifest["master"] = capture.safe(cast.name)
            pair = output / "master" / manifest["master"]
            pair.mkdir(parents=True)
            for field in ("head", "profile"):
                name = field + ".png"
                shutil.copyfile(cast/name, pair/name)
            master.archived(output, manifest, (output/(r["film"]+".json") for r in refs.values()))
        (output/"takes.json").write_text(json.dumps(manifest, indent=2)+"\n")
        if with_measurements:
            from . import observations

            observations.freeze(output)
            manifest["measurements_sha256"] = digest(output/"observations"/"index.json")
            (output/"takes.json").write_text(json.dumps(manifest, indent=2)+"\n")
        output.rename(dest)
    return manifest


def first(character: str, choices: Path, dest: Path, *, with_measurements: bool = False, cast: Path | None = None):
    """Import a reviewed first script without inventing guide voices.

    Every entry selects a film, its directions' calibration, and the words
    independently heard in it. Reuse the same checks as a single camera
    import and preserve the order of the chosen lines in the viewer.
    """
    from . import camera_audio
    from .takes import LOUD_HZ

    if dest.exists():
        raise FileExistsError(dest)
    actor = capture.safe(character)
    selected = json.loads(choices.read_text())
    fields = {"id", "movie", "calibration", "transcript"}
    if (not isinstance(selected, list) or not selected or any(
            not isinstance(row, dict) or set(row) != fields
            or not all(isinstance(s, str) and s.strip() for s in row.values()) for row in selected)):
        raise ValueError("Choose an id, movie, calibration and heard transcript for each line")
    if len({item["id"] for item in selected}) != len(selected):
        raise ValueError("Choose a single delivery of each new line")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        page = stage/"empty"
        page.mkdir()
        catalog = dict(character=actor, note="Dialogue as recorded in the source films.",
                       voices={}, takes=[], hears=[], loud_hz=LOUD_HZ)
        (page/"speech.json").write_text(json.dumps(catalog))
        plans = []
        for i, row in enumerate(reversed(selected)):
            movie, slate = [(choices.parent/row[k]).resolve() for k in ("movie", "calibration")]
            if not json.loads(slate.read_text()).get("script"):
                raise ValueError("Use a new character's camera script")
            fresh = stage/str(i)
            take = camera_audio.prepare(page, movie, slate, row["id"], row["transcript"], fresh)
            plans.append(dict(id=take["id"], voice=take["voice"], movie=str(movie), calibration=str(slate)))
            page = fresh
        plan = stage/"selected.json"
        plan.write_text(json.dumps(plans[::-1]))
        return freeze(page, plan, dest, with_measurements=with_measurements, cast=cast)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recordings", type=Path, nargs="?")
    p.add_argument("--new", metavar="CHARACTER", help="Reviewed first script with camera audio and a transcript per take")
    p.add_argument("choices", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--master", type=Path, help="Include the original head.png and profile.png matching every film")
    p.add_argument("--with-measurements", action="store_true",
                   help="Include the reviewed multiview solve. Require every film and label set.")
    args = p.parse_args()
    if (args.new is None) == (args.recordings is None):
        p.error("Supply existing recordings or --new CHARACTER")
    make, source = (first, args.new) if args.new is not None else (freeze, args.recordings)
    data = make(source, args.choices, args.destination, with_measurements=args.with_measurements, cast=args.master)
    print("Frozen", len(data["lines"]), "lines for", data["character"])
