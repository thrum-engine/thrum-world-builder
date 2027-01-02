"""Reload a dressed actor, its motion and the surfaces which follow that rig.

This checks the files used by the viewer. It cannot judge acting, contact or
garment fit. Use mocap.check and watch the paired films for those checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_clip(row: dict, data: bytes, body: str, bones: set[str]) -> str:
    """Check the same packed quaternion, translation and optional belt tracks the page reads."""
    name, count, tracks = row["name"], row["samples"], row["bones"]
    if row["body"] != body:
        raise ValueError(f"{name} was fitted to a different body")
    if len(set(tracks)) != len(tracks) or set(tracks) - bones:
        raise ValueError(f"{name} has missing or repeated bone bindings")
    columns = 5 if row.get("pace") else 3
    if count < 2 or not (0 < row["fps"] < float("inf")):
        raise ValueError(f"{name} has an invalid time base")
    size = 8 * len(tracks) * count
    if len(data) != row["bytes"] or len(data) != size + 4 * columns * count:
        raise ValueError(f"{name} has the wrong number of samples")
    stamp = hashlib.sha1(data).hexdigest()[:8]
    if row["file"] != f"{name}.{stamp}.bin":
        raise ValueError(f"{name} differs from its index")
    q = np.frombuffer(data, "<i2", count=size // 2).reshape(count, len(tracks), 4).astype(float) / 32767
    if np.any(np.abs(np.linalg.norm(q, axis=-1) - 1) > 2 / 32767):
        raise ValueError(f"{name} has invalid bone turns")
    if not np.isfinite(np.frombuffer(data, "<f4", offset=size)).all():
        raise ValueError(f"{name} has non-finite motion")
    return hashlib.sha256(data).hexdigest()


def transfer(track, moved, info: dict, body: str, leg: float) -> None:
    """Check the initial transfer on the receiving skeleton, before IK and looping."""
    scale = leg / float(track["leg"])
    if (str(moved["target"]) != body or not np.isfinite(scale) or scale <= 0
            or info.get("ticks") != track["ticks"].tolist()
            or info.get("retained") != track["retained"].tolist()
            or info.get("fps") != float(track["fps"])
            or not np.isclose(info.get("scale", np.nan), scale, rtol=1e-10, atol=0)
            or not np.isclose(moved["scale"], scale, rtol=1e-10, atol=0)):
        raise ValueError("Body, cameras or stride in the motion transfer changed")
    for key in ("channels", "ticks", "index", "retained", "stands", "planted", "rate", "fps", "leg", "source"):
        if not np.array_equal(moved[key], track[key]):
            raise ValueError(f"Recorded {key} changed during motion transfer")
    if ("grasp" in track) != ("grasp" in moved) or ("grasp" in track) != ("grasp" in info):
        raise ValueError("Recorded grasp missing or added on transfer")
    if "grasp" in track and not (np.array_equal(moved["grasp"], track["grasp"])
                                 and np.array_equal(info["grasp"], track["grasp"])):
        raise ValueError("Recorded grasp changed during motion transfer")
    th = moved["th"]
    if (th.shape != track["th"].shape or moved["belt"].shape != (2,)
            or not np.array_equal(th[:, 3:], track["th"][:, 3:])
            or not np.allclose(th[:, :3], track["th"][:, :3] * scale, rtol=1e-10, atol=1e-12)
            or not np.allclose(moved["belt"], track["belt"] * scale, rtol=1e-10, atol=1e-12)):
        raise ValueError("Joint rotations, world travel or belt differ from measured transfer")


def grasp(row, info):
    """Check that the actual viewer grip and the start of reach survived packing."""
    from . import grip
    from .sphere import source_clock

    ticks = np.asarray(info["ticks"])
    samples = source_clock(info, ticks, row["samples"], row["fps"])
    expected = grip.sample(np.asarray(info["grasp"]), ticks, samples, len(samples)-1)
    engaged = np.flatnonzero(expected.any(axis=1))
    prop = row.get("ball") or {}
    clearance = np.asarray(prop.get("clearance"), dtype=float)
    if (clearance.shape != expected.shape or not np.isfinite(clearance).all() or (clearance < 0).any()):
        raise ValueError("Missing or invalid grasp clearance")
    if (len(engaged) == 0 or prop.get("reach") != engaged[0] / row["fps"]
            or not np.array_equal(prop.get("grip"), expected.round(4))):
        raise ValueError("Packed grasp differs from measured timing")


def require_clips(rows: list, films: dict) -> None:
    required = {k for k, v in films.items() if v["kind"] != "picture"} | {"Range"}
    if "Walk" in films:
        required.update(("Start", "Idle", "Stop"))
    missing = required - {r["name"] for r in rows}
    if missing:
        raise ValueError(f"Clips missing from the index: {sorted(missing)}")


def incomplete(root: Path, actor: str, performer: str) -> str:
    """Find a broken motion export on resume, before deciding to skip fitting.

    Only read the index, small packed tracks and provenance fields here. The
    final check measures the transfer again against the actual GLB and films.
    """
    from zipfile import BadZipFile
    from .library import available

    public = root / "web/public"
    motion = public / "lab/motion" / actor
    home = root / "workspace/studies/motion"
    path = motion / "clips.json"
    try:
        body = json.loads((public / "actors" / actor / "actor.json").read_text())["sha256"]
        rows = json.loads(path.read_text())
        films = available(home, actor, performer)
        require_clips(rows, films)
        seen = set()
        for row in rows:
            name, src = row["name"], row["source"]
            if name in seen or Path(name).name != name or Path(row["file"]).name != row["file"]:
                return f"invalid motion entry: {name}"
            seen.add(name)
            path = motion / row["file"]
            read_clip(row, path.read_bytes(), body, set(row["bones"]))
            if src.get("film") and src.get("performer") != performer:
                return f"wrong performer: {name}"
            film = films.get(name)
            if not film or not film.get("paired"):
                continue
            folder = home / "solve" / film["film"] / actor
            path = folder / (name + ".json")
            info = json.loads(path.read_text())
            proof = film.get("track_sha256")
            if (src.get("film") != film["film"] or not src.get("paired") or info["target"] != body or
                    len(info["cameras"]) != src["views"] or info.get("track_sha256") != proof or
                    src.get("track_sha256") != proof):
                return f"stale fit: {path.name}"
            if "grasp" in info:
                grasp(row, info)
            if proof is not None:
                path = folder / "gait.npz"
                with np.load(path, allow_pickle=False) as moved:
                    if str(moved["target"]) != body or str(moved["source"]) != info["source"]:
                        return f"stale transfer: {name}/{path.name}"
    except FileNotFoundError as e:
        return f"missing: {e.filename}"
    except (OSError, EOFError, BadZipFile, ValueError, TypeError, KeyError, AttributeError) as e:
        return f"invalid {path.name}: {e}"
    return ""


def verify(actor: str, performer: str) -> dict:
    from ....contract import ROOT
    from ..clothing.pack import loosen
    from ..motion_check import Glb, Mover
    from ..softbody.subject import JOINT_FIT
    from .fit import recordings
    from .rig import HOME

    public = ROOT / "web/public"
    character = public / "actors" / actor
    model = character / "character.glb"
    meta = json.loads((character / "actor.json").read_text())
    with model.open("rb") as f:
        body = hashlib.file_digest(f, "sha256").hexdigest()
    if meta["sha256"] != body or not meta.get("wears"):
        raise ValueError(f"{actor} needs a matching dressed export")
    glb = Glb(model)
    if glb.doc["skins"][0].get("extras", {}).get("thrumJointFit") != JOINT_FIT:
        raise ValueError("Build the calibrated rig again")
    mover = Mover(glb)
    motion = public / "lab/motion" / actor
    rows = json.loads((motion / "clips.json").read_text())
    _, source = recordings(actor, performer)
    films = {k: v for k, v in source.items() if (HOME / performer / (v["film"] + ".mp4")).is_file()}
    require_clips(rows, films)
    digest, measured = {}, {}
    for row in rows:
        k, src = row["name"], row["source"]
        if k in digest or Path(row["file"]).name != row["file"]:
            raise ValueError(f"Invalid index entry for {k}")
        if src.get("film") and (src.get("performer") != performer or actor.rsplit("-v", 1)[0] != performer and row.get("face")):
            raise ValueError(f"Unexpected performance source for {k}")
        if k in films and films[k]["kind"] not in ("start", "stop") and src.get("film") != films[k]["film"]:
            raise ValueError(f"{k} uses another recording")
        if k in films and films[k].get("paired"):
            from .stereo import fingerprint
            from .plates import first
            code = films[k]["film"]
            sheet = HOME / performer / f"{code}.json"
            meta = first(sheet)
            movie = sheet.with_suffix(".mp4")
            proof = films[k].get("track_sha256")
            if proof is not None:
                from .archive import replay
                track = replay(movie, films[k]["kind"], proof)
                stamp = track["source"]
            else:
                stamp = fingerprint(sheet, movie, films[k]["kind"], meta["model"])
            info = json.loads((HOME / "solve" / code / actor / (k+".json")).read_text())
            if (not src.get("paired") or src.get("views") != len(meta["cameras"]) or
                    info.get("source") != stamp or info.get("target") != body or
                    info.get("track_sha256") != proof or src.get("track_sha256") != proof or
                    len(info.get("cameras",[])) != len(meta["cameras"])):
                raise ValueError(f"{k} does not match the calibrated multi-view input and rig")
            if proof is not None:
                from types import SimpleNamespace
                from .stereo import span
                pivots = SimpleNamespace(pivot=np.asarray(mover.pivot), at={n:i for i,n in enumerate(mover.names)})
                with np.load(HOME / "solve" / code / actor / "gait.npz", allow_pickle=False) as moved:
                    transfer(track, moved, info, body, span(pivots))
                measured[k] = dict(track=proof, cameras=info["retained"], scale=info["scale"],
                                   exposures=len(info["ticks"]))
            if "grasp" in info:
                grasp(row, info)
                if k in measured:
                    measured[k]["grasp"] = info["grasp"]
        digest[k] = read_clip(row, (motion / row["file"]).read_bytes(), body, set(mover.names))
    from ..softbody.response import verify as check_tissue
    attrs = glb.mesh("Body")["primitives"][0]["attributes"]
    tissue = check_tissue(public / "lab/playground" / f"tissue-{actor}.bin", body, glb.read(attrs["TEXCOORD_0"]))
    soft = public / "lab/softbody" / actor
    flesh = json.loads((soft / "flesh.json").read_text())
    if flesh["sha256"] != body or (soft / "flesh.bin").stat().st_size != flesh["bytes"]:
        raise ValueError("Soft body does not match the dressed export")
    clothing = public / "lab/clothing" / actor
    sets = {entry["id"]: entry["file"] for entry in json.loads((clothing / "wardrobe.json").read_text())["sets"]}
    for key in ("base", "sport"):
        file = sets[key]
        head = json.loads((clothing / f"{file}.json").read_text())
        if head["sha256"] != body or head["character"] != actor:
            raise ValueError(f"{key} does not match the dressed export")
        loosen(head, (clothing / f"{file}.bin").read_bytes())
    # A new material or facial surface changes the GLB digest even when every
    # rest joint is unchanged. Compare the hierarchy in name order and ignore
    # signed zero. The exported rest rig consists of local translations.
    joints = sorted((name, mover.names[k] if k >= 0 else None, (v+0.).tolist())
                    for name, k, v in zip(mover.names, mover.parent, mover.offset, strict=True))
    skeleton = hashlib.sha256(json.dumps(joints, allow_nan=False).encode()).hexdigest()
    return dict(actor=actor, body=body, skeleton=skeleton, tissue=tissue, performer=performer, joints=len(mover.names), clips=len(rows),
                samples=sum(row["samples"] for row in rows), tracks=digest, transfers=measured)


def spoken(lines: dict, row: dict, movie: str) -> None:
    """Group alternate voice clocks by the original performance."""
    name, text = row["id"], row["text"]
    words, after = [], 0
    for start, stop, *_ in row["words"]:
        if not after <= start < stop <= len(text):
            raise ValueError(f"{name} has a word outside its script")
        words.append(text[start:stop].casefold().replace("’", "'"))
        after = stop
    if not words or not all(word.strip() for word in words):
        raise ValueError(f"{name} has no aligned words")
    line = lines.setdefault(name, {"words": words, "movies": []})
    if words != line["words"]:
        raise ValueError(f"{name} has different words across readings")
    if movie not in line["movies"]:
        line["movies"].append(movie)
        line["movies"].sort()


def face_files(actor: str, captured: bool, *, public: Path | None = None, rest: Path | None = None) -> dict:
    """Check all fitted face data the animation graph promises the viewer."""
    from ....contract import ROOT
    import re

    lab = (public if public is not None else ROOT / "web/public")/"lab"
    person = re.sub(r"-v\d+$", "", actor)

    def mesh(folder: str, label: str):
        path = lab / folder / actor / label
        info = json.loads(path.with_suffix(".json").read_text())
        if info["character"] != actor or int(info["vertices"]) < 1:
            raise ValueError(f"{label} belongs to another rig")
        data = path.with_suffix(".bin").read_bytes()
        stop = 0
        for name, a in sorted(info["arrays"].items(), key=lambda item:item[1]["at"]):
            dtype = np.dtype(a["type"])
            size = int(np.prod(a["shape"]))
            end = a["at"] + size*dtype.itemsize
            if (dtype.kind not in "fiu" or size < 0 or a["at"] < stop or end > len(data) or
                    not np.isfinite(np.frombuffer(data, dtype, size, a["at"])).all()):
                raise ValueError(f"Bad {label} data in {name}")
            stop = end
        if not stop or len(data)-stop >= 16:
            raise ValueError(f"Unmatched {label} binary")
        return info, hashlib.sha256(data).hexdigest()

    expressions, face_hash = mesh("expressions", "face")
    mouth, teeth_hash = mesh("mouth", "fitted")
    if mouth["vertices"] != expressions["vertices"] or not mouth.get("fine"):
        raise ValueError("The detailed teeth and the face must use the same head")
    living = lab/"living"/actor
    own = json.loads((living/"own.json").read_text())
    labels = set(expressions["own"])
    if len(labels)<11 or set(own["moods"]["names"]) != labels:
        raise ValueError("Missing or stale photographed expressions")
    for title in (*labels, "Calm"):
        if not (lab/"expressions"/actor/"pictures"/(title+".jpg")).stat().st_size:
            raise ValueError(f"No recorded face for {title}")
    for path in (living/"own.bin", living/"lines.webp", living/"moods.webp", lab/"mouth"/actor/"lips.png"):
        if not path.stat().st_size:
            raise ValueError(f"Empty expression data {path.name}")
    result = dict(expressions=sorted(labels), face=face_hash, mouth=teeth_hash)
    if captured:
        from ..speech import binding, capture, observations, replay
        from ..speech.__main__ import check_recordings
        from .recording import digest

        page = lab/"speech"/actor
        versioned = rest is not None or (page/"speech.json").is_file()
        if not versioned:
            page = lab/"speech"/person
        book = json.loads((page/"speech.json").read_text())
        if versioned:
            binding.check(book, actor, rest)
        check_recordings(book, page)
        folder = capture.library(person)
        refs = replay.files(person, folder, json.loads((folder/"takes.json").read_text()))
        seen = set()
        dialogue = result["dialogue"] = {}
        for row in book["takes"]:
            face = row["face"]
            meta = face["capture"]
            key = row["id"], meta.get("from_voice", row["voice"])
            movie, slate = refs[key]
            recording = observations.find(movie, slate)
            film_id = digest(movie)
            if (meta.get("measurements") != (recording.identity if recording else None) or
                    meta["source"] != digest(slate)[:16]+"-"+film_id[:16] or
                    not meta.get("registered") or meta.get("clock")!="camera" or
                    not face["file"].endswith("."+digest(page/face["file"])[:12]+".face.bin")):
                raise ValueError(f"Unverified speech performance {key}")
            spoken(dialogue, row, film_id)
            seen.add(key)
        if seen != set(refs):
            raise ValueError("Captured readings and viewer take list differ")
        result["captures"] = len(replay.tracks(person, page))
        result["readings"] = len(book["takes"])
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("actor")
    ap.add_argument("performer")
    ap.add_argument("--performance", action="store_true")
    ap.add_argument("--captured", action="store_true")
    ap.add_argument("--rest", type=Path, help="Require a versioned performance fitted to this rest mesh")
    ap.add_argument("--receipt", type=Path, help="Record all active viewer products for later comparison")
    ap.add_argument("--voice", action="store_true", help="Include generated speech in a receipt")
    args = ap.parse_args()
    result = verify(args.actor, args.performer)
    if args.performance or args.captured:
        result.update(face_files(args.actor, args.captured, rest=args.rest))
    if args.receipt:
        from ....contract import ROOT
        from . import comparison, receipt
        if args.captured or args.voice:
            # The contact checks use the same split vertices as the exported
            # mesh. A fresh studio has no previously generated triangle table.
            from ..speech.surface import lips
            lips(ROOT/"web/public/lab/speech/lips.json", log=lambda _: None)
        if films := comparison.prepare(ROOT, result):
            result["motion_movies"] = films
        receipt.write(args.receipt, receipt.collect(ROOT/"web", result, voice=args.voice))
    print(json.dumps(result, indent=2))
