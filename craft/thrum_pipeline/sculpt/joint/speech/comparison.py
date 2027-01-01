"""Local comparison movies for signed multi-camera speech.

Keep one original video stream, without sound, per approved capture. A viewer
selects a rectangle as it turns. Switching angles preserves the exact exposure.
Only the offline capture archive may supply images. This is separate from all
deliverable assets, in the same private directory as speech.reference.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from ..filmed import KEEP
from ..mocap.recording import digest
from . import binding, capture, landmarks, observations, perform, reference, replay


def outputs(folder):
    """Plan all silent movies even when one has gone missing since the last run."""
    manifest = json.loads((folder / "takes.json").read_text())
    names = set()
    for entry in manifest.get("lines", {}).values():
        for row in (entry, *entry.get("additional", [])):
            names.add(capture.key_from_digests(row["movie_sha256"], row["slate_sha256"]) + ".mp4")
    return sorted(names)


def fitted_clock(face, seconds):
    """Match each captured exposure to its time on this specific voice."""
    samples = face.get("mouth") or []
    video = np.asarray(seconds, dtype=float)
    if len(samples) != len(video) or len(video) < 2:
        raise ValueError("A film needs one lip sample per exposure")
    return reference.clock(video * perform.RATE, [s[0] for s in samples])


def layout(slate, tracking):
    """A fixed scale and eye line. Never recenter to chase a moving face."""
    panels = landmarks.rectangles(slate["size"], slate)
    if not np.array_equal(panels, tracking["rects"]) or float(tracking["fps"]) != perform.RATE:
        raise ValueError("The camera layout or recording rate no longer matches the tracked film")
    times = tracking["seconds"]
    if not np.allclose(times, np.arange(len(times)) / perform.RATE, atol=.001, rtol=0):
        raise ValueError("Need a continuous camera clock")
    points = tracking["points"]
    if points.shape[:2] != (len(times), len(panels)):
        raise ValueError("Incomplete face tracking")
    pupils = points[:, 0, [468, 473], :2]
    first = panels[0]
    eyes = reference.eye_frame(dict(pupils=pupils, size=(first[3], first[2])))
    if not eyes:
        raise ValueError("The front camera has no measured eye level")
    # Use the first neutral exposures. Recomputing this offset every frame
    # would cancel real head movement. Profile views can lack visible irises.
    def centre(camera, markers, width, height):
        pair = points[:5, camera][:, markers, :2].mean(axis=1)
        good = pair[np.isfinite(pair).all(axis=1)]
        if len(good):
            xy = np.median(good, axis=0) / [width, height]
            if ((xy >= 0) & (xy <= 1)).all():
                return xy.round(6).tolist()
        return None

    views = []
    for i, (view, panel) in enumerate(zip(slate["views"], panels)):
        yaw = float(view["yaw"])
        if not -180 <= yaw <= 180:
            raise ValueError("Invalid camera direction")
        views.append(dict(yaw=yaw, panel=panel,
                          eyes=centre(i, [468, 473], *panel[2:]),
                          mouth=centre(i, [13, 14], *panel[2:])))
    return dict(eyes=eyes, size=slate["size"], views=views)


def packet_index(meta, packets, times, length):
    """Point to the original H.264 samples in *decode* order.

    Browser playback and the drawing of a 3D pose normally run on two
    separate clocks. A small index lets the local viewer pick an original
    frame by exposure number without converting or re-encoding a picture.
    Other codecs retain ordinary video playback.
    """
    if meta.get("codec_name") != "h264" or meta.get("codec_tag_string") != "avc1":
        return None
    # ffprobe writes 16 hex bytes per line before its ASCII column.
    header = bytes.fromhex("".join(
        row.split(":", 1)[1][:40] for row in meta["extradata"].splitlines() if row.strip()))
    if len(header) != int(meta["extradata_size"]) or len(header) < 7 or header[0] != 1:
        raise ValueError("Invalid AVC decoder configuration")
    numerator, denominator = map(int, meta["time_base"].split("/"))
    ticks = numerator / denominator
    samples = []
    end = 0
    for p in packets:
        begin, size = int(p["pos"]), int(p["size"])
        t = int(p["pts"]) * ticks
        frame = round(t * perform.RATE)
        if (not 0 <= frame < len(times) or abs(float(times[frame]) - t) > .001 or
                begin < end or size <= 0 or begin + size > length):
            raise ValueError("A video sample differs from its fitted exposure")
        samples.append([frame, begin, size, int("K" in p["flags"])])
        end = begin + size
    if (not samples or samples[0][0] != 0 or not samples[0][3] or
            sorted(row[0] for row in samples) != list(range(len(times)))):
        raise ValueError("Missing or repeated video exposures")
    return dict(header=header.hex(), samples=samples, bytes=length)


def indexed(path, times):
    def probe(*fields):
        raw = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                       "-of", "json", *fields, str(path)])
        return json.loads(raw)

    meta, = probe("-show_data", "-show_entries",
                  "stream=codec_name,codec_tag_string,extradata,extradata_size,time_base")["streams"]
    packets = probe("-show_entries", "packet=pts,pos,size,flags")["packets"]
    return packet_index(meta, packets, times, path.stat().st_size)


def muted(movie, output):
    # Remux the original compressed pictures. No second colour transform,
    # audio track, camera metadata, fade or retimed edit.
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(movie),
                    "-map", "0:v:0", "-map_metadata", "-1", "-map_chapters", "-1",
                    "-an", "-c:v", "copy", "-movflags", "+faststart", str(output)], check=True)


def prepare(person, folder, page, out, *, cache=KEEP, actor=None):
    """Publish a validated, local-only index last. Keep independent retakes."""
    capture.safe(person)
    manifest = folder / "takes.json"
    script = page / "speech.json"
    prior = (digest(manifest), digest(script))
    sources = replay.files(person, folder, json.loads(manifest.read_text()))
    book = json.loads(script.read_text())
    if actor:
        binding.check(book, actor)
    if book.get("character") != person or not book.get("takes"):
        raise ValueError("A fitted book for this speaker is required")
    out.mkdir(parents=True, exist_ok=True)
    records, films = {}, {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for take in book["takes"]:
            line, voice = map(capture.safe, (take["id"], take["voice"]))
            face = take["face"]
            link = face["capture"]
            original = capture.safe(link.get("from_voice", voice))
            movie, slate = sources[line, original]
            key = capture.key_for(movie, slate)
            if link.get("source") != key or link.get("movie") != movie.name or link.get("clock") != "camera":
                raise ValueError("The accepted take and this face use different films")
            if key not in films:
                base = observations.root(cache, link) / "capture" / key
                config = json.loads(slate.read_text())
                head = base / (movie.stem + ".head.npz")
                stamp = "paired_" + digest(head)[:24]
                with np.load(head) as fitted, np.load(base / (movie.stem + ".video.npz")) as data:
                    meta = layout(config, data)
                    meta["height"] = reference.field_height(fitted)
                    meta["file"] = key + ".mp4"
                    seconds = data["seconds"]
                muted(movie, stage / meta["file"])
                stream = indexed(stage / meta["file"], seconds)
                if stream:
                    meta["stream"] = stream
                if capture.key_for(movie, slate) != key:
                    raise ValueError("The recording changed during comparison preparation")
                films[key] = (stamp, meta, seconds, config["line"], link.get("measurements"))
            stamp, meta, seconds, text, record = films[key]
            if face["film"] != stamp or take["text"] != text or link.get("measurements") != record:
                raise ValueError("The measured face or words differ from the accepted recording")
            row = dict(meta, voice=voice, face=face["file"], clock=fitted_clock(face, seconds))
            if line in records:
                records[line]["alternates"].append(row)
            else:
                records[line] = dict(row, alternates=[])
        if prior != (digest(manifest), digest(script)):
            raise ValueError("The performance library changed while preparing comparison films")
        index = stage / "index.json"
        index.write_text(json.dumps(records, allow_nan=False, separators=(",", ":")))
        for video in stage.glob("*.mp4"):
            video.replace(out / video.name)
        index.replace(out / index.name)
    print(f"{len(films)} private camera films for {len(book['takes'])} readings")
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("person")
    p.add_argument("--actor", help="An actor-specific playback directory")
    args = p.parse_args()
    key = binding.location(args.person, args.actor)
    prepare(args.person, perform.HOME / "capture" / args.person, perform.PAGE / key,
            Path("web/.local-reference") / key, actor=args.actor)
