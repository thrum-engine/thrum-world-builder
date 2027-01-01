"""Save reviewed camera measurements once, before binding any actor.

    python -m thrum_pipeline.sculpt.joint.speech.observations path/to/speech/capture/speaker

Run after the first approved fit. The bundle preserves the original
landmarks, camera solution, refined expression trajectory, shoulder flow
and semantic masks. It contains neither an actor's deformed vertices nor
the normal images used to refine the trajectory. The receiving build
checks the camera agreement again, then measures the lips and fits them
to its own teeth, jaw and rest shape.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import tempfile

import numpy as np

from ..filmed import KEEP
from ..mocap.recording import digest, writing

VERSION = "speech-observations-1"
TRACKS = ("video", "glr", "head")


def root(cache: Path, capture: dict) -> Path:
    """Isolate a recorded solve from live tracker caches."""
    if "measurements" not in capture:
        return cache
    identity = capture["measurements"]
    if not isinstance(identity, str) or not re.fullmatch("[a-f0-9]{64}", identity):
        raise ValueError("Invalid speech recording identifier")
    return cache/"recorded"/identity


def save(path: Path, raw: bytes, *, after: Path | None = None):
    if path.exists():
        if digest(path) != hashlib.sha256(raw).hexdigest():
            raise ValueError(f"Different recorded data already exists at {path}")
        if after is None or path.stat().st_mtime_ns >= after.stat().st_mtime_ns:
            return
    with writing(path) as output:
        output.write(raw)


@dataclass(frozen=True)
class Recording:
    movie: Path
    package: Path
    identity: str

    def open(self):
        raw = self.package.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.identity:
            raise ValueError(f"Changed measurements for {self.movie.name}")
        return np.load(BytesIO(raw), allow_pickle=False)

    def restore(self, base: Path) -> None:
        with self.open() as data:
            for name in TRACKS:
                save(base/(self.movie.stem+"."+name+".npz"), data[name].tobytes())
            if "shoulders" in data:
                save(base/"shoulders.npz", data["shoulders"].tobytes())

    def labels(self, front: Path, cache: Path) -> None:
        with self.open() as data:
            if "paired_"+hashlib.sha256(data["head"].tobytes()).hexdigest()[:24] != front.stem:
                raise ValueError(f"Recorded head changed for {front.name}")
            for name in ("clean","seen"):
                save(cache/(front.stem+"_"+name+".npz"), data[name].tobytes(), after=front)


def find(movie: Path, slate: Path) -> Recording | None:
    """A missing or corrupt member of a declared set is an error."""
    folder = movie.parent/"observations"
    if not folder.exists():
        return None
    index = json.loads((folder/"index.json").read_text())
    row = index.get("movies",{}).get(movie.name)
    if (index.get("format") != VERSION or not row or row.get("movie") != digest(movie)
            or row.get("slate") != digest(slate)):
        raise ValueError(f"Camera measurements do not match {movie.name}")
    path = folder/(movie.stem+".npz")
    if not path.is_file() or digest(path) != row.get("sha256"):
        raise ValueError(f"Missing or changed measurements for {movie.name}")
    return Recording(movie,path,row["sha256"])


def validate(movie, slate, item):
    views = json.loads(slate.read_text())["views"]
    rects = [v["panel"] for v in views]
    media, calibration = digest(movie), digest(slate)
    head_hash = hashlib.sha256(item["head"]).hexdigest()
    with (np.load(BytesIO(item["video"])) as track, np.load(BytesIO(item["glr"])) as glr,
          np.load(BytesIO(item["head"])) as head, np.load(BytesIO(item["clean"])) as clean,
          np.load(BytesIO(item["seen"])) as masks):
        n = len(track["seconds"])
        if (len(rects) not in (2,3) or n < 2 or track["points"].shape != (n,len(views),478,3)
                or not np.array_equal(track["rects"], rects)
                or any(float(q["fps"]) != 24 for q in (track,glr,head,clean))
                or not np.allclose(track["seconds"], np.arange(n)/24, atol=.001, rtol=0)):
            raise ValueError("The camera clocks or panel layout disagree")
        a, b = str(glr["source"]), str(track["source"])
        source = "face-joint-1:"+a+":"+b
        if (not a.startswith("glr-plates-1:"+media+":") or not a.endswith(":"+json.dumps(rects))
                or not b.startswith("face-track-1:video:") or ":"+media+":" not in b
                or not b.endswith(":"+calibration) or str(head["source"]) != source
                or str(clean["source"]) != source or str(clean["capture"]) != head_hash):
            raise ValueError("The camera fit belongs to another recording")
        p = glr["points"]
        if (p.shape != (len(views),n,len(glr["index"]),2) or not np.isfinite(p).all()
                or not np.array_equal(clean["other_points"],p[1:])
                or not np.array_equal(clean["other_sigmas"],glr["unsure"][1:])
                or not np.array_equal(clean["index"],glr["index"])
                or not np.array_equal(head["index"],glr["index"])
                or not np.array_equal(p[0],head["points"]) or not np.array_equal(p[0],clean["points"])
                or len(head["cameras"])!=len(views) or len(clean["psi"])!=n
                or not np.isfinite(clean["psi"]).all() or len(masks["parts"])!=n
                or masks["parts_box"].shape!=(n,3) or np.any(masks["parts_box"][:,2]<=0)):
            raise ValueError("The fitted face, markers and semantic labels disagree")
        if "shoulders" in item:
            with np.load(BytesIO(item["shoulders"])) as s:
                if ":"+head_hash+":" not in str(s["source"]) or s["flow"].shape[1]!=n:
                    raise ValueError("Shoulders belong to a different recording")
    return dict(movie=media, slate=calibration, frames=n, panels=len(views))


def freeze(folder: Path, *, cache: Path = KEEP) -> dict:
    from . import capture, replay

    output = folder/"observations"
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((folder/"takes.json").read_text())
    files = replay.files(manifest["character"], folder, manifest)
    index = {}
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        dest = Path(temp)/"observations"
        dest.mkdir()
        for movie, slate in files.values():
            base = cache/"capture"/capture.key_for(movie,slate)
            paths = {k:base/(movie.stem+"."+k+".npz") for k in TRACKS}
            stem = "paired_"+digest(paths["head"])[:24]
            paths["clean"] = cache/(stem+"_clean.npz")
            if (base/"shoulders.npz").is_file():
                paths["shoulders"] = base/"shoulders.npz"
            data = {k:p.read_bytes() for k,p in paths.items()}
            labels = BytesIO()
            with np.load(cache/(stem+"_seen.npz")) as src:
                np.savez_compressed(labels, parts=src["parts"], parts_box=src["parts_box"])
            data["seen"] = labels.getvalue()
            about = validate(movie,slate,data)
            target = dest/(movie.stem+".npz")
            np.savez(target, **{k:np.frombuffer(v,np.uint8) for k,v in data.items()})
            index[movie.name] = dict(about,sha256=digest(target))
        (dest/"index.json").write_text(json.dumps(dict(format=VERSION,movies=index),indent=2)+"\n")
        if json.loads((folder/"takes.json").read_text()) != manifest or replay.files(manifest["character"],folder,manifest) != files:
            raise ValueError("The performance library changed while reading it")
        dest.rename(output)
    return index


if __name__ == "__main__":
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("folder", type=Path)
    opt = command.parse_args()
    for name,row in freeze(opt.folder).items():
        print(f"{name}: {row['panels']} panels, {row['frames']} exposures")

