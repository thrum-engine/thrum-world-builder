"""Two synchronised views from a locked casting sheet, without a redraw.

Use only the studio's separated head and profile portraits. The full
turnaround and the secondary hair, skin and expression sheets are not
inputs. The head model estimates only crop scale and orientation. Neither
photo is warped. The subsequent film solve calibrates its own cameras.

    python -m thrum_pipeline.sculpt.joint.speech.master PROJECT UNUSED_DIRECTORY
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import subprocess as sp

import numpy as np

from ..mocap.recording import digest


def locked(project: str) -> Path:
    """The casting selected in the studio, even if an old sheet is still accepted."""
    from ..from_studio import ROOT, cast_as
    from .capture import safe

    chosen = cast_as(safe(project))
    if not chosen or Path(chosen).name != chosen or chosen in (".", ".."):
        raise ValueError(f"No locked casting for {project}")
    return ROOT/"workspace/playground"/project/"sheets/cast"/chosen


def verify(cast: Path, meta: dict) -> None:
    """Reject missing, stale, swapped or replaced portraits before using a take."""
    views = meta.get("views", [])
    if meta.get("master") != cast.name or len(views) != 2:
        raise ValueError("This film belongs to a different master")
    for view, (name, allowed) in zip(views, (("head", (0,)), ("profile", (-90, 90))), strict=True):
        if (view.get("field") != name or view.get("yaw") not in allowed
                or digest(cast/(name+".png")) != view.get("portrait_sha256")):
            raise ValueError(f"The locked {name} differs from the film")


def archived(folder: Path, manifest: dict, slates) -> Path | None:
    """Resolve the private originals, independent of the current studio casting.

    Existing libraries without an attached portrait pair still replay. An
    archive that declares a pair must have both portraits and the same two
    digests on every take, including alternate readings.
    """
    if "master" not in manifest:
        return None
    from .capture import safe

    root = folder / "master"
    pair = root / safe(manifest["master"])
    if root.is_symlink() or pair.is_symlink() or not pair.is_dir():
        raise ValueError("Missing or linked master portrait directory")
    for field in ("head", "profile"):
        path = pair / (field + ".png")
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked {field} portrait in speech archive")
    rows = list(slates)
    if not rows:
        raise ValueError("No master performances in archive")
    for path in rows:
        verify(pair, json.loads(path.read_text()))
    return pair


def from_project(project: str, folder: Path) -> dict:
    cast = locked(project)
    result = prepare(cast, folder)
    verify(locked(project), result)
    return result


def oriented(image, noise, model, profile):
    """Read the side from the photographed skull, without reflecting it."""
    points = np.column_stack((model*1000., np.ones(len(model))))
    if (points.shape != (len(image), 4) or image.shape != (len(points), 2)
            or noise.shape != (len(points),) or not np.isfinite(points).all()
            or not np.isfinite(image).all() or not np.all(np.isfinite(noise) & (noise > 0))):
        raise ValueError("Invalid head landmarks")
    weight = 1/noise
    for _ in range(5):
        fit, _, rank, _ = np.linalg.lstsq(points*weight[:, None], image*weight[:, None], rcond=None)
        if rank != 4:
            raise ValueError("Unable to measure the casting camera")
        weight = (noise**2+np.square(points@fit-image).sum(1))**-.5
    scale = np.linalg.norm(fit[:3], axis=0)
    yaw = (90 if fit[2, 0] < 0 else -90) if profile else 0
    expected = [1., 0., 0.] if not yaw else [0., 0., -np.sign(yaw)]
    if not (scale.min() > 0 and fit[:3, 0]@expected > np.cos(np.deg2rad(15))*scale[0]
            and -fit[1, 1] > np.cos(np.deg2rad(15))*scale[1]):
        raise ValueError("Expected the locked front and true profile portraits")
    lo, hi = np.quantile(image, [.01, .99], axis=0)
    return yaw, ((lo+hi)/2, (hi[1]-lo[1])/scale[1], scale[1])


def measure(image, noise, model, yaw):
    """Validate a requested camera and return its crop measurements."""
    seen, pose = oriented(image, noise, model, bool(yaw))
    if seen != yaw:
        raise ValueError("The portrait is the opposite profile")
    return pose


def crops(shapes, poses, width, height):
    """Match face height and keep the entire measured face in the frame."""
    pitch = 1.35*max(mm for _, mm, _ in poses)/height
    views = []
    for (w, h), (centre, _, scale) in zip(shapes, poses, strict=True):
        size = np.rint(np.array([width, height])*pitch*scale).astype(int)
        room = [w, h]-size
        if np.any(size <= 0) or np.any(room < 0):
            raise ValueError("Insufficient space around the master portrait")
        start = np.clip(np.rint(centre-size/2).astype(int), 0, room)
        views.append([*start.tolist(), *size.tolist()])
    return views, float(pitch)


def prepare(cast: Path, folder: Path, *, width=640, height=768):
    from PIL import Image
    from .. import face_reader

    if folder.exists():
        raise FileExistsError(folder)
    paths = [cast/"head.png", cast/"profile.png"]
    hashes = [digest(f) for f in paths]
    images, shapes = [], []
    for f in paths:
        with Image.open(f) as im:
            shapes.append(im.size)
            im.thumbnail((1024, 1024), Image.Resampling.BOX)
            images.append(np.asarray(im.convert("RGB")))
    marks, uncertainty, ids = face_reader.landmarks(images, follow=False)
    head = face_reader.Head(ids)
    good = head.rigid & (head.eye < 0)
    poses, yaws = [], []
    for i, image in enumerate(images):
        scale = shapes[i][0]/image.shape[1]
        yaw, pose = oriented(marks[i, good]*scale, uncertainty[i, good]*scale, head.mean[good], i == 1)
        poses.append(pose)
        yaws.append(yaw)
    boxes, pitch = crops(shapes, poses, width, height)
    views, graph = [], []
    for i, (path, box) in enumerate(zip(paths, boxes, strict=True)):
        x, y, w, h = box
        graph.append(f"[{i}:v]crop={w}:{h}:{x}:{y}:exact=1,scale={width}:{height}:flags=lanczos,setsar=1[v{i}]")
        views.append(dict(field=path.stem, yaw=yaws[i], panel=[i*width,0,width,height], crop=box,
                          original=list(shapes[i]), portrait_sha256=hashes[i]))
    folder.mkdir(parents=True)
    file = folder/"angles.png"
    sp.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(paths[0]),
            "-threads", "1", "-i", str(paths[1]), "-filter_complex_threads", "1",
            "-filter_complex", ";".join([*graph, "[v0][v1]hstack=inputs=2[plate]"]),
            "-map", "[plate]", "-frames:v", "1", str(file)], check=True)
    if hashes != [digest(f) for f in paths]:
        raise ValueError("The casting portraits changed")
    meta = dict(version=1, master=cast.name, size=[2*width,height], views=views,
                first_sha256=digest(file), mm_per_px=pitch)
    file.with_suffix(".json").write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", help="Studio character with a locked casting master")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(from_project(args.project, args.output))
