"""Let the sculpt inspector open exactly the actor on the registered stage.

Both the embedded studio and the standalone inspector serve the same
self-contained cache. Only the dressed GLB and already published master
face targets can enter it. There are no body sheets or maps here.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import tempfile

from .mocap.receipt import write
from .mocap.showcase import digest


def portrait(folder: Path, shot: dict, stem: str, label: str, out: Path) -> dict:
    from PIL import Image

    # Constrain the lookup to the exported head views, even in a stale book.
    if shot.get("picture") != f"targets/{stem}.jpg":
        raise ValueError(f"Unexpected portrait path for {stem}")
    path = folder / shot["picture"]
    if path.resolve() != path:
        raise ValueError("Expected a published local portrait")
    with Image.open(path) as image:
        width, height = image.size
    q = shot["camera"]
    distance, back = q["metres_away"], q["back"]
    target = [x - d * distance for x, d in zip(q["position"], back, strict=True)]
    focal = 18 / (math.tan(math.radians(q["fov_y_deg"] / 2)) * q["aspect"])
    camera = dict(mode="pinhole", width=width, height=height, distance_m=distance, target_gltf_m=target,
                  azimuth_deg=math.degrees(math.atan2(back[0], back[2])),
                  elevation_deg=math.degrees(math.asin(back[1])), focal_mm=focal,
                  sensor_width_mm=36, up=q["up"], right=q["right"])
    name = stem.rsplit("_", 1)[1]
    shutil.copyfile(path, out / f"{name}.jpg")
    return dict(view_name=name, label=label, camera=camera,
                channels=dict(photo=f"{name}.jpg", photo_source="Face master"))


def dressed(path: Path) -> list[float]:
    """The solver centres its world on the hips less 12 cm (fit.pose_body)."""
    from .motion_check import Glb

    glb = Glb(path)
    attrs = glb.mesh("Body")["primitives"][0]["attributes"]
    if "_BASEWEAR" not in attrs:
        raise ValueError("Actor has no base garment")
    inside = glb.read(attrs["_BASEWEAR"])
    if len(inside) != len(glb.read(attrs["POSITION"])) or not (inside > 0).any():
        raise ValueError("Actor has an empty or incomplete base garment")
    x, y, z = next(n["translation"] for n in glb.doc["nodes"] if n.get("name") == "Hips")
    return [x, y - .12, z]


def update(home: Path, member, release: dict | None = None) -> None:
    """Replace the registered joint study without disturbing other artists' experiments."""
    home = home.resolve()
    public = home.parent
    actor = member.actor
    folder = home / actor
    cameras = public.parents[1] / member.work / member.tag / "solved_cameras.json"
    if not cameras.is_file() or not (folder / "actor.json").is_file():
        return  # the isolated animation builder has no inspector
    source = folder
    if release:
        binding = next((r for r in release["members"] if r["id"] == actor), None)
        if binding:
            if not re.fullmatch(r"[a-f0-9]{64}", release["release"]):
                raise ValueError("Invalid local release")
            source = public.parent / ".local-reference/showcase" / release["release"] / "actors" / actor
            if (binding["studio"] != json.loads((folder/"actor.json").read_text())["sha256"]
                    or binding["body"] != json.loads((source/"actor.json").read_text())["sha256"]):
                raise ValueError("Actor differs from the active release")
    about = json.loads((source/"actor.json").read_text())
    if not about.get("wears"):
        raise ValueError(f"{actor} needs a base garment for the inspector")
    directory = public / "sculpt-inspector"
    index = directory / "index.json"
    catalogue = json.loads(index.read_text()) if index.exists() else {"characters": []}
    people = catalogue["characters"]
    names = {member.subject, actor, *member.aliases}
    project = next((a for a in member.aliases if not re.search(r"-v\d+$", a)), member.subject)
    matches = [p for p in people if p["id"] in names]
    others = [p for p in people if p["id"] not in names]
    retired = tuple(f"{name}_joint_" for name in names)
    experiments = {}
    bookmarks = set()
    for person in matches:
        bookmarks.update(person.get("bookmarks", []))
        for item in (person.get("main"), *person.get("experiments", [])):
            if not item:
                continue
            key = item["subject_id"]
            if key in names or key.startswith(retired):
                if key != actor:
                    bookmarks.add(key)
            else:
                experiments[key] = item
    item = dict(subject_id=actor, label="Dressed actor", scope="whole_body", manifest=f"{actor}/manifest.json")
    current = dict(id=project, name=member.display, main=item, experiments=list(experiments.values()),
                   bookmarks=sorted(bookmarks | (names - {actor})))
    catalogue["characters"] = [current, *others] if member.featured else [*others, current]
    out = directory / actor
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve() != out:
        raise ValueError("Expected a local inspector cache")
    # Never overwrite an artist's existing sculpt or copy an unchecked product.
    if any(out.iterdir()) and (not (out/"manifest.json").is_file()
                              or json.loads((out/"manifest.json").read_text()).get("actor") != actor):
        raise ValueError(f"Another study already occupies {out}")
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        mesh = stage / "character.glb"
        shutil.copyfile(source / mesh.name, mesh)
        if digest(mesh) != about["sha256"]:
            raise ValueError(f"{actor} changed while preparing the inspector")
        centre = dressed(mesh)
        targets = folder / "targets.json"
        book = json.loads(targets.read_text()) if targets.is_file() else {}
        views = []
        for suffix, label in (("cast", "Face"), ("side", "Profile")):
            key = member.subject + "_" + suffix
            if key in book:
                views.append(portrait(folder, book[key], key, label, stage))
        for name, value in json.loads(cameras.read_text())["views"].items():
            c = value["camera"]
            c["target_gltf_m"] = [x + a for x, a in zip(c["target_gltf_m"], centre, strict=True)]
            views.append(dict(view_name=name, label=name.replace("_", " ").capitalize(), camera=c, channels={}))
        if not views:
            raise ValueError("Missing inspection views")
        manifest = dict(subject_id=actor, character_id=project, title=member.display, actor=actor,
                        sha256=about["sha256"], scope="whole_body", sculpt_glb=mesh.name,
                        wears=about["wears"], views=views, stages=[])
        for f in stage.iterdir():
            f.replace(out / f.name)
        write(out / "manifest.json", manifest)
        write(index, catalogue)
