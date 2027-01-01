"""Reopen GLBs, inspect the measured blade in opposing light and exercise wind.

Run this after building. Outputs belong outside the content-addressed kit.
This reproduces the engine's wind weighting for an offline diagnostic pose.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw

from ..render import import_model
from ....buildings.review import look, setup
from .motion import gust, probe


def rig():
    # Reuse the imported point order and the actual _WIND attribute.
    obj = next(o for o in bpy.context.scene.objects
               if o.type == "MESH" and "_WIND" in o.data.attributes)
    mesh = obj.data
    weights = np.empty((len(mesh.vertices), 4), dtype=np.float32)
    mesh.attributes["_WIND"].data.foreach_get("color", weights.ravel())
    points = np.empty((len(weights), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", points.ravel())
    vertices = points[:, [0, 2, 1]] * [1, 1, -1]
    return mesh, vertices, weights


def pose(member, plant, **params):
    mesh, vertices, weights = plant
    delta = gust(vertices, weights, member["height_m"], member["radius_m"], **params)
    moved = vertices+delta
    xyz = moved[:, [0, 2, 1]] * [1, -1, 1]
    mesh.vertices.foreach_set("co", xyz.ravel().astype("f"))
    mesh.update()
    pinned = vertices[:, 1] <= .00001
    if not pinned.any() or np.max(np.abs(delta[pinned])) > 1e-7:
        raise ValueError("A root moved during the offline gust.")
    return {"roots": int(pinned.sum()), "max_root_m": float(np.max(np.abs(delta[pinned]))),
            "max_leaf_m": float(np.linalg.norm(delta[weights[:, 2]>.5], axis=1).max())}


def movie(scene, entry, plant, out, count):
    # Render a finite pulse from rest to rest. Recompute the vertices
    # from the exported rest pose on every frame, with a delayed lean.
    frames = []
    with TemporaryDirectory(dir=out) as folder:
        scene.render.filepath = str((Path(folder)/"frame.png").resolve())
        for i in range(count):
            phase = i/count
            pulse = np.sin(np.pi*phase)**2
            force = .69 * pulse * (.84+.16*np.sin(phase*14.5))
            flex = np.sin(np.pi*max(0, (phase-.07)/.93))**2
            pose(entry, plant, force=force, beat=.012*i/15, lean=flex)
            bpy.ops.render.render(write_still=True)
            with Image.open(scene.render.filepath) as photo:
                frames.append(photo.convert("RGB"))
    frames[0].save(out/"gust.webp", save_all=True, append_images=frames[1:],
                   duration=67, loop=0, quality=87, method=3)


def _world(xyz):
    x, y, z = xyz
    return Vector((x, -z, y))


def _scene(size, samples, path, height):
    points = import_model(path, {})
    scene, sun = setup(size, samples)
    scene.cycles.seed = 13
    scene.cycles.transparent_max_bounces = 32
    scene.render.threads = 4
    scene.render.resolution_y = size
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_persistent_data = True
    scene.objects["Plane"].active_material.node_tree.nodes["Principled BSDF"].inputs[0].default_value = (.20, .22, .21, 1)
    scene.camera.data.clip_start = max(.0001, .0002*height)
    scene.camera.data.type = "ORTHO"
    return scene, sun, points


def study(build, out, *, member="a", size=432, samples=4, wind_frames=0):
    if out.resolve().is_relative_to(build.resolve()):
        raise ValueError("Keep the review outside the cached build.")
    if not (128 <= size <= 2048 and 1 <= samples <= 128 and 0 <= wind_frames <= 90):
        raise ValueError("Choose 128–2048 pixels, 1–128 samples and up to 90 gust frames.")
    info = json.loads((build/"plant-study.json").read_bytes())["studies"][member]
    entry = json.loads((build/"kit/scene.json").read_bytes())["members"][member]
    h = entry["height_m"]
    out.mkdir(exist_ok=True, parents=True)
    view = info["inspect"]
    target, normal, side = (_world(view[k]) for k in ("centre", "normal", "side"))
    panels = []

    def snap(name, title, centre, direction, width, light, distance=None):
        camera = scene.camera
        camera.data.ortho_scale = width
        camera.location = centre+direction.normalized()*(distance or width*4)
        look(camera, centre-camera.location)
        look(sun, -light)
        scene.render.filepath = str((out/(name+".png")).resolve())
        bpy.ops.render.render(write_still=True)
        panels.append((name, title))

    scene, sun, points = _scene(size, samples, build/"kit"/entry["model"], h)
    low, high = points.min(axis=0), points.max(axis=0)
    centre = Vector((high+low)*.5)
    width = max(high-low)*1.17
    eye = Vector((.44, -1, .37))
    light = Vector((-1, -.52, .94))
    snap("whole", "Near", centre, eye, width, light)
    scale = view["length"]*1.52
    a = normal*.32+side
    b = normal*.32-side
    snap("left", "Blade / grazing from left", target, normal+side*.21, scale, a, scale*1.25)
    snap("right", "Blade / grazing from right", target, normal+side*.21, scale, b, scale*1.25)
    plant = rig()
    motion = pose(entry, plant)
    motion["exported"] = [probe(build/"kit"/file, entry) for file in [entry["model"], *entry["lods"]]]
    snap("gust", "Near / sample gust", centre, eye, width, light)
    if wind_frames:
        movie(scene, entry, plant, out, wind_frames)
        motion["clip"] = {"file": "gust.webp", "frames": wind_frames, "ms_per_frame": 67}
    del plant
    for tier, file in enumerate(entry["lods"], 1):
        scene, sun, _ = _scene(size, samples, build/"kit"/file, h)
        snap(f"lod{tier}", f"Level {tier}", centre, eye, width, light)
    sheet = Image.new("RGB", (size*3, 2*(size+26)), (26, 33, 30))
    draw = ImageDraw.Draw(sheet)
    for i, (filename, label) in enumerate(panels):
        x, y = size*(i%3), (size+26)*(i//3)
        with Image.open(out/(filename+".png")) as photo:
            sheet.paste(photo.convert("RGB"), (x, y))
        draw.text((x+12, y+size+5), label, fill=(231, 236, 218))
    sheet.save(out/"review.png")
    (out/"wind.json").write_text(json.dumps(motion, indent=2)+"\n")
    return motion


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=432)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--member", default="a")
    parser.add_argument("--wind-frames", type=int, default=0)
    print(json.dumps(study(**vars(parser.parse_args()))))
