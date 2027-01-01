"""Capture offline construction references and an independent camera for a known stock model.

An agent can use these inexpensive controls to test a new family, scale, light or LOD.
The builder receives just the selected images. No scene, depth or material is exported.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from math import pi

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageOps

from thrum_pipeline.asset.concepts.render import import_model, softbox
from thrum_pipeline.asset.concepts.sources import protected
from thrum_pipeline.buildings.review import look, setup
from thrum_pipeline.receipts import atomic_write_json, sha256_file

CAMERAS = {"isolated": (0, -1, 0), "profile": (1, 0, 0), "top": (0, 0, 1),
           "back": (0, 1, 0), "base": (0, 0, -1), "witness": (.76, -1, .49)}


def photograph(path, folder, size=896, samples=8):
    protected(path)
    protected(path.resolve())
    if not 128 <= size <= 2048 or not 1 <= samples <= 128 or path.suffix.lower() != ".glb":
        raise ValueError("Choose a local GLB, size 128–2048 and 1–128 samples")
    if folder.is_symlink() or folder.exists() and any(folder.iterdir()):
        raise ValueError("Keep the previous capture. Choose an empty output folder.")
    folder.mkdir(parents=True, exist_ok=True)
    cloud = import_model(path, {})
    lo, hi = cloud.min(axis=0), cloud.max(axis=0)
    centre = Vector((lo + hi) / 2)
    extent = float(max(hi - lo))
    before = set(bpy.context.scene.objects)
    sc, sun = setup(size, samples)
    sc.render.resolution_y = size
    sc.render.film_transparent = True
    sc.render.use_persistent_data = True
    sc.cycles.seed = 123
    sc.camera.data.type = "ORTHO"
    sc.camera.data.clip_start = extent * .01
    sc.camera.data.clip_end = extent * 16
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    for obj in sc.objects:
        if obj.type == "MESH" and obj not in before:
            obj.hide_render = True
    look(sun, (.6, .7, -1))
    sun.data.energy = 1.65
    sun.data.angle = .38
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (.86, .89, .985, 1)
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = .95
    softbox(centre, (-.91, -1.32, 1.25), extent, 52, (1, .91, .86), (1.7, 1.8))
    softbox(centre, (1.1, .54, .77), extent, 57, (.78, .89, 1), (.78, 1.6))
    report = dict(schema=1, model=sha256_file(path), span_m=round(float(hi[0] - lo[0]), 6), views={})
    card = Image.new("RGB", (3 * 384, 2 * 384), "#33383d")
    for i, (name, vec) in enumerate(CAMERAS.items()):
        ray = Vector(vec).normalized()
        sc.camera.location = centre + extent * 4 * ray
        if name in {"top", "base"}:
            sc.camera.rotation_euler = (pi if name == "base" else 0, 0, 0)
        else:
            look(sc.camera, -ray)
        rotation = np.array(sc.camera.rotation_euler.to_matrix())
        xy = (cloud - np.asarray(centre)) @ rotation
        span = float(np.abs(xy[:, :2]).max() * 2.12)
        sc.camera.data.ortho_scale = span
        dest = folder / (name+".png")
        sc.render.filepath = str(dest)
        bpy.ops.render.render(write_still=True)
        with Image.open(dest) as render:
            picture = render.convert("RGBA")
        picture.save(dest)
        tile = ImageOps.contain(picture, (384, 384))
        card.paste(tile, (384 * (i % 3), 384 * (i // 3)), tile.getchannel("A"))
        report["views"][name] = dict(file=dest.name, sha256=sha256_file(dest),
                                     metric_frame=span, direction=[ray.x, ray.z, -ray.y])
    card.save(folder/"preview.png")
    atomic_write_json(folder/"capture.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--size", type=int, default=896)
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(photograph(args.glb, args.out.absolute(), args.size, args.samples)))
