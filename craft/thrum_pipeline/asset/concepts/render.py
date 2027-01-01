"""Neutral studio photographs of the reloaded runtime geometry, in a clean process."""
from __future__ import annotations

import json
from pathlib import Path
from math import atan2, radians

import bpy
import numpy as np
from mathutils import Vector

from ...buildings.review import look, setup
from ...receipts import sha256_file


def open_master(file: Path):
    bpy.ops.wm.open_mainfile(filepath=str(file), load_ui=False, use_scripts=False)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and obj.data.vertices]
    if not meshes:
        raise ValueError(f"No editable geometry in {file.name}")
    linked = [img.name for img in bpy.data.images if img.source == "FILE" and img.users
              and not img.packed_file and not Path(bpy.path.abspath(img.filepath)).is_file()]
    if linked:
        raise ValueError("Missing master textures " + ", ".join(linked[:4]))
    return dict(name=file.name, sha256=sha256_file(file), parts=len(meshes),
                vertices=sum(len(obj.data.vertices) for obj in meshes))


def import_model(path: Path, scene: dict):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    for door in scene.get("doors", []):
        bpy.ops.object.select_all(action="DESELECT")
        bpy.ops.import_scene.gltf(filepath=str(path.parent / door["model"]))
        x, y, z = door["at"]
        for obj in bpy.context.selected_objects:
            if obj.parent is None:
                obj.rotation_mode = "XYZ"
                obj.rotation_euler.z += door["yaw_radians"]
                obj.location += Vector((x, -z, y))
    bpy.context.view_layer.update()
    arrays = []
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            a = np.empty(3 * len(obj.data.vertices), dtype="f")
            obj.data.vertices.foreach_get("co", a)
            matrix = np.asarray(obj.matrix_world)
            arrays.append(a.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
    return np.concatenate(arrays)


def softbox(target, offset, span, energy, color, shape):
    position = target + Vector(offset) * span
    bpy.ops.object.light_add(type="AREA", location=position)
    lamp = bpy.context.object
    lamp.data.energy = energy * span ** 2
    lamp.data.shape = "RECTANGLE"
    lamp.data.size, lamp.data.size_y = [v * span for v in shape]
    lamp.data.color = color
    look(lamp, target - position)
    return lamp


def sweep(obj, centre, span, foot):
    """Continuous studio cove. Keep the floor edge out of grazing views."""
    material = obj.active_material
    curve = np.linspace(0, np.pi / 2, 33)
    rim = [(-12, 0), *zip(2.4 + np.sin(curve) * 2, 2 - np.cos(curve) * 2), (4.4, 12)]
    points = [(x * span, d * span, h * span) for d, h in rim for x in (-12, 12)]
    faces = [(a, a+1, a+3, a+2) for a in range(0, len(points)-2, 2)]
    obj.data = bpy.data.meshes.new("Cove")
    obj.data.from_pydata(points, [], faces)
    obj.data.materials.append(material)
    obj.location = centre.x, centre.y, foot - span * .0003
    obj.visible_shadow = False
    for polygon in obj.data.polygons:
        polygon.use_smooth = True


def panels(folder, out, settings):
    kit = folder / "kit"
    recipe = json.loads((kit / "manifest.json").read_bytes())
    entry, scene = recipe["entry"], recipe["semantics"]
    masters = [open_master(p) for p in sorted(folder.rglob("*.blend"))]
    points = import_model(kit / entry, scene)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("The reloaded mesh has no finite vertices")
    lo, hi = points.min(axis=0), points.max(axis=0)
    centre = Vector((hi + lo) / 2)
    span = float(np.max(hi - lo))
    size = settings["size"]
    prior = set(bpy.context.scene.objects)
    sc, sun = setup(size, settings["samples"])
    sc.render.resolution_y = size
    sc.render.threads = 4
    sc.cycles.seed = 18
    sc.cycles.transparent_max_bounces = 24
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.use_persistent_data = True
    ground, = [obj for obj in sc.objects if obj.type == "MESH" and obj not in prior]
    sweep(ground, centre, span, lo[2])
    ground.active_material.node_tree.nodes["Principled BSDF"].inputs[0].default_value = (.18, .19, .186, 1)
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (.68, .78, .92, 1)
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = .46
    sc.camera.data.clip_start = max(.0001, .003 * span)
    sc.camera.data.clip_end = max(100, 40 * span)
    sun.data.angle = radians(7)
    sun.data.color = (1, .88, .75)
    key = softbox(centre, (-1.6, -1.05, 1.24), span, 70, (1, .91, .78), (1.2, 1.8))
    softbox(centre, (1.25, .65, .5), span, 48, (.66, .8, 1), (.31, 1.45))
    # Foreground geometry near the optical centre gives a reproducible detail
    # view even when a handle or chimney extends far outside the main shape.
    projected = points[:, (0, 2)] - np.asarray(centre)[[0, 2]]
    target = np.argmin(np.sum(projected**2, axis=1) + .08 * span * (points[:, 1] - lo[1]))
    close = Vector(points[target])
    faces = [("front", (0, -1, 0), False), ("oblique", (.83, -1.8, .43), False),
             ("reverse", (-1.1, 1.6, .35), False), ("above", (.72, -.49, 1.6), False),
             ("detail", (.18, -1, .17), True), ("rake", (.18, -1, .17), True)]
    views = {}
    for name, ray, tight in faces:
        direction = Vector(ray).normalized()
        aim = close if tight else centre
        front = name == "front"
        sc.render.film_transparent = front
        ground.hide_render = front
        ground.rotation_euler.z = atan2(direction.x, -direction.y)
        sc.camera.data.type = "ORTHO" if front else "PERSP"
        sc.camera.data.ortho_scale = float(max(hi[0] - lo[0], hi[2] - lo[2]) * 1.065)
        look(sc.camera, -direction)
        rotation = np.array(sc.camera.rotation_euler.to_matrix())
        xy_depth = (points - np.asarray(aim)) @ rotation
        lens = 70 if tight else 55
        sc.camera.data.lens = lens
        # Fit actual vertices with a 6% margin inside the square film gate.
        dist = float(np.max(np.max(np.abs(xy_depth[:, :2]), axis=1) * lens / 18 * 1.13 + xy_depth[:, 2]))
        if tight:
            dist = max(.68 * span, float(xy_depth[:, 2].max()) + .04 * span)
        eye = aim + direction * dist
        sc.camera.location = eye
        glancing = name in ("rake", "reverse")
        look(sun, (-1, -.21, -.19) if glancing else (.88, .45, -.77))
        sun.data.energy = 3.9 if glancing else 2.8
        key.hide_render = glancing
        dest = out / (name + ".png")
        sc.render.filepath = str(dest)
        bpy.ops.render.render(write_still=True)
        # Keep a resumed frame comparison independent of Blender file paths,
        # render duration, EXIF timestamps and host-specific ancillary chunks.
        from PIL import Image
        with Image.open(dest) as image:
            clean = Image.fromarray(np.asarray(image))
        clean.save(dest)
        views[name] = dict(file=dest.name, eye=list(eye), aim=list(aim), light="raking" if glancing else "soft")
    return dict(engine="Blender Cycles", settings=settings, masters=masters, entry=entry,
                vertices=len(points), file_sha256=sha256_file(kit / entry), views=views)
