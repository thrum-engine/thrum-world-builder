"""Render the published level and re-hung leaf, including its open pose, in Cycles."""

from math import cos, radians, sin
from pathlib import Path
import json

from PIL import Image


def display_bed(p):
    if p.tide and "profile" in p.tide:
        return max(-p.pier_depth, p.tide["profile"]["gauge_bed_m"])
    if p.water_history:
        return max(-p.pier_depth, p.water_history["bank"]["bed_m"])
    return -p.pier_depth


def cameras(p):
    depth = -display_bed(p)
    span = max(p.width, p.depth, p.height + depth)
    z = (p.height - depth) * 0.46
    if p.tide:
        gauge = ((p.a + 1.41, -p.b - 4.33, -.49), (p.a - .72, -p.b, -1.67), 41, .5)
        if p.tide.get("profile") or p.water_history:
            bed = display_bed(p)
            distance = max(1.7, -bed * 1.38)
            gauge = ((p.a + .4 * distance, -p.b - distance, -.43),
                     (p.a - .43, -p.b, (bed - .3) / 2), 41, .5)
        return {
            "street": ((0, -span * 1.92, 1.57), (0, -p.b, z), 46, .06),
            "approach": ((span * 1.37, -span * 1.84, span * .814), (0, -.5, z), 48, 0),
            "gauge": gauge,
            "closed": ((-.286, -p.b - 4.184, 1.48), (0, -p.b, 1.55), 34, .41),
            "open": ((.678, -p.b - 3.25, 1.58), (0, -p.b, 1.38), 31, .43),
            "inside": ((.039, -p.b + .28, 1.57), (-.25, p.b, 1.43), 18, 2.06),
        }
    detail = {
        "counter": ((1.84, p.b - 3.09, 1.65), (0.25, p.b - 0.72, 1.31), 33, 2.23),
    }
    if p.style == "arcade":
        detail = {
            "workshop": ((-1.446, p.b - 0.65, 4.65), (0.831, -p.b, 4.32), 22, 2.47),
        }
    return {
        "street": ((0, -span * 2.22, 1.57), (0, -p.b, z), 44, 0.06),
        "approach": ((span * 1.53, -span * 2.09, span * 0.98), (0, -0.5, z), 49, 0),
        "rear": ((-span * 1.81, span * 1.91, span * 1.34), (0, -0.06, z), 47, 0),
        "open": ((0.678, -p.b - 3.25, 1.58), (0, -p.b, 1.38), 31, 0.43),
        "inside": ((0.039, -p.b + 0.28, 1.57), (-0.25, p.b, 1.43), 18, 2.06),
        **detail,
    }


def render(p, kit: Path, folder: Path, size=512, samples=16):
    import bpy
    from mathutils import Vector
    from ...review import look, setup

    folder.mkdir(parents=True, exist_ok=True)
    spec = json.loads((kit / "scene.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(kit / spec["level"]))
    door, = spec["doors"]
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.import_scene.gltf(filepath=str(kit / door["model"]))
    leaf, = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    leaf.rotation_mode = "XYZ"
    sc, sun = setup(size, samples)
    sc.objects["Plane"].location.z = display_bed(p) - 0.001
    sc.render.resolution_y = size
    sc.render.threads = 4
    sc.render.use_persistent_data = True
    sc.cycles.seed = p.seed % 2147483647
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sheet = Image.new("RGB", (size * 3, size * 2))
    for i, (name, (eye, target, lens, exposure)) in enumerate(cameras(p).items()):
        angle = radians(door["swing_degrees"] if name in {"open", "inside"} else 0)
        x, y, z = door["hinge"]
        r = door["size_m"][0] / 2
        leaf.location = (x + cos(angle) * r, -z + sin(angle) * r, y)
        leaf.rotation_euler.z = angle
        sc.camera.location = eye
        sc.camera.data.lens = lens
        look(sc.camera, Vector(target) - Vector(eye))
        look(sun, (1, -0.73, -0.84) if name == "rear" else (-0.63, 0.92, -0.84))
        sc.view_settings.exposure = exposure
        dest = folder / (name + ".png")
        sc.render.filepath = str(dest)
        bpy.ops.render.render(write_still=True)
        with Image.open(dest) as panel:
            sheet.paste(panel, ((i % 3) * size, (i // 3) * size))
    sheet.save(kit / "preview.png")


def street_review(p, kit, folder, size=384, samples=6):
    """Render the low-cost GLBs side by side under the same sun as the hero lot."""
    import bpy
    from mathutils import Vector
    from ...review import look, setup

    spec = json.loads((kit / "scene.json").read_text())
    paths = list(spec["street"])
    folder.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (size * len(paths), size))
    for i, name in enumerate(paths):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(kit / name))
        sc, sun = setup(size, samples)
        sc.render.resolution_y = size
        sc.render.threads = 4
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_mode = "RGB"
        span = max(p.width, p.depth, p.height + p.pier_depth)
        sc.camera.location = (span * 0.92, -span * 2.115, span * 1.16)
        sc.camera.data.lens = 44
        look(sc.camera, Vector((0, -0.66, p.height * 0.47)) - sc.camera.location)
        look(sun, (-0.63, 0.92, -0.84))
        dest = folder / (name + ".png")
        sc.render.filepath = str(dest)
        bpy.ops.render.render(write_still=True)
        with Image.open(dest) as panel:
            sheet.paste(panel, (i * size, 0))
    sheet.save(folder / "street-variants.png")
