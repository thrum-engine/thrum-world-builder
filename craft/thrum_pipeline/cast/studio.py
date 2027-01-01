"""Turntable and motion sheets from the re-imported runtime bytes, offscreen on CPU."""

from __future__ import annotations

from dataclasses import dataclass
from math import sin, cos, radians
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from ..receipts import atomic_write_bytes
from ..verify.glb_audit import audit_blend_file


@dataclass(frozen=True)
class View:
    clip: str
    time: float  # fraction of a cycle
    yaw: float
    elevation: float
    span: float  # vertical and horizontal extent, metres
    center: tuple[float, float, float]  # Y up, Z forward


def load(path):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.render.fps = 60
    bpy.ops.import_scene.gltf(filepath=str(Path(path).resolve()))
    bpy.context.view_layer.update()
    return bpy.context.scene


def master(source, output):
    import bpy

    scene = load(source)
    scene.frame_start = 0
    scene.frame_end = int(max(action.frame_range[1] for action in bpy.data.actions))
    scene.frame_set(0)
    bpy.ops.file.pack_all()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(output.resolve()), compress=True, copy=True)
    return audit_blend_file(output)


def studio(scene, size, samples):
    import bpy
    from mathutils import Vector

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 3
    scene.cycles.seed = 4193
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.use_file_extension = True
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.color = (.32, .39, .46)
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -.5

    def add(name, data):
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        return obj

    camera = add("Study", bpy.data.cameras.new("Study"))
    camera.data.type = "ORTHO"
    scene.camera = camera

    def light(label, at, power, color, size):
        lamp = add(label, bpy.data.lights.new(label, "AREA"))
        lamp.location = at
        lamp.data.energy = power
        lamp.data.color = color
        lamp.data.shape = "DISK"
        lamp.data.size = size
        lamp.rotation_euler = (Vector((0, 0, .9)) - lamp.location).to_track_quat("-Z", "Y").to_euler()

    light("Softbox", (-2.4, -3.2, 4.2), 320, (1., .88, .75), 3.1)
    light("Window", (2.3, -1.6, 2.4), 115, (.72, .87, 1.), 2.3)
    light("Edge", (1.4, 2.4, 2.6), 300, (1., .86, .71), 2.)
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -.002))
    floor = bpy.context.active_object
    mat = bpy.data.materials.new("Sweep")
    mat.diffuse_color = (.26, .31, .33, 1)
    floor.data.materials.append(mat)
    return camera, floor


def render_sheet(path, views, output, size=384, samples=6, cols=3):
    """Render a labelled grid. Publish only six square views as a catalogue preview."""
    import bpy
    from mathutils import Vector
    from io import BytesIO

    scene = load(path)
    rig, = (obj for obj in scene.objects if obj.type == "ARMATURE")
    camera, floor = studio(scene, size, samples)
    sheet = Image.new("RGB", (size * cols, size * ((len(views) + cols - 1) // cols)), "#26333b")
    with TemporaryDirectory(prefix="thrum-cast-") as work:
        frame = Path(work) / "panel.png"
        scene.render.filepath = str(frame)
        for i, view in enumerate(views):
            action = bpy.data.actions[view.clip]
            rig.animation_data.action = action
            rig.animation_data.action_slot = action.slots[0]
            a, b = action.frame_range
            when = a + (b - a) * view.time
            scene.frame_set(int(when), subframe=when % 1)
            yaw, el = radians(view.yaw), radians(view.elevation)
            sight = Vector((sin(yaw) * cos(el), -cos(yaw) * cos(el), sin(el)))
            x, y, z = view.center
            camera.location = Vector((x, -z, y)) + sight * 6
            camera.rotation_euler = (-sight).to_track_quat("-Z", "Y").to_euler()
            camera.data.ortho_scale = view.span
            floor.hide_render = view.clip == "Fly"
            bpy.ops.render.render(write_still=True)
            with Image.open(frame) as rendered:
                panel = rendered.convert("RGB")
            draw = ImageDraw.Draw(panel, "RGBA")
            h = max(20, round(size * .067))
            draw.rectangle((0, size - h, size, size), fill=(15, 27, 35, 223))
            font = ImageFont.load_default(size=round(h * .5))
            draw.text((h * .4, size - h * .54), f"{view.clip}   {when / 60:.2f} s",
                      anchor="lm", fill="#f3f1e9", font=font)
            draw.text((size - h * .4, size - h * .54), f"{view.yaw:+.0f}°   {view.span:.2f} m",
                      anchor="rm", fill="#a5cecc", font=font)
            sheet.paste(panel, ((i % cols) * size, (i // cols) * size))
    out = BytesIO()
    sheet.save(out, format="PNG")
    return atomic_write_bytes(output, out.getvalue())


def catalogue_views(recipe):
    if recipe["builder"] == "worker":
        h = recipe["body"]["height"]
        return [
            View("Idle", 0., 0, 5, h * 1.21, (0, h * .46, .02)),
            View("Walk", .13, 77, 5, h * 1.21, (0, h * .46, .02)),
            View("Wave", .52, 25, 5, h * 1.29, (0, h * .49, .02)),
            View("Idle", .15, -16, 5, .47, (0, h - .134, .1)),
            View("Idle", 0., 145, 5, h * 1.21, (0, h * .46, .02)),
            View("Wave", .5, 0, 5, 1.1, (0, h - .3, .01)),
        ]
    s = recipe["scale"]
    rise = .375 * (recipe["neck_length"] - 1.)
    return [
        View("Watch", 0., 64, 5, 1.3 * s, (0, .47 * s, .03 * s)),
        View("Watch", .09, 14, 9, 1.3 * s, (0, .48 * s, .02 * s)),
        View("Watch", 0., -82, 6, .48 * s, (0, (.90 + rise) * s, .20 * s)),
        View("Fish", .48, 84, 7, 1.18 * s, (0, .33 * s, .15 * s)),
        View("Fly", .25, 10, 65, 2.1 * s, (0, .48 * s, 0)),
        View("Fly", 0., -24, 5, 2.1 * s, (0, .59 * s, 0)),
    ]


def motion_views(recipe):
    if recipe["builder"] == "worker":
        h = recipe["body"]["height"]
        return [View("Walk", i / 8, 77 if i < 4 else -126, 4, .78 * h, (0, .292 * h, 0))
                for i in range(8)]
    s = recipe["scale"]
    return [View("Fish", t, 80, 5, 1.18 * s, (0, .432 * s, .15 * s))
            for t in (.37, .41, .47, .63)] + [
        View("Fly", t, -28, 22, 2.1 * s, (0, .5 * s, 0)) for t in (0., .25, .5, .75)
    ]
