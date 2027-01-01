"""Reopen all three models with identical camera, substrate and illumination."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def local(p):
    x, y, z = p
    return x, -z, y


def compare(paths, history, recipe, job, size, samples):
    import bpy
    from mathutils import Vector
    from ...review import look, setup

    views = recipe["views"]
    header = 34
    sheet = Image.new("RGB", (size * len(paths), size * len(views) + header), "#171e24")
    pen = ImageDraw.Draw(sheet)
    for i, (name, path) in enumerate(paths.items()):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(path))
        sc, sun = setup(size, samples)
        ground = sc.objects["Plane"]
        ground.location.z = max(min(s["y_m"][0] for s in recipe["surfaces"]), history.bed_m) - .001
        ground.data.materials[0].node_tree.nodes["Principled BSDF"].inputs[0].default_value = (.085, .072, .057, 1)
        sc.render.resolution_y = size
        sc.render.threads = 3
        sc.render.use_persistent_data = True
        sc.render.image_settings.file_format = "PNG"
        sc.cycles.seed = recipe["seed"]
        look(sun, (.63, .92, -.52))
        pen.text((i * size + 12, 8), name, font=ImageFont.load_default(size=17), fill="#e1dccd")
        for j, view in enumerate(views):
            eye = Vector(local(view["eye"]))
            sc.camera.location = eye
            sc.camera.data.lens = view["lens"]
            look(sc.camera, Vector(local(view["target"])) - eye)
            sc.view_settings.exposure = view.get("exposure", 0)
            dest = Path(job, f"{i}-{view['name']}.png")
            sc.render.filepath = str(dest)
            bpy.ops.render.render(write_still=True)
            with Image.open(dest) as panel:
                sheet.paste(panel, (i * size, j * size + header))
    sheet.save(job / "comparison.png")
