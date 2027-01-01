"""Make original offline studio photographs with known scale, without generative services.

This is an independent test fixture. It deliberately renders a lit, imperfect high resolution
surface. Construction plugins only get the flat photograph and its width. No maps, geometry,
lens, procedural material or control dimensions cross that boundary.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator
import cv2

from thrum_pipeline.contract import ROOT
from thrum_pipeline.receipts import sha256_file

GRAIN = ROOT.parent / "landscapes/factory/environments/grove/sources/gneiss.png"


def enamel(edge, rng):
    """Kiln speckle, salt erosion, iron inclusions and a hand-applied border."""
    import json
    manifest = json.loads(GRAIN.with_name("rights.json").read_bytes())
    grain = manifest["sources"]["gneiss"]
    if grain["sha256"] != sha256_file(GRAIN) or grain["decision"] != "approved":
        raise ValueError("Restore the checked stone study before rendering")
    with Image.open(GRAIN) as im:
        stone = np.asarray(im.convert("L").resize((edge, edge)), dtype="f") / 255
    y, x = np.indices(stone.shape, dtype=np.float32) / edge

    def cloud(w, h):
        return cv2.resize(rng.standard_normal((h, w), dtype=np.float32),
                          (edge, edge), interpolation=cv2.INTER_CUBIC)

    trace = stone - cv2.GaussianBlur(stone, (0, 0), 11)
    t = cloud(25, 27)
    speckle = cloud(edge, edge)
    q = y + .0013 * cloud(20, 7) + .0007 * t
    drips = np.maximum(0, cloud(63, 5))
    u = q + .024 * drips ** 1.65 * np.exp(-((y - .193) / .16)**2)
    wear = np.clip(2.8 * (cloud(50, 37) * .17 - trace * 3.2 + t * .14 - .45), 0, 1)
    salt = np.clip(1.2 - 1.5 * abs(u - .15) + 1.9 * trace + .081 * t, 0, 1)
    rgb = np.array([202, 205, 180], dtype="f") * (.71 + .42 * salt[..., None])
    boundary = ((q > .925) | (q < .042)) | (u < .187)
    ink = np.zeros_like(y)
    ink[boundary] = .83
    for start, depth in [(.053, .008), (.208, .013), (.232, .005), (.277, .003),
                         (.337, .007), (.369, .011), (.731, .012), (.755, .003), (.824, .056)]:
        ink[(q >= start) & (q <= start + depth)] = .95
    ink[(q > .25) & (q < .324) & (abs((q - .285)*36 - np.sin(x * 138.23)) < .215)] = .9
    # Draw broken botanical brushwork repeatedly around the vessel.
    motif = Image.new("L", (edge, edge))
    draw = ImageDraw.Draw(motif)
    for k in range(7):
        origin = (.087 + k) * edge / 7
        r = rng.uniform(-.26, .26)
        line = []
        for f in np.linspace(0, 1, 84):
            cx = origin + edge * (.075 * f + .021 * np.sin(f * 6 + r))
            cy = edge * (.703 - .297 * f)
            line.append((cx, cy))
        draw.line(line, fill=210, width=6)
        for i in range(9, 81, 9):
            sign = (-1) ** (i // 9)
            x0, y0 = line[i]
            w = edge * rng.uniform(.026, .054)
            h = edge * rng.uniform(.02, .055)
            for radius in (1, .67):
                points = [(x0 + sign*w*f, y0 - h*f**.8 + s*.014*edge*radius*np.sin(f*3.14159))
                          for s in (-1, 1) for f in np.linspace(0, 1, 22)[::s]]
                draw.polygon(points, fill=221 if radius == 1 else 171)
            for j in range(1, 3):
                radius = float(rng.uniform(.002, .005) * edge)
                a, b = x0 + sign*w*(.72 + j*.22), y0 - h - .017*edge
                draw.ellipse((a-radius, b-radius, a+radius, b+radius), fill=188)
    brush = cv2.GaussianBlur(np.asarray(motif, dtype="f"), (0, 0), 1.45)
    ink = np.maximum(ink, brush / 255) * (1 - .63 * wear)
    ink = np.clip(ink * (.96 + .08 * cloud(90, 65)), 0, 1)
    dark = np.array([27, 62, 86], dtype="f")
    rgb = rgb*(1-ink[..., None]) + dark*ink[..., None]
    trail = .023 * np.sin(y * 1067 + cloud(4, 75)) + .074 * t + .7 * trace + .022 * speckle
    rgb *= 1 + trail[..., None]
    raw = np.clip((q - .892) * 156 + cloud(127, 34) * 1.5, 0, 1)
    flecks = np.clip((cloud(882, 943) - 2.61) * 2, 0, 1)
    stain = np.maximum.reduce((wear*.72, raw, flecks))
    rgb = rgb * (1-stain[..., None]) + [130, 73, 42]*(1 + 1.4*trail[..., None])*stain[..., None]
    return np.clip(rgb, 4, 251).astype("uint8")


def jar(folder: Path):
    import bpy
    rng = np.random.default_rng(98)
    image = folder / "glaze.png"
    Image.fromarray(enamel(2048, rng)).save(image)
    # A hand thrown stoneware vessel. This dense production fixture uses no
    # simplifier, material fitter or geometry helpers from the pipeline.
    spline = np.array([
        [0, .138], [.006, .145], [.017, .146], [.025, .139], [.041, .152],
        [.125, .181], [.30, .218], [.345, .217], [.356, .213], [.359, .216],
        [.364, .216], [.368, .211], [.40, .199], [.427, .178], [.446, .147],
        [.462, .109], [.476, .098], [.49, .097], [.493, .101], [.498, .102],
        [.501, .097], [.515, .099], [.519, .11], [.533, .113], [.538, .107],
    ])
    height = .538
    axis = np.linspace(0, height, 540)
    radius = PchipInterpolator(*spline.T)(axis)
    y = np.r_[axis, .539, .538, .536, axis[-4:21:-2]]
    r = np.r_[radius, .099, .092, .089, radius[-4:21:-2]-.012]
    angle = np.linspace(-np.pi, np.pi, 421)
    phi, level = np.meshgrid(angle, y)
    r = r[:, None] + .00037*np.cos(8*phi + 5.2*level) + .00049*np.sin(level*552 + .31*phi)
    xyz = np.stack((r*np.sin(phi), -r*np.cos(phi), level + .00064*np.sin(phi*4 + level*17)), axis=-1)
    uv = np.stack((phi/(2*np.pi)+.5, level/height), axis=-1)
    stride = len(angle)
    f = np.arange((len(y)-1)*stride).reshape(-1, stride)[:, :-1].ravel()
    faces = np.stack([f, f+1, f+stride+1, f+stride], axis=1)
    vertices = bpy.data.meshes.new("Thrown earthenware")
    vertices.from_pydata(xyz.reshape(-1,3).tolist(), [], faces.tolist())
    vertices.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    vertices.uv_layers.new().uv.foreach_set("vector", uv.reshape(-1,2)[faces].astype("f").ravel())
    model = bpy.data.objects.new("Salt jar", vertices)
    bpy.context.scene.collection.objects.link(model)
    mat = bpy.data.materials.new("Crazed slip")
    mat.use_nodes = True
    tree = mat.node_tree
    bsdf = tree.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = .396
    bsdf.inputs["Coat Weight"].default_value = .27
    bsdf.inputs["Coat Roughness"].default_value = .28
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(image))
    tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 266
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = .37
    bump.inputs["Distance"].default_value = .00032
    tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    model.data.materials.append(mat)
    return .44, height


def render(folder: Path, kind: str, width: int):
    import bpy
    from mathutils import Vector
    from thrum_pipeline.buildings.review import look, setup

    folder.mkdir(parents=True, exist_ok=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if kind == "jar":
        span, height = jar(folder)
    else:
        source = ROOT.parents[1] / "assets/assets/urban/wharf/keg.glb"
        bpy.ops.import_scene.gltf(filepath=str(source))
        bpy.context.view_layer.update()
        p = np.array([o.matrix_world @ q.co for o in bpy.context.scene.objects if o.type == "MESH" for q in o.data.vertices])
        span = float(np.ptp(p[:,0]))
        height = float(p[:,2].max())
    sc, sun = setup(width, 24)
    sc.objects["Plane"].hide_render = True
    sc.render.film_transparent = True
    sc.render.resolution_y = width
    sc.cycles.seed = 827
    sc.camera.data.type = "ORTHO"
    sc.camera.data.ortho_scale = max(height,span) * 1.085
    sc.camera.location = (0, -3*span, height/2)
    look(sc.camera, (0, 1, 0))
    look(sun, (.93, .76, -.89))
    sun.data.energy = 3.4
    sun.data.angle = .13
    sc.world.node_tree.nodes["Background"].inputs[1].default_value = .48
    for loc, power, size, color in [((1.5, -.43, 1.3), 24, .69, (.68,.83,1)),
                                    ((-1.42, -1.51, 1.6), 53, 1.29, (1,.83,.68))]:
        bpy.ops.object.light_add(type="AREA", location=Vector(loc)*height)
        lamp = bpy.context.object
        lamp.data.shape = "RECTANGLE"
        lamp.data.size = size * height
        lamp.data.size_y = height * 2
        lamp.data.energy = power * height**2
        lamp.data.color = color
        look(lamp, Vector((0,0,height*.55)) - lamp.location)
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.filepath = str(folder / "photo.png")
    bpy.ops.render.render(write_still=True)
    # Remove Blender's timestamp, workstation paths and render statistics.
    # Identical samples should be reusable as a single pinned input.
    from thrum_pipeline.reference_studio.images import prepare
    photo = folder / "photo.png"
    photo.write_bytes(prepare(photo.read_bytes())[0])
    print(f"{kind}, known width {span:.5g} m")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--subject", choices=["jar", "keg"], default="jar")
    p.add_argument("--width", type=int, default=1280)
    args = p.parse_args()
    render(args.out.resolve(), args.subject, args.width)
