"""Reopen two delivered assemblies and compare the same surfaces under matched light."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ....receipts import atomic_write_json, sha256_file


def render(root, out, *, width=1024, samples=8, frames=("porch", "latch", "rake", "staves"), bare=False):
    import bpy
    from mathutils import Vector
    from ...review import look, setup

    out.mkdir(parents=True, exist_ok=False)
    scene = json.loads((root / "scene.json").read_bytes())
    name = scene["site"]["unmarked"] if bare else next(k for k in scene["models"] if k.endswith("-raised.glb"))
    door, = scene["doors"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(root / name))
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.import_scene.gltf(filepath=str(root / door["model"]))
    leaf, = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    x, y, z = door["at"]
    leaf.location = (x, -z, y)
    sc, sun = setup(width, samples)
    floor = -scene["site"]["foundation_m"] if "gauge" in frames else -1.32
    sc.objects["Plane"].location.z = floor
    sc.render.resolution_y = round(width * 9 / 16)
    sc.render.threads = 4
    sc.render.use_persistent_data = True
    sc.cycles.seed = 50319
    sc.cycles.max_bounces = 3
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.view_settings.exposure = .39
    front = ((-.096, -z - 3.24, 1.609), (-.096, -z, 1.681), 24.)
    views = {
        "porch": (*front, (-.69, .93, -.56)),
        "rake": (*front, (.89, .34, -.364)),
        "latch": ((.019, -z - .737, 1.334), (.433, -z, 1.041), 29., (-.75, .91, -.432)),
        "staves": ((.32, -z - 1.434, 1.496), (1.277, -z, 1.524), 31., (-.792, .86, -.377)),
        "roof": ((-3.25, -z - 6, 2.532), (0, -z, 2.131), 29., (.813, .92, -.514)),
    }
    if "gauge" in frames:
        gx, gy, gz = scene["site"]["tide"]["gauge"]
        center = max(floor + .48, .74 * gy)
        views["gauge"] = ((gx + 1.01, -gz - 3.51, center + .29), (gx - .69, -gz, center),
                          27., (.64, .89, -.54))
    if "board" in frames:
        x, y, z = scene["site"]["unmarked_board"][0]["at"]
        views["board"] = ((x + .16, -z - 2.45, 1.66), (x, -z, y - .11), 30., (-.81, .56, -.38))
    exposure = {k: (2.65 if k == "board" else .39) for k in frames}
    for key in frames:
        eye, target, lens, ray = views[key]
        sc.camera.location = eye
        sc.camera.data.lens = lens
        sc.view_settings.exposure = exposure[key]
        look(sc.camera, Vector(target) - Vector(eye))
        look(sun, ray)
        sc.render.filepath = str((out / (key + ".png")).resolve())
        bpy.ops.render.render(write_still=True)
    atomic_write_json(out / "views.json", dict(views={k: views[k] for k in frames}, width=width,
                      samples=samples, exposure=exposure, seed=sc.cycles.seed,
                      inputs={k:sha256_file(root / k) for k in (name, door["model"], "scene.json")}))


def compare(before, after, dest, titles=("Existing kit", "Candidate")):
    a, b = [json.loads((root / "views.json").read_bytes()) for root in (before, after)]
    if {k: v for k, v in a.items() if k != "inputs"} != {k: v for k, v in b.items() if k != "inputs"}:
        raise ValueError("Camera and lighting recipes changed")
    w = a["width"]
    h, header = round(w * 9 / 16), round(w * .061)
    order = [k for k in ("porch", "latch", "staves", "rake", "roof", "gauge", "board") if k in a["views"]]
    result = Image.new("RGB", (w * 2 + 3, h * len(order) + header), "#262420")
    paint = ImageDraw.Draw(result)
    font = ImageFont.load_default(size=header // 2)
    for i, (root, title) in enumerate(zip((before, after), titles, strict=True)):
        x = i * (w + 3)
        paint.text((x + header // 3, header // 5), title, font=font, fill="#f3e7d4")
        for j, key in enumerate(order):
            with Image.open(root / (key + ".png")) as photo:
                result.paste(photo, (x, header + j * h))
    result.save(dest, quality=95, subsampling=0)


def piles(kit, out, **settings):
    site = json.loads((kit / "scene.json").read_bytes())["site"]
    frames = ("gauge", "board") if site.get("unmarked_board") else ("gauge",)
    render(kit, out / "marked", frames=frames, **settings)
    render(kit, out / "unmarked", frames=frames, bare=True, **settings)
    compare(out / "marked", out / "unmarked", out / "compare.jpg", ("Surveyed water marks", "Unmarked piles"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kit", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--against", type=Path)
    ap.add_argument("--piles", action="store_true", help="Compare the gauge and unmarked member of this kit")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=8)
    args = ap.parse_args()
    if args.piles:
        if args.against:
            ap.error("--piles compares the two members of one kit. Remove --against.")
        piles(args.kit.resolve(), args.output, width=args.width, samples=args.samples)
    else:
        render(args.kit.resolve(), args.output, width=args.width, samples=args.samples)
        if args.against:
            compare(args.against, args.output, args.output / "compare.jpg")
