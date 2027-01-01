"""Optional offline front, parallax, entry and relight photographs from the delivered kit."""
from math import pi
import json

import cv2
import numpy as np
from PIL import Image, ImageOps

from ....receipts import atomic_write_json


def edges(image):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    return cv2.Canny(cv2.GaussianBlur(gray, (3, 3), .66), 47, 110) > 0


def compare(source, front, span_m, output):
    """Report both sides of the comparison at a declared world-space tolerance."""
    actual = Image.open(front).convert("RGB")
    ref = source.resize(actual.size, Image.Resampling.LANCZOS)
    ppm = actual.width / span_m
    left, right = edges(ref), edges(actual)
    def score(a, b):
        d = cv2.distanceTransform((~b).astype("uint8"), cv2.DIST_L2, 5)[a] / ppm
        if not len(d):
            return dict(count=0)
        return dict(count=len(d), fraction_10cm=round(float(np.mean(d <= .1)), 4),
                    median_cm=round(float(np.median(d)) * 100, 2), p90_cm=round(float(np.quantile(d, .9)) * 100, 2))
    overlay = np.full((*left.shape, 3), 28, "uint8")
    overlay[left] = [231, 138, 82]
    overlay[right] = [71, 183, 219]
    overlay[right & left] = [238, 239, 222]
    Image.fromarray(overlay).save(output / "lines.png")
    ref.save(output / "source.png")
    return dict(observed_to_rendered=score(left, right), rendered_to_observed=score(right, left),
                pixels_per_metre=round(ppm, 4), tolerance_m=.1,
                method="Bidirectional Euclidean distance between visible Canny contours in the calibrated front view.")


def render(fit, build, output, size=1024, samples=5, source=None):
    """Pass the fit dictionary and build folder. Write only to a new review folder."""
    import bpy
    from mathutils import Vector
    from ....buildings.review import look, setup
    from ..render import import_model
    output = output.resolve()
    output.mkdir()
    kit = build.resolve() / "kit"
    scene = json.loads((kit / "scene.json").read_bytes())
    hero = scene["members"]["frontage"]["model"]
    import_model(kit / hero, scene)
    sc, sun = setup(size, samples)
    sc.render.use_persistent_data = True
    sc.render.threads = 4
    sc.cycles.seed = 18
    sc.cycles.max_bounces = 3
    camera = sc.camera
    p, o = fit["construction"], fit["observations"]
    w, b = p["width"], p["depth"] / 2
    l, roof, r, base = o["bounds_px"]
    top = min([roof] + [e[1] for e in o["stacks_px"]])
    h = (base - top) * o["metres_per_px"][1]
    door = min(scene["doors"], key=lambda door: abs(door["at"][0]))
    x, _, front = door["at"]

    def photo(name, position, target, ray, lens=37, ortho=False):
        camera.location = position
        camera.data.type = "ORTHO" if ortho else "PERSP"
        camera.data.ortho_scale = max(w, h)
        camera.data.lens = lens
        look(camera, Vector(target) - Vector(position))
        look(sun, ray)
        sc.render.resolution_y = round(size * (h / w if ortho else .675))
        sc.render.filepath = str(output / f"{name}.png")
        bpy.ops.render.render(write_still=True)

    east, west = (.83, .67, -.75), (-.84, .43, -.41)
    pose = (0, -b - 3, h / 2), (0, 0, h / 2)
    photo("front", *pose, east, ortho=True)
    photo("rake", *pose, west, ortho=True)
    span = max(w, h * 1.49)
    photo("oblique", (-span * .71, -b - span * .94, h * .41), (0, -.81 * b, h * .44), west, lens=33)
    photo("service", (span * .61, b + span * 1.12, h * .93), (0, .64 * b, h * .44),
          (-.8, -.61, -.86), lens=34)
    right = max(h * 1.44, 2 * b)
    photo("right", (w / 2 + right * 1.12, -right * .44, h * .38), (w / 2, 0, h * .46), west, lens=34)
    photo("door", (x - 1.98, -front - 4.12, 1.57), (x, -front, 1.82), east, lens=26)
    opened = bpy.data.objects[door["model"][:-4]]
    opened.rotation_mode = "XYZ"
    opened.rotation_euler.z = pi / 2
    opened.location = (door["hinge"][0], -front + door["collider_m"][0] / 2, 0)
    for light in scene["point_lights"]:
        a, c, z = light["position"]
        bpy.ops.object.light_add(type="POINT", location=(a, -z, c))
        bulb = bpy.context.object.data
        # A studio approximation for the Cycles relight, independent of SDK exposure.
        bulb.energy, bulb.color = light["intensity"] * (4 * pi / 95), light["color"]
        bulb.shadow_soft_size = .22
    photo("open", (x + .42, -front - 1.78, 1.57), (x - .04, -front, 1.42), west, lens=16)
    sc.view_settings.exposure = 2.1
    photo("inside", (x, -front + 1.27, 1.57), (x * .9, b - 1, 1.37), east, lens=24)
    sheet = Image.new("RGB", (size * 2, round(size * .675) * 4), "#282b2a")
    cell = size, round(size * .675)
    for i, name in enumerate(("front", "rake", "oblique", "door", "service", "right", "open", "inside")):
        tile = ImageOps.pad(Image.open(output / f"{name}.png").convert("RGB"), cell, color="#282b2a")
        sheet.paste(tile, (i % 2 * size, i // 2 * cell[1]))
    sheet.save(output / "sheet.jpg", quality=94)
    box = (l, top, r, base)
    if source:
        scores = compare(Image.open(source).crop(box), output / "front.png", w, output)
        atomic_write_json(output / "edges.json", scores)
    return box
