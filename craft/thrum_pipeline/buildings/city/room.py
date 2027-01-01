"""Reopen a room and its registered SDK fittings for human-scale inspection."""

import json
from math import ceil, cos, isfinite, radians, sin
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

from ...receipts import atomic_write_json, sha256_file
from .waterside.access import level_walk

GROVE = Path(__file__).resolve().parents[4] / "landscapes/factory/scripts/grove"


def local(p):
    """Public SDK metres to Blender's right-handed, Z-up basis."""
    x, y, z = p
    if not all(isfinite(q) for q in (x, y, z)):
        raise ValueError("Non-finite room position")
    return x, -z, y


def read_mesh(path, at=(0, 0, 0), yaw=0):
    import bpy

    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.import_scene.gltf(filepath=path)
    obj, = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    obj.location = local(at)
    obj.rotation_mode = "XYZ"
    obj.rotation_euler.z = radians(yaw)
    bpy.context.view_layer.update()
    return obj


def bearings(matrix, spec, shell, reach):
    """Signed gaps measured along the support normal, positive when floating."""
    from mathutils import Vector

    backward = {"wall": (0, 1, 0), "ground": (0, 0, -1)}[spec["pivot"]]
    normal = (matrix.to_3x3() @ Vector(backward)).normalized()
    points = [matrix @ Vector(local(point)) for point in spec["bearings"]]
    hits = [shell.ray_cast(p - normal * reach, normal, 2 * reach)[3] for p in points]
    return normal, points, [None if hit is None else round(hit - reach, 6) for hit in hits]


def snap(data, plan, candidate, reach):
    """Move only along a direct mount's normal. No lateral drift or new yaw."""
    import bpy
    from mathutils import Vector
    from ..audit import tree

    bpy.ops.wm.read_factory_settings(use_empty=True)
    shell = tree(read_mesh(data["model"]))
    props = {p["id"]: p for p in candidate["worlds"][plan["world"]]["props"]}
    changes, errors = [], []
    for spec in data["props"]:
        name = spec["id"]
        row = props.get(name)
        if not row or row["at"].get("anchor") != plan["building"]["id"] or row.get("attach"):
            errors.append([name, "fit direct building anchors individually"])
            continue
        obj = read_mesh(spec["path"], spec["at"], spec["yaw"])
        normal, _, gaps = bearings(obj.matrix_world, spec, shell, reach)
        if None in gaps:
            errors.append([name, "missing support within reach", gaps])
            continue
        # Start 0.2 mm outside the closest bearing. Raised seams and other
        # details may touch between rays. Back off at most 2 mm in total.
        old = row["at"].get("offset", [0, 0, 0])
        fit = None
        for i in range(1, 11):
            step = round(min(gaps) - i * .0002, 6)
            if abs(step) > reach or max(gaps) - step > .0020001:
                break
            delta = normal * step
            new = [round(a + b, 6) for a, b in zip(old, (delta.x, delta.z, -delta.y), strict=True)]
            # Test the exact emitted pose with 0.05 mm extra contact travel.
            # Incremental Float32 transforms can otherwise hide a tiny overlap
            # when a mat sits on a proud screw or a board seam.
            x, y, z = new
            obj.location = Vector(local([x, y + row.get("lift", 0), z])) + normal * .00005
            bpy.context.view_layer.update()
            if shell.overlap(tree(obj)):
                continue
            fit = dict(id=name, before=old, after=new, travel_m=step, pivot=spec["pivot"])
            break
        if fit is None:
            errors.append([name, "uneven support or blocked mount", gaps])
            continue
        row["at"]["offset"] = fit["after"]
        changes.append(fit)
    return changes, errors


def assemble(data, walk, lane_width):
    import bpy
    from mathutils import Vector
    from ..audit import tree

    bpy.ops.wm.read_factory_settings(use_empty=True)
    shell = tree(read_mesh(data["model"]))
    fixtures, errors, seating = {}, [], {}
    lights = [(local(l["position"]), l) for l in data["lights"]]
    for spec in data["props"]:
        name = spec["id"]
        obj = read_mesh(spec["path"], spec["at"], spec["yaw"])
        part = tree(obj)
        mat = obj.matrix_world
        if spec.get("light"):
            lamp = spec["light"]
            lights.append((mat @ Vector(local(lamp["position"])), lamp))
        # A mounting witness must touch the actual wall, desktop or floor,
        # including its profile and openings. Check the fitting side as well.
        _, points, gaps = bearings(mat, spec, shell, .01)
        for i, (p, gap) in enumerate(zip(points, gaps, strict=True)):
            if part.find_nearest(p)[3] > .002:
                errors.append([name, "missing bearing", i])
            if gap is None or gap < -.00005 or gap > .002:
                errors.append([name, "support gap", i, gap])
        seating[name] = gaps
        if shell.overlap(part):
            errors.append([name, "intersects building"])
        for prior, other in fixtures.items():
            if part.overlap(other):
                errors.append([name, "intersects", prior])
        fixtures[name] = part
    doors = {}
    count = 0
    for door in data["doors"]:
        leaf = read_mesh(door["path"])
        angle = radians(door["swing_degrees"])
        steps = max(1, ceil(abs(door["swing_degrees"])))
        x, y, z = local(door["hinge"])
        r = door["size_m"][0] / 2
        for i in range(steps + 1):
            a = door["yaw_radians"] + i * angle / steps
            leaf.location = (x + cos(a) * r, y + sin(a) * r, z)
            leaf.rotation_euler.z = a
            bpy.context.view_layer.update()
            shape = tree(leaf)
            count += 1
            for name, part in fixtures.items():
                if shape.overlap(part):
                    errors.append([name, "door swing", i])
        doors[door["mark"]] = shape
    path = list(level_walk(list(map(local, walk))))
    clearance, headroom, lane = 100, 100, 100
    obstacles = {"shell": shell, **doors, **fixtures}
    for i, (x, y, z) in enumerate(path):
        tangent = Vector(path[min(i + 1, len(path) - 1)]) - Vector(path[max(i - 1, 0)])
        if tangent.xy.length < .00001:
            raise ValueError("A room route needs distinct neighbouring horizontal points")
        right = Vector((tangent.y, -tangent.x, 0)).normalized()
        floor = shell.ray_cast((x, y, z + .08), (0, 0, -1), .12)[0]
        if floor is None or abs(floor.z - z) > .005:
            errors.append(["floor", x, y, z])
        for name, shape in obstacles.items():
            hit = shape.ray_cast((x, y, z + .08), (0, 0, 1), 10)[0]
            if hit is not None:
                headroom = min(headroom, hit.z - z)
                if hit.z - z < 2:
                    errors.append([name, "headroom", x, y, z])
            for h in (.309, .49, .711, .935, 1.07, 1.17, 1.41, 1.625):
                position = (x, y, z + h)
                distance = shape.find_nearest(position)[3]
                clearance = min(clearance, distance)
                if distance < .265:
                    errors.append([name, "walker", x, y, z + h])
                for side in (-1, 1):
                    reach = shape.ray_cast(position, right * side, 12)[3]
                    if reach is None:
                        continue
                    lane = min(lane, reach * 2)
                    if reach * 2 < lane_width:
                        errors.append([name, "lane", i, h, side, round(reach, 5)])
    return dict(passed=not errors, issues=errors[:12], total_issues=len(errors), mounts_m=seating,
                pins=data["pins"], fixtures=len(fixtures), lights=len(lights), sweep_poses=count,
                walk_positions=len(path), body_radius_m=.265, clearance_m=round(clearance, 5),
                headroom_m=round(headroom, 5), centred_lane_m=round(lane, 5)), lights


def render(job, views, lights, size, samples):
    import bpy
    from mathutils import Vector
    from ..review import look, setup

    scene, sun = setup(size, samples)
    scene.objects["Plane"].location.z = -4
    scene.render.threads = 4
    scene.render.use_persistent_data = True
    scene.render.resolution_y = round(size * 9 / 16)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    look(sun, (-.63, .92, -.84))
    for point, spec in lights:
        bpy.ops.object.light_add(type="POINT", location=point)
        light = bpy.context.object.data
        # Undo Craft's point-light export scaling for this CPU appearance
        # review. The SDK controls exposure and local lighting in the game.
        light.energy = spec["intensity"] / 5.2
        light.color = spec["color"]
        light.shadow_soft_size = .105
    height = scene.render.resolution_y
    sheet = Image.new("RGB", (size * 2, ceil(len(views) / 2) * height))
    for i, (name, view) in enumerate(views.items()):
        scene.camera.location = local(view["eye"])
        scene.camera.data.lens = view["lens"]
        look(scene.camera, Vector(local(view["target"])) - Vector(scene.camera.location))
        dim = view.get("dusk", False)
        sun.data.energy = .6 if dim else 5.2
        scene.world.node_tree.nodes["Background"].inputs[1].default_value = .11 if dim else .86
        scene.view_settings.exposure = 1.4
        file = job / (name + ".png")
        scene.render.filepath = str(file)
        bpy.ops.render.render(write_still=True)
        with Image.open(file) as panel:
            sheet.paste(panel, ((i % 2) * size, (i // 2) * height))
    sheet.save(job / "sheet.png")


def inspect(brief, job, production, assets, size=704, samples=12, measure_only=False, fit_mounts=None):
    def resolve(path):
        return json.loads(subprocess.check_output(
            ["node", GROVE / "kit-room.mjs", assets, path, brief], text=True))

    inputs = dict(plan=sha256_file(brief), production=sha256_file(production))
    plan = json.loads(brief.read_text())
    if plan.get("schema") != 1 or len(plan["walk"]) < 2 or not (128 <= size <= 1920 and 1 <= samples <= 128):
        raise ValueError("Use a v1 room with a walking route and a valid panel size")
    views = plan["views"]
    if not 1 <= len(views) <= 12 or not all(
            re.fullmatch(r"[a-z][a-z0-9-]{0,40}", k) and k != "sheet" for k in views):
        raise ValueError("Use 1–12 distinct named cameras")
    lane_width = plan.get("lane_m", 1.2)
    if not 1.2 <= lane_width <= 10:
        raise ValueError("Use a 1.2–10 m wide route")
    if fit_mounts is not None and not .003 <= fit_mounts <= .5:
        raise ValueError("Fit mounts within 0.003–0.5 m of their authored support")
    data = resolve(production)
    job = job.resolve()
    job.mkdir(parents=True, exist_ok=False)
    changes, errors = [], []
    if fit_mounts is not None:
        candidate = json.loads(production.read_text())
        changes, errors = snap(data, plan, candidate, fit_mounts)
        if not errors:
            # Run the production validator and the full independent room
            # inspection again on the serialized proposal before releasing it.
            with TemporaryDirectory(dir=job) as tmp:
                path = Path(tmp) / "production.json"
                atomic_write_json(path, candidate)
                revised = resolve(path)
            if data["pins"] != revised["pins"]:
                raise ValueError("The library changed while fitting this room")
            data = revised
    report, lights = assemble(data, plan["walk"], lane_width)
    if inputs != dict(plan=sha256_file(brief), production=sha256_file(production)):
        raise ValueError("A room input changed while fitting fixtures")
    report.update(inputs)
    if fit_mounts is not None:
        report["fitting"] = dict(reach_m=fit_mounts, changes=changes, errors=errors)
        report["passed"] = report["passed"] and not errors
        if report["passed"]:
            path = job / "production.json"
            atomic_write_json(path, candidate)
            report["fitting"]["proposal"] = sha256_file(path)
    atomic_write_json(job / "room.json", report)
    if not measure_only:
        render(job, views, lights, size, samples)
    return report
