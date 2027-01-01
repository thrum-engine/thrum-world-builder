"""Measure movement on exported meshes, including a shut-door negative control."""

from math import ceil, cos, dist, radians, sin
from pathlib import Path
import json

from ....receipts import atomic_write_json


def level_walk(vertices, step=0.07):
    for start, end in zip(vertices, vertices[1:]):
        n = max(1, ceil(dist(start, end) / step))
        for i in range(n):
            yield tuple(a + i / n * (b - a) for a, b in zip(start, end))
    yield vertices[-1]


def route(p):
    """Continue through the lobby to the service counter, then take the stairs."""
    base = [(0.064, -p.b + 0.057, 0), (0, 0, 0), (0, p.b - 1.6, 0)]
    if p.style != "arcade":
        yield from level_walk(base)
        return
    stair = p.stair
    x, start, end = stair["x"], stair["start"], stair["end"]
    bottom, top = start - 0.448, end + 0.424
    turn = x + 1.027
    base += [(0, 0, 0), (turn, 0, 0), (turn, bottom, 0), (x, bottom, 0), (x, start - 0.064, 0)]
    yield from level_walk(base)
    for j in range(stair["risers"] - 1):
        for fraction in (0.25, 0.5, 0.75):
            yield (x, start + (j + fraction) * stair["going"], (j + 1) * stair["rise"])
    h = stair["floor"]
    yield from level_walk([(x, end + 0.054, h), (x, top, h), (0, top, h), (0, 0, h)])


def probe(p, kit, model):
    import bpy
    from ...audit import tree

    spec = json.loads((kit / "scene.json").read_text())
    door, = spec["doors"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(kit / model))
    structure, = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    fixed = tree(structure)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.import_scene.gltf(filepath=str(kit / door["model"]))
    leaf, = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    leaf.rotation_mode = "XYZ"

    def pose(degrees):
        angle = radians(degrees) + door["yaw_radians"]
        x, y, z = door["hinge"]
        r = door["size_m"][0] / 2
        leaf.location = (x + cos(angle) * r, -z + sin(angle) * r, y)
        leaf.rotation_euler.z = angle
        bpy.context.view_layer.update()
        return tree(leaf)

    # A missing leaf must fail even when the source-level hinge was correct.
    closed = pose(0)
    origin = (0, -p.b - 1.33, 1.4)
    shut = closed.ray_cast(origin, (0, 1, 0), 2.0)[2] is not None
    opened = pose(door["swing_degrees"])
    errors = [] if shut else [("shut", "entry missed")]
    if opened.overlap(fixed):
        errors.append(("hinge", "open collision"))
    # Probe the entire aperture, not just its centre. Start outside even the arcade.
    rays = 0
    for i in range(31):
        for j in range(41):
            point = (-0.539 + 0.04 * i, -p.b - 1.33, 0.045 + 0.05 * j)
            for name, obj in (("fixed", fixed), ("door", opened)):
                rays += 1
                if obj.ray_cast(point, (0, 1, 0), 2.59)[2] is not None:
                    errors.append(("open", point, name))
    path = list(route(p))
    headroom = clearance = 100
    for x, y, z in path:
        pos = x, y, z + 0.061
        floor = fixed.ray_cast(pos, (0, 0, -1), 0.103)[0]
        if floor is None or abs(floor.z - z) > 0.004:
            errors.append(("floor", pos))
        for obj in (fixed, opened):
            ceiling = obj.ray_cast(pos, (0, 0, 1), 10)[0]
            if ceiling is not None:
                headroom = min(headroom, ceiling.z - z)
                if ceiling.z - z < 2:
                    errors.append(("ceiling", pos))
            for offset in (0.492, 0.711, 0.935, 1.17, 1.41, 1.625):
                distance = obj.find_nearest((x, y, z + offset))[3]
                clearance = min(clearance, distance)
                if distance < 0.265:
                    errors.append(("body", pos, offset))
    return dict(passed=not errors, issues=errors[:12], total_issues=len(errors),
                closed_blocks=shut, open_rays=rays, aperture_m=[1.20, 2.0],
                headroom_m=round(headroom, 4), body_clearance_m=round(clearance, 4),
                body_radius_m=0.265, positions=len(path),
                rise_count=p.stair["risers"] if p.style == "arcade" else 0)


def inspect(p, job: Path):
    import bpy
    from ..audit import sweep
    from ..master_check import inspect as master

    folder, kit = job / "master", job / "kit"
    source = json.loads((folder / "building.json").read_text())
    blend = master(folder / "master.blend")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(folder / "building.glb"))
    hits = sweep(bpy.context.scene, source["doors"])
    names = [p.id + ".glb"]
    if p.pier_depth:
        names.append(p.id + "-raised.glb")
    if p.tide:
        names.append(p.id + "-unmarked.glb")
    if p.water_history:
        names.append(p.id + "-piles-dry.glb")
    routes = {name: probe(p, kit, name) for name in names}
    passed = blend["passed"] and not hits and all(row["passed"] for row in routes.values())
    report = dict(passed=passed, master=blend, poses=91, sweep_contacts=hits, models=routes)
    atomic_write_json(job / "access.json", report)
    if not passed:
        raise ValueError(f"Building access failed. See {job / 'access.json'}")
    return report
