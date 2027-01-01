"""Sample the actual delivery meshes in SDK coordinates. No authored access flag."""
from math import cos, radians, sin
import numpy as np

from ....buildings.city.cell import triangles
from ....verify.glb_audit import parse_glb_chunks


def geometry(path):
    (chunk,) = triangles(*parse_glb_chunks(path))
    _, _, attrs, faces = chunk
    return attrs["POSITION"], faces.tolist()


def bvh(vertices, faces):
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons(vertices.tolist(), faces, all_triangles=True)


def rotate(vertices, door, angle):
    a = radians(angle)
    c, s = cos(a), sin(a)
    matrix = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    return (vertices + door["at"] - np.array(door["hinge"])) @ matrix + door["hinge"]


def passage(fixed, leaf, x, z, target):
    return sum(tree.ray_cast((x + dx, y, z + 1), (0, 0, -1), z + 1 - target)[0] is not None
               for tree in (fixed, leaf) for dx in np.linspace(-.32, .32, 9)
               for y in (.12, .38, .82, 1.24, 1.61, 1.86))


def door_proof(kit, fixed, door, z):
    v, f = geometry(kit / door["model"])
    x, _, front = door["at"]
    collision = []
    end = max(-z + 1.55, front - 2.4)
    for angle in range(0, 91, 2):
        actor = bvh(rotate(v, door, angle), f)
        if fixed.overlap(actor):
            collision.append(angle)
        if angle == 0:
            blocked = passage(fixed, actor, x, z, end)
    opened = passage(fixed, actor, x, z, end)
    floors = [fixed.ray_cast((x + dx, .27, dz), (0, -1, 0), .32)[0]
              for dx in (-.22, 0, .22) for dz in np.linspace(z - .08, end, 16)]
    supported = all(q is not None and abs(q.y) < .02 for q in floors)
    return dict(model=door["model"], contact_degrees=collision, closed_hits=blocked,
                open_hits=opened, supported=supported, path_m=round(z - end, 4),
                passed=not collision and not opened and blocked == 54 and supported)


def fenestration(fixed, plan, o):
    """Scan horizontal and vertical reveal sections in the exported wall.

    The centre comparison uses the image measurements, including discrepancies
    introduced by lowering heads to clear a lintel or lifting sills above a slab.
    """
    l, _, r, base = o["bounds_px"]
    sx, sy = o["metres_per_px"]
    step = .02
    offsets, depths, missed = [], [], []
    for a in plan["openings"]:
        if a["kind"] != "window":
            continue
        z = plan["depth"] / 2 - (plan["gallery"] if a["floor"] == 0 else 0)
        x, y = a["x"], (a["top"] + a["bottom"]) / 2
        x1 = x + a["width"] * .309

        def distance(u, v):
            point = fixed.ray_cast((u, v, z + .009), (0, 0, -1), .26)[0]
            return z - point.z if point else 0.

        across = [u for u in np.arange(x - a["width"] / 2, x + a["width"] / 2, step)
                  if distance(u, y) > .09]
        vertical = [v for v in np.arange(a["bottom"], a["top"], step) if distance(x1, v) > .09]
        if not across or not vertical:
            missed.append(a["index"])
            continue
        left, t, right, b = o["openings"][a["index"]]["px"]
        expected = np.array([(left + right - l - r) * sx / 2, (base - (t + b) / 2) * sy])
        measured = [(across[0] + across[-1]) / 2, (vertical[0] + vertical[-1]) / 2]
        offsets.append(float(np.linalg.norm(expected - measured)))
        depths.append(round(distance(x1, y), 4))
    return dict(sample_step_m=step, sampled_windows=len(depths), missed=missed,
                glazing_depths_m=sorted(set(depths)),
                median_centre_delta_m=round(float(np.median(offsets)), 4) if offsets else None,
                max_centre_delta_m=round(max(offsets), 4) if offsets else None)


def inspect(kit, entry, scene, plan, o):
    fixed = bvh(*geometry(kit / entry))
    z = plan["depth"] / 2
    probes = [door_proof(kit, fixed, door, z) for door in scene["doors"]]
    access = dict(passed=bool(probes) and all(q["passed"] for q in probes),
                  swing_step_degrees=2, body_m=[.64, 1.86], entrances=probes)
    # Check that every mounted light has a nearby fixture in the final mesh.
    # The nearest distance is reported in metres, independent of exposure.
    lamps = []
    for light in scene["point_lights"]:
        q = light["position"]
        room = sum(x < q[0] for x in plan["partitions"])
        hit = fixed.find_nearest(q)
        lamps.append(dict(room=room, position=q, lumens=round(float(4 * np.pi * light["intensity"]), 2),
                          nearest_surface_m=round(float(hit[-1]), 4)))
    return dict(access=access, fenestration=fenestration(fixed, plan, o), lamps=lamps)
