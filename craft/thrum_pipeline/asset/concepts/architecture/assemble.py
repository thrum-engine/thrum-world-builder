"""One checked v2 building per measured elevation or derived module."""
import numpy as np

from ....receipts import atomic_write_json
from ..frontage.deliver import door_record, lamps
from ..frontage.mesh import master, pack
from ..frontage.proof import bvh, geometry, inspect
from .plan import cutlist
from .structure import construct, leaf
from .surface import Atlas, samples


def passage(path, p):
    """Probe the exported tunnel from outside one face to beyond the other."""
    tree = bvh(*geometry(path))
    x, d = p["portal"]["x"], p["depth"]/2
    checks = [(x+dx,y,d+.5) for dx in np.linspace(-.37,.37,11)
              for y in (.075,.32,.82,1.24,1.61,1.92)]
    hits = sum(tree.ray_cast(q, (0,0,-1), 2*d+1)[0] is not None for q in checks)
    floor = [tree.ray_cast((x+dx, .22, z), (0,-1,0), .25)[0]
             for dx in (-.32,0,.32) for z in np.linspace(-d+.02,d-.02,32)]
    bad = sum(hit is None or abs(hit.y) > .015 for hit in floor)
    jambs = [tree.ray_cast((x,1.2,z), (u,0,0), p["portal"]["width"]*.56)[0]
             for z in (-d+.12,0,d-.12) for u in (-1,1)]
    bounded = all(hit is not None for hit in jambs)
    return dict(passed=not hits and not bad and bounded, rays=len(checks), blocked=hits, sides=bounded,
                floor_samples=len(floor), unsupported=bad, aperture_m=[.74,1.92], path_m=2*d)


def closed(path, p):
    tree = bvh(*geometry(path))
    holes = [a for a in p["openings"] if a["kind"] == "door"]
    return all(tree.ray_cast((a["x"], a["top"]*.5,p["depth"]/2+.5),(0,0,-1),.85)[0] is not None
               for a in holes)


def build_kit(task, fit, out):
    import bpy  # noqa: F401  Embedded mathutils and Blender must share the same ABI.

    o = fit["observations"]
    p = cutlist(task, o)
    p.update(gallery=0, partitions=[])
    kit = out / "kit"
    kit.mkdir()
    src = samples(task.fit_dir, o)
    edge = task.options.get("texture_px", 1024)
    editable, doors, lights = [], [], []
    street, costs, access = {}, {}, {}
    role = p["coverage"]
    names = (["building.glb"] if role in ("enterable", "passage") else ["exterior.glb"])
    names += ["street.glb", "distance.glb"]
    entry = names[0]
    members = {"building": dict(model=entry, pivot="ground", lods=names[1:])}

    def export(lot, name, size, door=None):
        parts = [(k, q) for k,q in lot.parts.items() if q.faces]
        atlas = Atlas(src,p,size,door)
        costs[name], model = pack(parts, kit/name, p, atlas)
        return model

    if role == "enterable":
        for a in p["openings"]:
            if a["kind"] == "door":
                door = door_record(len(doors),a,p)
                doors.append(door)
                editable.append((export(leaf(task,a), door["model"], 256,a), door))
    for lod, name in enumerate(names):
        lot = construct(task,p,lod)
        model = export(lot,name,max(128,edge >> lod))
        if not lod:
            editable.append((model,None))
            lights = list(lamps(lot.lights))
        if role == "passage":
            access[name] = passage(kit/name,p)
        elif lod or role != "enterable":
            if not closed(kit/name,p):
                raise ValueError(f"{name} has a hole at the sealed door.")
            street[name] = dict(model=name, enterable=False, triangles=costs[name]["triangles"])
    master(out,editable)

    a,d = p["width"]/2,p["depth"]/2
    entrance = min(doors,key=lambda q: abs(q["at"][0]))["at"][0] if doors else (p["portal"] or {}).get("x",0)
    site = dict(footprint=[[-a,-d],[a,-d],[a,d],[-a,d]], entrance=[entrance,0,d],
                frontage_m=round(max(0,max(costs[n]["bounds"][1][2] for n in names)-d),5),
                eave_side_m=round(max(0,max(abs(b[0]) for n in names for b in costs[n]["bounds"])-a),5))
    if p["roof"] == "battlement":
        site["joins"] = dict(left=[-a,0,0], right=[a,0,0])
    if role == "passage":
        site["exit"] = [entrance,0,-d]
    scene = dict(site=site, doors=doors, point_lights=lights, street=street, members=members, access=access)
    proof = dict(costs=costs, wall_patch_px=src[3], access=access)
    if doors:
        observed = {**o, "bounds_px":[*o["wall_px"][:1], 0, o["wall_px"][1], o["image_px"][1]],
                    "openings": p["openings"]}
        if p["mirror"]:
            observed["bounds_px"][0] = o["image_px"][0]-o["wall_px"][1]
            observed["bounds_px"][2] = o["image_px"][0]-o["wall_px"][0]
        for i,q in enumerate(p["openings"]):
            q["index"], q["floor"] = i, 0
        report = inspect(kit,entry,scene,p,observed)
        access[entry] = report.pop("access")
        proof.update(report)
    atomic_write_json(out/"construction.json",p)
    atomic_write_json(out/"proof.json",proof)
    if not all(q["passed"] for q in access.values()):
        raise ValueError(f"Access failed. Check clearance and door locations. {access}")
    atomic_write_json(kit/"scene.json",scene)
    return dict(entry=entry, members=members, kind="building",
                review=[f"Coverage is {role}. Check projected trim, estimated surfaces and depth of {2*d:g} m.",
                        "The geometry tests use a level pad. Verify player movement in the game."])
