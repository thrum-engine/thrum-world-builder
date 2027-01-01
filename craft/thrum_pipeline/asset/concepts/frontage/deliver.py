"""Private construction package. All scene transforms are in physical metres, +Y up, +Z to street."""
import numpy as np
from PIL import Image

from ....receipts import atomic_write_json
from .appearance import walls
from .joinery import leaf
from .massing import construct
from .mesh import batch, distant_albedo, master


def door_record(i, aperture, p):
    x, z = aperture["x"], p["depth"] / 2 - p["gallery"] - .142
    width, h = aperture["width"] - .116, aperture["top"] - .038
    return dict(mark=f"Entry{i}", model=f"leaf-{i}.glb", at=[x, 0, z],
                hinge=[x - width / 2, 0, z], yaw_radians=0, clear_m=round(width - .11, 5),
                collider_m=[width, h, .072], size_m=[width, h, .254],
                role="entry", level="F0", swing_degrees=90)


def lamps(records):
    for light in records:
        x, y, z = light["position"]
        ceiling = light.get("fixture") == "pendant"
        # SDK staging converts candela to isotropic lumens with 4π.
        yield dict(position=[x, z, -y], intensity=light["energy"] if ceiling else 31.8,
                   color=[1., .79, .55] if ceiling else [1., .64, .37], range=6.2 if ceiling else 2.45)


def compile_front(task, fit, out):
    import bpy  # Registers mathutils required by Craft's section and BVH functions.
    from .proof import inspect
    p, o = fit["construction"], fit["observations"]
    rgb = np.asarray(Image.open(task.fit_dir / "front.png").convert("RGB"))
    kit = out / "kit"
    kit.mkdir()
    width = task.options.get("texture_px", 2048 if rgb.shape[1] > 1024 else 1024)
    sign = None
    if p["sign"]:
        a, t, b, u = p["sign"]
        sign = rgb[t:u, a:b]
    entry = "frontage.glb"
    lods = ["street.glb", "distance.glb"]
    members = dict(frontage=dict(model=entry, pivot="ground", lods=lods))
    costs, street, doors, editable = {}, {}, [], []
    front, tone = walls(rgb, o)
    for aperture in p["openings"]:
        if aperture["kind"] == "door":
            door = door_record(len(doors), aperture, p)
            name = door["model"]
            doors.append(door)
            costs[name], model = batch(leaf(door, aperture), kit / name, p, 256)
            editable.append((model, door))
    if not doors:
        raise ValueError("No accessible entrance. Set door_columns to one or more ground-floor bays.")
    for lod, name in enumerate([entry, *lods]):
        lot = construct(task.id, p, lod)
        cover = distant_albedo(editable, p, front, max(512, width // 2)) if lod == 2 else front
        costs[name], model = batch(lot, kit / name, p, max(256, width >> lod),
                                   cover, tone, sign)
        if lod:
            street[name] = dict(model=name, enterable=False, triangles=costs[name]["triangles"])
        else:
            lights = list(lamps(lot.lights))
            editable.append((model, None))
    master(out, editable)
    x, z = p["width"] / 2, p["depth"] / 2
    centre = min(doors, key=lambda a: abs(a["at"][0]))
    site = dict(footprint=[[-x, -z], [x, -z], [x, z], [-x, z]],
                entrance=[centre["at"][0], 0, z],
                frontage_m=round(max(row["bounds"][1][2] for n, row in costs.items()
                                     if n == entry or n in lods) - z, 5))
    scene = dict(site=site, doors=doors, point_lights=lights, street=street, members=members)
    proof = inspect(kit, entry, scene, p, o)
    atomic_write_json(out / "proof.json", dict(**proof, costs=costs))
    scene["access"] = {entry: proof["access"]}
    atomic_write_json(kit / "scene.json", scene)
    if not proof["access"]["passed"]:
        raise ValueError("An entry failed the exported geometry walk or swing test. Inspect proof.json.")
    return dict(entry=entry, members=members, kind="building",
                review=["Review overhead trim, party walls and the inferred ground-floor depth in master.blend."])
