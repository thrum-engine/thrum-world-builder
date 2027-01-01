"""Private, flat street assemblies. All placements use glTF metres, facing +Z."""

from dataclasses import asdict
from hashlib import sha256
import json
from zipfile import ZipFile, ZIP_DEFLATED
from random import Random

from ...receipts import atomic_write_json
from .frontage import Plan as Front
from .waterside import Plan as Shop


def design(key, style, sign, seed, **changes):
    rng = Random(f"{seed}/{key}")
    options = dict(id=key, label=sign, sign=sign, width=6.4, depth=5.6,
                   seed=rng.randrange(1000000), paint=rng.choice(["Marine", "Pine", "Claret", "Indigo"]),
                   plaster=rng.choice(["Mint", "Ochre", "Peach", "Bath", "Stucco"]))
    tile = rng.choice(["SunTile", "Barrel", "Burnt"])
    if style == "timber":
        options.update(style=style, eave=2.95, rise=1.84, pier_depth=4.2, use="store")
    elif style == "arcade":
        options.update(style=style, eave=6.15, rise=1.24, pier_depth=0, use="store",
                       shade=rng.choice(["canvas", "stripe", "eaves"]), tile=tile)
    else:
        options.update(profile=style, roof="Patina" if style == "tower" else tile)
    optional = {"arcade": {"balcony"}, "tower": {"time"}}.get(style, set())
    if set(changes) - ((options.keys() | optional) - {"id", "profile"}):
        raise ValueError(f"Unknown settings for {key}")
    return (Shop if "style" in options else Front)(**(options | changes))


def layout(designs, row, seed=0, gap_m=.25, *, sealed=False):
    if not isinstance(row, list) or not row or type(seed) is not int or not 0 <= gap_m <= 100:
        raise ValueError("Supply a nonempty row, integer seed and gap of 0–100 m")
    plans = {k: design(k, seed=seed, **v) for k, v in designs.items()}
    lots = []
    edge = 0
    for member in row:
        key, sep, suffix = member.partition("/")
        p = plans.get(key)
        if not p or (sep and (suffix != "shell" or not isinstance(p, Shop))):
            raise ValueError(f"Unknown street member {member}")
        if sealed and isinstance(p, Shop):
            sep = "/"
        margin = .502 if getattr(p, "style", None) == "timber" else .18
        x = edge + margin + p.a
        lots.append(dict(design=key, at=[round(x, 5), 0, -p.b], footprint=p.footprint,
                         model=key + ("-shell" if sep else "") + ".glb",
                         enterable=isinstance(p, Shop) and not sep))
        edge = x + p.a + margin + gap_m
    return plans, dict(width_m=round(edge - gap_m, 5), lots=lots)


def run(brief, root, plan=False, preview=False, all_sealed=False):
    plans, street = layout(sealed=all_sealed, **json.loads(brief.read_text()))
    if plan:
        return street
    from .frontage.compile import build as frontage
    from .waterside.compile import build as waterside

    jobs = {}
    models = {}
    totals = dict(triangles=0, primitives=0)
    files = set()
    sealed = dict(triangles=0, primitives=0)
    for lot in street["lots"]:
        key = lot["design"]
        p = plans[key]
        if key not in jobs:
            recipe = asdict(p)
            token = sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
            base = root / "designs" / token
            base.mkdir(parents=True, exist_ok=True)
            source = base / "recipe.json"
            atomic_write_json(source, recipe)
            build = waterside if isinstance(p, Shop) else frontage
            jobs[key] = base / "job", build(source, base / "job", draft=True)
        job, report = jobs[key]
        kit = job / "kit"
        lot["kit"] = kit.relative_to(root).as_posix()
        names = [lot["model"]]
        if lot["enterable"] or isinstance(p, Front):
            files.add(kit / "scene.json")
        if lot["enterable"]:
            scene = json.loads((kit / "scene.json").read_text())
            lot.update(doors=scene["doors"], level=scene["level"], shell=key + "-shell.glb")
            names.extend(d["model"] for d in lot["doors"])
            files.add(kit / scene["level"])
            files.update(kit / name for name in scene["models"])
        fallback = report["models"][lot.get("shell", lot["model"])]
        for metric in sealed:
            sealed[metric] += fallback[metric]
        for name in names:
            files.add(kit / name)
            stats = report["models"][name]
            if not lot["enterable"] and stats["primitives"] != 1:
                raise ValueError(f"Expected one primitive for {name}")
            models[lot["kit"] + "/" + name] = stats
            for metric in totals:
                totals[metric] += stats[metric]
    totals.update(unique_glb_bytes=sum(m["bytes"] for m in models.values()), addresses=len(street["lots"]))
    totals["all_sealed"] = sealed
    street.update(models=models, totals=totals, units="metres", outward=[0, 0, 1], up="+Y")
    if preview:
        render(root, street)
    atomic_write_json(root / "street.json", street)
    with ZipFile(root / "street.zip.tmp", "w", ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(files | {root / "street.json"}):
            archive.write(path, path.relative_to(root))
    (root / "street.zip.tmp").replace(root / "street.zip")
    return dict(**totals, reused=sum(report["cached"] for _, report in jobs.values()))


def render(root, street):
    import bpy
    from mathutils import Vector
    from ..review import look, setup

    bpy.ops.wm.read_factory_settings(use_empty=True)
    height = 0
    for lot in street["lots"]:
        x, _, z = lot["at"]
        parts = [(lot["model"], (x, -z, 0))]
        for door in lot.get("doors", []):
            dx, dy, dz = door["at"]
            parts.append((door["model"], (x + dx, -z - dz, dy)))
        for model, at in parts:
            bpy.ops.object.select_all(action="DESELECT")
            bpy.ops.import_scene.gltf(filepath=str((root / lot["kit"] / model).resolve()))
            obj, = [o for o in bpy.context.selected_objects if o.type == "MESH"]
            obj.location = at
            height = max(height, max((obj.matrix_world @ Vector(v)).z for v in obj.bound_box))
    scene, sun = setup(1600, 5)
    scene.render.resolution_y = 600
    width = street["width_m"]
    scene.camera.location = (width * .38, -max(height * 3.2, width * 1.07), height * .8)
    scene.camera.data.lens = 35
    look(scene.camera, Vector((width / 2, 2, height * .47)) - scene.camera.location)
    look(sun, (-.63, .92, -.84))
    scene.render.filepath = str((root / "street.png").resolve())
    scene.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)
