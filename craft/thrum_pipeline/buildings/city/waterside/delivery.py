"""Compose SDK, pad and street variants from a single inspected export."""

from collections import defaultdict
from dataclasses import asdict
import shutil

import numpy as np

from ....asset import engine
from ....receipts import atomic_write_json, sha256_file
from ....verify.glb_audit import parse_glb_chunks
from ...runtime import restore_tangents
from ..cell import triangles
from ..compile import labels
from ..package import stats
from .finish import cut_uv, emission, maps
from .structure import construct
from .streetscape import streetscape


def author(p, folder):
    from ...master import populate, save

    folder.mkdir(parents=True, exist_ok=True)
    s = construct(p)
    stock = maps(folder / "maps")
    populate(s, folder / "maps")
    emission()
    labels(s)
    finish_uv = cut_uv
    finish = None
    if p.style == "timber":
        from .timber import bind, runtime_uv
        finish = bind(s, folder / "maps", stock)
        finish_uv = runtime_uv
    save(folder, p.rise / p.a, finish_uv=finish_uv)
    path = folder / "building.glb"
    tangent = restore_tangents(path)
    doc, blob = parse_glb_chunks(path)
    for name, _, attrs, _ in triangles(doc, blob):
        uv = attrs.get("TEXCOORD_0")
        if uv is not None and (not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1):
            raise ValueError("Invalid runtime UV on " + name)
    meta = dict(id=p.id, mode="full", design=asdict(p), height=p.height, rooms=s.rooms,
                doors=s.doors, lights=s.lights, windows=s.windows, stock=stock,
                site=dict(start=[0, -p.b - 2.7, 0], front=[0, -p.b - p.width * 1.75, p.height * 0.44]),
                glb_sha256=sha256_file(path), blend_sha256=sha256_file(folder / "master.blend"),
                restored_tangents=tangent["restored_tangents"], **stats(doc))
    if finish:
        meta["timber"] = finish
    atomic_write_json(folder / "building.json", meta)
    return meta


def batch(doc, blob, output, include, *, bare=False):
    """Compact all static geometry into one primitive per material."""
    by_material = defaultdict(list)
    if bare:
        pitch = next(i for i, mat in enumerate(doc["materials"]) if mat["name"] == "Pitch")
    for name, mat, attrs, faces in triangles(doc, blob):
        if bare and name.endswith(".Piers.TidePiles"):
            kind = doc["materials"][mat]["name"]
            if kind in {"TideMoss", "Salt", "Mineral"}:
                continue
            if kind in {"WetWood", "TideWood"}:
                mat = pitch
        if include(name):
            by_material[mat].append((attrs, faces))
    group = []
    for mat, parts in sorted(by_material.items()):
        vertices = 0
        data = defaultdict(list)
        indices = []
        for attrs, faces in parts:
            indices.append(faces + vertices)
            vertices += len(attrs["POSITION"])
            for key, values in attrs.items():
                if key == "TANGENT" and "normalTexture" not in doc["materials"][mat]:
                    continue
                data[key].append(values)
        group.append((mat, {k: np.concatenate(v) for k, v in data.items()}, np.concatenate(indices)))
    b = engine.component(doc, blob, {"Structure": group})
    return b.save(output)


def package(p, folder, kit):
    kit.mkdir(parents=True, exist_ok=True)
    game = folder / "thrum"
    scene = engine.emit(folder, game)
    audit = engine.audit(game, folder)
    if not audit["passed"]:
        raise ValueError(audit)
    doc, blob = parse_glb_chunks(folder / "building.glb")
    def static(name):
        return not name.endswith(".Entry")

    def pad(name):
        return static(name) and name.split(".")[1] != "Piers"

    models = {p.id + ".glb": batch(doc, blob, kit / (p.id + ".glb"), pad)}
    if p.pier_depth:
        raised = p.id + "-raised.glb"
        models[raised] = batch(doc, blob, kit / raised, static)
    street = {}
    for key in ["shell", *p.variants]:
        design = p if key == "shell" else p.variant(key)
        name = f"{p.id}-{key}.glb"
        models[name] = streetscape(design, folder / key, kit / name, folder / "maps")
        street[name] = dict(sign=design.sign, paint=design.paint, eave_m=design.eave,
                            ridge_m=design.height, enterable=False)
    for door in scene["doors"]:
        shutil.copyfile(game / "assets" / door["model"], kit / "door.glb")
        door["model"] = "door.glb"
        door["collider_m"] = [1.4, 2.25, 0.085]
    shutil.copyfile(game / "assets" / scene["level"], kit / scene["level"])
    scene["models"] = {"door.glb": next(iter(scene["models"].values())), **models}
    scene["street"] = street
    scene["glazing"] = "Open sashes with solid muntins. Street variants are closed."
    scene["site"] = dict(footprint=p.footprint, apron=[0, 0, p.b + 1.35], entrance=[0, 0, p.b],
                         outward=[0, 0, 1], foundation_m=p.pier_depth,
                         origin="finished-floor-centre", frontage_m=1.2 if p.style == "arcade" else 1.065,
                         eave_side_m=0.16 if p.style == "arcade" else 0.502)
    if p.tide:
        from .tide import seating
        scene["site"]["tide"] = seating(p)
        # A second pile assembly keeps the same apertures and bearings
        # but carries no ruler, painted bands, numerals or historical tide.
        neutral = p.id + "-unmarked.glb"
        def reusable(name):
            return static(name) and not (name.endswith(".Piers.TideGauge") or ".Piers.ReadingType" in name
                                         or ".Inside.TimesType" in name)
        scene["models"][neutral] = batch(doc, blob, kit / neutral, reusable, bare=not p.water_history)
        brace = min(float(a["POSITION"][:, 1].min()) for name, _, a, _ in triangles(doc, blob)
                    if name.endswith(".Piers.CrossBracing"))
        detail = scene["site"]["tide"]
        scene["site"].update(unmarked=neutral, unmarked_limits=dict(
            bed_min_m=detail["bed_min_m"], bed_max_m=min(detail["bed_max_m"], round(brace, 5)),
            max_water_m=-.34))
        if p.use == "landing":
            from .fixtures import chalk_rows
            scene["site"]["unmarked_board"] = chalk_rows(p)
    if p.water_history:
        from .history import apply
        apply(p, scene, kit)
    level, _ = parse_glb_chunks(kit / scene["level"])
    points = level["extensions"]["KHR_lights_punctual"]["lights"]
    scene["point_lights"] = [dict(position=n["translation"], **points[n["extensions"]["KHR_lights_punctual"]["light"]])
                             for n in level["nodes"] if "KHR_lights_punctual" in n.get("extensions", {})]
    scene["targets"] = {scene["marks"][n["name"]]: n["translation"] for n in level["nodes"]
                        if n["name"] in scene["marks"]}
    if p.style == "arcade":
        spec = p.stair
        scene["stair"] = dict(start=[spec["x"], 0, -spec["start"]], end=[spec["x"], spec["floor"], -spec["end"]],
                              width=spec["width"], risers=spec["risers"], rise=spec["rise"], going=spec["going"])
    atomic_write_json(kit / "scene.json", scene)
    return scene, audit
