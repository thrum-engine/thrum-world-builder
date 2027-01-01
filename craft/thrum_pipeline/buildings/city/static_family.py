"""Batch a set of opaque static assemblies into portable one-draw members.

The family owns its grammar, placements, seating tests and inspection views.
The compiler owns the editable master, measured exports and release receipt.
"""
from dataclasses import asdict, dataclass
from math import pi
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from PIL import Image

from ...asset.atlas import compact
from ...receipts import atomic_write_json, sha256_file
from ...verify.glb_audit import parse_glb_chunks
from .cell import triangles
from .compile import labels
from .master_check import inspect
from .waterside.compile import digest, reuse
from .waterside.finish import cut_uv, emission, maps


def vector(v):
    return [round(float(q), 5) for q in v]


@dataclass(frozen=True)
class Export:
    model: str
    low: np.ndarray
    high: np.ndarray
    radius: float
    triangles: int

    def facts(self):
        return dict(model=self.model, draws=1, triangles=self.triangles,
                    size_m=vector(self.high - self.low), bounds_m=[vector(self.low), vector(self.high)])


def measure(model, limit):
    doc, blob = parse_glb_chunks(model)
    primitives = list(triangles(doc, blob))
    if len(primitives) != 1:
        raise ValueError(f"{model.name} requires exactly one draw")
    _, _, attrs, faces = primitives[0]
    points, uv = attrs["POSITION"], attrs["TEXCOORD_0"]
    if not np.isfinite(points).all() or not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1:
        raise ValueError(f"Invalid vertex range in {model.name}")
    if not 0 < len(faces) <= limit:
        raise ValueError(f"{model.name} measured {len(faces)} triangles for a budget of {limit}")
    radius = np.linalg.norm(points[:, (0, 2)], axis=1).max()
    return Export(model.name, points.min(0), points.max(0), round(float(radius), 5), len(faces))


class Batch:
    def __init__(self, job):
        # The embedded Blender wheel registers mathutils on first import.
        # Construction uses its vectors before the first export.
        import bpy  # noqa: F401

        self.job = job
        self.kit, self.material = job / "kit", job / "maps"
        self.kit.mkdir()
        self.models = {}
        self.stock = maps(self.material)

    def export(self, key, assembly, *, limit, pbr=False):
        from ..master import populate, save

        model = self.kit / (key + ".glb")
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,62}", key) or model.name in self.models:
            raise ValueError(f"Invalid or duplicate member name {key}")
        folder = self.job / "master" / key
        folder.mkdir(parents=True)
        populate(assembly, self.material)
        labels(assembly)
        emission()
        save(folder, 0, finish_uv=cut_uv)
        blend = folder / "master.blend"
        atomic_write_json(folder / "building.json", dict(blend_sha256=sha256_file(blend), doors={}))
        check = inspect(blend)
        if not check["passed"]:
            raise ValueError(check)
        self.models[model.name] = compact(folder / "building.glb", model, name=key, pbr=pbr)
        return measure(model, limit)


@dataclass(frozen=True)
class Frame:
    name: str
    instances: list
    eye: tuple
    target: tuple
    lens: float
    sun: tuple = (-.63, .92, -.84)
    dusk: bool = False
    wall: bool = False
    lights: tuple = ()


def sheet(batch, panels, seed, size, samples):
    """Render the exported GLBs. Frame coordinates use Blender's Z-up space."""
    import bpy
    from mathutils import Vector
    from ..review import look, setup

    if len(panels) != 6 or len({p.name for p in panels}) != 6:
        raise ValueError("Provide six distinct named review frames")
    out = batch.job / "review"
    out.mkdir()
    result = Image.new("RGB", (size * 3, size * 2))
    for i, frame in enumerate(panels):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        for key, position in frame.instances:
            name = key + ".glb"
            if name not in batch.models:
                raise ValueError(f"Unpublished preview member {key}")
            bpy.ops.object.select_all(action="DESELECT")
            bpy.ops.import_scene.gltf(filepath=str(batch.kit / name))
            obj, = [o for o in bpy.context.selected_objects if o.type == "MESH"]
            obj.location = position
        sc, sun = setup(size, samples)
        sc.render.resolution_y = size
        sc.render.threads = 4
        sc.cycles.seed = seed % 2147483647
        sc.camera.location = frame.eye
        sc.camera.data.lens = frame.lens
        look(sc.camera, Vector(frame.target) - Vector(frame.eye))
        look(sun, frame.sun)
        if frame.wall:
            wall = sc.objects["Plane"].copy()
            sc.collection.objects.link(wall)
            wall.location = (0, .0005, 0)
            wall.rotation_euler.x = pi / 2
        for at, color, watts in frame.lights:
            bpy.ops.object.light_add(type="POINT", location=at)
            bulb = bpy.context.object.data
            bulb.color = color
            bulb.energy = watts
            bulb.shadow_soft_size = .105
        if frame.dusk:
            sc.world.node_tree.nodes["Background"].inputs[1].default_value = .084
            sun.data.energy = .81
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_mode = "RGB"
        file = out / (frame.name + ".png")
        sc.render.filepath = str(file)
        bpy.ops.render.render(write_still=True)
        with Image.open(file) as panel:
            result.paste(panel, ((i % 3) * size, (i // 3) * size))
    result.save(batch.kit / "preview.png")


def build_family(p, job, *, command, source, kind, entry, dependencies, author, panels,
                 size=512, samples=16, draft=False, biome="urban"):
    if not (128 <= size <= 1536 and 1 <= samples <= 256):
        raise ValueError("Use 128–1536 px square panels and 1–256 samples")
    signature = digest(p, dict(size=size, samples=samples, draft=draft), [Path(__file__), *dependencies])
    job = job.resolve()
    if job.exists():
        return dict(reuse(job, signature), cached=True)
    started = perf_counter()
    job.mkdir(parents=True, exist_ok=False)
    batch = Batch(job)
    scene = author(p, batch)
    if entry not in batch.models:
        raise ValueError(f"Missing primary member {entry}")
    kit = batch.kit
    atomic_write_json(kit / "scene.json", scene)
    if not draft:
        sheet(batch, panels(p), p.seed, size, samples)
        atomic_write_json(kit / "recipe.json", asdict(p))
        payload = sorted(["scene.json", "recipe.json", "preview.png", *batch.models])
        rights = dict(
            source=source,
            generator="craft/thrum_pipeline/buildings/city/" + command,
            signature=signature,
            rebuild=f"cd world-builder/craft && THRUM_OFFLINE=1 .venv/bin/python thrum.py asset {command} KIT/recipe.json NEW_JOB",
            stock=batch.stock,
            decision="approved",
            files={name: sha256_file(kit / name) for name in payload},
        )
        atomic_write_json(kit / "kit.json", dict(
            id=p.id, label=p.label, kind=kind, biome=biome, version="1.0.0", entry=entry,
            license="MIT", rights=rights, semantics=scene, payload=payload,
        ))
    names = [*kit.iterdir(), *(job / "master").glob("*/*"), *(job / "review").glob("*.png")]
    record = dict(signature=signature, models=batch.models, seconds=round(perf_counter() - started, 3),
                  draft=draft, files={str(f.relative_to(job)): sha256_file(f) for f in names})
    atomic_write_json(job / "job.json", record)
    return dict(record, cached=False)
