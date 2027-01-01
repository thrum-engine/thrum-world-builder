"""Compile a waterside lot for review, or verify and reuse a previous job."""

from dataclasses import asdict
import importlib.metadata
import json
from pathlib import Path
from time import perf_counter

from ....receipts import atomic_write_json, sha256_bytes, sha256_file
from . import Plan
from .finish import SOURCES


def digest(p, config, extra=()):
    """Cover both the local cutting code and the shared masters it calls into."""
    here = Path(__file__).parent
    city, buildings = here.parent, here.parents[1]
    # Sibling generators consume only the finishing library and this
    # receipt helper. New pile or roof cuts mustn't invalidate street props.
    own = [here / name for name in ("finish.py", "patina.py", "compile.py")]
    if isinstance(p, Plan):
        own = [f for f in here.glob("*.py") if f.name != "tide.py" or p.tide is not None]
    if getattr(p, "water_history", None):
        own.extend(city / "exposure" / n for n in ("__init__.py", "panel.py", "field.py", "model.py", "atlas.py"))
    files = [
        *own,
        *extra,
        *(buildings / n for n in ("master.py", "section.py", "surfaces.py", "runtime.py", "audit.py", "review.py")),
        *(city / n for n in ("geometry.py", "audit.py", "master_check.py", "compile.py", "cell.py",
                            "package.py", "harbour/tiles.py")),
        buildings.parent / "asset/engine.py",
        buildings.parent / "asset/atlas.py",
        buildings.parent / "verify/glb_audit.py",
        SOURCES / "rights.json",
        SOURCES / "drift.png",
    ]
    signature = dict(design=asdict(p), config=config, bpy=importlib.metadata.version("bpy"),
                     files=[sha256_file(path) for path in sorted(files)])
    return sha256_bytes(json.dumps(signature, sort_keys=True, allow_nan=False).encode())


def spec(p, kit, scene, stock, fingerprint, access):
    """A portable, hash-bound release receipt with no local job paths or source captures."""
    atomic_write_json(kit / "recipe.json", asdict(p))
    payload = sorted(["scene.json", "recipe.json", "preview.png", scene["level"], *scene["models"]])
    rights = dict(
        source="Original Thrum lot geometry and procedural materials with reviewed Grove driftwood albedo.",
        generator="craft/thrum_pipeline/buildings/city/waterside",
        signature=fingerprint,
        rebuild=("cd world-builder/craft && THRUM_OFFLINE=1 .venv/bin/python "
                 "thrum.py asset waterside KIT/recipe.json NEW_JOB"),
        stock=stock,
        decision="approved",
        files={name: sha256_file(kit / name) for name in payload},
    )
    semantics = dict(**scene["site"], doors=scene["doors"], level=scene["level"],
                     street=scene["street"], targets=scene["targets"], style=p.style,
                     elevated=p.id + "-raised.glb" if p.pier_depth else None,
                     points=scene["point_lights"], access=access["models"])
    if "stair" in scene:
        semantics["stair"] = scene["stair"]
    record = dict(id=p.id, label=p.label, kind="building",
                  biome="urban" if p.style == "arcade" else "temperate",
                  version="1.0.0", entry=p.id + ".glb", license="MIT", rights=rights,
                  semantics=semantics, payload=payload)
    atomic_write_json(kit / "kit.json", record)


def reuse(job, signature):
    path = job / "job.json"
    if not path.is_file():
        raise ValueError(f"{job} is occupied or incomplete. Pick a fresh job directory.")
    record = json.loads(path.read_text())
    if record["signature"] != signature:
        raise ValueError("Inputs or generator changed. Preserve this job and build into a fresh directory.")
    for name, old in record["files"].items():
        file = job / name
        if not file.resolve().is_relative_to(job) or not file.is_file() or sha256_file(file) != old:
            raise ValueError(f"Cached artifact changed. Preserving {name}.")
    return record


def build(brief, job, *, size=512, samples=16, draft=False):
    if not (128 <= size <= 1536 and 1 <= samples <= 256):
        raise ValueError("Use 128–1536 px square panels and 1–256 samples")
    p = Plan(**json.loads(brief.read_text()))
    signature = digest(p, dict(size=size, samples=samples, draft=draft))
    job = job.resolve()
    if job.exists():
        return dict(reuse(job, signature), cached=True)

    from .access import inspect
    from .delivery import author, package
    from .preview import render, street_review

    started = perf_counter()
    job.mkdir(parents=True, exist_ok=False)
    kit, master = job / "kit", job / "master"
    meta = author(p, master)
    scene, audit = package(p, master, kit)
    access = inspect(p, job)
    atomic_write_json(job / "adaptation.json", audit)
    if not draft:
        render(p, kit, job / "review", size, samples)
        street_review(p, kit, job / "review", min(512, size), min(10, samples))
        spec(p, kit, scene, meta["stock"], signature, access)
    names = [*kit.iterdir(), *master.glob("building.*"), master / "master.blend",
             job / "access.json", job / "adaptation.json"]
    if p.water_history:
        names.append(job / "history.json")
    if not draft:
        names.extend((job / "review").glob("*.png"))
    record = dict(signature=signature, models=scene["models"], seconds=round(perf_counter() - started, 3),
                  draft=draft, files={str(f.relative_to(job)): sha256_file(f) for f in names})
    atomic_write_json(job / "job.json", record)
    return dict(record, cached=False)


