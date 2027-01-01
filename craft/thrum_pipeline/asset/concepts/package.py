"""Private candidates reuse the full kit GLB and placement audits.

Release into the shared catalogue is a separate, provenance-checked operation.
The local game gets only runtime members and a clear statement of their status.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory

from ...receipts import atomic_write_bytes, atomic_write_json
from ...reference_studio.store import below
from .cache import digest, files
from .recipe import FACTORY, Request

PRIVATE = b"Private design study only. No rights to redistribute this art are granted.\n"


def audit(kit: Path, payload: dict):
    process = subprocess.run(
        ["node", str(Path(__file__).with_name("audit.mjs"))], cwd=FACTORY, text=True,
        input=json.dumps(dict(payload, dir=str(kit)), allow_nan=False), capture_output=True,
    )
    if process.returncode:
        raise ValueError("Kit validation failed. " + process.stderr.strip()[:1200])
    return json.loads(process.stdout)


def make(req: Request, evidence: dict, build_key: str, generated: dict, out: Path) -> dict:
    kit = out / "kit"
    before = files(kit)
    if any(n != "scene.json" and not re.fullmatch(r"[a-z][a-z0-9-]*\.glb", n) for n in before):
        raise ValueError("Put only runtime GLBs and scene.json in the kit directory")
    scene = json.loads((kit / "scene.json").read_bytes())
    if not generated["members"] or scene.get("members") != json.loads(json.dumps(generated["members"])):
        raise ValueError("The builder must describe the same members as the delivered scene")
    kind = generated.get("kind", "family")
    if kind not in {"family", "building"}:
        raise ValueError("Unsupported placement contract")
    payload = dict(schema=2, id=req.id, label=req.id, kind=kind, biome="local", version="1.0.0",
                   entry=generated["entry"], files=before, units="metres", up="+Y", semantics=scene,
                   scope="private", license="reference-only",
                   rights=dict(decision="private-review", generator=req.family, method=build_key,
                               source=evidence["source_sha256"], locked=evidence["locked"]))
    checked = audit(kit, payload)
    scene = checked["semantics"]
    atomic_write_json(kit / "scene.json", scene)
    atomic_write_bytes(kit / "LICENSE", PRIVATE)
    payload.update(files=files(kit), semantics=scene, budgets=checked["budgets"])
    payload["budgets"]["payloadBytes"] = sum((kit / n).stat().st_size for n in payload["files"])
    payload["fingerprint"] = digest(payload)[:24]
    seal = atomic_write_json(kit / "manifest.json", payload)
    masters = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.blend"))
    if not masters:
        raise ValueError("Missing editable Blender master")
    return dict(sha256=seal, kind=kind, entry=payload["entry"], members=sorted(scene["members"]),
                metrics=checked["metrics"], masters=masters, review=generated.get("review", []))


def verify(kit: Path, result: dict, *, validate: bool = True):
    manifest = kit / "manifest.json"
    if files(kit) != {**json.loads(manifest.read_bytes())["files"], "manifest.json": result["sha256"]}:
        raise ValueError("Private kit changed after validation")
    payload = json.loads(manifest.read_bytes())
    if payload.get("scope") != "private" or payload.get("license") != "reference-only":
        raise ValueError("Expected a private concept package")
    if validate:
        report = audit(kit, payload)
        if result["metrics"] != report["metrics"]:
            raise ValueError("Current meshes no longer match their measured costs")
    return payload


def costs(req: Request, result: dict):
    limits = req.budget.model_dump(exclude_none=True)
    over = []
    for name, row in result["metrics"].items():
        for key, limit in limits.items():
            if row[key] > limit:
                over.append(dict(model=name, field=key, actual=row[key], limit=limit))
    return over


def mount(game: Path, kit: Path, result: dict):
    payload = verify(kit, result, validate=False)
    root = game.resolve(strict=True)
    if not below(root, "grove.json").is_file():
        # A selected, locked study can precede terrain and game creation.
        # Authorise only the matching recipe in this draft's own folder.
        recipe = below(root, "world", "concepts", payload["id"] + ".json")
        if not recipe.is_file():
            raise ValueError("Mount into an existing Grove game or prepare a locked study first")
        draft = Request.model_validate_json(recipe.read_bytes())
        if (draft.id != payload["id"] or not payload["rights"]["locked"] or
                draft.sha256 != payload["rights"]["source"] or draft.family != payload["rights"]["generator"]):
            raise ValueError("This private kit does not match the draft's locked source")
    dest = below(root, "build", "grove", "concepts", payload["id"], result["sha256"])
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent, prefix=".kit-") as tmp:
            candidate = Path(tmp) / "publish"
            candidate.mkdir()
            for name in [*payload["files"], "manifest.json"]:
                copyfile(below(kit, name), below(candidate, name))
            verify(candidate, result, validate=False)
            try:
                candidate.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    verify(dest, result, validate=False)
    return dict(folder=dest.relative_to(root).as_posix(), concepts={payload["id"]: result["sha256"]})
