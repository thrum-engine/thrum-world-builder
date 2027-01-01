"""Adapt an image or an immutable Reference Studio lock to a private, offline build.

A plugin can see the chosen images only. In particular it cannot accidentally fit an
evaluation oblique or a second version of a design lying beside its construction view.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

from ...contract import assert_not_holdout
from ...receipts import atomic_write_bytes, sha256_bytes, sha256_file
from ...reference_studio.brief import Concept, View
from ...reference_studio.images import MAX_BYTES, prepare
from ...reference_studio.store import below, segment
from .api import Builder, Task
from .recipe import Request


def protected(path: Path):
    # Check before opening the image. Include names with suffixes and parents.
    for part in path.parts:
        if part in {"/", ".", ".."}:
            continue
        name = Path(part).stem.lower()
        for token in [name, *re.split(r"[^a-z0-9]+", name)]:
            if token:
                assert_not_holdout(token)


def normal(path: Path, expected: str | None = None):
    protected(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError(f"Expected a local reference of up to 48 MiB at {path.name}")
    raw = path.read_bytes()
    if expected and sha256_bytes(raw) != expected:
        raise ValueError(f"Changed reference {path.name}. Check the design and pin it again.")
    payload, _, meta = prepare(raw)
    return payload, meta


@dataclass(frozen=True)
class Evidence:
    slot: str
    record: dict
    payloads: dict[str, bytes]

    def task(self, req: Request, folder: Path, fit_dir: Path | None = None) -> Task:
        paths = {}
        for slot, data in self.payloads.items():
            dest = folder / (sha256_bytes(data) + ".png")
            if not dest.exists():
                atomic_write_bytes(dest, data)
            if dest.is_symlink() or sha256_file(dest) != sha256_bytes(data):
                raise ValueError("An archived image changed. Preserve that file and restore its source.")
            paths[slot] = dest
        return Task(id=req.id, primary=paths.pop(self.slot), intent=self.record["intent"], views=paths,
                    span_m=self.record["span_m"], size_m=self.record["size_m"], fit_dir=fit_dir, options=req.options)


def read_source(spec: Path, req: Request, plugin: Builder, root: Path | None = None) -> Evidence:
    path = spec.parent / req.source
    protected(path)
    if path.is_symlink():
        raise ValueError("Choose the original reference or a locked reference pack")
    path = path.resolve(strict=True)
    protected(path)
    if root and not path.is_relative_to(root.resolve(strict=True)):
        raise ValueError("The reference must be inside the selected project")
    if not path.is_dir() and path.name != "manifest.json":
        if req.use or req.slot:
            raise ValueError("Select image slots on a Reference Studio folder, or use one picture alone")
        payload, info = normal(path, req.sha256)
        slot = plugin.SLOTS[0]
        record = dict(locked=False, primary=slot, source_sha256=info["source_sha256"], intent=req.intent,
                      size_m=req.size_m, span_m=req.span_m, images={slot: info})
        return Evidence(slot, record, {slot: payload})

    folder = path if path.is_dir() else path.parent
    manifest = below(folder, "manifest.json")
    if manifest.stat().st_size > 2_000_000:
        raise ValueError("Too many references in the lock")
    raw = manifest.read_bytes()
    key = sha256_bytes(raw)
    if req.sha256 and key != req.sha256:
        raise ValueError("The approved reference lock has changed. Check its revision.")
    pack = json.loads(raw)
    if (pack.get("schema") != 1 or pack.get("kind") != "references" or
            pack.get("locked") is not True or pack.get("license") != "reference-only"):
        raise ValueError("Expected a Reference Studio lock")
    segment(pack["id"])
    brief = Concept.model_validate({k: pack[k] for k in ("title", "intent", "constraints")})
    slots = {}
    for value in pack["views"]:
        view = View.model_validate({**value, "thumbnail_sha256": "0"*64})
        name = segment(view.slot)
        if name in slots or view.file != name + ".png" or pack["files"].get(view.file) != view.sha256:
            raise ValueError(f"Invalid lock for {name}")
        slots[name] = view
    if set(pack["files"]) != {v.file for v in slots.values()}:
        raise ValueError("Unexpected files declared in the lock")
    slot = req.slot or next((s for s in plugin.SLOTS if s in slots), None)
    if not slot:
        raise ValueError("Missing a construction view. Supply one of " + ", ".join(plugin.SLOTS))
    selected = [slot, *req.use]
    if len(set(selected)) != len(selected):
        raise ValueError("Select each view once")
    payloads, images = {}, {}
    for name in selected:
        if name not in slots or name in {"reverse", "evaluation", "test"}:
            raise ValueError(f"Missing or reserved construction view {name}")
        view = slots[name]
        payload, info = normal(below(folder, view.file), view.sha256)
        if (info["width"], info["height"]) != (view.width, view.height):
            raise ValueError(f"Unexpected image size in {name}")
        payloads[name] = payload
        images[name] = dict(info, role=view.role, origin=view.origin, source_sha256=view.source_sha256,
                            locked_sha256=view.sha256)
    record = dict(locked=True, reference=pack["id"], primary=slot, source_sha256=key,
                  intent=req.intent or brief.intent, size_m=req.size_m or brief.constraints.size_m,
                  span_m=req.span_m or slots[slot].span_m, images=images)
    return Evidence(slot, record, payloads)
