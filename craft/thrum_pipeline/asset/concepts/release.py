"""CLI-only handoff for a rights-reviewed studio work. Never publish from a lock alone."""
from __future__ import annotations

import json
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import Field

from ...contract import ROOT
from ...receipts import atomic_write_json, sha256_file
from ...reference_studio.brief import Digest, Label, Record, Slug
from ...reference_studio.store import below
from .cache import files
from .package import audit
from .recipe import FACTORY
from .workflow import make


class Evidence(Record):
    id: Slug
    family: Slug
    source_sha256: Digest
    files: dict[str, Digest]


class Approval(Record):
    schema_version: Literal[1] = Field(alias="schema")
    decision: Literal["approved"]
    license: Literal["MIT"]
    label: Label
    biome: Slug
    version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    source: str = Field(min_length=12, max_length=1200)
    rebuild: str = Field(min_length=12, max_length=1600)
    stock: dict[Slug, Digest]
    original: dict[str, Digest] = Field(default_factory=dict)
    reviewed: Evidence

    def check_inputs(self):
        # The publish command also rechecks stock against inputs.json and the actual files.
        registry = json.loads((FACTORY / "environments/grove/sources/rights.json").read_bytes())
        for key, sha in self.stock.items():
            src = registry["sources"].get(key, {})
            if registry["license"] != self.license or src.get("decision") != "approved" or src.get("sha256") != sha:
                raise ValueError(f"Unreviewed source {key}")
        # A non-stock image requires an explicit in-tree original production record.
        # Neither an arbitrary upload nor a private Reference Studio approval grants MIT.
        if self.reviewed.source_sha256 not in self.stock.values():
            if not self.original:
                raise ValueError("This image has no stock or original studio production record")
            originals = json.loads((ROOT / "examples/concepts/releases/originals.json").read_bytes())
            source = originals.get(self.reviewed.source_sha256)
            if not source or source["generators"] != self.original or source["stock"] != self.stock:
                raise ValueError("Image and production ingredients are not listed as an original studio work")
        for path, sha in self.original.items():
            if not re.fullmatch(r"scripts/[a-z][a-z0-9_]*\.py", path) or sha256_file(below(ROOT, *path.split("/"))) != sha:
                raise ValueError("Changed original production record")


def prepare(brief: Path, job: Path, *, approval: Path | None = None, dest: Path | None = None,
            size: int = 512, samples: int = 16):
    if (approval is None) != (dest is None):
        raise ValueError("Pass both --approval and --dest after visual and source review")
    built = make(brief, job, stage="review", size=size, samples=samples)
    if not built["passed"]:
        raise ValueError("Resolve the asset budget before release")
    kit = Path(built["kit"])
    preview = Path(built["preview"])
    raw = kit / "manifest.json"
    private = json.loads(raw.read_bytes())
    if private.get("license") != "reference-only" or private.get("scope") != "private":
        raise ValueError("Expected a private studio candidate")
    names = {name: sha for name, sha in private["files"].items() if name != "LICENSE"}
    if ("scene.json" not in names or built["entry"] not in names or
            any(name != "scene.json" and not re.fullmatch(r"[a-z][a-z0-9-]*\.glb", name) for name in names)):
        raise ValueError("Unexpected release file")
    evidence = Evidence(id=built["id"], family=built["family"], source_sha256=built["reference"]["sha256"],
                        files={**names, "preview.png": sha256_file(preview)})
    response = dict(reviewed=evidence.model_dump(), preview=str(preview), comparison=built["comparison"],
                    approved=False, calls=0)
    if approval is None:
        return response

    record = Approval.model_validate_json(approval.read_bytes())
    if record.reviewed != evidence:
        raise ValueError("Review was for a different source, model, scene or preview")
    record.check_inputs()
    # Optional independent provenance reported by the builder, in addition to the design image.
    from .recipe import builder
    plugin = builder(evidence.family)
    sources = plugin.__name__ + ".provenance"
    if find_spec(sources) is not None:
        for key, sha in import_module(sources).stock(kit.parent).items():
            if record.stock.get(key) != sha:
                raise ValueError(f"Include the builder's exact {key} source in the approval")
    scene = json.loads((kit / "scene.json").read_bytes())
    runtime = dict(id=evidence.id, label=record.label, kind=built["kind"], biome=record.biome,
                   license=record.license, version=record.version, entry=built["entry"], semantics=scene,
                   payload=sorted(evidence.files))
    rights = dict(decision=record.decision, source=record.source, stock=record.stock, original=record.original,
                  source_sha256=evidence.source_sha256, generator="craft/thrum_pipeline/asset/concepts/"+evidence.family,
                  rebuild=record.rebuild, files=evidence.files)
    public = dict(**runtime, rights=rights)
    if re.search(r"/Users/|/home/|/private/|[A-Za-z]:\\", json.dumps(public)):
        raise ValueError("Remove private paths before release")
    if dest.is_symlink():
        raise ValueError("Use a regular new directory for the release")
    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".release-") as tmp:
        folder = Path(tmp) / "runtime"
        folder.mkdir()
        for name in names:
            copyfile(below(kit, name), folder / name)
        copyfile(preview, folder / "preview.png")
        if files(folder) != evidence.files:
            raise ValueError("Payload changed while staging")
        audit(folder, dict(**runtime, files=evidence.files))
        atomic_write_json(folder / "kit.json", public)
        if dest.exists():
            if files(folder) != files(dest):
                raise ValueError("Keep the previous release and use a new directory")
        else:
            folder.rename(dest)
    return dict(response, approved=True, spec=str(dest / "kit.json"))
