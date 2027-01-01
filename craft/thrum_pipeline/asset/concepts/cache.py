"""Immutable stage folders for minimum-work offline iteration."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ...contract import ROOT
from ...receipts import atomic_write_json, sha256_bytes, sha256_file
from .recipe import FACTORY

HERE = Path(__file__).parent
GROVE = FACTORY / "scripts/grove"


def digest(value) -> str:
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def files(folder: Path) -> dict[str, str]:
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Expected a local directory at {folder}")
    rows = {}
    for p in sorted(folder.rglob("*")):
        if p.is_symlink():
            raise ValueError(f"Keep symbolic links out of the build at {p}")
        if p.is_file():
            rows[p.relative_to(folder).as_posix()] = sha256_file(p)
    return rows


def signature(family: str, stage: str) -> str:
    # Vary only the builder in use. Editing a camera should not re-fit a hundred facades.
    sources = [ROOT / "requirements.txt", HERE / "api.py", HERE / "worker.py",
               ROOT / "thrum_pipeline/receipts.py"]
    if stage == "review":
        sources.extend((HERE / "review.py", HERE / "render.py", ROOT / "thrum_pipeline/buildings/review.py"))
    else:
        sources.extend((HERE / "sources.py", HERE / "recipe.py", HERE / "options.mjs",
                        ROOT / "thrum_pipeline/reference_studio/images.py", FACTORY / "package-lock.json"))
        folder = HERE / family
        config = folder / "dependencies.json"
        if config.is_file():
            sources.append(folder / "__init__.py")
            for pattern in json.loads(config.read_bytes())[stage]:
                root = ROOT.parent if pattern.startswith(("craft/", "landscapes/")) else folder
                matches = sorted(root.glob(pattern))
                if not matches:
                    raise ValueError(f"Missing dependency {pattern} in {family}")
                sources.extend(p.resolve() for p in matches if p.is_file())
        else:
            sources.extend(p for p in folder.rglob("*") if p.suffix in {".json", ".py", ".mjs"})
        if stage == "build":
            sources.extend((HERE / "package.py", HERE / "audit.mjs", GROVE / "kit-audit.mjs",
                            GROVE / "machines/site.mjs", GROVE / "sdk/syntax.mjs",
                            ROOT / "thrum_pipeline/buildings/city/cell.py"))
    return digest({p.relative_to(ROOT.parent).as_posix(): sha256_file(p) for p in set(sources)})


@dataclass
class Stage:
    path: Path
    key: str
    value: dict
    cached: bool
    elapsed: float


def archive(base: Path, inputs: dict, create=None) -> Stage:
    start = perf_counter()
    key = digest(inputs)
    dest = base / key[:24]
    if dest.is_symlink() or base.is_symlink():
        raise ValueError("A cache path must be a regular directory")

    def read(reused):
        hashes = files(dest)
        receipt_path = dest / "stage.json"
        if not receipt_path.is_file():
            raise ValueError(f"Incomplete cached job at {dest}")
        saved = json.loads(receipt_path.read_bytes())
        stamp = saved.pop("digest")
        hashes.pop("stage.json")
        if stamp != digest(saved) or saved["key"] != key or saved["files"] != hashes:
            raise ValueError(f"Changed files in {dest}. Keep the edits and restore the original or use another job.")
        return Stage(dest, key, saved["result"], reused, perf_counter() - start)

    if dest.exists():
        return read(True)
    if create is None:
        raise ValueError(f"No matching {base.name} for this version. Build it before verification.")
    base.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=base, prefix=".working-") as tmp:
        work = Path(tmp) / "output"
        work.mkdir()
        result = create(work)
        before = files(work)
        if "stage.json" in before:
            raise ValueError("A builder tried to replace the stage receipt")
        data = dict(schema=1, key=key, inputs=inputs, result=result, files=before)
        atomic_write_json(work / "stage.json", {**data, "digest": digest(data)})
        try:
            work.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
            return read(True)
    return read(False)
