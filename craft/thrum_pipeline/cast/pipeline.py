"""Rebuild only what changed. All heavyweight imports stay out of warm checks."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..contract import assert_not_holdout
from ..export.skinned import write_actor
from ..receipts import atomic_write_bytes, atomic_write_json, sha256_file
from ..verify.glb_audit import audit_glb
from . import studio
from .probes import figure_probe, measure
from .recipes import FAMILIES, validate
from .release import SIDE, digest, files, notice, semantics, sources


def _receipt(path):
    if path.exists():
        return json.loads(path.read_text())
    return {}


def _safe_destination(path):
    for name in path.resolve().parts:
        assert_not_holdout(name)


def build(root, recipe, *, replace=False):
    recipe = validate(recipe)
    identifier = recipe["id"]
    folder = Path(root) / identifier
    _safe_destination(folder)
    pins = sources(recipe)
    previous = _receipt(folder / "build.json")
    current = files(folder, recipe)
    if previous.get("files", {}) != current and not replace:
        raise ValueError(f"{folder} has missing or untracked runtime files. Build elsewhere or use --replace")
    if previous and previous["recipe"] == recipe and previous["sources"] == pins and current == previous["files"]:
        return previous, True

    # A bad recipe or failed pose gate must not disturb yesterday's working export.
    actor = FAMILIES[recipe["builder"]].build(recipe)
    entry = identifier + ".glb"
    with TemporaryDirectory(prefix="thrum-cast-") as work:
        model = Path(work) / entry
        write_actor(actor, model)
        motion = measure(model, recipe)
        atomic_write_bytes(folder / entry, model.read_bytes())
    if recipe["builder"] == "worker":
        atomic_write_bytes(folder / (identifier + ".figure.ron"), SIDE)
    atomic_write_bytes(folder / "LICENSE", notice(recipe))
    report = dict(recipe=recipe, sources=pins, files=files(folder, recipe),
                  semantics=semantics(actor, recipe), motion=motion)
    atomic_write_json(folder / "build.json", report)
    return report, False


def verify(folder, report, *, thrum=None):
    """Fresh Khronos, Three, Blender and optional public SDK checks."""
    recipe = report["recipe"]
    if files(folder, recipe) != report["files"]:
        raise ValueError("Changed runtime files")
    path = folder / (recipe["id"] + ".glb")
    result = audit_glb(path)
    if not result["passed"] or result["validator"]["numWarnings"] or not result["reload"]:
        raise ValueError(f"Unable to validate {path}: {result['reasons']}")
    gates = {key: result[key] for key in ("validator", "structure", "reload", "threejs")}
    gates["motion"] = measure(path, recipe)
    if recipe["builder"] == "worker" and thrum:
        gates["figure"] = figure_probe(thrum, path, recipe["stride"])
    if files(folder, recipe) != report["files"]:
        raise ValueError("Runtime files changed during verification")
    return gates


def review(folder, report, *, thrum=None, master=False, cycle=False, replace=False):
    recipe = report["recipe"]
    gates = verify(folder, report, thrum=thrum)
    previous = _receipt(folder / "review.json")
    model = folder / (recipe["id"] + ".glb")
    if master:
        # Masters are artist-editable. Never silently replace edits.
        path = folder / "master.blend"
        if path.exists() and not replace:
            raise FileExistsError(f"Preserving {path}. Save a copy or use --replace")
        result = studio.master(model, path)
        if not result["passed"]:
            raise ValueError("Master audit failed: " + repr(result["reasons"]))
    preview = folder / "preview.png"
    renderer = sha256_file(Path(studio.__file__))
    matches = preview.exists() and sha256_file(preview) == previous.get("files", {}).get("preview.png")
    if preview.exists() and not replace and not matches:
        raise ValueError("Preserving changed preview. Choose another destination or use --replace")
    if (not matches or previous.get("renderer") != renderer
            or previous.get("files", {}).get(model.name) != report["files"][model.name]):
        studio.render_sheet(model, studio.catalogue_views(recipe), preview)
    if cycle:
        studio.render_sheet(model, studio.motion_views(recipe), folder / "motion.png",
                            size=256, samples=3, cols=4)
    if files(folder, recipe) != report["files"]:
        raise ValueError("Runtime files changed during review")
    data = {**report, **gates, "passed": True, "renderer": renderer,
            "files": files(folder, recipe, preview=True)}
    atomic_write_json(folder / "review.json", data)
    return digest(data)
