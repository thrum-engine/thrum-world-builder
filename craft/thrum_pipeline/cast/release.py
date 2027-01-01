"""Portable provenance and explicit reviewed output handoff to Grove."""

from __future__ import annotations

import json
from pathlib import Path

from ..contract import ROOT, validate_sha256_hex
from ..receipts import atomic_write_json, sha256_bytes, sha256_file
from .recipes import FAMILIES, validate

TEMPLATES = ROOT / "templates"
SOCKETS = {"BACK": "Spine2", "BELT": "Hips"}
SIDE = ("Figure(sockets: " + json.dumps(SOCKETS) + ")\n").encode()
SHARED = ("recipes.py", "form.py", "motion.py", "release.py", "../export/skinned.py",
          "../export/reduction.py", "../buildings/city/package.py")


def digest(value):
    return sha256_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def _templates(body):
    frame = body["frame"]
    yield from ("base.obj", "weights.mixamo.json", "rig.mixamo.json")
    for age in ("young", "old"):
        for group in ("african", "asian", "caucasian", "universal"):
            muscle = "-maxmuscle-averageweight" if group == "universal" else ""
            yield f"targets/macrodetails/{group}-{frame}-{age}{muscle}.target.gz"
    if body["smile"]:
        for side in ("Left", "Right"):
            for muscle in ("mouthSmile", "cheekSquint"):
                yield f"targets/faceunits/{muscle}{side}.target"
    for pattern in ("male_casualsuit05", "shoes04"):
        for suffix in (".obj", ".mhclo", "_diffuse.png", "_normal.png"):
            yield f"clothes/{pattern}/{pattern}{suffix}"


def sources(recipe):
    src = Path(__file__).parent
    family = FAMILIES[recipe["builder"]]
    code = {str((src / f).resolve().relative_to(ROOT)): sha256_file(src / f)
            for f in (*SHARED, *family.sources)}
    inputs = {}
    if recipe["builder"] == "worker":
        inputs = {path: sha256_file(TEMPLATES / path) for path in _templates(recipe["body"])}
    return dict(code=code, templates=inputs, notice=sha256_bytes(notice(recipe)))


def notice(recipe):
    text = (ROOT / "LICENSE").read_text()
    if recipe["builder"] == "worker":
        text += (
            "\nThe original procedural assembly, pigments, fitted accessories and animation\n"
            "use the following CC0 1.0 data from MakeHuman Community.\n"
            "HM08 geometry, body targets, rig and weights from MPFB2 revision\n"
            "0bf1118c5918b60c6f86c7ad7f05fa3cf1012613, system garments\n"
            "male_casualsuit05 and shoes04, and faceunits01 by Mika Suominen.\n"
            "https://creativecommons.org/publicdomain/zero/1.0/\n"
        )
    return text.encode()


def semantics(actor, recipe):
    row = dict(rig_family=actor.rig.family, joints=len(actor.rig.names), forward="+Z", origin="soles",
               motions={c.name: dict(seconds=c.seconds, loop=True) for c in actor.clips})
    if recipe["builder"] == "worker":
        row["sockets"] = dict(LEFT_HAND="LeftHand", RIGHT_HAND="RightHand", HEAD="Head", **SOCKETS)
        row["motions"]["Walk"]["speed_mps"] = recipe["stride"]
        row["assembly"] = {key: recipe[key] for key in
                           ("overlay", "groom", "headwear", "wardrobe", "equipment")}
        row["assembly"]["mode"] = "baked"
    return row


def files(folder, recipe, *, preview=False):
    names = [recipe["id"] + ".glb", "LICENSE"]
    if recipe["builder"] == "worker":
        names.append(recipe["id"] + ".figure.ron")
    if preview:
        names.append("preview.png")
    return {name: sha256_file(folder / name) for name in names if (folder / name).is_file()}


def release(folder, recipe, expected):
    """Issue a package only if the approved review still describes the current bytes."""
    validate_sha256_hex(expected)
    report = json.loads((folder / "review.json").read_text())
    if not report["passed"] or digest(report) != expected:
        raise ValueError("Approval does not match this review")
    recipe = validate(recipe)
    pins = sources(recipe)
    if report["recipe"] != recipe or report["sources"] != pins:
        raise ValueError("Inputs changed after review")
    payload = files(folder, recipe, preview=True)
    if payload != report["files"] or "preview.png" not in payload:
        raise ValueError("Runtime bytes changed after review")
    human = recipe["builder"] == "worker"
    if human and not report.get("figure", {}).get("success"):
        raise ValueError("Review with --thrum before releasing a Figure")
    identifier = recipe["id"]
    source = "Original procedural Thrum geometry, surface maps and animation"
    if human:
        source += " assembled on CC0 MakeHuman HM08, faceunits01 and system garment assets"
    rights = dict(
        decision="approved", files=payload, source=source,
        generator="craft/thrum_pipeline/cast/" + recipe["builder"] + ".py",
        rebuild=("cd craft && THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.cast "
                 "build workspace/marsh-cast --recipe "
                 f"../../assets/assets/{recipe['biome']}/{identifier}/manifest.json"),
        code_sha256=digest(pins["code"]), recipe=recipe,
    )
    if human:
        rights["inputs"] = dict(license="CC0-1.0", origin="craft/templates", files=pins["templates"])
    package = dict(kind="being", id=identifier, label=recipe["label"], biome=recipe["biome"],
                   license="MIT", version="1.0.0", entry=identifier + ".glb",
                   payload=list(payload), rights=rights, semantics=report["semantics"])
    return atomic_write_json(folder / "kit.json", package)
