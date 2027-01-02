"""Publish one verified animation pool to the loopback showcase.

Keep the studio's actors and its public folder untouched. Readers retain
the immutable version they first loaded, including delayed fetches (a
line of dialogue, an outfit or a movie). A failed check leaves the last
complete index in place. No directory copy of private sources is allowed.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from . import receipt


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def match_sculpt(build: Path, studio: Path, member) -> str:
    actor = member.actor
    folder = member.work/member.tag
    for name in ("surface.npz", "detail_rest.npy", "form_rest.npy"):
        source, target = build/folder/name, studio/folder/name
        if name == "form_rest.npy" and not (source.exists() or target.exists()):
            continue
        if not source.is_file() or not target.is_file() or digest(source) != digest(target):
            raise ValueError(f"{actor} changed sculpt ({name}). Rebuild the animation pool.")
    model = Path("web/public/actors")/actor
    # The approved portrait drives the fit. Other targets (e.g. hair)
    # can be produced independently while a transfer runs.
    if (build/model/"targets.json").is_file():
        key = member.subject + "_cast"
        def portrait(root):
            shot = json.loads((root/model/"targets.json").read_text())[key]
            return shot["lamp"], shot["camera"]
        if portrait(build) != portrait(studio):
            raise ValueError(f"{actor} changed face calibration. Rebuild the animation pool.")
    parent = json.loads((studio/model/"actor.json").read_text())
    fitted = json.loads((build/model/"actor.json").read_text())
    if (not parent.get("wears") or fitted.get("wears") != parent["wears"]
            or parent["vertices"] != fitted["vertices"]
            or digest(studio/model/"character.glb") != parent["sha256"]):
        raise ValueError(f"{actor} needs the same dressed studio character")
    return parent["sha256"]


def check_lids(head: dict, data: Path, positions, body: str):
    """Same binding and size checks as the browser, before activation."""
    import numpy as np

    from ..eyelids import LIMITS, faults

    eyes = head.get("eyes") or []
    if len(eyes) != 2 or {e.get("side") for e in eyes} != {"left", "right"}:
        raise ValueError("Both eyelids need measurements")
    for e in eyes:
        stats = e.get("report", {})
        if set(stats) != set(LIMITS) or not all(type(v) in (float, int) for v in stats.values()):
            raise ValueError(f"{e['side']} eyelid failed its geometry check")
        if errors := faults(stats):
            raise ValueError(f"{e['side']} eyelid failed its geometry check ({', '.join(errors)})")
    if head.get("body") != body or not head.get("fit"):
        raise ValueError("Rebuild the eyelids on the fitted body")
    fit = np.asarray(head["fit"], dtype=np.float64)
    if fit.ndim != 2 or fit.shape[1] != 4 or not np.isfinite(fit).all():
        raise ValueError("Invalid fitted lid landmarks")
    v = fit[:, 0].astype(int)
    if not ((v == fit[:, 0]) & (v >= 0) & (v < len(positions))).all():
        raise ValueError("Invalid fitted lid anchors")
    if not np.max(np.linalg.norm(positions[v]-fit[:, 1:], axis=1)) < .0003:
        raise ValueError("Rebuild the eyelids on the fitted body")
    with gzip.open(data, "rb") as stream:
        size = len(stream.read())
    for name, width in (("normal", 3), ("lid", 32)):
        a = head["arrays"][name]
        if (head["vertices"] <= 0 or a["wide"] != width or a["count"] != head["vertices"]
                or a["at"] < 0 or a["planes"] < 1 or a["at"] + a["count"]*width*a["planes"] > size):
            raise ValueError("Damaged eyelid data")


def paths(web: Path, report: dict) -> dict[str, str]:
    from ..motion_check import Glb
    from ..playground import touch_key

    row = report["verified"]
    actor, body = row["actor"], row["body"]
    if not row.get("tissue") or not row.get("expressions"):
        raise ValueError(f"{actor} needs fitted tissue and expression data")
    current = receipt.collect(web, row)
    if receipt.differences(current, report):
        raise ValueError(f"{actor} changed after verification")
    files = dict(current["files"])
    name = f"public/actors/{actor}/character.glb"
    if files[name] != body:
        raise ValueError(f"{actor} lost its fitted skeleton")
    glb = Glb(web/name)
    attrs = glb.mesh("Body")["primitives"][0]["attributes"]
    if "_BASEWEAR" not in attrs:
        raise ValueError(f"{actor} needs a base garment")
    lab = web/"public/lab"
    lids = lab/"eyes"/actor/"lids"
    check_lids(json.loads(lids.with_suffix(".json").read_text()), lids.with_suffix(".bin"),
               glb.read(attrs["POSITION"]), body)
    for base in (lids, lab/"living/shared", lab/"expressions/space", lab/"softbody/body"):
        for suffix in (".json", ".bin"):
            asset = base.with_suffix(suffix)
            files[asset.relative_to(web).as_posix()] = digest(asset)
    touch = lab/"playground"/(touch_key(glb.read(attrs["TEXCOORD_0"])) + ".bin")
    files[touch.relative_to(web).as_posix()] = digest(touch)
    return files


def copy_item(web: Path, destination: Path, name: str, expected: str) -> str:
    path = Path(name)
    if (path.is_absolute() or ".." in path.parts or len(path.parts) < 2
            or path.parts[0] not in ("public", ".local-reference")):
        raise ValueError("Expected a local viewer product")
    source = web/path
    if not source.resolve().is_relative_to((web/path.parts[0]).resolve()):
        raise ValueError("Viewer product points outside the build")
    relative = path.relative_to(path.parts[0])
    if path.parts[0] == ".local-reference":
        relative = "films"/relative
    target = destination/relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if digest(target) != expected:
        raise ValueError(f"Viewer product changed while publishing {name}")
    return relative.as_posix()


def activate(directory: Path, staged: Path, members: list, files: dict, reviewed: str | None = None) -> dict:
    version = json.dumps([members, files], sort_keys=True, allow_nan=False).encode()
    release = hashlib.sha256(version).hexdigest()
    if reviewed is not None and release != reviewed:
        raise ValueError("The animation package changed since review. Check the latest build before activation.")
    final = directory/release
    if final.exists():
        for key, sha in files.items():
            if digest(final/key) != sha:
                raise ValueError(f"Damaged installed animation file {key}")
    else:
        staged.rename(final)
    index = dict(version=1, release=release, members=members)
    receipt.write(directory/"index.json", index)
    return index


def publish(build: Path, studio: Path, group: list, reports: list[dict], *, reviewed: str | None = None) -> dict:
    """Optionally pin publication to the exact package inspected on a staging viewer."""
    if build.resolve() == studio.resolve():
        raise ValueError("Build the fitted skeleton separately from the studio actors")
    # All subjects are compared by the pool before publication. Only
    # actors explicitly offered for this release can enter its index.
    offered = [(m, r) for m, r in zip(group, reports, strict=True) if m.showcase]
    if not offered:
        raise ValueError("No actors selected for the showcase")
    directory = studio/"web/.local-reference/showcase"
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp)/"viewer"
        files, members, sources = {}, [], {}
        for member, report in offered:
            row = report["verified"]
            if row["actor"] != member.actor:
                raise ValueError("Mismatched animation receipt")
            studio_sha = match_sculpt(build, studio, member)
            members.append(dict(id=member.actor, label=member.display, body=row["body"],
                                studio=studio_sha,
                                recordings={k: v["track"] for k, v in row["transfers"].items()},
                                speech=bool(row.get("captures") and row.get("readings"))))
            try:
                sources.update(paths(build/"web", report))
            except ValueError as exc:
                raise ValueError(f"{member.actor}: {exc}") from exc
            # Expose only the sets verified by the animation build.
            name = f"lab/clothing/{member.actor}/wardrobe.json"
            (staged/name).parent.mkdir(parents=True, exist_ok=True)
            receipt.write(staged/name, {"sets": report["wardrobe"]})
            files[name] = digest(staged/name)
        for name, expected in sorted(sources.items()):
            key = copy_item(build/"web", staged, name, expected)
            files[key] = expected
        pool = staged/"films/pool.json"
        pool.parent.mkdir(parents=True, exist_ok=True)
        receipt.write(pool, {"members": members})
        files["films/pool.json"] = digest(pool)
        for (member, _), row in zip(offered, members, strict=True):
            if row["studio"] != match_sculpt(build, studio, member):
                raise ValueError("Studio character changed during publication")
        return activate(directory, staged, members, files, reviewed)
