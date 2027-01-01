"""Offline participant authoring. Invoke with python -m thrum_pipeline.cast."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from ..contract import ROOT, assert_not_holdout
from .pipeline import build, review, verify
from .recipes import FAMILIES, validate
from .release import release

EXAMPLES = ROOT / "examples/cast"


def _recipes(args):
    examples = {f.stem: f for f in EXAMPLES.glob("*.json")}
    if args.only:
        unknown = set(args.only) - set(examples)
        if unknown:
            raise ValueError(f"Unknown preset(s) {sorted(unknown)}")
    paths = args.recipe or [examples[k] for k in args.only or sorted(examples)]
    seen = set()
    for path in paths:
        for part in path.resolve().parts:
            assert_not_holdout(Path(part).stem or part)
        data = json.loads(path.read_text())
        if isinstance(data, dict) and data.get("kind") == "being":
            data = data.get("rights", {}).get("recipe")
        recipe = validate(data)
        if recipe["id"] in seen:
            raise ValueError(f"Duplicate identifier {recipe['id']}")
        seen.add(recipe["id"])
        yield recipe


def run(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    spec = commands.add_parser("describe", help="List presets or print one family's JSON schema")
    spec.add_argument("--family", choices=FAMILIES)
    for name in ("build", "verify", "review", "release"):
        sub = commands.add_parser(name)
        sub.add_argument("out", type=Path, help="Parent folder, one output directory per actor")
        choose = sub.add_mutually_exclusive_group()
        choose.add_argument("--only", action="append", metavar="PRESET")
        choose.add_argument("--recipe", action="append", type=Path, help="Recipe or v2 being manifest")
        if name in ("build", "review"):
            sub.add_argument("--replace", action="store_true", help="Overwrite locally changed generated files")
        if name in ("verify", "review"):
            sub.add_argument("--thrum", type=Path, help="Path to thrum for the Figure gait probe")
        if name == "review":
            sub.add_argument("--master", action="store_true", help="Write an editable Blender master")
            sub.add_argument("--cycle", action="store_true", help="Render eight additional motion panels")
        if name == "release":
            sub.add_argument("--expect", required=True, help="SHA-256 of one inspected review")
    args = cli.parse_args(argv)
    if args.action == "describe":
        if args.family:
            return FAMILIES[args.family].schema.model_json_schema()
        return dict(families=list(FAMILIES), presets=sorted(f.stem for f in EXAMPLES.glob("*.json")))
    recipes = list(_recipes(args))
    if args.action == "release" and len(recipes) != 1:
        cli.error("Use --only or --recipe to approve a single review")
    outputs = {}
    for recipe in recipes:
        name = recipe["id"]
        folder = args.out / name
        if args.action == "release":
            outputs[name] = dict(kit_sha256=release(folder, recipe, args.expect))
        elif args.action == "verify":
            report = json.loads((folder / "build.json").read_text())
            if recipe != report["recipe"]:
                raise ValueError("Wrong recipe for existing build")
            gates = verify(folder, report, thrum=args.thrum)
            outputs[name] = dict(passed=True, figure=gates.get("figure"), motion=gates["motion"])
        else:
            report, cached = build(args.out, recipe, replace=args.replace)
            row = dict(cached=cached, files=report["files"])
            if args.action == "review":
                row["review_sha256"] = review(folder, report, thrum=args.thrum, master=args.master,
                                               cycle=args.cycle, replace=args.replace)
            outputs[name] = row
    if args.action == "review":
        print("Review complete. Inspect each preview and motion sheet before release.", flush=True)
    return outputs


if __name__ == "__main__":
    try:
        print(json.dumps(run(), sort_keys=True), flush=True)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(str(exc)) from exc
