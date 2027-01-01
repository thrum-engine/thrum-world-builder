"""Reproduce a private, playable reference study in a clean SDK project. No network."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from thrum_pipeline.asset.concepts.sources import protected
from thrum_pipeline.contract import ROOT
from thrum_pipeline.receipts import atomic_write_json, sha256_file
from thrum_pipeline.reference_studio.brief import NewBrief
from thrum_pipeline.reference_studio.store import ReferenceStore, below, segment

GROVE = ROOT.parent / "landscapes/factory/scripts/grove"
SCENE = ROOT / "examples/glass-row"


def read(file):
    return json.loads(file.read_bytes())


def sdk_cache():
    """Share one compiler build between studies. Never fall back to a user-global store."""
    home = Path(os.environ.get("THRUM_HOME") or ROOT / "workspace/sdk-home").resolve()
    studio = ROOT.parent.parent.resolve()
    return home if home.is_relative_to(studio) and home != studio else ROOT / "workspace/sdk-home"


def command(game, args, data=None, *, report=True):
    env = {**os.environ, "PYTHONPATH": str(ROOT), "THRUM_OFFLINE": "1",
           "CARGO_NET_OFFLINE": "true", "THRUM_HOME": str(sdk_cache())}
    result = subprocess.run([str(a) for a in args], cwd=game, text=True, env=env,
                            input=json.dumps(data) if data is not None else None,
                            stdout=subprocess.PIPE if report else sys.stderr)
    if result.returncode:
        raise ValueError(f"{args[0]} stopped ({result.returncode}) " + (result.stdout or "")[-1500:])
    return json.loads(result.stdout) if report else None


def view(game, template, row):
    if row.get("control") == "jar":
        folder = below(game, "build", "demo", "jar")
        if not (folder/"photo.png").is_file():
            command(game,[sys.executable,"-P",ROOT/"scripts/concept_controls.py",folder],report=False)
        return folder/"photo.png"
    path = template/row["file"]
    protected(path)
    path = path.resolve(strict=True)
    protected(path)
    if not path.is_relative_to(ROOT.parent):
        raise ValueError("Keep replay sources in World Builder. Use Reference Studio to lock other private images.")
    if sha256_file(path) != row["sha256"]:
        raise ValueError(f"The reference changed at {path.name}")
    return path


def initialize(game, template):
    """Copy the authored example once. Later runs use the game-owned recipes."""
    protected(template)
    protected(game)
    if game.is_symlink() or template.is_symlink():
        raise ValueError("Use the real project directory")
    game.mkdir(exist_ok=True, parents=True)
    game = game.resolve(strict=True)
    template = template.resolve(strict=True)
    protected(template)
    protected(game)
    drafts = below(game, "build", "demo")
    setup = below(drafts, "inputs.json")
    if setup.exists():
        return game, read(setup)
    marker = below(drafts, "template.json")
    if any(game.iterdir()) and not marker.exists():
        raise ValueError("Choose an empty directory for the study. For existing games use the concept operation.")
    if not marker.exists():
        atomic_write_json(marker,dict(schema=1,template=template.name))
    entry = below(template, "grove.json")
    target = below(game, "grove.json")
    if not target.exists():
        shutil.copyfile(entry, target)
    for src in below(template, "world").rglob("*.json"):
        protected(src)
        parts = src.relative_to(template).parts
        dst = below(game, *parts)
        src = below(template, *parts)
        dst.parent.mkdir(exist_ok=True,parents=True)
        if not dst.exists():
            shutil.copyfile(src,dst)
    store = ReferenceStore(drafts/"references",game)
    pins = {}
    for item in read(below(template, "sources.json")):
        plan = NewBrief(**item["brief"])
        key = plan.id
        if key in pins or item["recipe"]["id"] != key:
            raise ValueError("Choose one recipe for each distinct reference")
        if key not in [row["id"] for row in store.inventory()]:
            store.create(plan)
        d = store.detail(key)
        for picture in item["views"]:
            slot = picture["slot"]
            if any(row["slot"] == slot for row in d["views"]):
                continue
            image = view(game,template,picture)
            d = store.upload(key,d["revision"],slot,image.read_bytes(),picture["origin"])
        store.lock(key,d["revision"])
        pins[key] = store.export(key,d["revision"])["manifest_sha256"]
        spec = dict(schema=1,source="../refs/"+key,sha256=pins[key],**item["recipe"])
        dst = below(game,"world","concepts",key+".json")
        if dst.exists() and read(dst) != spec:
            raise ValueError(f"Keeping a changed recipe for {key}")
        atomic_write_json(dst,spec)
    inputs = dict(references=pins, schema=1)
    atomic_write_json(setup,inputs)
    return game,inputs


def run(args):
    start = time.monotonic()
    elapsed = {}
    last = start

    def mark(name):
        nonlocal last
        now = time.monotonic()
        elapsed[name] = round(now-last, 3)
        last = now

    game, inputs = initialize(args.game, args.template)
    if not (game/"Cargo.toml").exists():
        command(game, ["node",GROVE/"cli.mjs","bootstrap"])

    def world(action, **fields):
        return command(game,["node",GROVE/"world.mjs",action,"--json","-"],dict(game=".",**fields))

    mark("reference_and_starter")
    recipe = below(game, "world", "production.json")
    original = recipe.read_bytes()
    batch = world("concept",ids=list(inputs["references"]),stage="review" if args.review else "build",
                  size=args.size,samples=args.samples)
    mark("concepts")
    if not batch["passed"]:
        raise ValueError(json.dumps([r for r in batch["studies"] if r.get("error")]))
    settings = json.loads(original)
    references = settings.setdefault("references",{})
    concepts = settings.setdefault("concepts",{})
    for k,v in inputs["references"].items():
        if references.setdefault(k,v) != v:
            raise ValueError(f"Revised reference {k}. Use the concept operation for a new study.")
    for key,pin in batch["concepts"].items():
        if key in concepts and concepts[key] != pin and not args.refresh_pins:
            raise ValueError("Inspect new candidate pins in build/grove/studies before --refresh-pins")
        concepts[key] = pin
    if recipe.read_bytes() != original:
        raise ValueError("The production plan changed during the batch. Keeping your edits.")
    if settings != json.loads(original):
        atomic_write_json(recipe, settings)
    inventory = world("brief")
    if inventory["queue"]:
        raise ValueError(json.dumps(inventory["queue"]))
    delivery = world("deliver")
    mark("compile_world")
    result = dict(game=str(game),calls=0,studies=batch["studies"],timing=elapsed,delivery={
        k:delivery[k] for k in ("worlds","bytes","cached","privateKits")})
    if args.cook or args.visit:
        command(game,["thrum","check","--cook"],report=False)
        mark("cook_and_compile_game")
    if args.visit:
        key = segment(args.visit)
        result["visit"] = world("visit",name=key,target=args.target)
        mark("visit")
    result["seconds"] = round(time.monotonic()-start,3)
    print(json.dumps(result,indent=2))
    if args.visit and not result["visit"]["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    os.environ["THRUM_OFFLINE"] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=Path)
    parser.add_argument("--template", type=Path, default=SCENE)
    parser.add_argument("--review", action="store_true", help="Reload and render each candidate")
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--refresh-pins", action="store_true", help="Adopt rebuilt versions of the same locked sources")
    parser.add_argument("--cook", action="store_true")
    parser.add_argument("--visit", help="A named offscreen route in world/visits.json")
    parser.add_argument("--target", choices=["offscreen","chrome-webgpu"], default="offscreen")
    run(parser.parse_args())
