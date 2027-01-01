"""CLI for concept-led asset builds."""

import json
from pathlib import Path
import os


def arguments(parser):
    commands = parser.add_subparsers(dest="action", required=True)
    street = commands.add_parser("street", help="Compile a row of reusable shops and sealed fronts")
    street.add_argument("brief", type=Path)
    street.add_argument("directory", type=Path)
    street.add_argument("--sealed", action="store_true", help="Substitute compact shells for all interiors")
    street.add_argument("--preview", action="store_true")
    street.add_argument("--plan", action="store_true")
    recipes = commands.add_parser("recipes", help="List concept families or fetch one strict recipe schema")
    recipes.add_argument("family", nargs="?")
    make = commands.add_parser("make", help="Measure an image or reference lock and build a private SDK kit offline")
    make.add_argument("brief", type=Path, help="Local concept recipe")
    make.add_argument("directory", type=Path, help="Private working directory, reusable across revisions")
    make.add_argument("--stage", choices=("plan", "fit", "build", "review", "verify"), default="review")
    make.add_argument("--size", type=int, default=384)
    make.add_argument("--samples", type=int, default=10)
    make.add_argument("--mount", type=Path, help="Stage checked runtime members in this Grove game")
    release = commands.add_parser("release", help="Inspect a studio candidate or package an approved MIT release")
    release.add_argument("brief", type=Path)
    release.add_argument("directory", type=Path, help="Reuse the private job from asset make")
    release.add_argument("--size", type=int, default=512)
    release.add_argument("--samples", type=int, default=16)
    release.add_argument("--approval", type=Path, help="Reviewed source and exact release file digests")
    release.add_argument("--dest", type=Path, help="New folder for a portable kit.json, outside the asset library")
    for name, description in (
        (
            "plan",
            "List reference inputs and missing captures without spending or writing",
        ),
        ("capture", "Import local pictures or explicitly request missing references"),
        ("fit", "Measure the design and report unsupported features"),
        ("build", "Produce a master and runtime package from cached inputs"),
        ("verify", "Check a built package and re-import its runtime meshes"),
        ("game", "Create a fresh Thrum game using a checked package"),
        ("waterside", "Build an offline enterable lot, detached door and street variants"),
        ("wharf", "Build an offline wharf family with placement and attachment points"),
        ("frontage", "Build a single-draw town landmark or compact merchant row"),
        ("rigging", "Build static sailing craft, net racks, shop signs and socketed light spans"),
        ("shelter", "Build storm shelter lights, instruments, rescue gear and counter fittings"),
        ("room", "Check mounted props, doors and access on a furnished SDK interior"),
    ):
        p = commands.add_parser(name, help=description)
        p.add_argument("brief", type=Path)
        p.add_argument("directory", type=Path)
        if name in ("waterside", "wharf", "frontage", "rigging", "shelter"):
            p.add_argument("--size", type=int, default=512, help="Square preview panel width in pixels")
            p.add_argument("--samples", type=int, default=16, help="Cycles samples per panel")
            p.add_argument("--draft", action="store_true", help="Skip the review sheet and release receipt")
        if name == "room":
            p.add_argument("--production", type=Path, required=True, help="SDK production plan with anchor-relative props")
            p.add_argument("--assets", type=Path, required=True, help="Published library containing building and furnishings")
            p.add_argument("--size", type=int, default=704)
            p.add_argument("--samples", type=int, default=12)
            p.add_argument("--measure-only", action="store_true")
            p.add_argument("--fit-mounts", type=float, nargs="?", const=.18, metavar="METRES",
                           help="Try a corrected copy with fixtures snapped along their support normals")
        if name in ("plan", "capture"):
            p.add_argument(
                "--only", nargs="+", help="Include these views and their prerequisites"
            )
        if name == "capture":
            p.add_argument(
                "--local",
                type=Path,
                help="Directory of approved concept.png, front.png, etc.",
            )
            p.add_argument(
                "--online",
                action="store_true",
                help="Allow paid Nano Banana generation and upload of the parent images for missing views",
            )
            p.add_argument(
                "--limit",
                type=int,
                default=0,
                help="Maximum number of newly requested image outputs",
            )
        if name in ("fit", "build"):
            p.add_argument(
                "--corrections",
                type=Path,
                help="Saved design revisions bound to the front image",
            )
        if name == "build":
            p.add_argument(
                "--materials",
                type=Path,
                help="Prepared library of measured interior materials",
            )
            p.add_argument(
                "--bindings-depth",
                type=Path,
                help="Optional checked relative.npy for the upright shelf reference",
            )
            p.add_argument(
                "--viewer", action="store_true", help="Also prepare an offline preview"
            )
        if name == "game":
            p.add_argument(
                "--sdk",
                type=Path,
                required=True,
                help="Local Thrum command-line executable",
            )
            p.add_argument(
                "--output", type=Path, required=True, help="New game directory"
            )
        if name in ("build", "verify"):
            p.add_argument(
                "--cooker", type=Path, help="Also run this local thrum-cook executable"
            )


def execute(o):
    if o.action != "capture" or not o.online:
        os.environ["THRUM_OFFLINE"] = "1"
    if o.action == "street":
        from ..buildings.city.street import run
        print(json.dumps(run(o.brief, o.directory, o.plan, o.preview, o.sealed), indent=2))
        return
    if o.action in {"recipes", "make", "release"}:
        from .concepts.cli import command
        return command(o)
    from .brief import load
    from .capture import collect, inventory
    if o.action == "room":
        from ..buildings.city.room import inspect
        report = inspect(o.brief, o.directory, o.production, o.assets, o.size, o.samples, o.measure_only, o.fit_mounts)
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(2)
        return
    if o.action in ("waterside", "wharf", "frontage", "rigging", "shelter"):
        if o.action == "waterside":
            from ..buildings.city.waterside.compile import build
        elif o.action == "frontage":
            from ..buildings.city.frontage.compile import build
        elif o.action == "rigging":
            from ..buildings.city.rigging.compile import build
        elif o.action == "shelter":
            from ..buildings.city.shelter import build
        else:
            from ..buildings.city.wharf import build
        report = build(o.brief, o.directory, size=o.size, samples=o.samples, draft=o.draft)
        print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))
        return
    brief = load(o.brief)
    if o.action == "plan":
        report = inventory(brief, o.directory, o.only)
    elif o.action == "capture":
        report = collect(
            brief,
            o.directory,
            only=o.only,
            local=o.local,
            online=o.online,
            limit=o.limit,
        )
    else:
        from .workflow import run

        report = run(brief, o)
    print(json.dumps(report, indent=2))
