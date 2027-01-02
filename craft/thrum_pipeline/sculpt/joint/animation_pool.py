"""Run one recorded animation library across an extensible set of local sculpts.

The default mode lists work. Both --build and --check use person.py's queue
and verify the active products before comparing the resulting receipts.
A failed member never contributes a receipt from an earlier successful run.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from ...contract import ROOT
from .mocap import receipt


DEFAULT_POOL = Path(__file__).with_name("animation_pool.json")


@dataclass(frozen=True)
class Member:
    subject: str
    tag: str
    sheets: str
    speech: bool = False
    label: str | None = None
    aliases: tuple[str, ...] = ()
    featured: bool = False
    showcase: bool = True

    @property
    def display(self):
        return self.subject if self.label is None else self.label

    @property
    def actor(self):
        return f"{self.subject}-{self.tag}"

    @property
    def work(self):
        return Path("workspace/joint")/self.subject


def members(spec: dict) -> list[Member]:
    name = re.compile(r"[a-z0-9_]+(?:-[a-z0-9_]+)*")
    moves = spec["movements"]
    if (not name.fullmatch(spec["performer"]) or not isinstance(moves, list) or not moves
            or not all(isinstance(s, str) and s for s in moves) or len(set(moves)) != len(moves)):
        raise ValueError("Choose a motion library and a distinct set of named recordings")
    lines = spec.get("shared_lines", [])
    if (not isinstance(lines, list) or not all(isinstance(s, str) and s.strip() for s in lines)
            or len(set(lines)) != len(lines)):
        raise ValueError("Choose distinct line ids for dialogue comparison")
    group = []
    identifiers = set()
    for row in spec["members"]:
        aliases = row.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(a, str) and name.fullmatch(a) for a in aliases):
            raise ValueError("Expected a list of former actor ids")
        item = Member(**{**row, "aliases": tuple(aliases)})
        if type(item.showcase) is not bool:
            raise ValueError(f"Expected a boolean showcase selection for {item.actor}")
        if type(item.featured) is not bool or item.featured and any(m.featured for m in group):
            raise ValueError("Only one actor can be featured")
        for key in (item.actor, *item.aliases):
            if key in identifiers:
                raise ValueError(f"Repeated actor id or alias {key}")
            identifiers.add(key)
        group.append(item)
    if len(group) < 2:
        raise ValueError("A transfer test needs at least two subjects")
    subjects, folders, labels = set(), set(), set()
    for member in group:
        path = Path(member.sheets)
        if (not name.fullmatch(member.subject) or not re.fullmatch(r"v\d+", member.tag)
                or type(member.speech) is not bool or not path.is_relative_to("workspace")
                or ".." in path.parts or not (ROOT/path).resolve().is_relative_to(ROOT.resolve()/"workspace")):
            raise ValueError(f"Invalid actor or sheet folder for {member.actor}")
        if member.subject in subjects or (ROOT/path).resolve() in folders:
            raise ValueError("Each subject needs a separate sculpt and its own sheets")
        label = member.display
        if (not isinstance(label, str) or not label.strip() or label != label.strip()
                or not label.isprintable() or label.casefold() in labels):
            raise ValueError(f"Choose a distinct name for {member.actor}")
        labels.add(label.casefold())
        subjects.add(member.subject)
        folders.add((ROOT/path).resolve())
    return group


def command(member: Member, library: str, mode: str) -> list[str]:
    flags = {"list": ["--list"], "check": ["--only", "check: animation files"], "build": []}
    return [sys.executable, "-u", "-m", "thrum_pipeline.sculpt.joint.person", str(member.work),
            "--tag", member.tag, "--id", member.actor, "--animate", "--performer", library,
            "--sheets", member.sheets, "--here", "1", *flags[mode]]


def compare(spec: dict, rows: list[dict]) -> list[str]:
    """The same cameras and actions must drive independent bodies and faces."""
    group = members(spec)
    if len(rows) != len(group):
        raise ValueError("Missing or extra animation receipt")
    first = rows[0]
    scripts, films = {}, {}
    required = set(spec["movements"])
    seen = {key: {} for key in ("body", "skeleton", "face", "mouth")}
    for member, row in zip(group, rows, strict=True):
        actor = member.actor
        if row.get("actor") != actor or row.get("performer") != spec["performer"]:
            raise ValueError(f"{actor} received another actor or motion library")
        if (row["transfers"].keys() != required or row.get("motion_movies", {}).keys() != required
                or row["tracks"].keys() != first["tracks"].keys() or row["clips"] != len(row["tracks"])):
            raise ValueError(f"{actor} needs the same measured motions, reference films and playback clips")
        if not row.get("expressions") or row["expressions"] != first["expressions"]:
            raise ValueError(f"{actor} has different expression coverage")
        if member.speech and not (row.get("captures", 0) > 0 and row.get("readings", 0) > 0):
            raise ValueError(f"{actor} lost its recorded dialogue")
        if member.speech:
            for name in spec.get("shared_lines", []):
                line = (row.get("dialogue") or {}).get(name) or {}
                words, movies = line.get("words"), line.get("movies")
                if (not isinstance(words, list) or not words or scripts.setdefault(name, words) != words
                        or not isinstance(movies, list) or not movies):
                    raise ValueError(f"{actor} needs an independent recording of the same words for {name}")
                for movie in movies:
                    if not isinstance(movie, str) or not re.fullmatch(r"[a-f0-9]{64}", movie):
                        raise ValueError(f"{actor} has no verified source film for {name}")
                    owner = films.setdefault(movie, actor)
                    if owner != actor:
                        raise ValueError(f"{actor} has the film from {owner} for {name}")
        for key, owners in seen.items():
            value = row.get(key)
            if not value:
                raise ValueError(f"Missing {key} for {actor}")
            if value in owners:
                raise ValueError(f"{actor} and {owners[value]} have the same {key}")
            owners[value] = actor
        if row is not first:
            receipt.transfer(first, row)
    return sorted(required)


def catalogue(group: list[Member], rows: list[dict]) -> None:
    """The local viewer sees only the last complete, verified group."""
    items = [dict(id=m.actor, label=m.display, body=row["body"],
                  speech=bool(row.get("captures") and row.get("readings")))
             for m, row in zip(group, rows, strict=True)]
    directory = ROOT/"web/.local-reference"
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        index = Path(tmp)/"pool.json"
        index.write_text(json.dumps({"members": items}, ensure_ascii=False, indent=2)+"\n")
        index.replace(directory/index.name)


def require_current(member: Member, performer: str) -> None:
    """A fresh receipt cannot certify a solver run on yesterday's inputs."""
    from . import person

    info = person.words(member.work, member.tag, member.actor, member.subject, "", performer)
    book = person.Book(ROOT/member.work/member.tag/"person/animation")
    for step in person.animation_steps(info, ROOT/member.sheets):
        if not step.check and (why := person.stale(step, info, book)):
            raise ValueError(f"{member.actor} needs --build ({step.name}, {why})")


def run(spec: dict, mode: str, studio: Path | None = None) -> None:
    group = members(spec)
    if studio is not None and studio.resolve() == ROOT.resolve():
        from . import animation_workspace
        return animation_workspace.run(ROOT, group, spec, mode)
    failed, rows, reports = [], [], []
    for member in group:
        print(f"\n{member.actor} · {mode}", flush=True)
        cmd = command(member, spec["performer"], mode)
        try:
            if mode == "check" and studio is not None:
                require_current(member, spec["performer"])
            status = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "THRUM_OFFLINE":"1"}).returncode
            if status:
                raise ValueError(f"person.py exited with {status}")
            if mode != "list":
                path = ROOT/member.work/member.tag/"person/animation/receipt.json"
                report = receipt.read(path)
                reports.append(report)
                row = report["verified"]
                print(f"{row['actor']} · {row['joints']} joints · {row['clips']} clips · "
                      f"{len(row['expressions'])} expressions · {row.get('captures', 0)} recorded films")
                rows.append(row)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            print(f"{member.actor} · {exc}", file=sys.stderr)
            failed.append(member.actor)
    if failed:
        raise ValueError("Animation failed for " + ", ".join(failed))
    if mode != "list":
        moves = compare(spec, rows)
        if studio is not None:
            from .mocap.showcase import publish
            index = publish(ROOT, studio, group, reports)
            print(f"Showcase release {index['release']} in {studio}")
        catalogue(group, rows)
        print(f"Verified {len(rows)} distinct actors with {len(moves)} common recordings")
        print("  ".join(moves))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List needed work for each actor (default)")
    mode.add_argument("--build", action="store_true", help="Build and check each actor in the working copy")
    mode.add_argument("--check", action="store_true", help="Recheck existing exports and refresh local comparison films and receipts")
    parser.add_argument("--showcase", type=Path, metavar="STUDIO_CRAFT",
                        help="Publish the verified pool into STUDIO_CRAFT. Use . for an isolated build beside this studio")
    args = parser.parse_args()
    try:
        run(json.loads(args.pool.read_text()), "build" if args.build else "check" if args.check else "list", args.showcase)
        if (args.build or args.check) and args.showcase and args.showcase.resolve() == ROOT.resolve() \
                and args.pool.resolve() == DEFAULT_POOL.resolve():
            from .cast_index import refresh
            refresh(ROOT/"web/public/actors")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise SystemExit(str(exc))


if __name__ == "__main__":
    main()
