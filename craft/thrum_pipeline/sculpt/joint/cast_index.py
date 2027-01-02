"""Publish one current build of a registered actor to all local viewers.

The list contains only installed actors. Former ids are bookmarks, never
separate menu entries. Historical export folders are left alone.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

from ...contract import ROOT
from .animation_pool import DEFAULT_POOL, Member, members
from .mocap.receipt import write


def current(rows: list[dict], group: list[Member]) -> list[dict]:
    by_id = {row["id"]: dict(row) for row in rows}
    keys = set(by_id)
    reserved = {k for m in group for k in (m.actor, *m.aliases)}
    for member in group:
        if member.actor not in by_id:
            continue
        row = by_id[member.actor]
        if member.label:
            row["name"] = member.label
        if member.featured:
            row["featured"] = True
        else:
            row.pop("featured", None)
        if not member.aliases:
            continue
        aliases = set(member.aliases)
        # Keep older links working even after the next re-index. Only a
        # registered lineage can retire its own tagged builds.
        lineages = {member.subject, *(a for a in member.aliases if not re.search(r"-v\d+$", a))}
        aliases.update(k for k in (*keys, *row.get("aliases", [])) if k not in reserved
                       and re.search(r"-v\d+$", k) and k.rsplit("-v", 1)[0] in lineages)
        if aliases:
            row["aliases"] = sorted(aliases)
        else:
            row.pop("aliases", None)
        for key in aliases:
            by_id.pop(key, None)
    if sum(bool(r.get("featured")) for r in by_id.values()) > 1:
        raise ValueError("Ambiguous featured actor in the viewer index")
    return sorted(by_id.values(), key=lambda row: (not row.get("featured"), row["id"]))


def active(home: Path) -> dict | None:
    """Drop a superseded binding on re-export. Existing tabs retain their files."""
    path = home.parent.parent / ".local-reference/showcase/index.json"
    if not path.is_file():
        return None
    release = json.loads(path.read_text())
    kept = []
    for row in release["members"]:
        if not re.fullmatch(r"[a-z0-9_-]+", row["id"]):
            raise ValueError("Invalid local actor id")
        about = home / row["id"] / "actor.json"
        if about.is_file() and json.loads(about.read_text()).get("sha256") == row["studio"]:
            kept.append(row)
    if len(kept) != len(release["members"]):
        release["members"] = kept
        write(path, release)
    return release


def refresh(home: Path, actor: dict | None = None) -> list[dict]:
    index = home / "index.json"
    rows = json.loads(index.read_text()) if index.exists() else []
    if actor is not None:
        previous = next((r for r in rows if r["id"] == actor["id"]), {})
        rows.append({**previous, **actor})
    group = members(json.loads(DEFAULT_POOL.read_text()))
    rows = current(rows, group)
    if home.name == "actors" and home.parent.name == "public":
        from .actor_inspection import update

        release = active(home)
        for member in group:
            if (member.featured or member.aliases) and (actor is None or actor["id"] == member.actor):
                update(home, member, release)
    write(index, rows)
    return rows


if __name__ == "__main__":
    for item in refresh(ROOT / "web/public/actors"):
        print(item["id"], item["name"])
