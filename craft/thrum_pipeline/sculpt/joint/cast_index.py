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
        tagged = re.compile(re.escape(member.subject) + r"-v\d+")
        aliases.update(k for k in (*keys, *row.get("aliases", []))
                       if k != member.actor and tagged.fullmatch(k))
        if aliases:
            row["aliases"] = sorted(aliases)
        else:
            row.pop("aliases", None)
        for key in aliases:
            by_id.pop(key, None)
    if sum(bool(r.get("featured")) for r in by_id.values()) > 1:
        raise ValueError("Ambiguous featured actor in the viewer index")
    return sorted(by_id.values(), key=lambda row: (not row.get("featured"), row["id"]))


def refresh(home: Path, actor: dict | None = None) -> list[dict]:
    index = home / "index.json"
    rows = json.loads(index.read_text()) if index.exists() else []
    if actor is not None:
        previous = next((r for r in rows if r["id"] == actor["id"]), {})
        rows.append({**previous, **actor})
    rows = current(rows, members(json.loads(DEFAULT_POOL.read_text())))
    write(index, rows)
    return rows


if __name__ == "__main__":
    for item in refresh(ROOT / "web/public/actors"):
        print(item["id"], item["name"])
