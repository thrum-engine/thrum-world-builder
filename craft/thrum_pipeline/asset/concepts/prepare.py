"""Translate a selected, locked construction reference into an editable game recipe."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ...receipts import sha256_file
from ...reference_studio.store import below, segment
from .workflow import make


def from_lock(root: Path, identifier: str, family: str, reference: str | None = None,
              *, pin: str | None = None, overrides: dict | None = None) -> dict:
    key = segment(identifier)
    pack = segment(reference or key)
    source = below(root, "world", "refs", pack, "manifest.json")
    destination = below(root, "world", "concepts", key + ".json")
    if not source.is_file():
        raise ValueError(f"Export the locked {pack} pack to this game in Reference Studio first")
    digest = sha256_file(source)
    if pin and pin != digest:
        raise ValueError("Reference changed since selection. Review its current lock.")
    changes = overrides or {}
    if set(changes) - {"intent", "slot", "use", "span_m", "size_m", "options", "budget"}:
        raise ValueError("Only construction views, measurements, intent, options and budget can change")
    body = dict(schema=1, id=key, family=segment(family), source="../refs/" + pack, sha256=digest, **changes)
    recipe = (json.dumps(body, indent=2, allow_nan=False) + "\n").encode()
    destination.parent.mkdir(exist_ok=True, parents=True)
    job = below(root, "build", "grove", "studies", key)
    # A bad option, missing construction view, or renamed reference must
    # never leave a broken recipe behind. Link without replacing an edit.
    with NamedTemporaryFile(dir=destination.parent, prefix=".prepare-", suffix=".json") as tmp:
        tmp.write(recipe)
        tmp.flush()
        result = make(Path(tmp.name), job, stage="plan", root=root)
        chosen = result["reference"]["slot"]
        lock = json.loads(source.read_bytes())
        if lock.get("id") != pack or sha256_file(source) != digest:
            raise ValueError("Reference pack changed during preparation")
        role = next(v["role"] for v in lock["views"] if v["slot"] == chosen)
        if role == "mood" and not changes.get("slot"):
            raise ValueError("Choose a construction view or explicitly select this mood image by slot")
        try:
            os.link(tmp.name, destination)
            created = True
        except FileExistsError:
            if destination.is_symlink() or json.loads(destination.read_bytes()) != body:
                raise ValueError(f"Preserving existing recipe {key}. Edit it or choose a new ID.") from None
            created = False
    return {**result, "stage": "prepare", "created": created, "recipe": f"world/concepts/{key}.json",
            "next": {"id": key, "stage": "fit"}}
