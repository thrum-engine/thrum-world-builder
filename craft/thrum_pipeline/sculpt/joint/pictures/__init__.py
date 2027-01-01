"""Pictures and films of one person, drawn by MiniMax H3 on a rented card, and the maps of freckles and moles read from them.

    python -m thrum_pipeline.sculpt.joint.pictures                        the whole way from a few words to the finished pictures and films, step by step, with every command
    python -m thrum_pipeline.sculpt.joint.pictures.go <person> ...        does all of it that is free, and says when somebody has to choose or a card is needed
    python -m thrum_pipeline.sculpt.joint.pictures.<tool> ...             one step. Every tool explains itself in its first lines
    python -m thrum_pipeline.sculpt.joint.pictures.rehearse <folder>      the whole way for somebody who does not exist, with a stand-in for the rented card: free

What belongs to one person lies in that person's folder, <workspace>/studies/pictures/<person>/, and never in here: words.json (how they are described, and the words that
were found for them by trying), choices.json (what somebody chose who looked) and sharp/not_good.json (which limbs did not come out). Beside the people's folders lie the queue
(jobs.json), what was chosen from it (picks.json), what has been made (index.json), the rented cards (pods.json), how many of them are allowed (limits.json) and their cost (LEDGER.md).

The workspace is craft/workspace, or the folder named by THRUM_WORKSPACE.
"""

from __future__ import annotations

import ctypes
import importlib
import os
import runpy
import shutil
import sys
from pathlib import Path

CRAFT = Path(__file__).resolve().parents[4]
WORKSPACE = Path(os.environ.get("THRUM_WORKSPACE") or CRAFT / "workspace").resolve()
PICTURES, JOINT, PLAYGROUND = WORKSPACE / "studies/pictures", WORKSPACE / "joint", WORKSPACE / "playground"


def named(path: Path) -> str:
    """How jobs and indexes name a file of the workspace: "workspace/...", wherever the workspace is."""
    for p in (Path(os.path.abspath(path)), Path(path).resolve()):  # first without following links, because a folder in there may be one
        if p.is_relative_to(WORKSPACE):
            return f"workspace/{p.relative_to(WORKSPACE)}"
    return str(p)


def found(name: str | Path) -> Path:
    """The other way round."""
    name = Path(name)
    return WORKSPACE / name.relative_to("workspace") if name.parts[:1] == ("workspace",) else name


def copy(a: Path, b: Path) -> None:
    """`b` becomes a copy of `a`, in one go. Where the disk can do that (every Mac) the two share their room until one of them is changed: a chosen draft costs nothing under its final name."""
    new = b.with_name(f".{b.name}.new")
    new.unlink(missing_ok=True)
    clone = getattr(ctypes.CDLL(None), "clonefile", None)
    if not clone or clone(os.fsencode(a), os.fsencode(new), 0):
        shutil.copyfile(a, new)
    new.replace(b)


def stand_in(name: str, tool: str) -> None:
    """For a file that this package has taken over: whoever starts or imports it at its old place gets the tool from here. `name` is that file's __name__."""
    full = f"{__name__}.{tool}"
    if name == "__main__":
        runpy.run_module(full, run_name="__main__", alter_sys=True)
    else:
        sys.modules[name] = importlib.import_module(full)
