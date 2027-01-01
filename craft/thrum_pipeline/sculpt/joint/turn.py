#!/usr/bin/env python3
"""Wait for a turn, then run a heavy command, so that this Mac is never asked for more than it has.

    python3 thrum_pipeline/sculpt/joint/turn.py [--gb 6] [--name skin] -- <command ...>

Use it for anything that needs more than about 2 GB of memory or more than half a minute of work: Blender, bakes, fits,
solvers, headless browsers, mocap. `--gb` is the most memory the command needs. Turns are given in the order they were
asked for. A command starts when the others running leave room for it, at most four at once. The studio goes before
everybody: somebody sits before it, and a rented card runs meanwhile. While a large command waits for room, smaller ones
behind it may start for its first two minutes. It prints how long it waited, and ends with the command's own exit code.
`--list` shows who runs and who waits.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess as sp
import sys
import time
from pathlib import Path

BOOK = Path(os.environ.get("THRUM_TURNS") or Path(__file__).resolve().parents[3] / "workspace/studies/tools/turns.json")  # a list of their own is for tests
MOST, ROOM_GB, SPARE_GB = 4, 22.0, 5.0  # commands at once, what they may use together, what must stay free
# The name of the commands that the owner's studio gives (playground/sheet_studio.py), what is enough to stay free beside them, and what all may have asked for together then: most
# commands take less than they ask for, and a rented card must not wait for memory that lies free.
STUDIO, STUDIO_SPARE_GB, STUDIO_ROOM_GB = "studio", 2.0, 26.0
PASS = 120  # seconds for which a command that finds no room lets smaller ones go before it; then the room is kept for it


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def free_gb() -> float:
    """Memory that is free or can be had at once."""
    said = sp.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", said)[1])
    pages = lambda name: int(re.search(rf"{name}:\s+(\d+)", said)[1])
    return page * (pages("Pages free") + pages("Pages inactive") + pages("Pages speculative") + pages("Pages purgeable")) / 2**30


def book(change):
    """Change the list of turns, one process at a time."""
    BOOK.parent.mkdir(parents=True, exist_ok=True)
    BOOK.touch()
    with BOOK.open("r+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        text = f.read()
        rows = [r for r in (json.loads(text) if text.strip() else []) if alive(r["pid"])]
        out = change(rows)
        f.seek(0)
        f.truncate()
        f.write(json.dumps(rows, indent=1))
    return out


def next_one(rows: list[dict], free: float, now: float) -> dict | None:
    """Who may start, of all that wait."""
    running = [r for r in rows if r["since"]]
    used, young = sum(r["gb"] for r in running), sum(r["gb"] for r in running if now - r["since"] < 20)  # has not taken its memory yet
    if len(running) >= MOST:
        return None
    for r in sorted((r for r in rows if not r["since"]), key=lambda r: (r.get("name") != STUDIO, not r.get("first"), r["asked"])):
        if used + r["gb"] <= (STUDIO_ROOM_GB if r.get("name") == STUDIO else ROOM_GB) and (not running or free - young >= r["gb"] + (STUDIO_SPARE_GB if r.get("name") == STUDIO else SPARE_GB)):
            return r
        if r.get("name") == STUDIO or now - r["asked"] > PASS:
            return None
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gb", type=float, default=6.0)
    ap.add_argument("--name", default="")
    ap.add_argument("--first", action="store_true", help="before all others that wait; only for what everybody waits for")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.list:
        for r in book(list):
            print(f"{'runs ' if r['since'] else 'waits'} {time.time() - (r['since'] or r['asked']):6.0f} s  {r['gb']:4.1f} GB  {r['name']:<12} {r['command'][:110]}")
        print(f"{free_gb():.1f} GB free")
        return 0
    command = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not command:
        ap.error("no command")
    me, asked, gb = os.getpid(), time.time(), min(a.gb, ROOM_GB)
    book(lambda rows: rows.append({"pid": me, "name": a.name, "gb": gb, "asked": asked, "first": a.first, "since": 0, "command": " ".join(command)}))

    def mine(rows) -> bool:
        r = next_one(rows, free_gb(), time.time())
        if r and r["pid"] == me:
            r["since"] = time.time()
            return True
        return False

    told = False
    while not book(mine):
        time.sleep(2)
        if not told and time.time() - asked > 5:
            print(f"[turn] waiting for room, {gb:.0f} GB", file=sys.stderr, flush=True)
            told = True
    waited = time.time() - asked
    if told:
        print(f"[turn] waited {waited:.0f} s", file=sys.stderr, flush=True)
    page = any(w in " ".join(command) for w in ("node ", "replay", "finished", "beside", "blender", "shoot", "views", "dressed", "portrait", "rest_pose"))
    if waited > 60 and not page and "python" in " ".join(command[:3]):
        print("[turn] this Mac is full. Without a browser this command would have run at once on the rented machine:\n"
              "[turn]   THRUM_POD=pod2 python3 thrum_pipeline/sculpt/joint/away.py --missing <big inputs> --with <changed inputs> --get <results> -- <command>", file=sys.stderr, flush=True)
    child = sp.Popen(["nice", "-n", "5", *command])
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, lambda n, _: child.send_signal(n))
    try:
        return child.wait()
    finally:
        book(lambda rows: rows.__setitem__(slice(None), [r for r in rows if r["pid"] != me]))


if __name__ == "__main__":
    sys.exit(main())
