"""The queue: what is to be made, what has been made, and what was seen in it.

    queue_                                       how many pictures are waiting, for what, and which failed
    queue_ pick <picture> <stands for>           choose a picture: whatever waits for that name may be drawn now
    queue_ keep <picture> [<picture> ...]        the same for pictures that stand for themselves: juna_laugh and juna_anger_s2 become juna_laugh and juna_anger
    queue_ judge <picture> <verdict> <why>       what somebody saw who looked at it: good, usable or rejected
    queue_ again <picture> <what was wrong>      draw it once more, with new words or a new seed; twice at most

jobs.json    every picture wanted: words, sources, seed, what it waits for, state (new, held, sent, made, failed)
picks.json   which finished picture stands for a name that other pictures are built on, e.g. <person>_neutral
index.json   what the studies read: one entry for each finished picture, best first look and measurements included
"""

from __future__ import annotations

import fcntl
import json
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from . import PICTURES

HERE = PICTURES  # the name that tools beside the pictures use
KEEP = PICTURES / "state"
JOBS, PICKS, INDEX = PICTURES / "jobs.json", PICTURES / "picks.json", PICTURES / "index.json"


@contextmanager
def opened(path: Path, empty):
    KEEP.mkdir(parents=True, exist_ok=True)
    with (KEEP / (path.stem + ".lock")).open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(path.read_text()) if path.is_file() else empty
        yield data
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
        tmp.replace(path)


def read(path: Path, empty):
    return json.loads(path.read_text()) if path.is_file() else empty


def add(jobs: list[dict]) -> int:
    """Add jobs whose name is not there yet, and bring those still waiting up to date."""
    for p in {j["person"] for j in jobs}:
        f = PICTURES / p / "words.json"
        if f.exists() and not json.loads(f.read_text()).get("read_over"):
            raise SystemExit(f"nothing is asked for yet: read {f} over first, then set read_over to true in it")
    n = 0
    with opened(JOBS, {}) as all_:
        for j in jobs:
            old = all_.get(j["name"])
            if old and old["state"] in ("new", "held"):
                old.update(j, state="new")
                old["seed"] = j["seed"] + 100 * len(old.get("earlier", []))  # a retry gets its own seed
            if not old:
                all_[j["name"]] = {"state": "new", "added": time.time(), "priority": 0, "order": 50, **j}
                n += 1
    return n


def needs(job: dict) -> list[str]:
    return [r["pick"] for r in job["sources"] if "pick" in r]


def claim(machine: str, kinds: tuple[str, ...] = ("still",)) -> dict | None:
    """The next job whose sources are all chosen, of the first of these kinds that has one."""
    picks = read(PICKS, {})
    with opened(JOBS, {}) as all_:
        for kind in kinds:
            ready = [j for j in all_.values() if j["state"] == "new" and (j.get("kind") or "still") == kind and all(n in picks for n in needs(j)) and j.get("only", machine) == machine]
            if ready:
                break
        else:
            return None
        j = min(ready, key=lambda j: (j.get("priority", 0), j.get("order", 50), j["added"]))
        j.update(state="sent", machine=machine, sent=time.time())
        return dict(j)


def under_way(machine: str) -> list[dict]:
    """What this machine had been sent when the dispatcher last stopped."""
    return [dict(j) for j in read(JOBS, {}).values() if j["state"] == "sent" and j.get("machine") == machine]


def finish(name: str, **what) -> None:
    with opened(JOBS, {}) as all_:
        all_[name].update(what)


def record(entry: dict) -> None:
    with opened(INDEX, {"about": "", "pictures": []}) as ix:
        ix["about"] = ("Pictures of generated people made with MiniMax H3 Image for the character studies. Private research only: the model's licence does not allow release. "
                       "`checked` says what was seen by eye; until it is filled in, treat the picture as unseen. `verdict` is good, usable (with the fault named) or rejected. "
                       "Colours are L*, a*, b* of cheeks and forehead; `moved` is how far the head outline shifted from the picture it was edited from, in pixels of the full-size file. "
                       "Clips: `measured` comes from the face points in every frame, `heard` from laying the sentence over the sound; nobody has listened to them. `against_first_draw` says how far the second draw of a mood (_s2) differs from the first. "
                       "`trimmed`, `mirrored` and `warped` say what was changed after the model. Everything that was asked for and not made is in `not_made` with the reason.")
        ix["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        ix["pictures"] = [p for p in ix["pictures"] if p["name"] != entry["name"]] + [entry]
        ix["pictures"].sort(key=lambda p: (p["person"], p["study"], p["name"]))


def judge(name: str, verdict: str, seen: str) -> None:
    with opened(INDEX, {"pictures": []}) as ix:
        for p in ix["pictures"]:
            if p["name"] == name:
                before = read(JOBS, {}).get(name, {}).get("earlier")
                if before:
                    p["earlier_tries"] = before
                p.update(verdict=verdict, checked=seen, checked_at=time.strftime("%H:%M"))
                break
        else:
            raise SystemExit(f"no picture {name}")
        ix["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")


def pick(name: str, stands_for: str) -> None:
    entry = next((p for p in read(INDEX, {"pictures": []})["pictures"] if p["name"] == name), None)
    if not entry:
        raise SystemExit(f"no picture {name}")
    with opened(PICKS, {}) as p:
        p[stands_for] = entry["file"]


def summary() -> None:
    from collections import Counter

    jobs, picks = read(JOBS, {}), read(PICKS, {})
    print(dict(sorted(Counter((j.get("priority", 0), j["state"]) for j in jobs.values()).items())))
    print("waiting for:", dict(Counter(n for j in jobs.values() if j["state"] == "new" for n in needs(j) if n not in picks)))
    for j in jobs.values():
        if j["state"] in ("sent", "failed"):
            print(" ", j["state"], j["name"], j.get("machine"), j.get("error", "")[:140])


def main() -> None:
    cmd, *rest = sys.argv[1:] or ["summary"]
    if cmd == "judge":
        judge(rest[0], rest[1], " ".join(rest[2:]))
    elif cmd == "pick":
        pick(rest[0], rest[1])
    elif cmd == "keep":
        for name in rest:
            pick(name, re.sub(r"_s\d+$", "", name))
    elif cmd == "again":
        with opened(JOBS, {}) as all_:
            j = all_[rest[0]]
            j.setdefault("earlier", []).append(" ".join(rest[1:]))
            if len(j["earlier"]) > 2:
                raise SystemExit("two retries used: record why it failed instead")
            j["state"] = "held"  # until the tool that asked for it has run again, so that no machine takes it with the old wording
        print(rest[0], "held; now run the tool that asked for it once more")
    else:
        summary()


if __name__ == "__main__":
    main()
