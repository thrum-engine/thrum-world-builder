"""Build the flesh of published characters. This one command is all of it, also after a character was sculpted again.

    python -m thrum_pipeline.sculpt.joint.softbody ciara henrik          about 10 minutes for a slim body and 20 for a heavy one, one thread
    python -m thrum_pipeline.sculpt.joint.softbody ciara --seconds 45    stop after about that long; say it again to go on

Where only head, nails or toes have changed since, or how the flesh swings, the joints need no new solving, and it takes seconds.

It reads web/public/actors/<name>/character.glb and writes web/public/lab/softbody/<name>/flesh.{json,bin}. Solved poses are kept in
workspace/studies/softbody/<name>/<key>/, where the key stands for the sculpt and the code, so nothing is solved twice and nothing old is used.
The page refuses files that belong to another sculpt or another version of the code, and says so.
"""

from __future__ import annotations

import argparse
import json

from . import shapes, write
from .anatomy import layers
from .core import CRAFT
from .subject import Subject

ACTORS = CRAFT / "web/public/actors"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("who", nargs="+")
    p.add_argument("--seconds", type=float, default=float("inf"))
    a = p.parse_args()
    write.shared()
    for who in a.who:
        ch, lay = layers(Subject.load(ACTORS / who / "character.glb"))
        if write.solved(who, ch):
            print(write.again(who, ch, lay))
            continue
        store = CRAFT / "workspace/studies/softbody" / who / shapes.key(ch.sub.sha256)
        done = shapes.solve(ch, lay, store, a.seconds)
        if not done:
            print(who, "is not done; run this again")
            continue
        out = write.character(who, ch, lay, shapes.pack(ch, lay, store))
        print(out, json.dumps({k: round(float(v), 3) for k, v in lay.size.items()}))


if __name__ == "__main__":
    main()
