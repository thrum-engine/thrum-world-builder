"""How the hair lies once it hangs, worked out once in the page's own hair (`compose` in web/lab/hair/long.js) and kept with it.

Usage: python -m thrum_pipeline.sculpt.joint.hair_rest <file from the page> <folder with hair.bin and hair.json>
The file: how many locks, points along each and how many of the page's points lie between two of them, then where each lock was cut (share of its length), then for every
point how far it lies from where its guides alone would put it, millimetres along, beside and above the lock there. All as 32-bit floats. After that may come the fine hairs of
the hairline, turned the way the long ones lie: how many (-1: as they are), then twelve numbers for each (its lock, its root, `lean` and `curl` as in hair_scalp.wisps); and for every
clump the lock it hangs in: its number, how far to the side of the lock's middle in half widths, half its width in metres; and for every clump the two others that some of its
hairs change over to."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

from .hair import Pack


def keep(file: Path, folder: Path) -> dict:
    a = np.fromfile(file, "<f4")
    n, points, every = (int(v) for v in a[:3])
    cut, moved, rest = a[3 : 3 + n], a[3 + n : 3 + n + 3 * n * points].reshape(n * points, 3), a[3 + n + 3 * n * points :]
    many = max(0, int(rest[0])) if len(rest) else 0
    fine, lock = rest[1 : 1 + 12 * many].reshape(-1, 12) if len(rest) and rest[0] >= 0 else None, rest[1 + 12 * many : 1 + 12 * many + 3 * n].reshape(-1, 3)
    other = rest[1 + 12 * many + 3 * n :].reshape(-1, 2)
    head = json.loads((folder / "hair.json").read_text())
    pack = Pack()
    data = gzip.decompress((folder / "hair.bin").read_bytes())
    names = ("rest.cut", "rest.moved", "rest.lock") + (("clump.other",) if len(other) else ()) + (("wisp.clump", "wisp.offset", "wisp.lean", "wisp.curl") if fine is not None else ())
    kept = {k: v for k, v in head["arrays"].items() if k not in names}
    size = max(v["at"] + int(np.prod(v["shape"])) * v["planes"] for v in kept.values())
    pack.parts, pack.index, pack.size = [data[:size]], kept, size
    pack.add("rest.cut", cut[:, None], "f2", 1 / 512)
    pack.add("rest.moved", moved, "f2", 0.05)
    if len(lock):
        pack.add("rest.lock", lock * [1, 1, 1000], "f2", 1 / 64)
    if len(other):
        pack.add("clump.other", other.astype(np.uint16), "u2")
    if fine is not None:
        fine = fine[np.argsort(fine[:, 0], kind="stable")]
        pack.add("wisp.clump", fine[:, 0].astype(np.uint16), "u2")
        pack.add("wisp.offset", fine[:, 1:4], "f2", 0.05)
        pack.add("wisp.lean", fine[:, 4:8], "f2", 0.001)
        pack.add("wisp.curl", fine[:, 8:12], "f2", 0.01)
    about = {k: v for k, v in head.items() if k not in ("arrays", "version", "bytes")} | {"rest": {"points": points, "every": every} | ({"fine": len(fine)} if fine is not None else {"fine": head.get("rest", {}).get("fine", 0)})}
    size = pack.write(folder, about)
    return {"locks": n, "points": points, "moved_mm": np.percentile(np.linalg.norm(moved, axis=1), [50, 95, 100]).round(1).tolist(), "bytes": size}


if __name__ == "__main__":
    print(keep(Path(sys.argv[1]), Path(sys.argv[2])))
