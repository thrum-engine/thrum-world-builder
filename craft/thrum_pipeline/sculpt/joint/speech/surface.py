"""Which triangles of the animated body are the upper and which the lower lip, for measuring whether they really touch.

The vertex order is the same for every character, so one small file serves all. The page never needs it; only the check does.
"""

from __future__ import annotations

import json

import numpy as np

from ..detail import Fine
from ..expressions import body_vertices
from ..model import Skin


RINGS = 7  # how many rows of quads inside the mouth still count as the inner side of a lip: about 8 mm


def lips(out, log=print) -> None:
    skin = Skin()
    up, quads1, src = body_vertices(skin, Fine(skin))
    first = np.full(up.shape[0], -1, np.int64)
    first[src[::-1]] = np.arange(len(src))[::-1]
    share = lambda g: np.asarray(up @ (g > 0.5).astype(float)).ravel() > 0.5
    inside = np.asarray(up @ skin.cavity.astype(float)).ravel() > 0
    own = {n: share(skin.groups[n]) for n in ("upper_lip", "lower_lip")}
    x, about = np.asarray(up @ skin.adapter.template_vertices[skin.index]), {}
    quads = {n: own[n][quads1].all(1) for n in own}
    seen = {n: v.copy() for n, v in own.items()}
    # Grow both inwards, row by row and side by side, so that each keeps to its own side of the corner of the mouth.
    for _ in range(RINGS):
        for n, other in (("upper_lip", "lower_lip"), ("lower_lip", "upper_lip")):
            more = seen[n][quads1].any(1) & (inside | own[n])[quads1].all(1) & ~quads[n] & ~quads[other]
            quads[n] |= more
        for n in own:
            seen[n][quads1[quads[n]]] = True
    for n, k in quads.items():
        q = quads1[k]
        about[n] = first[np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])].tolist()
        log(f"[speech] {n}: {len(q)} quads, {int(own[n][q].all(1).sum())} of them outside, from {x[q][..., 1].min() * 1e3:.0f} to {x[q][..., 1].max() * 1e3:.0f} mm")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(about, separators=(",", ":")))
