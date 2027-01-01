"""Does the person only listen while somebody else speaks, and what does the face do meanwhile?

    listens <film.mp4 or name> <track.json>

The track file of the speech study says who speaks when (`parts`). While the other one speaks the lips must not move as they do in speech: a film in which they form the
other's words is no good and gets the verdict "failed" at once. A smile may stand open, but it stands still. While the person speaks, m, b and p must find the lips shut, as in `follows`. Also: blinks, nods, brows, lids and smile, each against the first
pictures, every half second, so that somebody who fits expressions sees when a smile comes and how long it stays.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from . import follows as f
from . import found
from . import queue_ as q

STILL = .006  # how much the gap between the lips changes from picture to picture, in distances between the outer eye corners. Speaking: .015 to .03, listening or smiling: .002


def main() -> None:
    path = f.film_of(sys.argv[1])
    person, track = path.stem.split("_")[0], found(sys.argv[2])
    told, F = json.loads(track.read_text()), f.film(path)
    gap, wide, P = f.mouth(F)
    n, loud = len(F), f.loudness(path, len(F))
    g = np.interp(np.arange(n), np.flatnonzero(~np.isnan(gap)), gap[~np.isnan(gap)])
    rest, late = float(np.median(g[:8])), float(told.get("before", 0))
    out = {"film": path.name, "pictures": n, "no_face_in": int(np.isnan(gap).sum()), "listens": [], "speaks": []}
    step = np.abs(np.diff(g, prepend=g[0]))
    for part in told["parts"]:
        a, b = (int((late + part[k]) * f.FPS) for k in ("from", "to"))
        if part["who"] != person:
            w, s = g[a:b] - rest, np.convolve(loud, np.ones(3) / 3, "same")
            like = max(float(np.corrcoef(g[a + k: b + k], s[a:b])[0, 1]) for k in range(-3, 4) if a + k >= 0 and b + k <= n)
            moves = float(step[a:b].mean())
            out["listens"].append({"to": part["line"], "gap_at_most": round(float(np.percentile(w, 97)), 3), "open_pct_of_time": round(100 * float((w > .03).mean())), "moves": round(moves, 4), "like_the_sound": round(like, 2),
                                   "silent": moves < STILL})
            continue
        line = track.with_name(f"{person}_say_{part['line']}.json")
        if not line.is_file():
            continue
        rows = [(u, t0 + part["from"], t1 + part["from"]) for u, t0, t1 in f.sounds_of(json.loads(line.read_text()) | {"before": late})]
        shut = []
        for u, t0, t1 in rows:
            i0, i1 = int(np.floor(t0 * f.FPS)), int(np.ceil(t1 * f.FPS))
            if u in f.SHUT and i1 < n:
                w = g[max(0, i0 - 2): i1 + 3]
                shut.append((u, round(t0, 2), round(float(w.min()) - rest, 3)))
        ins = [float(g[int(t0 * f.FPS): int(t1 * f.FPS) + 1].max()) - rest for u, t0, t1 in rows if u in f.OPEN and t1 * f.FPS < n]
        first = next((t0 for u, t0, _ in rows if u not in (".", "SIL", "")), None)
        a0 = max(0, int((first or 0) * f.FPS) - 29)  # the 1.2 seconds before the first sound: when do the lips part for the breath? None: they were apart already, in a smile
        before = np.flatnonzero(g[a0:int((first or 0) * f.FPS)] - rest > .02)
        before = before if len(before) and before[0] > 0 else []
        out["speaks"].append({"line": part["line"], "shut": f"{sum(s[2] < .015 for s in shut)} of {len(shut)}", "gap_there": shut, "open": f"{sum(o > .03 for o in ins)} of {len(ins)}", "first_sound_at": round(first, 2) if first else None,
                              "lips_part_at": round((a0 + int(before[0])) / f.FPS, 2) if len(before) else None})
    d = lambda i, j: np.linalg.norm(P[:, i] - P[:, j], axis=1)
    eye = np.nanmedian(d(263, 33))
    lids = (d(159, 145) / d(33, 133) + d(386, 374) / d(362, 263)) / 2

    def above(b: int, outer: int, inn: int) -> np.ndarray:  # a brow's height over the line through both corners of its eye. Measured from the lid it seems to jump up with every blink
        a, c = P[:, outer, :2], P[:, inn, :2]
        u, v = (c - a) / np.linalg.norm(c - a, axis=1, keepdims=True), P[:, b, :2] - a
        return np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])

    brows, inner = (above(105, 33, 133) + above(334, 263, 362)) / 2 / eye, (above(107, 33, 133) + above(336, 263, 362)) / 2 / eye
    nose = (P[:, 1, 1] - (P[:, 33, 1] + P[:, 263, 1]) / 2) / eye
    tilt = np.degrees(np.arctan2(P[:, 263, 1] - P[:, 33, 1], P[:, 263, 0] - P[:, 33, 0]))
    open_ = np.nanmedian(lids[:12])
    shut = lids < .55 * np.nanmedian(lids)
    starts = np.flatnonzero(shut & ~np.r_[False, shut[:-1]])
    out["blinks_at"] = [round(float(i) / f.FPS, 2) for i in starts]
    smooth = lambda v: np.convolve(np.pad(np.interp(np.arange(n), np.flatnonzero(~np.isnan(v)), v[~np.isnan(v)]), 2, "edge"), np.ones(5) / 5, "valid")
    nod = smooth(nose)
    from scipy.signal import find_peaks
    out["nods_at"] = [round(float(i) / f.FPS, 2) for i in find_peaks(nod, prominence=.02, distance=6)[0]]
    print(json.dumps(out))
    print("second | lids  smile  brows  inner brows  nose down  tilt  lips apart   (1.00 = as in the first half second)")
    w0, b0, i0_, n0, t0_ = (float(np.nanmedian(v[:12])) for v in (wide, brows, inner, nose, tilt))
    for i in range(6, n, 12):
        k = slice(max(0, i - 3), i + 4)
        m = lambda v: float(np.nanmedian(v[k]))
        print(f"{i / f.FPS:5.1f}  | {m(lids) / open_:.2f}  {m(wide) / w0:.2f}   {m(brows) / b0:.2f}   {m(inner) / i0_:.2f}        {(m(nose) - n0) * 100:+5.1f}     {m(tilt) - t0_:+4.1f}   {m(g) - rest:.3f}")
    with q.opened(q.INDEX, {"pictures": []}) as ix:
        for p in ix["pictures"]:
            if p["name"] == path.stem:
                p["listens"] = {k: v for k, v in out.items() if k not in ("film", "pictures")}
                if not all(x["silent"] for x in out["listens"]) and not p.get("checked"):
                    p |= {"verdict": "failed", "checked": "measured, not looked at: the lips move with the other one's words"}


if __name__ == "__main__":
    main()
