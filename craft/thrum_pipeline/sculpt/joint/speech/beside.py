"""Does the skin of her face go as in the film? Measured on the skin itself, as `dense judge` does it, but of what a line really plays: its face file, or the rule's when it had never seen the line.
No camera, no nod and no finder come between, so this is the measure for cheeks, corners, nostrils, tip of the nose and chin.

    python -m thrum_pipeline.sculpt.joint.speech beside <character> [back,help]

Each place: how alike the two curves are, and the size of the movement (the film's = 1); < marks a place that misses. read: the film's numbers as they were read, which `dense judge` judges. played: the line's face
file, which must lose nothing of that. learned: exam/<line>.json, the rule without this film, if `speech exam` has made it; it is shown and not judged.
"""

from __future__ import annotations

import json
import re

import numpy as np

from ..dense import ALIKE, FILMS, PLACES, SIZE, STILL, on_page
from ..folds import poses
from .perform import BEFORE, PAGE, timed_frames


LOST = 0.03, 0.05  # so much of the likeness and of the size may go lost between the numbers of a film and what the page plays


def against(hers: np.ndarray, ours: np.ndarray, sure: np.ndarray) -> tuple[float, float] | str:
    """How alike two courses of the same points are and how large ours is against hers, over the moments at which the film shows them; or why nothing can be said."""
    ok = sure.mean(1) > 0.25
    if ok.sum() < 24:
        return "not seen"
    h, o = ((q * sure).sum(1)[ok] / sure.sum(1)[ok] for q in (hers, ours))
    if h.std() < STILL:
        return "still"
    if not np.isfinite(o).all() or o.std() < 1e-10:
        return 0.0, 0.0
    return float(np.corrcoef(h, o)[0, 1]), float(o.std() / h.std())


def misses(x: tuple[float, float]) -> bool:
    return x[0] < ALIKE or not SIZE[0] <= x[1] <= SIZE[1]


def lost(read: dict, played: dict) -> list[str]:
    """The places at which a line plays less of the film, or more, than had been read from it."""
    both = [k for k, x in played.items() if not isinstance(x, str) and not isinstance(read[k], str)]
    return [k for k in both if misses(played[k]) and (read[k][0] - played[k][0] > LOST[0] or abs(played[k][1] - read[k][1]) > LOST[1])]


def moved(who: str, raw: np.ndarray, ids: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """How far up these vertices stand, mm, with these numbers on the page."""
    return 1e3 * np.concatenate([poses(who, [{"raw": np.round(v, 4).tolist()} for v in raw[a : a + 80]])[:, ids, 1] for a in range(0, len(raw), 80)]) - 1e3 * rest[ids, 1]


def beside(body: str, lines: list[str] | None = None, log=print) -> bool:
    """False if a line loses on the way to the page what had been read from its film."""
    who, rest, where, good = re.sub(r"-v\d+$", "", body), None, {}, True
    takes = json.loads((PAGE / who / "speech.json").read_text())["takes"]
    direct = {t["id"]: t for t in takes if (t.get("face") or {}).get("film") and "pace" not in t["face"]}
    if not direct:
        log(f"{who}: no filmed lines to check")
        return False
    lines = lines or list(direct)
    log(f"{'':22s}" + "".join(f"{k:>20s}" for k in PLACES))
    for line in lines:
        own = direct.get(line)
        if not own:
            log(f"{line}: no direct performance")
            good = False
            continue
        face = own["face"]
        name = face["film"]
        if not all((FILMS / f"{name}_{ext}.npz").is_file() for ext in ("clean", "dense")):
            log(f"{line}: missing film readings for {name}")
            good = False
            continue
        with np.load(FILMS / f"{name}_clean.npz") as raw:
            r = {k: raw[k] for k in ("psi", "rest", "gaze", "turn")}
        # A retake can have a suffix and a reply can start several seconds into an exchange.
        # The correction for lip timing is keyed by the line. Geometry belongs to the actual clip.
        frames, t, *_ = timed_frames(r, own, face.get("begins", BEFORE), face.get("until", 99.0),
                                     f"{who}_say_{line}", log=lambda *_: None)
        z = np.load(FILMS / f"{name}_dense.npz")
        points = z["points"]
        if (key := points.tobytes()) not in where:
            seat = on_page(points)
            back = np.full(len(points), -1)
            back[seat[seat >= 0]] = np.flatnonzero(seat >= 0)
            where[key] = {k: np.searchsorted(points, v) for k, v in PLACES.items()}, back
        at, back = where[key]
        ids = np.concatenate(list(at.values()))
        rest = poses(body, [{}])[0] if rest is None else rest
        ways = {"read": r["psi"][frames] - r["rest"]}
        exam = PAGE / who / "exam" / f"{line}.json"
        for how, take in (("played", own), ("learned", json.loads(exam.read_text()) if exam.is_file() else None)):
            if take is None:
                continue
            F = take["face"]
            d = np.fromfile(PAGE / who / F["file"], "<i2").reshape(-1, F["numbers"] + 3)[:, : F["numbers"]] * F["scale"]
            s = np.clip(F["from"] + F["rate"] * t, 0, len(d) - 1.001)
            i = s.astype(int)
            ways[how] = d[i] + (s - i)[:, None] * (d[i + 1] - d[i])
        speaks = (t > -0.3) & (t < own["seconds"] + 0.2)
        with z:
            move, sure = z["move"], z["sure"]
            if len(move) != len(r["psi"]) or len(sure) != len(move):
                log(f"{line}: incomplete tracking for {name}")
                good = False
                continue
            hers = 1e3 * float(z["unit"]) * move[frames[:, None], ids, 1]
            sure = sure[frames[:, None], ids] / 255.0
            del move
        said = {}
        for how, raw in ways.items():
            ours, a, said[how] = moved(body, raw, back[ids], rest), 0, {}
            for k, v in at.items():
                said[how][k] = against(*(q[speaks, a : a + len(v)] for q in (hers, ours, sure)))
                a += len(v)
            log(f"{line + ' ' + how:22s}" + "".join(f"{x if isinstance(x, str) else f'{x[0]:.2f} x{x[1]:.2f}' + ' <' * misses(x):>20s}" for x in said[how].values()))
        if all(isinstance(x, str) for x in said["read"].values()):
            log(f"{line}: no measurable movement in {name}")
            good = False
        if gone := lost(said["read"], said.get("played", {})):
            good = False
            log(f"{line}: BROKEN, its face file no longer goes as its film at {', '.join(gone)} (speech film {who} {line})")
    return good
