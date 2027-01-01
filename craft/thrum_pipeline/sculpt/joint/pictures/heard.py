"""Does a talking film with a voice of its own say its line?

    heard <name or film.mp4> [...]

Lays the right sentence and wrong ones over the recording with the speech study's aligner (studies/speech/aligner.pkl, read only) and ranks them; the right one should win clearly.
Also gives the time of every word, and how open the lips are in the middle of each m, b and p. This is a measurement, not an ear: it cannot judge accent or feeling.
"""
import json
import pickle
import subprocess as sp
import sys
from pathlib import Path

import numpy as np

from . import PICTURES
from . import queue_ as q
from .follows import film_of

from ..speech import align as A
from ..speech.words import PRACTICE


def lips(path: Path) -> np.ndarray:
    import cv2
    from . import crops
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return np.array(out)
        p = crops.face(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        out.append(np.nan if p is None else np.linalg.norm(p[13] - p[14]) / np.linalg.norm(p[263] - p[33]))


def lines() -> dict[str, str]:
    """What each film should say, by its name."""
    f = PICTURES.parent / "speech/pictures.json"
    out = {r["name"]: r["prompt"].split('"')[1] for r in json.loads(f.read_text()) if "clip" in str(r["kind"]) and '"' in r["prompt"]} if f.is_file() else {}
    return out | {j["name"]: j["says"] for j in q.read(q.JOBS, {}).values() if j.get("says")}  # the films made by talk carry their words


def main() -> None:
    model = pickle.loads((PICTURES.parent / "speech/aligner.pkl").read_bytes())
    model = model if isinstance(model, A.Model) else model["model"]
    LINES = lines()
    for name in sys.argv[1:]:
        path = film_of(name)
        stem = path.stem
        if stem not in LINES:
            raise SystemExit(f"nobody has written down what {stem} should say")
        key = stem
        hz = 22050
        x = np.frombuffer(sp.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(hz), "-f", "f32le", "-"], capture_output=True).stdout, np.float32).copy()
        e = np.sqrt(np.convolve(x * x, np.ones(441) / 441, "same"))
        on = np.flatnonzero(e > e.max() * .03)
        a, b = max(0, on[0] - hz // 10), min(len(x), on[-1] + hz // 10)
        y = x[a:b]
        model.level.pop(name, None)
        model.fit_level(name, [A.Speech.of(y, hz, {"text": LINES[key]}, name)])
        rank = []
        for who, text in [*LINES.items(), *((f"practice {i}", t) for i, t in enumerate(PRACTICE[::3]))]:
            if who != key and text == LINES[key]:
                continue
            try:
                s = A.Speech.of(y, hz, {"text": text}, name)
                chain = s.chain()
            except KeyError:  # sounds that are no words, such as "aah"
                continue
            S = model.score(model.norm(s))
            S[:, A.UNITS.index(A.QUIET)] -= 2 * np.maximum(0, s.loud + 14)[:, None]  # what is loud is no pause; the same rule for every line, whatever the speech study's align() does at the time
            try:
                p = A.path(S, chain)
            except ValueError:
                continue
            unit = np.array([A.UNITS.index(u) for u, _, _ in chain])[p // 3]
            rank.append((float(S[np.arange(len(p)), unit, p % 3].mean()), who, text))
        rank.sort(reverse=True)
        place = [w for _, w, _ in rank].index(key) + 1
        right = rank[place - 1][0]
        print(f"\n{name}: the right line ranks {place} of {len(rank)}; fit {right:.2f}, best wrong one {next(r for r in rank if r[1] != key)[0]:.2f}, typical wrong one {np.median([r[0] for r in rank if r[1] != key]):.2f}")
        s = A.Speech.of(y, hz, {"text": LINES[key]}, name)
        sounds = [(u, t0 + a / hz, t1 + a / hz, w) for u, t0, t1, w in A.align(model, s, None)]
        words = LINES[key].split()
        print("  " + "  ".join(f"{words[w]}@{min(t0 for _, t0, _, k in sounds if k == w):.2f}" for w in range(len(words)) if any(k == w for *_, k in sounds)))
        L = lips(path)
        shut = [(u, t0, t1, float(np.nanmin(L[max(0, int(t0 * 24 - 1)): int(t1 * 24 + 2)]))) for u, t0, t1, w in sounds if u in ("M", "B", "P") and int(t0 * 24 - 1) < len(L)]
        print("  lips at m, b, p: " + " ".join(f"{u}@{t0:.2f}={g:.3f}" for u, t0, _, g in shut), f"  shut {sum(g < .02 for *_, g in shut)} of {len(shut)}")
        with q.opened(q.INDEX, {"pictures": []}) as ix:
            for p in ix["pictures"]:
                if p["name"] == name:
                    p["heard"] = {"right line ranks": f"{place} of {len(rank)}", "fit": round(right, 2), "best wrong line": round(next(r for r in rank if r[1] != key)[0], 2), "words start at s": {f"{i + 1} {words[i]}": round(min(t0 for _, t0, _, k in sounds if k == i), 2) for i in range(len(words)) if any(k == i for *_, k in sounds)},
                                  "lips shut on m, b, p": f"{sum(g < .02 for *_, g in shut)} of {len(shut)}"}


if __name__ == "__main__":
    main()
