"""Does a talking film follow its sound?

    follows <film.mp4 or name> [track.json]

The lips are read in every picture (how far apart, how wide, against the width of the skull) and laid beside the sound: with a track file of the speech study (its sounds and
their times) every m, b, p must find the lips shut, every f and v the lower lip up, every open vowel the lips apart, and by how many pictures they come early or late. Without
one only the whole mouth is laid against the loudness. Also: the same light from start to end. For a film with a voice of its own there is `heard`.
"""
from __future__ import annotations

import json
import subprocess as sp
import sys
from pathlib import Path

import cv2
import numpy as np

from . import PICTURES, crops, found
from . import queue_ as q

FPS = 24
SHUT, LIP, OPEN = {"M", "B", "P"}, {"F", "V"}, {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "OW", "EY", "ER", "UH"}


def film_of(name: str) -> Path:
    return Path(name) if name.endswith(".mp4") else PICTURES / name.split("_")[0] / f"{name}.mp4"


def film(path: Path) -> list[np.ndarray]:
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            return out
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))


def mouth(frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gap between the lips, width of the mouth (both as shares of the outer eye corners' distance), and the points themselves."""
    pts = []
    for f in frames:
        p = crops.face(f)
        pts.append(np.full((478, 2), np.nan) if p is None else np.asarray(p)[:478, :2])
    P = np.array(pts)
    eye = np.linalg.norm(P[:, 263] - P[:, 33], axis=1)
    eye = np.nanmedian(eye)
    gap = np.mean([np.linalg.norm(P[:, a] - P[:, b], axis=1) for a, b in ((13, 14), (312, 317), (82, 87))], 0) / eye
    return gap, np.linalg.norm(P[:, 61] - P[:, 291], axis=1) / eye, P


def loudness(path: Path, n: int, hz: int = 16000) -> np.ndarray:
    x = np.frombuffer(sp.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(hz), "-f", "f32le", "-"], capture_output=True).stdout, np.float32)
    k = hz // FPS
    x = np.pad(x, (0, max(0, n * k - len(x))))[: n * k].reshape(n, k)
    return np.sqrt((x**2).mean(1))


def main() -> None:
    path = film_of(sys.argv[1])
    F = film(path)
    gap, wide, P = mouth(F)
    n, loud = len(F), loudness(path, len(F))
    out = {"film": path.name, "pictures": n, "no_face_in": int(np.isnan(gap).sum())}
    g = np.nan_to_num(gap, nan=np.nanmedian(gap))
    a = g - g.mean()
    lag = [float(np.corrcoef(a[max(0, k): n + min(0, k)], np.convolve(loud, np.ones(3) / 3, "same")[max(0, -k): n - max(0, k)])[0, 1]) for k in range(-12, 13)]
    out["mouth_against_loudness"] = {"best_at_pictures_late": int(np.argmax(lag)) - 12, "likeness": round(max(lag), 2), "at_none": round(lag[12], 2)}
    if len(sys.argv) > 2:
        t = json.loads(found(sys.argv[2]).read_text())
        rows = sounds_of(t)
        rest = float(np.nanmedian(g[: FPS // 3]))  # lips closed at the start
        shut, late = [], []
        for u, t0, t1 in rows:
            i0, i1 = int(np.floor(t0 * FPS)), int(np.ceil(t1 * FPS))
            if u in SHUT and i1 < n:
                w = g[max(0, i0 - 3): i1 + 4]
                j = int(np.argmin(w)) + max(0, i0 - 3)
                shut.append((u, round(t0, 2), round(float(g[max(0, i0): max(i0 + 1, i1)].min()) - rest, 3)))
                near = np.flatnonzero(w < w.min() + .006) + max(0, i0 - 3)
                late.append(float(np.median(near)) - (i0 + i1 - 1) / 2)
        op = [float(g[int(t0 * FPS): max(int(t0 * FPS) + 1, int(t1 * FPS) + 1)].max()) - rest for u, t0, t1 in rows if u in OPEN and t1 * FPS < n]
        out |= {"lips_shut_on_m_b_p": f"{sum(s[2] < .012 for s in shut)} of {len(shut)}", "gap_there": shut, "late_by_pictures": {"middle": round(float(np.median(late)), 1), "each": np.round(late, 1).tolist()} if late else None,
                "open_vowels_open": f"{sum(o > .03 for o in op)} of {len(op)}", "gap_in_vowels": round(float(np.median(op)), 3) if op else None}
        quiet = np.ones(n, bool)
        for u, t0, t1 in rows:
            if u not in ("SIL", "", "QUIET", ".", "_"):
                quiet[int(t0 * FPS): int(t1 * FPS) + 2] = False
        out["still_when_silent"] = round(float(np.nanstd(g[quiet])), 4) if quiet.sum() > 6 else None
    # the same person from start to end: colour of the cheeks and sharpness of the mouth
    turned = np.nanmedian(np.linalg.norm(P[:, 50] - P[:, 1], axis=1) / np.linalg.norm(P[:, 280] - P[:, 1], axis=1))  # from the side only the cheek towards the camera counts
    cheeks = [50] if turned > 1.6 else [280] if turned < 1 / 1.6 else [50, 280]
    r = 12
    s = np.array([np.mean([f[int(P[i][k][1]) - r: int(P[i][k][1]) + r, int(P[i][k][0]) - r: int(P[i][k][0]) + r].reshape(-1, 3).mean(0) for k in cheeks], 0)
                  for i, f in enumerate(F) if not np.isnan(P[i][cheeks]).any() and P[i][cheeks].min() > r + 2 and P[i][cheeks][:, 0].max() < f.shape[1] - r - 2 and P[i][cheeks][:, 1].max() < f.shape[0] - r - 2])
    if len(s) > 8:
        m = s.mean(1)
        out["light"] = {"drift_levels": round(float(m[-8:].mean() - m[:8].mean()), 1), "flicker_levels": round(float(np.abs(np.diff(m)).mean()), 2)}
    print(json.dumps(out))
    with q.opened(q.INDEX, {"pictures": []}) as ix:  # beside the film, so that whoever reads it knows how far to trust it
        for p in ix["pictures"]:
            if p["name"] == path.stem:
                p["follows"] = {k: v for k, v in out.items() if k not in ("film", "pictures", "mouth_against_loudness")}


def sounds_of(t) -> list[tuple[str, float, float]]:
    """(sound, begin, end) in seconds, from whatever the speech study's file calls them."""
    late = float(t.get("before", 0)) if isinstance(t, dict) else 0.0  # silence put before the page's own take
    t = t.get("take", t) if isinstance(t, dict) else t
    rows = t if isinstance(t, list) else next((t[k] for k in ("sounds", "phones", "units", "align") if k in t), [])
    out = []
    for r in rows:
        if isinstance(r, dict):
            u = r.get("sound") or r.get("unit") or r.get("p") or r.get("phone")
            a, b = (r.get(k) for k in (("t0", "t1") if "t0" in r else ("start", "end")))
        else:
            u, a, b = r[0], r[1], r[2]
        out.append((str(u).rstrip("012").upper(), float(a) + late, float(b) + late))
    return out


if __name__ == "__main__":
    main()
