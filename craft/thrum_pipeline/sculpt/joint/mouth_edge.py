"""Where the red of a person's closed lips ends, and how softly, from all their portraits from the front.

    python -m thrum_pipeline.sculpt.joint.mouth_edge ciara-v8 [--look | --read] [--dry]

mouth_lips.py reads that border from the sharpest portrait, by where the redness falls. On a lit lip that fails: its bright side is hardly redder than the skin, and
the border came out one to two millimetres too low there. The part finder that marks lips and teeth in films (`filmed.parts`) knows a lip by its looks. It reads the
portraits alike within half a millimetre. It has a habit of its own as well, so it looks at the finished page's picture of the same moment too, through the same
camera and in the same light, and our border is moved by what the two differ. Of several portraits the middle one counts, place by place.

Where exactly the red begins, and how crisply, is read across that border: where the redness of the light (film taken off) climbs steepest, and how steep that is.

Goes into web/public/lab/mouth/<id>/portrait.json: `red`, metres over (under) the line at the 33 places, upper lip first, and `fade`, where the red is half gone in
millimetres outside the border and over how many it goes, for both lips. Runs after mouth_portrait.py, twice after a new skin. Each round 3.5 GB and a minute
for the page, then 4 GB and ten seconds for the finder, not both at once.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from ...contract import ROOT
from .viewer_page import beside
from . import film, filmed

LAB, READ, ACTORS = (ROOT / p for p in ("web/public/lab/mouth", "workspace/studies/mouth/real", "web/public/actors"))
SIDE = 0.35  # a portrait turned further than this shows one half of the mouth too narrow to be read
LEAST, MOST = -0.0025, 0.004  # metres of red at the very corner, where its end may lie further in; and how far the border may go in one round
ACROSS = np.arange(-5, 5.01, 0.05)  # millimetres inside the border
STEEP = 2.2  # how steeply the red may climb out of a corner, millimetres up for one along. A full lower lip leaves it at more than sixty degrees


def look(who: str, out: Path) -> dict:
    """Both pictures of every portrait from the front, near by."""
    from playwright.sync_api import sync_playwright

    exe = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)
    photos = list(json.loads((ACTORS / who / "targets.json").read_text()))
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, executable_path=str(exe) if exe else None, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        page = b.new_page(viewport={"width": 1100, "height": 1000}, device_scale_factor=1)
        page.goto(f"{beside()}?c={who}&photo={photos[0]}&light=Photograph&high=1000&keep=1", wait_until="domcontentloaded")
        page.wait_for_function("document.title.endsWith('beside the photograph')", timeout=240_000)
        got = page.evaluate(f"async()=>(await import('/lab/mouth/portrait.js?'+Date.now())).near(beside,{json.dumps(photos)})")
        faults = page.evaluate("()=>beside.features.said")
        b.close()
    if faults:
        raise SystemExit(f"a shader failed, so the pictures are worth nothing: {faults[0][:300]}")
    for name, v in got["photos"].items():
        for k, kind in (("hers", "film"), ("ours", "replay")):
            (out / f"{name}_{kind}.jpg").write_bytes(base64.b64decode(v.pop(k).split(",")[1]))
    return got


def filled(marks: np.ndarray) -> np.ndarray:
    """Everything inside the outer edge of both lips. The finder leaves holes where it is surest, because its short numbers overflow there."""
    lips = np.isin(marks, (filmed.UPPER_LIP, filmed.LOWER_LIP)).astype(np.uint8)
    rims, _ = cv2.findContours(cv2.morphologyEx(lips, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(lips)
    if rims:
        cv2.drawContours(out, [max(rims, key=cv2.contourArea)], -1, 1, -1)
    return out > 0


def border(rgb: np.ndarray, marks: np.ndarray, places: list[float], mm: float) -> np.ndarray | None:
    """Heights of the red over (under) the line at the places, in millimetres. The line is the darkest row between the two lips. A lip runs out in a point, which the
    finder's marks, a few millimetres high to the last, do not show: no height is more than the way to their end, and past that it is less than nothing."""
    whole = filled(marks)
    xs = np.flatnonzero(whole.any(0))
    if len(xs) < 20:
        return None
    a, b = xs[0], xs[-1]
    dark = cv2.GaussianBlur(film.linear(rgb)[..., 1], (0, 0), 0.15 * mm)
    top, low, line = [], [], []
    for x in range(a, b + 1):
        y = np.flatnonzero(whole[:, x])
        top.append(y[0]), low.append(y[-1] + 1)
        m = marks[y[0] : y[-1] + 1, x]
        side = np.r_[0, np.cumsum((m == filmed.UPPER_LIP).astype(int) - (m == filmed.LOWER_LIP))]  # largest where upper lip is above and lower lip below
        best = np.flatnonzero(side == side.max())
        u, d = y[0] + best[0] - round(0.5 * mm), y[0] + best[-1] + round(0.5 * mm)
        line.append(u + int(dark[u : d + 1, x].argmin()) if side.max() > 1 and side.max() - side[-1] > 1 else np.nan)
    line = np.array(line, float)
    ok = np.isfinite(line)
    if ok.sum() < 0.5 * len(line):
        return None
    line = gaussian_filter1d(median_filter(np.interp(np.arange(len(line)), np.flatnonzero(ok), line[ok]), round(1.5 * mm) | 1, mode="nearest"), 0.8 * mm, mode="nearest")
    calm = lambda q: gaussian_filter1d(np.asarray(q, float), 0.5 * mm, mode="nearest")
    x, at = np.array(places), np.arange(a, b + 1)
    end = STEEP * np.minimum(x - a, b - x)  # below zero past the marks
    return np.stack([np.minimum(np.interp(x, at, line - calm(top)), end), np.minimum(np.interp(x, at, calm(low) - line), end)]) / mm


def crisp(rgb: np.ndarray, marks: np.ndarray, mm: float) -> list[tuple[float, float]]:
    """For each lip where the red begins, in millimetres inside the finder's border, and over how many it does so. Read column by column, where redness climbs steepest, and the
    middle one of all columns is taken: put together first, columns whose marks jump would make any edge look soft."""
    light = cv2.GaussianBlur(film.scene(film.linear(cv2.GaussianBlur(rgb, (0, 0), 0.12 * mm))), (0, 0), sigmaX=0.6 * mm, sigmaY=0.01)
    lips = filled(marks)
    xs, out = np.flatnonzero(lips.any(0)), []
    for l in (0, 1):
        rows = []
        for u in np.r_[np.arange(0.12, 0.46, 0.01), np.arange(0.54, 0.88, 0.01)]:
            x = int(xs[0] + u * (xs[-1] - xs[0]))
            y, s = np.flatnonzero(lips[:, x]), 1 if l == 0 else -1
            c = light[np.clip(np.round((y[0] if l == 0 else y[-1]) + s * ACROSS * mm).astype(int), 0, len(light) - 1), x]
            r = np.log(c[:, 0] / c[:, 1])
            steep = np.gradient(gaussian_filter1d(r, 0.1 / (ACROSS[1] - ACROSS[0])), ACROSS)
            near = np.flatnonzero(abs(ACROSS) < 2.2)
            j = near[steep[near].argmax()]
            step = np.interp(ACROSS[j] + 2, ACROSS, r) - np.interp(ACROSS[j] - 2, ACROSS, r)
            if step > 0.08:
                rows.append((ACROSS[j], step / steep[j]))
        out.append(tuple(np.median(rows, 0)) if len(rows) > 10 else (0.4, 1.5))
    return out


def renew(who: str) -> dict:
    """Cuts all portraits out again as they are now, beside the page's own pictures of them, and marks lips and teeth in them."""
    out = READ / who / "edge"
    out.mkdir(parents=True, exist_ok=True)
    got = look(who, out)
    for f in out.glob("*_replay_parts.png"):
        f.unlink()
    (out / "near.json").write_text(json.dumps(got))
    filmed.parts(out)
    return got


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id", help="the published person")
    a.add_argument("--look", action="store_true", help="only the pictures (a browser)")
    a.add_argument("--read", action="store_true", help="only the reading (a graphics card)")
    a.add_argument("--dry", action="store_true", help="say what differs, write nothing")
    o = a.parse_args()
    out = READ / o.id / "edge"
    out.mkdir(parents=True, exist_ok=True)
    if o.look or not o.read:
        for f in out.glob("*_replay_parts.png"):
            f.unlink()
        (out / "near.json").write_text(json.dumps(look(o.id, out)))
    if o.look and not o.read:
        return
    got = json.loads((out / "near.json").read_text())
    filmed.parts(out)
    move, fades = [], []
    for name, v in got["photos"].items():
        if abs(v["side"]) > SIDE:
            continue
        hers, ours = (cv2.imread(str(out / f"{name}_{k}_parts.png"), cv2.IMREAD_GRAYSCALE) for k in ("film", "replay"))
        photo, page = (cv2.imread(str(out / f"{name}_{k}.jpg"))[..., ::-1].copy() for k in ("film", "replay"))
        x, y = border(photo, hers, v["places"], v["mm"]), border(page, ours, v["places"], v["mm"])
        if x is None or y is None:
            continue
        move.append(x - y)
        both = []
        for rgb, marks in ((photo, hers), (page, ours)):
            both.append([w for at, wide in crisp(rgb, marks, v["mm"]) for w in (-at, wide)])
        fades.append(both)
        d = x - y
        print(
            f"[lips] {name}: hers is higher than ours by {np.abs(d[0]).mean():.2f} mm on the upper lip (from {d[0].min():+.2f} to {d[0].max():+.2f}), deeper by {np.abs(d[1]).mean():.2f} on the lower (from {d[1].min():+.2f} to {d[1].max():+.2f}); "
            f"the red begins {both[0][0]:+.1f} and {both[0][2]:+.1f} mm outside, over {both[0][1]:.1f} and {both[0][3]:.1f}; ours {both[1][0]:+.1f} and {both[1][2]:+.1f}, over {both[1][1]:.1f} and {both[1][3]:.1f}"
        )
    if not move:
        raise SystemExit("no portrait from the front could be read")
    # The border is where the red begins. The finder's edge lies a little outside of that, further on a soft edge than on a sharp one, so both are read. How crisp it is counts as the
    # sharpest portrait has it: the others are softer because they are.
    fades = np.array(fades)
    hers, ours = np.median(fades, 0)
    hers[[1, 3]] = fades[:, 0][:, [1, 3]].min(0)
    was = np.array(got.get("fade") or [0.3, 3, -0.3, 2])
    d = gaussian_filter1d(np.median(move, 0), 0.8, axis=1, mode="nearest") + (hers - ours + was)[[0, 2], None] * np.clip(np.minimum(np.arange(33), np.arange(33)[::-1]) / 6, 0, 1)
    red = np.maximum(np.array(got["high"]) + 1e-3 * np.clip(d, -1e3 * MOST, 1e3 * MOST), LEAST)
    fade = np.r_[0, np.clip(was[1] * hers[1] / ours[1], 0.8, 6), 0, np.clip(was[3] * hers[3] / ours[3], 0.8, 6)]
    print(f"[lips] the border moves by {np.abs(d).mean():.2f} mm on average, at most {np.abs(d).max():.2f}; the red fades over {fade[1]:.1f} mm, on the lower lip over {fade[3]:.1f}")
    if not o.dry:
        file = LAB / o.id / "portrait.json"
        kept = json.loads(file.read_text()) if file.exists() else {}
        file.write_text(json.dumps(kept | {"red": np.round(red, 6).tolist(), "fade": np.round(fade, 2).tolist()}))
        print(f"[lips] {file}")


if __name__ == "__main__":
    main()
