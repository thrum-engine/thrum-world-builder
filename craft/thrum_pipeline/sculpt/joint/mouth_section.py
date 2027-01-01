"""How light runs across a person's lips, from their outer edge to their inner one, and how far ours have to be turned up or down, place by place, to show the same.

    python -m thrum_pipeline.sculpt.joint.mouth_section ciara-v8 [--read | --fit | --colour] [--try] [--dry]

A sculpted lip is a roll. A person's is nearly flat over three quarters of its height and turns in only at its inner edge, and when they talk it stays so, while a sculpt's rolls
in further the more it is pulled. In the light of a room a roll goes from bright to dark, which looks like a lip that has been filled. No outline shows that, so it is read as
light: at eight places across each lip, in the middle half of the mouth and on its way to the corners, against the skin round it, film taken off. In pictures the finder's marks say what is lip (`filmed.parts`), in ours
the page itself. The difference in light is laid on as a turn of the surface (web/lab/mouth/red.js, `mouthFlat`), not as paint, so it holds in every light. What is left in
colour goes on as a tint: her lips go from pink outside to a warm, wet red inside. There is one table for lips that touch, one for 3.5 and one for 12 millimetres between them.

Learned from the portraits seen from the front (mouth_edge.py has cut them out) and from every second moment of the films in web/public/actors/<id>/filmed.json, eight at most for
each width of the opening, and as many seen from the side (`mouth_sides.json`, laid out by `--sides` from the book of the dense study); all three kinds count the same. The other half is there to judge it by: `--judge` reads them and changes nothing. Goes into web/public/lab/mouth/<id>/portrait.json as `sections`, radians,
and `hues`, natural logarithms, with `tint_of`, the skin the hues were worked out on: with another one the page leaves them out and says so. Runs after mouth_edge.py and after
every new skin. The reading takes a minute, the fit 3.5 GB and four minutes.

`--colour` is what a new skin or a new portrait needs: the portraits are cut out and read anew, the light stays as it is, the tint is fitted from where it stands, and before it
how strongly the creases of each lip show (`lined`), so that they are as deep as in the sharpest portrait whatever relief the skin brings. workspace/studies/mouth/tools/colour_fit.sh
runs it here or on the rented machine and says whether it worked.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

from ...contract import ROOT
from . import film, filmed
from . import mouth_edge as edge
from .mouth_edge import SIDE, filled

LAB, READ, ACTORS = (ROOT / p for p in ("web/public/lab/mouth", "workspace/studies/mouth/real", "web/public/actors"))
PLACES = np.linspace(0.08, 0.92, 8)
ROUND, AWAY = np.linspace(0.2, 0.8, 15), (4, 6, 8)  # the skin a lip is compared with: above the upper one and below the lower one, at these shares of the width and this many millimetres off
BANDS = [np.linspace(0.28, 0.72, 41), np.r_[np.linspace(0.11, 0.25, 14), np.linspace(0.75, 0.89, 14)]]  # shares of the width of the mouth: the middle, the sides
COLUMNS = np.sort(np.concatenate(BANDS))
MOST = 8  # moments for each width of the opening
WIDTHS = {"shut": (0, 1.2), "open": (1.2, 6), "wide": (6, 99)}


def light(rgb: np.ndarray, lips: np.ndarray):
    """The light of a picture as natural logarithms against the skin round the lips, and how the mouth lies in it. A lip looks as dark and as red as it is beside that skin; against
    the chin, which it was compared with first, it came out right and still too dark, because the skin round it was too light."""
    xs = np.flatnonzero(lips.any(0))
    x0, wide = xs[0], xs[-1] - xs[0]
    mm = wide / 50
    L = np.log(film.scene(film.linear(cv2.GaussianBlur(rgb, (0, 0), 0.2 * mm))) + 1e-3)
    beside = []
    for x in (int(x0 + u * wide) for u in ROUND):
        if len(rows := np.flatnonzero(lips[:, x])):
            beside += [L[int(np.clip(y, 0, len(L) - 1)), x] for a in AWAY for y in (rows[0] - a * mm, rows[-1] + a * mm)]
    return L - np.median(beside, 0), [int(x0 + u * wide) for u in COLUMNS], mm


def across(L: np.ndarray, edges: list, mm: float) -> dict | None:
    """edges: for every column the outer and inner row of the upper lip, then of the lower one, or nothing where a lip is too low to be read."""
    out = {"rows": []}
    for band in BANDS:
        here = [e for u, e in zip(COLUMNS, edges) if e and u in band]
        if len(here) < 8:
            return None
        rows, tall = [[], []], [[], []]
        for x, *four in here:
            for l, (o, i) in enumerate((four[:2], four[2:])):
                rows[l].append(L[np.round(o + (i - o) * PLACES).astype(int), x])
                tall[l].append(abs(i - o) / mm)
        out["rows"].append([np.round(np.median(r, 0), 3).tolist() for r in rows])
        if "gap" not in out:
            out |= {"gap": round(max(0.0, float(np.median([(e[4] - e[2] - 1) / mm for e in here]))), 2), "tall": [round(float(np.median(t)), 2) for t in tall]}
    return out


def moving(rgb: np.ndarray, marks: np.ndarray) -> dict | None:
    lips = filled(marks)
    if lips.sum() < 100:
        return None
    L, columns, mm = light(rgb, lips)
    edges = []
    for x in columns:
        up, low = (np.flatnonzero((marks[:, x] == k) & lips[:, x]) for k in (filmed.UPPER_LIP, filmed.LOWER_LIP))
        edges.append((x, up[0], up[-1], low[-1], low[0]) if min(np.ptp(up) if len(up) else 0, np.ptp(low) if len(low) else 0) > 2 * mm and low[0] >= up[-1] - 2 else None)
    return across(L, edges, mm)


def still(rgb: np.ndarray, marks: np.ndarray) -> dict | None:
    """A closed mouth. The finder leaves holes there, so its outer edge counts and the darkest row between."""
    lips = filled(marks)
    L, columns, mm = light(rgb, lips)
    green = cv2.GaussianBlur(L[..., 1], (0, 0), 0.15 * mm)
    rim = [np.flatnonzero(lips[:, x]) for x in columns]
    line = [r[0] + int(0.3 * len(r)) + int(green[r[0] + int(0.3 * len(r)) : r[-1] - int(0.35 * len(r)), x].argmin()) for r, x in zip(rim, columns)]
    line = [int(np.median(line[max(0, i - 3) : i + 4])) for i in range(len(line))]
    return across(L, [(x, r[0], c - 1, r[-1], c + 1) if min(c - r[0], r[-1] - c) > 2 * mm else None for x, r, c in zip(columns, rim, line)], mm)


load = lambda p: cv2.imread(str(p))[..., ::-1].copy()


def portraits(who: str) -> dict:
    out, here = {}, READ / who / "edge"
    if (here / "near.json").exists():
        for name, v in json.loads((here / "near.json").read_text())["photos"].items():
            if abs(v["side"]) < SIDE and (here / f"{name}_film_parts.png").exists():
                out[name] = still(load(here / f"{name}_film.jpg"), cv2.imread(str(here / f"{name}_film_parts.png"), 0)) | {"still": True}
    return out


def read(who: str) -> dict:
    out = portraits(who)
    here, names = READ / who / "section", {}
    here.mkdir(parents=True, exist_ok=True)
    for book in (ACTORS / who / "filmed.json", ACTORS / who / "mouth_sides.json"):
        names |= {n: ACTORS / who / v["picture"] for n, v in json.loads(book.read_text()).items() if (ACTORS / who / v["picture"]).exists()} if book.exists() else {}
    for name, picture in names.items():
        if not (here / f"{name}_film.jpg").exists():
            shutil.copy(picture, here / f"{name}_film.jpg")
    if any(not (here / f"{n}_film_parts.png").exists() for n in names):
        filmed.parts(here)
    for name in names:
        m, rgb = cv2.imread(str(here / f"{name}_film_parts.png"), 0), load(here / f"{name}_film.jpg")
        if m.shape != rgb.shape[:2]:
            rgb = cv2.resize(rgb, m.shape[::-1], interpolation=cv2.INTER_AREA)
        if got := moving(rgb, m):
            out[name] = got | ({"side": True} if name.startswith("side_") else {})
    return out


def chosen(hers: dict, second: int = 0) -> list[str]:
    """Portraits, and of the films every second moment, spread evenly over them, for each width of the opening."""
    names = [n for n, v in hers.items() if v.get("still")] if not second else []
    for side in (None, True):
        films = [n for n, v in hers.items() if not v.get("still") and v.get("side") == side]
        for lo, hi in WIDTHS.values():
            some = [n for i, n in enumerate(films) if i % 2 == second and lo <= hers[n]["gap"] < hi]
            names += [some[i] for i in np.unique(np.linspace(0, len(some) - 1, min(MOST, len(some))).round().astype(int))] if some else []
    return names


def fit(who: str, hers: dict, names: list[str], trial: bool, rounds: int, colour: bool = False) -> dict:
    from playwright.sync_api import sync_playwright

    exe = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)
    book = "&book=filmed" if (ACTORS / who / "filmed.json").exists() else ""
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, executable_path=str(exe) if exe else None, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        page = b.new_page(viewport={"width": 1100, "height": 1000}, device_scale_factor=1)
        page.goto(f"http://127.0.0.1:5173/lab/beside.html?c={who}{book}&light=Photograph&high=1024&keep=1{'&mouth=try' if trial else ''}&only=motion,skin,eyes,mouth,softbody,hair,living,expressions", wait_until="domcontentloaded")
        page.set_default_timeout(900_000)
        page.evaluate("async()=>{await (await import('/lab/mouth/kit.js')).ready()}")
        got = page.evaluate("async([names,hers,rounds,colour])=>{const s=await (await import('/lab/mouth/section.js')).section(beside,names,{hers});const lines=rounds?await s.creased():null;return {...(rounds?await s.fit(rounds,colour?{only:'colour'}:{}):{say:await s.look()}),lines}}", [names, hers, rounds, colour])
        if colour:  # hers on the left, ours on the right, to look at
            some = [n for n in names if hers[n].get("still")][:4]
            two = page.evaluate("async n=>(await (await import('/lab/mouth/portrait.js')).near(beside,n)).photos", some)
            rows = [np.hstack([cv2.imdecode(np.frombuffer(base64.b64decode(two[n][k].split(",")[1]), np.uint8), 1) for k in ("hers", "ours")]) for n in some]
            rows = [r[r.shape[0] // 5 : -r.shape[0] // 5] for r in rows]
            cv2.imwrite(str(READ / who / "colour_fit.jpg"), np.vstack([r[:, : min(q.shape[1] for q in rows)] for r in rows]), [1, 88])
        faults, got["skin"] = page.evaluate("()=>beside.features.said"), page.evaluate("()=>beside.stage.others.skin?.person?.baked_as??null")
        b.close()
    if faults:
        raise SystemExit(f"a shader failed, so the pictures are worth nothing: {faults[0][:300]}")
    return got


def lay(who: str, found: dict, file: Path | None = None) -> Path:
    """Puts what was fitted into the page's file, in one go, so that no page reads half of it, and leaves everything else in there as it is."""
    file = file or LAB / who / "portrait.json"
    was, new = file.read_text(), file.with_name(file.name + ".new")
    (READ / who / "portrait_before.json").write_text(was)
    new.write_text(json.dumps(json.loads(was) | found))
    os.replace(new, file)
    return file


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id", help="the published person")
    a.add_argument("--read", action="store_true", help="only read the pictures")
    a.add_argument("--fit", action="store_true", help="only the page, with what was read before")
    a.add_argument("--colour", action="store_true", help="after a new skin or a new portrait: portraits read anew, then only the tint and how strongly the creases show")
    a.add_argument("--judge", action="store_true", help="how far off the moments are that nothing was learned from")
    a.add_argument("--try", dest="trial", action="store_true", help="the files in web/lab/mouth_try, and into their portrait.json")
    a.add_argument("--rounds", type=int, default=4)
    a.add_argument("--dry", action="store_true", help="say what comes out, write nothing")
    o = a.parse_args()
    kept = READ / o.id / "section.json"
    if o.colour:  # the portraits as they are now; mouth_edge cuts them out and has them marked, and writes nothing else
        edge.renew(o.id)
        o.rounds = min(o.rounds, 3)
    if not (o.fit or o.judge or o.colour) or not kept.exists():
        kept.write_text(json.dumps(read(o.id)))
    elif o.colour:
        kept.write_text(json.dumps(json.loads(kept.read_text()) | portraits(o.id)))
    hers = json.loads(kept.read_text())
    if o.read:
        print(f"[lips] {len(hers)} pictures read: {kept}")
        return
    got = fit(o.id, hers, chosen(hers, int(o.judge)), o.trial, 0 if o.judge else o.rounds, o.colour)
    print(got["say"])
    if o.judge:
        return
    print("[lips] light and colour across both lips off by", got["log"], "natural logarithms, round by round; fitted on the skin", got["skin"])
    if v := got.get("lines"):
        print(f"[lips] creases, upper and lower lip: hers fall {v['hers']} below the middle in lightness, ours fell {v['before']} (without them {v['none']}) and fall {v['after']} now, with {v['lined']} of their strength")
    file = LAB / o.id / ("try/portrait.json" if o.trial else "portrait.json")
    found = {"sections": got["sections"], "hues": got["hues"], "tint_of": got["skin"]} | ({"lined": got["lines"]["lined"]} if got.get("lines") else {})
    (READ / o.id / "colour_fit.json").write_text(json.dumps(found))
    if not o.dry:
        print(f"[lips] {lay(o.id, found, file)}; as it was before: {READ / o.id / 'portrait_before.json'}")


if __name__ == "__main__":
    main()
