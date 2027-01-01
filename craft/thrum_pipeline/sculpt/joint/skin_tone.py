"""The tint of every part of the body beside the face, on the page and in the first photograph, and by how much the next bake has to change it.

    python -m thrum_pipeline.sculpt.joint.skin_tone <folder> <picture> --skin ciara-v8 --out parts.json [--origin origin.npz]

`finished.py --whole <picture>` has left <picture>_photo.png and <picture>_ours.png in the folder: the person from head to foot, and the page's picture of the character in
the same light. Beside the face of the same picture the colour of the light drops out, so what is left between the two is skin. The two stand a little differently and light
falls off along a real body, so only the tint is read, never how light a part is. In a picture from head to foot the
face is small, and picture makers like to flush it. Where there are portraits as well (`--portraits`), they say what colour the face has, and what the small one has beyond that is not
held against the rest of the body. The file is what `skin bake --parts` reads; made again after that bake it settles in two rounds.

This replaces a guess: from the photograph alone nobody can tell a paler chest from a chest that mirrors more of the lamp. Drawn in the same light, both do.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import film, finished
from .skin import HOME, TO_Y, Camera, _faces, lab_of_rgb, to_linear
from .skin_origin import PARTS

FACE = ("forehead", "bridge of the nose", "cheek, left", "cheek, right", "chin")
# Points of the pose finder (left; the right one has the next number), how far from the first toward the second, and which part of the body the skin there belongs to.
AT = {"upper arm": ((11, 13, 0.45), (11, 13, 0.65)), "forearm": ((13, 15, 0.35), (13, 15, 0.6)), "hand": ((15, 19, 0.45),), "thigh": ((23, 25, 0.6), (23, 25, 0.75)), "shin": ((25, 27, 0.3), (25, 27, 0.5), (25, 27, 0.7)), "foot": ((27, 31, 0.45),)}


def undone(rgb: np.ndarray) -> np.ndarray:
    """The page's film the other way round (film.py): the light that fell into the camera."""
    return film.scene(np.maximum(to_linear(np.asarray(rgb, float)), 1e-5))


def places(im: np.ndarray, finder) -> tuple[dict, float] | None:
    """Where each part of the body lies in a picture from head to foot: part -> pixels; and millimetres a pixel."""
    q = finished.joints(im)
    if q is None:
        return None
    mm = 1640 * 0.485 / np.mean([np.linalg.norm(q[23 + s] - q[27 + s]) for s in (0, 1)])
    head = q[0]
    r = 190 / mm
    y0, x0 = int(max(0, head[1] - r)), int(max(0, head[0] - r))
    cut = im[y0 : int(head[1] + r), x0 : int(head[0] + r)]
    k = 1400 / cut.shape[0]
    p = finished.points(cv2.resize(cut, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), finder)
    if p is None:
        return None
    p = p / k + [x0, y0]
    size = np.linalg.norm(p[454] - p[234])
    out = {"face": [p[i] + np.array([dx, dy]) * size for i, dx, dy in (finished.SKIN[n] for n in FACE)]}
    for name, rows in AT.items():
        out[name] = [q[a + s] + (q[b + s] - q[a + s]) * t for a, b, t in rows for s in (0, 1)]
    pit, chin = q[11] / 2 + q[12] / 2, p[152]
    down = (pit - chin) / np.linalg.norm(pit - chin)
    out["neck"] = [chin + down * t / mm + [side / mm, 0] for t in (45, 60) for side in (-18, 18)]
    out["chest"] = [pit + down * t / mm + [side / mm, 0] for t in (-5, 15, 35) for side in (-30, 0, 30)]
    return out, mm


def read(im: np.ndarray, back, finder) -> dict:
    """Log light of each part, the middle of boxes of 2 cm; a box that is mostly cloth, hair or background is left out: those are not as red as skin."""
    got = places(im, finder)
    if got is None:
        return {}
    where, mm = got
    light, n, out = np.log(np.maximum(back(im), 1e-4)), max(2, round(9 / mm)), {}
    for name, at in where.items():
        rows = []
        for x, y in np.rint(at).astype(int):
            box = light[max(0, y - n) : y + n + 1, max(0, x - n) : x + n + 1].reshape(-1, 3)
            if len(box) and np.median(box[:, 0] - box[:, 2]) > 0.18 and box.std(0).max() < 0.35:
                rows.append(np.median(box, 0))
        if rows:
            out[name] = np.mean(rows, 0)
    return out


# Along a limb: from which point of the finder to which, where on the way, and how far to its sides, in millimetres.
ALONG = {"upper arm": (11, 13, (0.3, 0.45, 0.6, 0.75, 0.9), 10), "forearm": (13, 15, (0.1, 0.25, 0.4, 0.55, 0.7, 0.85), 10), "thigh": (23, 25, (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0), 22), "shin": (25, 27, (0.12, 0.25, 0.4, 0.55, 0.7, 0.85), 22)}


def read_along(im: np.ndarray, back, finder) -> dict:
    """Log light down each limb, the middle of boxes of 2 cm, three side by side, left and right together, so that a lamp from one side drops out. Beside the face of the picture."""
    got, q = places(im, finder), finished.joints(im)
    if got is None or q is None:
        return {}
    where, mm = got
    light, n, out = np.log(np.maximum(back(im), 1e-4)), max(2, round(9 / mm)), {}

    def box(p):
        x, y = np.rint(p).astype(int)
        b = light[max(0, y - n) : y + n + 1, max(0, x - n) : x + n + 1].reshape(-1, 3)
        return np.median(b, 0) if len(b) and np.median(b[:, 0] - b[:, 2]) > 0.18 and b.std(0).max() < 0.35 else None

    face = np.mean([b for p in where["face"] if (b := box(p)) is not None], 0)
    for part, (a, b, at, aside) in ALONG.items():
        rows = np.full((len(at), 3), np.nan)
        for i, t in enumerate(at):
            each = []
            for s in (0, 1):
                way = q[b + s] - q[a + s]
                across = np.array([-way[1], way[0]]) / np.linalg.norm(way)
                three = [v for d in (-aside, 0, aside) if (v := box(q[a + s] + way * t + across * d / mm)) is not None]
                if three:
                    each.append(np.mean(three, 0))
            if each:
                rows[i] = np.mean(each, 0) - face
        out[part] = rows
    return out


def along(folder: Path, name: str, used: dict, parts: dict, share: float, flush: np.ndarray) -> dict:
    """The tint down each limb for the next bake: what the last one was told, and `share` of what the page still lacks, a little smoothed, and never far from the limb as a whole."""
    cam, finder = Camera.load(), _faces()[1]
    photo, ours = (read_along(np.asarray(Image.open(folder / f"{name}_{w}.png").convert("RGB")), back, finder) for w, back in (("photo", lambda a: cam.develop(to_linear(a.astype(float)))), ("ours", undone)))
    tint = lambda d: d - (d @ TO_Y)[..., None]
    out = {}
    for part, (_, _, at, _) in ALONG.items():
        if part not in photo or part not in ours or part not in parts:
            continue
        d = tint(photo[part]) - tint(ours[part]) + flush
        ok = np.isfinite(d).all(1)
        if ok.sum() < 3:
            continue
        d = np.column_stack([np.interp(at, np.array(at)[ok], d[ok, c]) for c in range(3)])
        d = np.column_stack([np.convolve(np.pad(d[:, c], 1, mode="edge"), (0.25, 0.5, 0.25), mode="valid") for c in range(3)])
        have = np.asarray(used[part][1], float) if part in used else np.repeat(np.asarray(parts[part], float)[None], len(at), 0)
        new = have + share * 0.08 * np.tanh(d / 0.08)
        mid = new.mean(0)
        most = 0.05 if "arm" in part else 0.12  # arms hang in their own shade, and shade is redder than skin
        new = mid + most * np.tanh((new - mid) / most)
        out[part] = [list(at), np.round(tint(new), 4).tolist()]
        print(f"[tone] {part:10s} photograph beside page, down the limb, red {np.round(d[:, 0], 3).tolist()}, blue {np.round(d[:, 2], 3).tolist()}")
    return out


LIPS = {"upper": (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191, 78), "lower": (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61)}


def lips(folder: Path, names: list[str], share: float) -> list | None:
    """What the lips of the portraits have beyond the page's, beside the skin of the same picture, log red green blue: the middle of both lips and of all portraits."""
    cam, finder, rows = Camera.load(), _faces()[1], []
    for name in names:
        got = []
        for who, back in (("photo", lambda a: cam.develop(to_linear(a.astype(float)))), ("ours", undone)):
            im = np.asarray(Image.open(folder / f"{name}_{who}.png").convert("RGB"))
            p = finished.points(im, finder)
            if p is None:
                break
            light, size = np.log(np.maximum(back(im), 1e-4)), np.linalg.norm(p[454] - p[234])
            n = max(2, round(size * 0.02))
            face = np.mean([np.median(light[int(y) - n : int(y) + n + 1, int(x) - n : int(x) + n + 1].reshape(-1, 3), 0) for i, dx, dy in (finished.SKIN[k] for k in FACE) for x, y in [p[i] + np.array([dx, dy]) * size]], 0)
            each = []
            for ids in LIPS.values():
                m = np.zeros(light.shape[:2], np.uint8)
                cv2.fillPoly(m, [np.rint(p[list(ids)]).astype(np.int32)], 1)
                m = cv2.erode(m, np.ones((max(3, round(size * 0.012)),) * 2, np.uint8)) > 0
                each.append(np.median(light[m], 0) - face)
            got.append(np.array(each))
        if len(got) == 2:
            rows.append((got[0] - got[1]).mean(0))
            print(f"[tone] lips in {name}: the photograph's beside ours, upper and lower, log red green blue {np.round(got[0] - got[1], 3).tolist()}")
    if not rows:
        return None
    return np.round(share * np.median(rows, 0), 4).tolist()


def head(folder: Path, names: list[str], share: float) -> list | None:
    """What the skin of the portraits has beyond the page's, log red green blue without the brightness: one tint for all of the head. Every place of the face counts by the light that it has in the
    photograph: warm skin in the light is what people look at. How light she is, the lamp decides."""
    cam, finder, rows = Camera.load(), _faces()[1], []
    for name in names:
        both = []
        for who, back in (("photo", lambda a: cam.develop(to_linear(a.astype(float)))), ("ours", undone)):
            im = np.asarray(Image.open(folder / f"{name}_{who}.png").convert("RGB"))
            p = finished.points(im, finder)
            if p is None:
                break
            light, size = np.log(np.maximum(back(im), 1e-4)), np.linalg.norm(p[10] - p[152]) * 0.8
            n, each = max(2, round(size * 0.02)), []
            for k, (i, dx, dy) in finished.SKIN.items():
                x, y = np.rint(p[i] + np.array([dx, dy]) * size).astype(int)
                box = light[max(0, y - n) : y + n + 1, max(0, x - n) : x + n + 1].reshape(-1, 3)
                good = k not in ("throat", "tip of the nose") and len(box) and np.median(box[:, 0] - box[:, 2]) > 0.1 and box.std(0).max() < 0.3
                each.append(np.median(box, 0) if good else np.full(3, np.nan))
            both.append(np.array(each))
        if len(both) == 2:
            d, w = both[0] - both[1], np.exp(both[0] @ TO_Y)
            ok = np.isfinite(d).all(1) & (np.abs((d - np.nanmedian(d, 0)) @ TO_Y) < 0.25)
            d = d - (d @ TO_Y)[:, None]
            mid = np.median(d[ok], 0)
            rows.append(np.average(mid + np.clip(d[ok] - mid, -0.04, 0.04), axis=0, weights=w[ok]))
            print(f"[tone] skin in {name}: the photograph's against ours at {ok.sum()} places, log red green blue {np.round(rows[-1], 3).tolist()}")
    if not rows:
        return None
    d = np.mean(rows, 0)
    return np.round(share * (d - d @ TO_Y), 4).tolist()


# Where finished.py reads the pattern of a limb, and how far down its bone (skin.along_bone) that is.
ROUGH = {"upper arm": (("upper arm", 0.55),), "forearm": (("forearm", 0.5),), "thigh": (("thigh", 0.6), ("above the knee", 0.86), ("knee", 1.0)), "shin": (("knee", 0.0), ("shin", 0.4), ("lower shin", 0.75))}


def rough(folder: Path, picture: str, before: dict | None, share: float = 0.85) -> dict:
    """By how much light and red have to vary more or less from place to place on arms and legs, for as_rough in skin.py: sizes of 1.5 to 6 mm in light and in red, and of 6 to 25 mm in red.
    Light and shade are left out of the last, because a picture cannot tell a broad patch of light from a paler one. before: what the skin in the picture was baked with."""
    photo, ours = (finished.body(np.asarray(Image.open(folder / f"{picture}_{w}.png").convert("RGB"))) for w in ("photo", "ours"))
    out = {}
    for part, spots in ROUGH.items():
        rows = []
        for name, t in spots:
            if name in photo and name in ours and "blotched" in photo[name]:
                three = lambda v: np.array([*v["mottled"], v["blotched"]], float)
                was = np.ones(3)
                if before and part in before:
                    was = np.array([np.interp(t, before[part]["at"], np.asarray(before[part]["gain"], float)[:, c]) for c in range(3)])
                rows.append((t, np.round(np.clip(was * (three(photo[name]) / np.maximum(three(ours[name]), 1e-3)) ** share, 0.4, (3.0, 2.0, 2.0)), 3).tolist()))
                print(f"[tone] pattern, {name:15s} photograph {np.round(three(photo[name]), 2).tolist()}, ours {np.round(three(ours[name]), 2).tolist()}, so times {rows[-1][1]}")
        if rows:
            out[part] = {"at": [t for t, _ in rows], "gain": [g for _, g in rows]}
    # How light a knee is changes with every fold in it, and that is form: in light its skin has no more pattern than the thigh above it.
    if all(p in out and ends in out[p]["at"] for p, ends in (("thigh", 1.0), ("shin", 0.0))):
        above = out["thigh"]["gain"][0][0]
        for p, ends in (("thigh", 1.0), ("shin", 0.0)):
            row = out[p]["gain"][out[p]["at"].index(ends)]
            row[0] = min(row[0], above)
    return out


def freckles(folder: Path, names: list[str], sharp: Path | None = None, aim: float = 0.95) -> list | None:
    """By how much freckles have to be stronger in red, green and blue for the page to show them as the sharpest portrait does, and no more than `aim` of it. Both show the same freckles, but
    up to a millimetre apart, which is more than one of them is wide: so patch by patch one pattern is laid on the other, and compared where both have one.
    sharp: a folder with the portraits as they were made. The page's copies are packed, which leaves lightness alone but runs the colour of anything finer than a millimetre together."""
    import cv2

    finder, best = _faces()[1], None
    for name in names:
        im = {w: np.asarray(Image.open(folder / f"{name}_{w}.png").convert("RGB")) for w in ("photo", "ours")}
        if sharp is not None and (sharp / f"{name}.png").is_file():
            with Image.open(sharp / f"{name}.png") as made:
                if abs(made.width / made.height - im["photo"].shape[1] / im["photo"].shape[0]) < 0.01:
                    im["photo"] = np.asarray(made.convert("RGB").resize(im["photo"].shape[1::-1], Image.BOX))
        p = {w: finished.points(v, finder) for w, v in im.items()}
        if any(v is None for v in p.values()):
            continue
        size = float(np.linalg.norm(p["ours"][10] - p["ours"][152]))
        if best is None or size > best[0]:
            best = size, name, im, p
    if best is None:
        return None
    from .skin_light_page import Places

    size, name, im, p = best
    at, mm = Places(im["photo"], im["ours"], finder), 118 / size
    skin = (cv2.erode(at.areas[0].astype(np.uint8), np.ones((9, 9))) > 0)[..., None]
    soft = lambda a, s: cv2.GaussianBlur(a, (0, 0), s / mm)

    def darker(rgb):  # than the skin around it, in log light as the picture shows it, for everything between .2 and 1.6 mm
        g = np.log(np.maximum(to_linear(rgb.astype(np.float64)), 0.003)).astype(np.float32)
        return np.dstack([np.maximum(soft(g[..., c], 1.6) - soft(g[..., c], 0.2), 0) for c in range(3)]) * skin

    a, b, half, most, rows = darker(at.photo), darker(im["ours"]), round(5 / mm), round(2 / mm), []
    high, wide = skin.shape[:2]
    for y in range(half + most, high - half - most, half):
        for x in range(half + most, wide - half - most, half):
            if skin[y - half : y + half, x - half : x + half].mean() < 0.7:
                continue
            here = b[y - half : y + half, x - half : x + half]
            match = cv2.matchTemplate(a[y - half - most : y + half + most, x - half - most : x + half + most, 1], here[..., 1], cv2.TM_CCOEFF_NORMED)
            _, sure, _, (i, j) = cv2.minMaxLoc(match)
            there = a[y - half + j - most : y + half + j - most, x - half + i - most : x + half + i - most]
            both = (there[..., 2] > 0.08) & (here[..., 2] > 0.08)
            if sure > 0.5 and both.sum() > 30:
                rows.append((there[both].sum(0), here[both].sum(0)))
    if len(rows) < 4:
        print(f"[tone] freckles in {name}: too few that both show")
        return None
    theirs, ours = (np.array([r[i] for r in rows]) for i in (0, 1))
    way = np.median(ours / theirs, 0)
    print(f"[tone] freckles in {name}, {len(rows)} patches: ours over the photograph's, red green blue {way.round(2).tolist()}, a quarter of them below {np.quantile(ours / theirs, 0.25, 0).round(2).tolist()}, a quarter above {np.quantile(ours / theirs, 0.75, 0).round(2).tolist()}")
    return np.clip(aim / way, 0.5, 2.0).round(3).tolist()


def compare(folder: Path, name: str) -> dict:
    """Part -> (tint beside the face in the photograph, in ours), log red green blue without the brightness."""
    cam, finder, got = Camera.load(), _faces()[1], {}
    for who, back in (("photo", lambda a: cam.develop(to_linear(a.astype(float)))), ("ours", undone)):
        got[who] = read(np.asarray(Image.open(folder / f"{name}_{who}.png").convert("RGB")), back, finder)
    if any("face" not in g for g in got.values()):
        return {}
    tint = lambda d: d - d @ TO_Y
    out = {}
    for k in got["photo"]:
        if k in got["ours"]:
            a, b = got["photo"][k] - got["photo"]["face"], got["ours"][k] - got["ours"]["face"]
            out[k] = {"photo": tint(a), "ours": tint(b), "light": (float(a @ TO_Y), float(b @ TO_Y)), "apart": tint(got["photo"][k]) - tint(got["ours"][k])}
            say = lambda v: lab_of_rgb(np.exp(v)).round(1).tolist()
            print(f"[tone] {k:10s} photograph {say(got['photo'][k])}, ours {say(got['ours'][k])}; beside the face {np.round(out[k]['photo'], 3).tolist()} and {np.round(out[k]['ours'], 3).tolist()}, "
                  f"so change by {np.round(out[k]['photo'] - out[k]['ours'], 3).tolist()}")
    return out


def palm(im: np.ndarray, back, finder) -> np.ndarray | None:
    """By how much her palms are redder than the forearm above them, where a picture from head to foot shows them to the camera. The page's own picture shows the backs of the hands: there is
    nothing to compare with, so this is taken as it is."""
    got, q = places(im, finder), finished.joints(im)
    if got is None or q is None:
        return None
    where, mm = got
    light, n, out = np.log(np.maximum(back(im), 1e-4)), max(2, round(6 / mm)), []
    for s in (0, 1):  # her left, her right
        wrist, small, first = q[15 + s], q[17 + s], q[19 + s]
        a, b = first - wrist, small - wrist
        if (a[0] * b[1] - a[1] * b[0]) * (1 - 2 * s) < 0.08 * np.linalg.norm(a) * np.linalg.norm(b):
            continue  # its back, or its edge
        read_ = lambda at: [np.median(box, 0) for x, y in np.rint(at).astype(int) if len(box := light[max(0, y - n) : y + n + 1, max(0, x - n) : x + n + 1].reshape(-1, 3)) and np.median(box[:, 0] - box[:, 2]) > 0.18 and box.std(0).max() < 0.35]
        inner, arm = read_([wrist + ((small + first) / 2 - wrist) * t for t in (0.35, 0.55, 0.75)]), read_(where["forearm"][s::2])
        if len(inner) > 1 and arm:
            d = np.mean(inner, 0) - np.mean(arm, 0)
            out.append(d - d @ TO_Y)
    return np.mean(out, 0) if out else None


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path, help="where finished.py left its pictures")
    a.add_argument("name", help="the picture from head to foot")
    a.add_argument("--skin", required=True, help="the baked skin that the page showed")
    a.add_argument("--out", type=Path)
    a.add_argument("--origin", type=Path, help="for a skin that was baked before it wrote down its own tints")
    a.add_argument("--share", type=float, default=0.85, help="how much of the difference is taken at once")
    a.add_argument("--portraits", nargs="*", default=[], help="pictures of the face in the same folder: they say what colour the skin has as a whole, and how strong its freckles are")
    a.add_argument("--sharp", type=Path, help="a folder with the same portraits as they were made, for the colour of the freckles: <pictures>/master/second")
    a.add_argument("--lips", type=Path, help="a folder with the same portraits of a page that leaves the mouth's own study out: they say how red the lips are")
    a.add_argument("--apply", action="store_true", help="also change the baked skin in place, in what holds for all of it: its tint, its freckles and its lips")
    o = a.parse_args()
    seen = compare(o.folder, o.name)
    all_ = head(o.folder, o.portraits, 1.0) if o.portraits else None
    flush = seen["face"]["apart"] - np.asarray(all_) if all_ is not None and "face" in seen else np.zeros(3)
    if flush.any():
        print(f"[tone] the small face of {o.name} is flushed by {np.round(flush, 3).tolist()} against the portraits; the body does not answer for that")
        for v in seen.values():
            v["photo"] = v["photo"] + flush
    rep = json.loads((HOME / o.skin / "skin.json").read_text())
    used = rep.get("parts_beside_face")
    if used is None and o.origin:
        used = {n: t.tolist() for n, t in zip(PARTS, np.load(o.origin)["tones"].astype(float)) if np.isfinite(t).all()}
    if not used:
        raise SystemExit("no tints to start from: bake with a first photograph, or name --origin")
    # Neck and chest may lie on the head's flat map: there skin_page_colour.py answers for them, and a tone would change nothing in what is measured here.
    mapped = rep.get("head_covers", [])
    new = {n: (np.asarray(t) + o.share * (seen[n]["photo"] - seen[n]["ours"]) if n in seen and n not in mapped else np.asarray(t)) for n, t in used.items()}
    # A hand shows a few square centimetres, half of them palm and in its own shadow. It is as yellow as its forearm, never more, and a hair pinker.
    if "hand" in new and "forearm" in new:
        d = new["hand"] - new["forearm"]
        new["hand"] = new["forearm"] + np.clip(0.3 * d, [0.0, -0.02, -0.01], [0.03, 0.0, 0.02])
    # A part that the picture does not show changes with the one it grows out of.
    for part, of in (("neck", "chest"), ("chest", "neck"), ("hand", "forearm"), ("foot", "shin")):
        if part not in seen and of in seen and part in new and part not in mapped:
            new[part] = new[part] + o.share * (seen[of]["photo"] - seen[of]["ours"])
    cam = Camera.load()
    inner = palm(np.asarray(Image.open(o.folder / f"{o.name}_photo.png").convert("RGB")), lambda a: cam.develop(to_linear(a.astype(float))), _faces()[1])
    if inner is not None and "forearm" in new:
        inner = new["forearm"] + inner
        print(f"[tone] palms: {np.round(inner, 3).tolist()} beside the face, {np.round(inner - new['forearm'], 3).tolist()} beside the forearms")
    worst = max(seen, key=lambda k: np.abs(seen[k]["photo"] - seen[k]["ours"]).max(), default=None)
    print(f"[tone] {o.skin}: worst part {worst}, off by {np.abs(seen[worst]['photo'] - seen[worst]['ours']).max():.3f} in log light" if worst else "[tone] nothing to compare")
    # The hem of the picture's underwear and the hands leave the ends of the limbs open; there the last place that shows skin counts.
    down = along(o.folder, o.name, rep.get("along_limbs", {}), used, o.share, flush)
    more = lips(o.lips, [n for n in o.portraits if (o.lips / f"{n}_ours.png").is_file()], 1.0) if o.lips else None
    red = np.round(np.asarray(rep.get("lips_beside_portraits", [0, 0, 0]), float) + (more if more is not None else 0), 4).tolist()
    if more is not None:
        print(f"[tone] lips: change by {more}, together {red}")
    white = np.exp(np.asarray(all_)) if all_ is not None else np.ones(3)
    if all_ is not None:
        print(f"[tone] all of the skin: times {white.round(3).tolist()}")
    louder = freckles(o.folder, o.portraits, o.sharp) if o.portraits and rep.get("freckle_takes") else None
    uneven = rough(o.folder, o.name, rep.get("pattern_beside_photograph"))
    if o.apply:
        if all_ is not None:
            rep["own_colour"], rep["white"] = (np.round(np.asarray(rep.get(k) or [1, 1, 1], float) * white, 4).tolist() for k in ("own_colour", "white"))
        if louder is not None:
            rep["freckle_takes"], rep["freckles_beside_portrait"] = (np.round(np.asarray(rep.get(k) or [1, 1, 1], float) * louder, 3).tolist() for k in ("freckle_takes", "freckles_beside_portrait"))
        if more is not None:
            rep["lip_tint"], rep["lips_beside_portraits"] = np.round(np.asarray(rep["lip_tint"], float) + more, 4).tolist(), red
        (HOME / o.skin / "skin.json").write_text(json.dumps(rep, indent=1))
        print(f"[tone] {o.skin} changed in place")
    if o.out:
        both = lambda k, by: np.round(np.asarray(rep.get(k) or [1, 1, 1], float) * (1 if o.apply or by is None else by), 4).tolist()
        o.out.write_text(json.dumps({"from": o.skin, "picture": o.name, "head": rep.get("head_beside_portraits", [0, 0, 0]), "white": both("white", white), "freckles": both("freckles_beside_portrait", louder), "parts": {n: np.round(v - v @ TO_Y, 4).tolist() for n, v in new.items() if n != "face"}, "along": down, "lips": red, "pattern": uneven, "palm": None if inner is None else np.round(inner - inner @ TO_Y, 4).tolist()}, indent=1))


if __name__ == "__main__":
    main()
