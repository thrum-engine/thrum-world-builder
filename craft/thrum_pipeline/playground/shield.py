"""The cover of the SFW view, put on by the server.

Pages used to lay boxes over a bare picture, each in its own way, and the picture itself was always sent. Now the one route that serves pictures asks here first, so no page can forget it.
`look(...)` says what a file shows: nothing that needs a cover, or boxes to paint black, or that nobody knows, and then the whole picture is coarsened. What is not known to be dressed counts as bare.
`covered(...)` gives a copy with the boxes painted into the pixels, kept in `.small/` beside the picture and taken away with it.

The dressed twin is always the better picture to look at. This is for the time until there is one, and for normals and depth, which never get one.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from . import small
from .casting_sheet import DRESSED

PICTURES = (".png", ".jpg", ".jpeg", ".webp")
HOW = 3  # raise it when the boxes are found in another way: older copies are then made again
ALL = "all"  # nothing is known about the picture: no part of it is shown sharp
CHEST, HIPS = (.155, .354), (.386, .600)  # bands over a standing figure, as shares of its height from the top. Measured on the cloth of 145 dressed sheets; between the two the waist stays visible, because the build is judged by it
BLACK = (12, 12, 14)
_busy = threading.Lock()
Box = tuple[float, float, float, float]  # left, top, right, bottom as shares of the picture


# ---------- where a figure has to be covered ----------

def _clip(b) -> Box:
    return tuple(float(min(1, max(0, v))) for v in b)


def _bands(on: np.ndarray, box: tuple[int, int, int, int], steep: bool = False) -> list[Box]:
    """Two boxes over one standing figure: `on` its pixels, `box` x, y, w, h. Seen steeply from above or below, heights say little, and one box covers the trunk."""
    H, W = on.shape
    x, y, w, h = box
    legs = np.flatnonzero(on[y + int(.62 * h): y + int(.72 * h), x: x + w].any(0))
    if steep or not len(legs):
        return [_clip((x / W, (y + .12 * h) / H, (x + w) / W, (y + .74 * h) / H))]
    a, b = x + legs[0], x + legs[-1] + 1
    more = .30 * (b - a) + .02 * h  # chest and hips are wider than the thighs, and from the side they stand out before and behind them
    left, right = (x, x + w) if w < .30 * h else (max(x, a - more), min(x + w, b + more))  # narrow: from the side
    return [_clip((left / W, (y + p * h) / H, right / W, (y + q * h) / H)) for p, q in (CHEST, HIPS)]


def _joints(rgb: np.ndarray) -> list[Box]:
    """The same two boxes from shoulders and hips, where a standing body is recognised; they hold when the head or the feet are cut off."""
    import cv2

    from .sheets import light

    k = 1024 / max(rgb.shape[:2])
    im = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    mp, find = light.pose_tool()
    got = find.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im)))
    if not got.pose_landmarks:
        return []
    p = np.array([[a.x, a.y] for a in got.pose_landmarks[0]])
    up, low = p[[11, 12]].mean(0), p[[23, 24]].mean(0)
    trunk = low[1] - up[1]
    if trunk < .08:  # lying, bent or not a body
        return []
    half = max(abs(p[11, 0] - p[12, 0]), abs(p[23, 0] - p[24, 0]), .35 * trunk * im.shape[0] / im.shape[1]) * .62
    return [_clip((up[0] - half, up[1] + .12 * trunk, up[0] + half, up[1] + .68 * trunk)), _clip((low[0] - half, low[1] - .28 * trunk, low[0] + half, low[1] + .42 * trunk))]


def _figure(rgb: np.ndarray, steep: bool = False, sure: bool = False) -> list[Box] | None:
    """One picture with one whole figure. `sure`: nobody has said that it is one, so it has to be found as such."""
    from . import casting_sheet as cast

    on, _, _ = cast._ground(rgb, 864)
    found = cast._islands(on)[1] if on.any() else []
    if len(found) > 1 or (sure and not found):
        return None
    big = found[0] if found else None
    joints = [] if steep else _joints(rgb)
    bands = _bands(on, big[1:], steep) if big and big[4] > .5 * on.shape[0] and big[3] < .98 * on.shape[1] else []
    return (bands + joints) or None


def _portrait(rgb: np.ndarray, at: tuple[int, int, int, int] | None = None) -> list[Box] | None:
    """A head with shoulders: everything from half a head below the chin is covered. A profile has no face that can be read, so there the whole lower part is."""
    from .sheets import checks

    H, W = rgb.shape[:2]
    x, y, w, h = at or (0, 0, W, H)
    part = rgb[y: y + h, x: x + w]
    try:
        face = checks.face(part)
    except Exception:  # noqa: BLE001  the reader is made for faces; anything else counts as unread
        face = None
    if face is None:
        return None
    q = face["points"]
    chin, tall = float(q[:, 1].max()), 1.35 * float(np.ptp(q[:, 1]))
    top = chin + .42 * tall
    return [] if top > .985 * h else [_clip((x / W, (y + top) / H, (x + w) / W, (y + h) / H))]


def _cast(rgb: np.ndarray) -> list[Box] | None:
    """A casting sheet: three whole figures and two portraits. The place of the chin is read in the portrait from the front and holds for the profile below it, drawn at the same size."""
    from . import casting_sheet as cast

    at = cast.fields(rgb)
    if at is None:
        return None
    on, _, k = cast._ground(rgb)
    label, _ = cast._islands(on)
    out: list[Box] = []
    for n in cast.WHOLE:
        x, y, w, h = (int(v * k) for v in at[n])
        mine = label[y + h // 3: y + h // 2, x: x + w]
        mine = np.bincount(mine[mine > 0]).argmax() if (mine > 0).any() else 0
        out += _bands(label == mine, (x, y, w, h))
    head = _portrait(rgb, at["head"])
    H, W = rgb.shape[:2]
    share = .62 if head is None else (head[0][1] * H - at["head"][1]) / at["head"][3] if head else 1.0
    for n in cast.HEADS:
        x, y, w, h = at[n]
        if share < .985:
            out.append(_clip((x / W, (y + share * h) / H, (x + w) / W, (y + h + .004 * H) / H)))
    return out


def _sheet(rgb: np.ndarray, said: dict) -> list[Box] | None:
    """A character sheet of the bare body: its order says where every figure stands, and the figure is looked for there."""
    from . import casting_sheet as cast

    H, W = rgb.shape[:2]
    out: list[Box] = []
    for f in said["fields"]:
        if f["group"] != "body":
            continue
        x, y, w, h = (round(f[n] * W / said["width"]) for n in ("x", "y", "w", "h"))
        part = rgb[y: y + h, x: x + w]
        on, _, _ = cast._ground(part, 512)
        big = max(cast._islands(on)[1], key=lambda b: b[3] * b[4], default=None) if on.any() else None
        if big and big[4] > .8 * on.shape[0]:
            got = _bands(on, big[1:])
        else:  # not where it should stand: the whole trunk of the place is covered
            got = [(0.0, .10, 1.0, .68)]
        out += [_clip(((x + a * w) / W, (y + b * h) / H, (x + c * w) / W, (y + d * h) / H)) for a, b, c, d in got]
    return out


# ---------- what a file shows ----------

def kind(rel: str, rec: Any = None) -> str:
    """'' needs no cover; otherwise how to look for what has to be covered. Told from where the studio itself puts its files and from the record of the picture."""
    p = Path(rel)
    top, name = p.parts[0], p.name
    if p.suffix.lower() not in PICTURES:
        return ""
    if top == "guides":
        return ""
    if top == "generations":
        if "crops" in p.parts:
            return "portrait"
        if rec is None:  # maps and leftovers: nobody knows what they show
            return ALL
        bare = rec.coverage_mode != "minimal_neutral_cover"  # a word such as "suit" in a prompt proves nothing
        if rec.framing == "portrait":
            return "portrait" if bare else ""
        if rec.framing == "casting_sheet":
            return "cast" if bare else "" if (rec.parent_id or rec.pair_id) else "cast"  # a dressed sheet is checked before it is kept
        return ("steep" if rec.view in ("above", "below") else "figure") if bare else "dressed"
    if top == "sheets" and len(p.parts) > 2:
        sheet = p.parts[1]
        if sheet == "cast" and p.parts[2].endswith(DRESSED):  # out of a dressed twin; that she is dressed is looked at again on every whole figure
            return "" if p.stem in ("head", "profile") else "dressed"
        if sheet == "cast":
            return "portrait" if p.stem in ("head", "profile") else "figure"
        if sheet == "shaved":
            return "portrait" if p.stem.startswith("from_") else ""  # drawn in a T-shirt, and then cut down to the head
        if sheet == "figure" or p.stem in ("her", "her_hair", "her_limbs"):
            return ALL
        if p.stem in ("her_head", "her_profile"):
            return "portrait"
        if sheet in ("hair", "hands_feet", "face", "expressions", "hair_close"):
            return ""
        if sheet == "body":
            if "_grey" in p.stem:
                return "" if not p.stem.endswith("_drawn") else ALL  # only written once everything is covered
            if "maps" in p.parts and name not in ("normal.png", "depth.png"):
                return "" if name.startswith("head_") else ALL
            return "sheet"
        if sheet == "skin":
            return "" if p.stem.startswith(("head", "face")) else ALL
        return ALL
    return "upload" if top == "refs" else ALL  # contact sheets, audits and the like show many figures at once


def _order_of(picture: Path) -> tuple[Path, dict]:
    """The picture a sheet, its normals or its depth were drawn as, and its order."""
    at = next(a for a in picture.parents if (a / "run.json").is_file())
    name = picture.parent.name if "maps" in picture.relative_to(at).parts else picture.stem
    for end in ("_look", "_best", "_layout", "_normal", "_depth", "_fabric", "_parts"):
        name = name.removesuffix(end)
    tried = re.sub(r"_try\d+$", "", name)
    if tried != name:  # one that failed its checks: of it there is only the copy that is looked at
        return picture, json.loads((at / f"order_{tried}.json").read_text())
    main = next(q for q in (at / f"{name}.png", at / f"{name}_best.png", at / f"{name}_look.jpg") if q.is_file())
    return main, json.loads((at / f"order_{name}.json").read_text())


def _find(picture: Path, how: str) -> list[Box] | str:
    from .sheets import cover

    if how == ALL:
        return ALL
    load = lambda p, w: np.asarray(Image.open(small.small(p, w)).convert("RGB"))
    if how == "sheet":
        main, said = _order_of(picture)
        got = _sheet(load(main, 2752), said)
    elif how == "cast":
        got = _cast(load(picture, 2752))
    elif how == "portrait":
        got = _portrait(load(picture, 1100))
    else:
        rgb = load(picture, 1100)
        if how == "dressed":
            try:
                on = cover.figure_covered(rgb)
                if min(on.values()) > .55:
                    return []
            except Exception:  # noqa: BLE001  not a figure on plain ground
                pass
        got = _figure(rgb, how == "steep", how == "upload")
    return ALL if got is None else got


def look(picture: Path, rel: str, rec: Any = None) -> list[Box] | str:
    """Boxes to cover, `ALL`, or an empty list when the picture can be shown as it is. Found once for every picture."""
    how = kind(rel, rec)
    if not how:
        return []
    st = picture.stat()
    said = {"how": f"{HOW}:{how}", "size": st.st_size, "time": st.st_mtime_ns}
    note = picture.parent / ".small" / f"{picture.name}.cover.json"
    if note.is_file():
        try:
            known = json.loads(note.read_text())
            if known["of"] == said:
                return known["boxes"]
        except (ValueError, KeyError):
            pass
    with _busy:
        try:
            boxes = _find(picture, how)
        except Exception:  # noqa: BLE001  whatever goes wrong, the picture stays covered
            boxes = ALL
    note.parent.mkdir(exist_ok=True)
    new = note.with_suffix(f".{threading.get_ident()}.new")
    new.write_text(json.dumps({"of": said, "boxes": boxes}))
    new.replace(note)
    return boxes


def paint(im: Image.Image, boxes: list[Box] | str) -> Image.Image:
    im = im.convert("RGB")
    if boxes == ALL:
        n = 14  # so few squares along the longer side that no shape is left
        k = n / max(im.size)
        return im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BOX).resize(im.size, Image.NEAREST)
    draw = ImageDraw.Draw(im)
    for a, b, c, d in boxes:
        draw.rectangle((int(a * im.width), int(b * im.height), int(np.ceil(c * im.width)), int(np.ceil(d * im.height))), fill=BLACK)
    return im


def covered(picture: Path, rel: str, rec: Any = None, width: int | None = None) -> Path | None:
    """A copy that may be shown, or nothing if the picture itself may be."""
    boxes = look(picture, rel, rec)
    if not boxes:
        return None
    src = small.small(picture, width) if width else picture
    mark = hashlib.sha256(json.dumps([boxes, picture.stat().st_mtime_ns, HOW]).encode()).hexdigest()[:10]
    out = picture.parent / ".small" / f"{picture.name}.cover-{mark}.{width or 'full'}.jpg"
    if not out.is_file():
        new = out.with_suffix(f".{threading.get_ident()}.new")
        with Image.open(src) as im:
            paint(im, boxes).save(new, "JPEG", quality=92, subsampling=0)
        new.replace(out)
    return out
