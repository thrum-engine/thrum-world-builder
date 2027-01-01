"""The casting sheet: a character is cast as one picture with five photographs of the same person.

At the left, over the full height, the whole figure from the front, from the left side and from behind; at the right, one above the other, a large portrait from the front and one in profile.
Words can then say what a front view never shows, a plait down the back or the line of the nose, and the sheets get everything they need from one moment: the build from three sides, the
face and the profile at the size in which the model reads a reference.

The layout was found by trying (31 December 2026, a woman and a man, nine rolls with even light): every roll had its five photographs in place, the figures equal in height to half a percent, and
the face of the small figure is the face of the portrait. Portraits first, four in a row or two rows of three worked as well, but cut the hair off or made the figures half as large.

How large: 11008 x 5504, 61 megapixels, where the model draws best: single lashes and lip lines are there, one pixel is .13 mm on a portrait and .33 mm on a whole figure. Below 20 eyes and skin get
coarse, at 100 patterns show. The same words and seed at another size are another person, so a character is chosen at this size and a draft only shows whether the words are right.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import sheet_casting as single

FRAMING = "casting_sheet"
DRESSED = "-grey"  # the end of the name of a folder with the photographs of a dressed twin
TIER = "master"  # the size a character is chosen and locked at; a draft only shows whether the words are right, because another size is another person
NAMES = ("front", "side", "back", "head", "profile")
WHOLE, HEADS = NAMES[:3], NAMES[3:]
LABELS = {"front": "the whole figure from the front", "side": "the whole figure from the left side", "back": "the whole figure from behind", "head": "the portrait from the front", "profile": "the portrait in profile"}
LAYOUT = ("A character sheet: five studio photographs of the same {person} in one picture. On the left, side by side over the full height of the picture, three times {their} whole figure from head to toe, "
          "all of the same size and standing on the same line: first seen from the front, then exactly from {their} left side in profile, facing the left edge of the picture, then from behind. On the right, one above the other, two large "
          "portraits of {their} head and shoulders: above from the front, looking into the camera, below exactly from {their} left side in profile, facing the left edge of the picture. Every photograph shows {them} complete with white space "
          "around {them}. In all of them {they} {stand} upright and symmetric, arms straight and held a little away from the body, fingers apart, bare feet a hip's width apart, head level, calm neutral expression.")
OPTICS = ("Shot on a medium-format camera with an 85 mm lens at waist height, several metres away, sharp from front to back. All photographs are taken at the same moment inside a round white tent that "
          "glows evenly from all sides, like under a white overcast sky: the left and the right half of {their} face and body are equally bright. Plain white background without anything in it, no lettering.")
WHO = {"female": dict(person="woman", they="she", stand="stands", their="her", them="her"), "male": dict(person="man", they="he", stand="stands", their="his", them="him")}
ANYBODY = dict(person="person", they="they", stand="stand", their="their", them="them")


def layout(frame: str) -> str:
    return LAYOUT.format(**WHO.get(frame, ANYBODY))


def optics(frame: str) -> str:
    return OPTICS.format(**WHO.get(frame, ANYBODY))


# ---------- where the photographs are ----------

def _ground(rgb: np.ndarray, tall: int = 864):
    """What stands on the ground, the colour of the ground everywhere, both small, and how small.

    The ground is white paper, but it may darken towards the floor, and every photograph has a ground of its own. So it is followed from the edges of the picture inwards in small steps:
    a floor grows darker slowly, a figure begins at once."""
    import cv2

    k = tall / rgb.shape[0]
    small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    way = np.ones((h + 2, w + 2), np.uint8)
    way[1:-1, 1:-1] = ~((lab[..., 0] > 72) & (np.hypot(lab[..., 1], lab[..., 2]) < 5))  # 0: light and without colour, so it may be ground
    calm, step = cv2.medianBlur(small, 3), (2, 2, 2)
    edge = [(x, y) for x in range(0, w, 6) for y in (0, h - 1)] + [(x, y) for y in range(0, h, 6) for x in (0, w - 1)]
    for x, y in edge:
        if not way[y + 1, x + 1]:
            cv2.floodFill(calm, way, (x, y), 0, step, step, 4 | cv2.FLOODFILL_MASK_ONLY | (2 << 8))
    reached = way[1:-1, 1:-1] == 2
    if reached.mean() < .1:  # no white ground at all
        reached = way[1:-1, 1:-1] == 0
    ground = np.full(small.shape, np.median(small[: tall // 100].reshape(-1, 3), 0), np.float32)
    for far in (90, 30):  # from what is around; nearer is better, where there is any
        much = cv2.GaussianBlur(reached.astype(np.float32), (0, 0), far)
        near = cv2.GaussianBlur(small.astype(np.float32) * reached[..., None], (0, 0), far) / np.maximum(much, 1e-6)[..., None]
        ground = np.where(much[..., None] > .02, near, ground).astype(np.float32)
    apart = np.linalg.norm(lab - cv2.cvtColor(ground / 255, cv2.COLOR_RGB2LAB), axis=2) > 7  # ground also shows between an arm and the body
    on = cv2.morphologyEx((apart & ~reached).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return on, ground, k


def _islands(on: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int, int]]]:
    """What stands by itself on the ground, large things only: number, x, y, width, height. Two portraits that touch where one ends and the other begins are cut there."""
    import cv2

    h = on.shape[0]
    n, label, stats, _ = cv2.connectedComponentsWithStats(on)
    big = [i for i in range(1, n) if stats[i][3] > .3 * h and stats[i][4] > .01 * on.size]
    right = [i for i in big if stats[i][0] + stats[i][2] / 2 > .62 * on.shape[1] and stats[i][3] > .8 * h]
    for i in right:  # two portraits in one
        rows = (label == i).sum(1).astype(float)
        mid = slice(int(.4 * h), int(.62 * h))
        y = mid.start + int(np.argmin(rows[mid]))
        if rows[y] < .45 * max(rows[:y].max(), rows[y:].max()):
            n += 1
            label[y + 1:][label[y + 1:] == i] = n - 1
            label[y][label[y] == i] = 0
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero(label == i) if (i in big or i >= len(stats)) else ((), ())
        if len(ys):
            out.append((i, int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1))
    return label, out


def tier(quality: str) -> str:
    """There are two sizes; older names of sizes mean one of them."""
    return "draft" if quality in ("draft", "sketch") else TIER


def fields(rgb: np.ndarray) -> dict[str, tuple[int, int, int, int]] | None:
    """Name of a photograph -> x, y, width, height of what it shows, in pixels of the picture; nothing if there are not these five."""
    on, _, k = _ground(rgb)
    big = [tuple(int(round(v / k)) for v in b[1:]) for b in _islands(on)[1]]
    whole = sorted(b for b in big if b[3] > .8 * rgb.shape[0])
    heads = sorted((b for b in big if b[3] <= .66 * rgb.shape[0]), key=lambda b: b[1])
    if len(big) != 5 or len(whole) != 3 or len(heads) != 2 or whole[2][0] + whole[2][2] / 2 > min(h[0] + h[2] / 2 for h in heads):
        return None
    return dict(zip(NAMES, whole + heads))


def _plain(part: np.ndarray, on: np.ndarray, ground: np.ndarray, k: float, corner: tuple[int, int], paper: np.ndarray) -> np.ndarray:
    """A piece of the picture with one colour of ground instead of a floor that darkens. The figure stays as it is; at its rim the ground that shines through is changed with it."""
    import cv2

    H, W = part.shape[:2]
    at = np.float32([[k, 0, (corner[0] + .5) * k - .5], [0, k, (corner[1] + .5) * k - .5]])
    from_small = lambda a: cv2.warpAffine(a.astype(np.float32), at, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    lift = paper.astype(np.float32) - from_small(ground)
    if np.abs(lift).max() < 2:
        return part
    outside = from_small(cv2.GaussianBlur(1 - cv2.erode(on, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.0))
    away = np.abs(part.astype(np.float32) - (paper - lift)).max(2)
    much = np.clip(1 - (away - 6) / 48, 0, 1) * outside
    return np.clip(part + lift * much[..., None], 0, 255).round().astype(np.uint8)


def cut(rgb: np.ndarray, at: dict[str, tuple[int, int, int, int]], name: str) -> np.ndarray:
    """One of the five photographs by itself on plain paper, with room around it. What reaches in from the one beside it is painted over."""
    import cv2

    on, ground, k = _ground(rgb)
    label = _islands(on)[0]
    x, y, w, h = at[name]
    pad = round(.03 * h)
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(rgb.shape[1], x + w + pad), min(rgb.shape[0], y + h + (pad if name in WHOLE else 0))
    part = rgb[y0:y1, x0:x1].copy()
    paper = np.median(rgb[: max(4, rgb.shape[0] // 100)].reshape(-1, 3), 0).astype(np.uint8)
    part = _plain(part, on, ground, k, (x0, y0), paper)
    here = label[int(y0 * k): int(np.ceil(y1 * k)), int(x0 * k): int(np.ceil(x1 * k))]
    inside = here[int((y - y0) * k): int((y - y0 + h) * k), int((x - x0) * k): int((x - x0 + w) * k)]
    mine = np.bincount(inside[inside > 0]).argmax()
    others = cv2.dilate(((here > 0) & (here != mine)).astype(np.uint8), np.ones((5, 5), np.uint8))
    big = [i for i in np.unique(here[(here > 0) & (here != mine)]) if (label == i).sum() > .005 * label.size]
    others &= cv2.dilate(np.isin(here, big).astype(np.uint8), np.ones((5, 5), np.uint8))
    part[cv2.resize(others, part.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0] = paper
    if name in WHOLE:  # upright like every picture of a whole figure, 2 to 3, with the same room above and below
        tall = h + 2 * pad
        out = np.empty((tall, max(part.shape[1] + 2 * pad, round(tall * 2 / 3)), 3), np.uint8)
        top = pad - (y - y0)
    else:
        side = max(part.shape[:2])
        out = np.empty((side, side, 3), np.uint8)
        top = side - part.shape[0]
    out[:] = paper
    left = (out.shape[1] - part.shape[1]) // 2
    out[top: top + part.shape[0], left: left + part.shape[1]] = part[: out.shape[0] - top]
    return out


def whole_in_the_picture(rgb: np.ndarray, at: dict[str, tuple[int, int, int, int]]) -> bool:
    """No figure touches the edge of the picture."""
    H, W = rgb.shape[:2]
    least = .002 * H
    return all(x > least and y > least and x + w < W - least and y + h < H - least for x, y, w, h in (at[n] for n in WHOLE))


def cut_all(picture: Path, folder: Path) -> dict[str, Path]:
    """The five photographs as files of their own, made once for a picture."""
    from PIL import Image

    out = {n: folder / f"{n}.png" for n in NAMES}
    stamp, said = folder / "from.json", {"picture": str(picture), "size": picture.stat().st_size, "how": 2}
    if stamp.is_file() and json.loads(stamp.read_text()) == said and all(p.is_file() for p in out.values()):
        return out
    rgb = np.asarray(Image.open(picture).convert("RGB"))
    at = fields(rgb)
    if at is None:
        raise RuntimeError("The five photographs of the casting sheet could not be told apart.")
    folder.mkdir(parents=True, exist_ok=True)
    for name, path in out.items():
        Image.fromarray(cut(rgb, at, name)).save(path, compress_level=3)
    stamp.write_text(json.dumps(said))
    return out


# ---------- is a roll one that the sheets can be drawn from? ----------

LIMITS = {"height": .02, "line": .015, "person": .50}


def read(picture: str | Path) -> dict[str, Any]:
    """Like `sheet_casting.read`, for a casting sheet: some seconds on the Mac, no card."""
    from .sheets import checks, light as lamp

    items: list[dict[str, Any]] = []

    def say(id_: str, title: str, ok: bool, meaning: str, short: str) -> None:
        items.append({"id": id_, "title": title, "ok": bool(ok), "meaning": meaning, "short": short})

    with single._reading:
        rgb = checks.load(picture)
        nothing = {"left_right": None, "top_down": None, "blown": None}
        at = fields(rgb)
        if at is None:
            say("layout", "Five photographs", False, "The picture does not show the five photographs apart from each other: three whole figures and two portraits. Two of them touch, or one is missing.", "Photographs not apart")
            return single.done(items, nothing, None)
        say("layout", "Five photographs", True, "Front, left side and back as whole figures, and two portraits.", "Five photographs")
        tall = [at[n][3] for n in WHOLE]
        foot = [at[n][1] + at[n][3] for n in WHOLE]
        same = np.ptp(tall) < LIMITS["height"] * max(tall) and np.ptp(foot) < LIMITS["line"] * max(tall)
        say("size", "One size", same, f"The three figures are equally tall to {100 * np.ptp(tall) / max(tall):.1f} %." if same else
            "The three figures differ in size or do not stand on one line, so their proportions cannot be read together.", "One size" if same else "Figures differ in size")
        inside = whole_in_the_picture(rgb, at)
        say("edge", "Nothing cut off", inside, "All three figures are whole." if inside else "A figure touches the edge of the picture, so a hand, the head or the feet may be cut off.", "Nothing cut off" if inside else "Cut off")
        seen: dict[str, str] = {}
        ways = turns(rgb, at, checks, seen)
        say("sides", "Seen from three sides", not ways, "The figures and the portraits are seen from where they should be." if not ways else " ".join(ways), "Three sides" if not ways else "Wrong side shown")
        large, front = cut(rgb, at, "head"), cut(rgb, at, "front")
        shone, below = lamp.reading(large), lamp.reading(front)
        if shone["left_right"] is None:
            say("light", "Even light", False, shone["meaning"], "No face from the front")
            return single.done(items, shone, None)
        worst = max((shone, below), key=lambda s: abs(s["left_right"] or 0))
        lamps = abs(worst["left_right"]) > lamp.LIMIT["left_right"]
        side = "left" if worst["left_right"] < 0 else "right"
        ok = shone["ok"] and (below["ok"] or below["left_right"] is None)
        say("light", "Even light", ok, (shone if not shone["ok"] else below if not below["ok"] else shone)["meaning"], f"Lamp from the {side}" if lamps else "Uneven from top to bottom" if not ok else "Even light")
        face = checks.face(large)
        x, y, size = checks.head_box(front)
        like = float(_print(face) @ _print(checks.face(front[y:y + size, x:x + size])))
        say("person", "One person", like >= LIMITS["person"], "The figure and the portrait show the same face." if like >= LIMITS["person"] else "The face of the figure is not the face of the portrait.",
            "One person" if like >= LIMITS["person"] else "Two different faces")
        single.stands(front, face["yaw"], lamp, say)
        head = round(1.35 * float(np.ptp(face["points"][:, 1])))
    out = single.done(items, shone, head)
    out["fields"], out["shows"] = {n: list(b) for n, b in at.items()}, seen
    return out


def portrait_png(picture: bytes, fields_: dict[str, list[int]]) -> bytes | None:
    """The large portrait, as the face for cards and references."""
    import io

    from PIL import Image

    with Image.open(io.BytesIO(picture)) as im:
        rgb = np.asarray(im.convert("RGB"))
    face = Image.fromarray(cut(rgb, {n: tuple(b) for n, b in fields_.items()}, "head"))
    face.thumbnail((1024, 1024), Image.LANCZOS)
    out = io.BytesIO()
    face.save(out, "PNG")
    return out.getvalue()


# ---------- the dressed twin ----------

DRESS_SIZE = (3456, 1728)  # only the clothing is taken from it, and that has no fine detail to lose
DRESS = ("<Picture 1> is a sheet of five studio photographs of <Subject 1>.\n"
         "The target image is the same sheet, photograph for photograph, with one thing added: in all of them {they} {wear}s {what}. "
         "The face, the hair, the skin, the poses, the light, the places and the sizes of all photographs stay as they are in <Picture 1>. Plain white background.")


def dress_words(frame: str) -> str:
    who = WHO.get(frame, ANYBODY)
    text = DRESS.format(they=who["they"], wear="wear", what=single.WEAR_HE if frame == "male" else single.WEAR)
    return text if who["they"] != "they" else text.replace("they wears", "they wear")


def dressed(bare: Path, drawn: bytes, frame: str) -> bytes:
    """The bare sheet with the clothing of the drawn one on it. Only the clothing is taken: a drawing of a drawing has other skin, and this one is there to be looked at."""
    import io

    from PIL import Image

    from .sheets import grey

    with Image.open(io.BytesIO(drawn)) as im:
        put = np.asarray(im.convert("RGB"))
    with Image.open(bare) as im:
        rgb = np.asarray(im.convert("RGB"))
    at = fields(rgb)
    if at is None:
        raise RuntimeError("The grey version needs a sheet with its five photographs side by side.")
    on, ground, k = _ground(put)
    put = _plain(put, on, ground, k, (0, 0), np.median(put[: max(4, put.shape[0] // 100)].reshape(-1, 3), 0).astype(np.uint8))  # a grey floor is not cloth
    got = grey.dress(rgb, put, {n: at[n] for n in WHOLE}, chest=frame != "male")
    if got is None:
        raise RuntimeError("The clothing did not come out on all three figures. Make the grey version again.")
    out = io.BytesIO()
    Image.fromarray(got).save(out, "PNG", compress_level=3)
    return out.getvalue()


def _print(face: dict) -> np.ndarray:
    v = np.asarray(face["who"], float).ravel()
    return v / np.linalg.norm(v)


def turns(rgb: np.ndarray, at: dict, checks: Any, seen: dict[str, str]) -> list[str]:
    """What is seen from a wrong side, in sentences: a face shows from the front, half of it from the side, none from behind. `seen` is told which side a profile shows."""
    import cv2

    from .sheets.parts import IS

    out = []
    for name in NAMES:
        im = cut(rgb, at, name)
        k = 1024 / im.shape[0]
        labels = checks.reader().read(cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), fine=False)
        y, x = np.nonzero(labels == IS["face_neck"])
        hy, hx = np.nonzero(np.isin(labels, [IS["face_neck"], IS["hair"]]))
        share = len(x) / max(1, len(hx))
        if name == "back":  # with short hair the neck shows, in the middle; a face shows at one side, or as a face
            y0, tall = hy.min(), int(.17 * labels.shape[0])
            x0 = int(hx.mean()) - tall // 2
            box = [int(v / k) for v in (max(y0 - tall // 8, 0), y0 + tall, max(x0, 0), x0 + tall)]
            if share > .12 and (abs(x.mean() - hx.mean()) > .1 * np.ptp(hx) or checks.face(im[box[0]:box[1], box[2]:box[3]])):
                out.append("The third figure is not seen from behind.")
        elif name in ("side", "profile"):
            if not len(x) or abs(x.mean() - hx.mean()) < .02 * np.ptp(hx):
                out.append(f"{'The second figure' if name == 'side' else 'The lower portrait'} is not in profile.")
            else:
                seen[name] = "left" if x.mean() < hx.mean() else "right"
        elif share < .15:
            out.append(f"{'The first figure' if name == 'front' else 'The upper portrait'} does not show the face.")
    return out
