"""One head of hair, seen by the ten cameras of the turnaround, down to the single hair; and the same hair without the head.

    hair <person> views [--views front,west] [--seeds 0,1]                          the approved hair pictures drawn once more, sharp
    hair <person> missing [--views front_east,back_east,above,below] [--seeds 0,1]  views nobody has made yet, from the bald crop and the approved front
    hair <person> only [--views front,...] [--ways none,form]                       the hair alone, in front of plain grey or on a grey display head
    hair <person> keep hair_front=<draft> only_front=<draft> ...                    save the chosen ones in <person>/head and note which square of the photograph they cover
    hair <person> same <view>=<draft> ...                                           how far the hair alone is the hair of the picture with the head

Pictures are never bent: head/index.json says which square of the photograph each one covers.
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import PICTURES, ask, copy, crops, named, people
from . import queue_ as q
from .sharpen import figure
from .ways import SHOWN, SQUARE

# the pictures of the first order that show the approved head of hair
APPROVED = {"front": "hair_front", "front_west": "hair_left45", "west": "hair_left90", "east": "hair_right90", "back": "hair_back", "back_west": "hair_backleft45"}  # hair_above was taken from 75 degrees up, not from the turnaround's camera: made anew
WHERE = {"front": "straight from the front", "front_west": "from the front left at 45 degrees, the tip of the nose pointing to the left edge of the picture", "front_east": "from the front right at 45 degrees, the tip of the nose pointing to the right edge of the picture",
         "west": "in exact left profile, the nose pointing to the left edge of the picture", "east": "in exact right profile, the nose pointing to the right edge of the picture", "back": "straight from behind, only the back of the head, the hair and the shoulders in view, no face",
         "back_west": "from behind and the left at 135 degrees, the back of the head and the left ear in view, of the face only the edge of the left cheek", "back_east": "from behind and the right at 135 degrees, the back of the head and the right ear in view, of the face only the edge of the right cheek",
         "above": "from the front and above, looking down on the crown and the parting, the eyes hidden by the lowered lids", "below": "from the front and below, the camera at the height of the collarbones looking up at the chin, both nostrils in view"}
LOOK = people.Words("hair")
SINGLE = "Every strand is a single, fine, separate hair: hundreds of hairs lie side by side in each lock, some cross over, some lie loose on top; short new hairs stand up along the hairline and the parting, and single stray hairs curl away from the outline"
LENS = "105 mm macro lens at f/16, everything in sharp focus from the nearest strand to the farthest. Soft, even, neutral daylight from all around, plain white background. Natural colour."


def box(person: str, view: str) -> list[int]:
    x, y, s = json.loads((PICTURES / person / "refs/refs.json").read_text())[view]["box"]
    big = int(s * 1.25)
    return [x - (big - s) // 2, y + s - big, big]


def bald(person: str, view: str) -> str:
    """The bald crop of this view with room for hair; made here if the first round did not need it."""
    f = PICTURES / person / "refs" / f"{view}_wide.png"
    if not f.is_file():
        at = PICTURES / person / "refs/refs.json"
        info = json.loads(at.read_text())
        views, _ = crops.sources(person)
        img = crops.load(views[view])
        if view not in info:
            info[view] = {"from": named(views[view]), "box": crops.head_box(img), "image": list(img.shape[1::-1]), "skin before": None, "skin after": None}
            at.write_text(json.dumps(info, indent=1))
        im = crops.recolour(crops.cut(img, tuple(box(person, view))), info["front"]["skin before"], info["portrait"]["skin"], .5)
        Image.fromarray(im).save(f)
    return str(f.relative_to(PICTURES))


def job(person: str, view: str, kind: str, way: str, n: int, prompt: str, sources: list, opt: dict) -> dict:
    return {"name": f"{person}_{kind}_{view}_{way}" + (f"_s{n + 1}" if n else ""), "person": person, "folder": f"{person}/head/drafts", "study": "hair again", "answers": f"head/{kind}_{view}", "priority": int(opt.get("--priority", 0)), "order": int(opt.get("--order", 0)),
            "seed": ask.seed(f"{person}_{kind}_{view}", n), "base": None, "face": False, "prompt": prompt, "size": SQUARE, "sources": sources, "how": dict(SHOWN), "view": view, "box": box(person, view)}


def again(person: str, view: str, n: int, opt: dict) -> dict:
    """An approved picture once more."""
    w = LOOK[person]
    src = q.read(q.PICKS, {}).get(f"{person}_{APPROVED[view]}") or f"{person}/{person}_{APPROVED[view]}.png"
    t = (f"<Picture 1> is a soft photograph, without fine detail, of <Subject 1>: {w['who']}, seen {WHERE[view]}, with {w['hair']}.\n"
         f"The target image is the very same photograph in perfect focus and at very high resolution: a single sharp unretouched colour photograph of <Subject 1> at the same instant from the same camera, framed exactly as <Picture 1>. The outline of the hair, every lock, wave, curl and gap, the parting, the hairline, the head, the ears, the face and the T-shirt are exactly those of <Picture 1>, at the same place and size.\n"
         f"What the sharper lens reveals is the hair itself. {SINGLE}. {w['strands']}. {LENS}")
    return job(person, view, "hair", "M1", n, t, [{"file": src}], opt)


def missing(person: str, view: str, n: int, opt: dict) -> dict:
    w, picks = LOOK[person], q.read(q.PICKS, {})
    near = {"front_east": "front_west", "back_east": "back_west", "below": None}.get(view)
    src = [{"file": bald(person, view)}, {"file": picks[f"{person}_hair_front"]}] + ([{"file": f"{person}/{person}_{APPROVED[near]}.png"}] if near else [])
    other = f" <Picture 3> shows the same hair {WHERE[near].split(',')[0]} (it hangs the same way on this side)." if near else ""
    t = (f"<Picture 1> is <Subject 1>, {w['who']}, with bare scalp, seen {WHERE[view]} (the exact head shape and the exact position, size and angle of the head, ears, neck and shoulders in the frame stay unchanged; the bare scalp becomes covered with hair that lies on it without making the skull any larger). "
         f"<Picture 2> shows the hair of <Subject 1> from the front (the exact hair: colour, length, thickness, wave and parting; and the T-shirt).{other}\n"
         f"The target image is a single sharp unretouched colour photograph of <Subject 1>, head and shoulders, framed exactly as <Picture 1> and seen {WHERE[view]}, with that same hair: {w['hair']}. Face at rest, lips closed, wearing the plain mid-grey round-neck cotton T-shirt. {SINGLE}. {w['strands']}. {LENS}")
    return job(person, view, "hair", "new", n, t, src, opt)


ONLY = {"form": "The target image shows the very same head of hair, unchanged in every lock and at exactly the same place and size in the frame, sitting on a plain, smooth, matt mid-grey display form instead of on a person: a featureless grey egg-shaped head without eyes, brows, nose, mouth or ears, on a plain grey neck and shoulders of the same material. Every part of the form that the hair does not cover is one even mid-grey.",
        "none": "The target image shows the hair alone, cut out of the photograph: the very same head of hair, unchanged in every lock and at exactly the same place and size in the frame, hanging in front of a plain mid-grey background with nothing under it. Where the face, the ears, the neck and the T-shirt were, there is only the same plain mid-grey."}


def only(person: str, view: str, way: str, n: int, opt: dict) -> dict:
    w = LOOK[person]
    src = f"{person}/head/hair_{view}.png"
    if not (PICTURES / src).is_file():
        src = q.read(q.PICKS, {}).get(f"{person}_{APPROVED[view]}") or f"{person}/{person}_{APPROVED[view]}.png"
    t = (f"<Picture 1> is <Subject 1>, {w['who']}, seen {WHERE[view]}, with {w['hair']}.\n{ONLY[way]}\nA single sharp unretouched colour photograph from the same camera. {SINGLE}. {w['strands']}. {LENS.replace('plain white background', 'plain mid-grey background')}")
    return job(person, view, "only", way, n, t, [{"file": src}], opt)


def fine(a: np.ndarray, b: np.ndarray, M: np.ndarray, inside: np.ndarray, mm: float) -> tuple[np.ndarray, dict]:
    """Improve the fit `M` (picture to bald picture, both 2048 wide) with small windows on face, ears and neck that can be found again. Hair says nothing."""
    n, r, s = a.shape[0], 24, 30
    w = cv2.warpAffine(b, M, (n, n), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    pts, got = cv2.goodFeaturesToTrack(a, 300, .008, 16, mask=inside, blockSize=15), []
    for x, y in (pts[:, 0].astype(int) if pts is not None else []):
        if min(x, y) < r + s or max(x, y) >= n - r - s or a[y - r: y + r + 1, x - r: x + r + 1].std() < 4:
            continue
        c = cv2.matchTemplate(w[y - r - s: y + r + s + 1, x - r - s: x + r + s + 1], a[y - r: y + r + 1, x - r: x + r + 1], cv2.TM_CCOEFF_NORMED)
        _, best, _, (u, v) = cv2.minMaxLoc(c)
        if best > .84 and 0 < u < 2 * s and 0 < v < 2 * s:
            got.append([x, y, x + u - s, y + v - s])
    q_ = np.array(got, np.float32).reshape(-1, 4)
    if len(q_) < 6:
        return M, {"windows": len(q_)}
    D, ok = cv2.estimateAffinePartial2D(np.ascontiguousarray(q_[:, 2:]), np.ascontiguousarray(q_[:, :2]), method=cv2.RANSAC, ransacReprojThreshold=5)
    ok = ok[:, 0] > 0
    if D is None or ok.sum() < 6 or ok.mean() < .5 or abs(np.hypot(D[0, 0], D[1, 0]) - 1) > .03:
        return M, {"windows": len(q_), "agree": int(ok.sum())}
    e = np.hypot(*((q_[:, 2:] @ D[:, :2].T + D[:, 2]) - q_[:, :2]).T) * mm
    both = np.vstack([D, [0, 0, 1]]) @ np.vstack([M, [0, 0, 1]])
    return both[:2], {"windows": len(q_), "agree": int(ok.sum()), "off_mm": [round(float(np.percentile(e, p)), 2) for p in (50, 95)]}


def lies(person: str, view: str, made: np.ndarray, guess: np.ndarray | None) -> tuple[list[float], dict, np.ndarray | None]:
    """Which square of the photograph this picture covers. From the 478 face points where there is a face, else from the ear, else from its neighbours (`guess`)."""
    n = 2048
    bald_ = np.asarray(Image.open(PICTURES / bald(person, view)).convert("RGB").resize((n, n), Image.LANCZOS))
    small = np.asarray(Image.fromarray(made).resize((n, n), Image.LANCZOS))
    X, Y, S = box(person, view)
    info = json.loads((PICTURES / person / "parts/parts.json").read_text())["parts"]
    mm = S / n / info[f"head_{view}"]["px_per_mm"]
    a, b = (cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (0, 0), 2.5).astype(np.float32) for im in (bald_, small))
    pa, pb = crops.face(bald_), crops.face(small)
    seen: dict = {}
    if pa is not None and pb is not None and view not in ("west", "east") and not view.startswith("back"):
        M, _ = cv2.estimateAffinePartial2D(pb[:, :2].astype(np.float32).copy(), pa[:, :2].astype(np.float32).copy(), method=cv2.LMEDS)
        e = np.hypot(*((pb[:, :2] @ M[:, :2].T + M[:, 2]) - pa[:, :2]).T) * mm
        seen = {"by": "478 face points", "off_mm": [round(float(np.percentile(e, p)), 2) for p in (50, 95)]}
    else:
        M, seen = guess, {"by": "its neighbours: nothing of face or ear can be compared"}
        if view != "back" and guess is not None:  # the outline of the face against the white wall, between brow and chin, on the side the nose points to
            ear = max((info[f"{s}_ear_{view}"] for s in ("left", "right")), key=lambda e: e["seen"])
            k = n / S
            ex, top, low = (ear["box"][0] + ear["box"][2] / 2 - X) * k, (ear["box"][1] + ear["box"][2] * .2 - Y) * k, (ear["box"][1] + ear["box"][2] * 1.02 - Y) * k
            rim = lambda im: cv2.morphologyEx(figure(im).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            y, x = np.nonzero(rim(bald_))
            on = (y > top) & (y < low) & ((x < ex) if view.endswith("west") else (x > ex))
            p = np.c_[x, y][on].astype(np.float64)
            t = np.c_[np.nonzero(rim(small))[::-1]].astype(np.float64)
            tree, size, move = cKDTree(t), float(np.hypot(guess[0, 0], guess[1, 0])), guess[:, 2].copy()
            for _ in range(60):
                d, i = tree.query((p - move) / size)
                near = d <= np.percentile(d, 85)
                u, v = t[i[near]], p[near]
                um, vm = u.mean(0), v.mean(0)
                size = float(np.clip(((u - um) * (v - vm)).sum() / ((u - um) ** 2).sum(), size - .01, size + .01))
                move = vm - size * um
            d = tree.query((p - move) / size)[0] * size * mm
            if .9 < size < 1.15 and np.median(d) < 1.5:
                M, seen = np.array([[size, 0, move[0]], [0, size, move[1]]]), {"by": "outline of the face", "off_mm": [round(float(np.percentile(d, q_)), 2) for q_ in (50, 95)]}
    inside = cv2.erode(figure(bald_).astype(np.uint8), np.ones((9, 9), np.uint8))
    better, w = fine(a, b, M.astype(np.float64), inside, mm)
    if "off_mm" in w and not (view.startswith("back") and w["agree"] < 10) and ("off_mm" not in seen or w["off_mm"][0] < seen["off_mm"][0]):
        M = better
        seen = {"by": seen["by"] + ", then small windows on face, ears and neck", **w}
    size, turn = float(np.hypot(M[0, 0], M[1, 0])), float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    mid = M[:, :2] @ [n / 2, n / 2] + M[:, 2]  # its middle, so that the small turn that is left out does not shift it
    return [round(float(v), 1) for v in (X + (mid[0] - size * n / 2) * S / n, Y + (mid[1] - size * n / 2) * S / n, size * S)], {**seen, "turned_deg": round(turn, 2)}, M


def keep(person: str, picks: list[str]) -> None:
    """hair_<view>=<draft> or only_<view>=<draft>: into <person>/head, untouched, with the square of the photograph it covers."""
    at = PICTURES / person / "head/index.json"
    J, guess = q.read(q.JOBS, {}), []
    turn = ("front", "front_west", "front_east", "above", "below", "west", "east", "back_west", "back_east", "back")
    for p in sorted(picks, key=lambda t: turn.index(t.split("=")[0].split("_", 1)[1])):
        name, draft = p.split("=")
        kind, view = name.split("_", 1)
        j = J[draft]
        for tail in ("", "_half"):
            copy(PICTURES / j["folder"] / f"{draft}{tail}.png", PICTURES / person / "head" / f"{name}{tail}.png")
        made = np.asarray(Image.open(PICTURES / j["folder"] / f"{draft}.png").convert("RGB"))
        ix = json.loads(at.read_text())
        if kind == "hair":
            where, seen, M = lies(person, view, made, np.mean(guess, 0) if guess else None)
            if view not in ("above", "below", "back"):
                guess.append(M)
        else:  # drawn from the hair picture of this view, in the same frame
            where, seen = ix["hair"][view]["box"], {"by": "same frame as the picture with the head", **same_hair(person, view, draft)}
        ppmm = json.loads((PICTURES / person / "parts/parts.json").read_text())["parts"][f"head_{view}"]["px_per_mm"]
        ix.setdefault(kind, {})[view] = {"file": f"{person}/head/{name}.png", "from": f"workspace/joint/{people.workspace(person)}/views/{view}.png", "box": where, "mm_per_px": round(where[2] / ppmm / made.shape[0], 4), "placed": seen, "made_as": draft, "seed": j["seed"], "made_from": [x["file"] for x in j["sources"]]}
        ix["about_hair"] = "Hair pictures are untouched; `box` (left, top, side, in pixels of the view in `from`) is the square of the photograph they cover, found by laying face and ears over the bald ones. They are not framed like the bald pictures."
        at.write_text(json.dumps(ix, indent=1))
        print(name, where, seen, flush=True)


def hair_mask(im: np.ndarray) -> np.ndarray:
    """Where hair is, by its colour: strong in colour, or dark brown. Works for red hair; the picture must be about 1024 wide."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.5), cv2.COLOR_RGB2HSV).astype(int)
    m = ((hsv[..., 0] < 20) | (hsv[..., 0] > 172)) & (hsv[..., 1] > 130) & (hsv[..., 2] > 12)
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0


def same_hair(person: str, view: str, draft: str) -> dict:
    """How far the hair alone is the hair of the picture with the head (same frame): common area, and how far locks moved."""
    n = 1024
    a = np.asarray(Image.open(PICTURES / person / "head" / f"hair_{view}_half.png").convert("RGB").resize((n, n), Image.LANCZOS))
    j = q.read(q.JOBS, {})[draft]
    b = np.asarray(Image.open(PICTURES / j["folder"] / f"{draft}_half.png").convert("RGB").resize((n, n), Image.LANCZOS))
    ma, mb = hair_mask(a), hair_mask(b)
    ga, gb = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32) for im in (a, b))
    r, s, got, tried = 20, 14, [], 0
    for y in range(r + s, n - r - s, 24):
        for x in range(r + s, n - r - s, 24):
            if ma[y - r: y + r + 1, x - r: x + r + 1].mean() < .9:
                continue
            tried += 1
            c = cv2.matchTemplate(gb[y - r - s: y + r + s + 1, x - r - s: x + r + s + 1], ga[y - r: y + r + 1, x - r: x + r + 1], cv2.TM_CCOEFF_NORMED)
            _, best, _, (u, v) = cv2.minMaxLoc(c)
            if best > .5:
                got.append(np.hypot(u - s, v - s))
    mm = json.loads((PICTURES / person / "head/index.json").read_text())["hair"][view]["mm_per_px"] * 4
    return {"common_area": round(float((ma & mb).sum() / max((ma | mb).sum(), 1)), 3), "locks_found_again": round(len(got) / max(tried, 1), 2), "locks_moved_mm": [round(float(np.percentile(got, p)) * mm, 1) for p in (50, 95)] if got else None}


def main() -> None:
    a = sys.argv[1:]
    person, what = a[:2]
    if what == "same":
        for p in a[2:]:
            print(p, same_hair(person, *p.split("=")), flush=True)
        return None
    if what == "keep":
        return keep(person, a[2:])
    opt = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}
    seeds = [int(v) for v in opt.get("--seeds", "0").split(",")]
    if what == "views":
        out = [again(person, v, n, opt) for v in opt.get("--views", ",".join(APPROVED)).split(",") for n in seeds]
    elif what == "missing":
        out = [missing(person, v, n, opt) for v in opt.get("--views", "front_east,back_east,above,below").split(",") for n in seeds]
    else:
        out = [only(person, v, w, n, opt) for v in opt.get("--views", "front").split(",") for w in opt.get("--ways", "none").split(",") for n in seeds]
    print(q.add(out), "added:", " ".join(j["name"] for j in out))


if __name__ == "__main__":
    main()
