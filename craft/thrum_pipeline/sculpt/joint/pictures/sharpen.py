"""Draw every part of a turnaround again, sharp, without moving anything: the crop of the photograph is shown to the model, and a picture of 16 megapixels is drawn from nothing
(ways.SHOWN). What is finer than the photograph's own pixels is new, everything else stays.

    sharpen start <joint workspace> --person <name> [--parts head,left_ear] [--views front,west] [--set sharp] [--seed 0] [--priority 0] [--order 0]
    sharpen check --person <name> [--set sharp]        measure how far what has come back lies from its photograph

Boxes and masks come from bodyparts.py. Limbs are cut out alone on white, so nobody has to look at a whole figure. Results: <person>/<set>/<part>_<view>.png and index.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import PICTURES, ask, crops, found, people
from . import queue_ as q
from .ways import SHOWN, SQUARE

ABOUT = people.Words("sharpen")
FROM = {"front": "straight from the front", "front_west": "from the front and {left}", "front_east": "from the front and {right}", "west": "exactly from the side, from {left}", "east": "exactly from the side, from {right}",
        "back_west": "from behind and {left}", "back_east": "from behind and {right}", "back": "straight from behind", "above": "from the front and above", "below": "from the front and below"}

# What each part looks like up close: only forms, no colour marks, because marks would differ from picture to picture.
FORM = {
    "head": "the bald, smoothly shaved head of {who}, with bare neck, in front of a plain white background. {face} Both ears are drawn sharply: the rolled outer rim, the fork of the inner ridge, the deep bowl, the small flap in front of the opening and the soft lobe. Clear edges of the lids, single lashes, single hairs in the brows, fine lines in the lips, visible pores, the finest creases of the skin",
    # nothing of the face may be named where none of it can be seen, or it gets drawn on the back of the head
    "head_back": "the back of the bald, smoothly shaved head and the bare nape of {who}, in front of a plain white background. Only the round back of the skull, the backs of the ears and the neck can be seen. The backs of the ears are drawn sharply: the edge of the rolled rim, the smooth curved shell, the soft lobe and the deep crease where the ear meets the head. The soft ridge at the base of the skull, the hollow and the two cords of the nape, fine creases across the neck, the faint shadow of shaved hair, visible pores",
    "ear": "the ear of {who}, with the bare skin of the shaved head around it. The ear is sharp in every fold: the thin rolled outer rim with its crisp shadow underneath, the flat groove inside it, the forked inner ridge, the deep dark bowl with the opening of the ear, the small firm flap in front of the opening and the small bump opposite it, the soft lobe and the clear crease where the ear meets the head",
    "neck": "the bare neck and collarbones of {who}, in front of a plain white background: the two cords of the neck, the hollow between the collarbones, the clear edges of the collarbones, fine lines across the neck",
    "nape": "the bare nape and the back of the shoulders of {who}, in front of a plain white background: the cords of the neck, the small bump of the lowest neck bone, the edge of the muscle that runs down to the shoulders",
    "upper_arm": "the bare upper arm of {who}. Everything beside the arm is one plain, smooth, heather-grey cotton cloth, exactly where <Picture 1> is grey, and behind it is a plain white background: the long round of the arm, the soft line between its muscles, the edge of the cloth",
    "elbow": "the bare elbow of {who} from behind, cut out in front of a plain white background: the point of the elbow with its loose, finely creased skin, the shallow dimple beside it",
    "forearm": "the bare forearm and wrist of {who}, cut out in front of a plain white background: the long soft muscles, the fine creases across the wrist, the round end of the bone on the little-finger side{veins}",
    "hand": "the bare hand of {who}, cut out in front of a plain white background: every finger apart, the creases across every joint, the lines of the palm or the small folds over the knuckles, short clean natural nails with their cuticles where nails can be seen{veins}",
    "knee": "the bare knee of {who}, cut out in front of a plain white background: the soft round of the kneecap, the shallow hollows beside it, the small folds of skin above it",
    # a part looks different from its other side, and whatever is named gets drawn, so only what this camera sees may be named
    "elbow_in": "the inside of the bare elbow of {who}, cut out in front of a plain white background: smooth, soft skin over the crook of the arm with at most one or two faint fine folds. The point of the elbow is on the far side and cannot be seen",
    "knee_back": "the back of the bare knee of {who}, cut out in front of a plain white background: smooth skin over the soft, shallow hollow of the knee with one faint fine crease",
    "shin": "the bare lower leg of {who}, cut out in front of a plain white background: the long straight edge of the shin bone, the two heads of the calf muscle, the tendon above the heel, the ankle bones",
    "foot": "the bare foot of {who}, cut out in front of a plain white background: five separate toes with clear dark gaps between them, short clean natural toenails with their cuticles where nails can be seen, folds over every toe joint, tendons on the instep, the ankle bones, the edge of the sole",
}
# Bones whose skin may show in the crop of each part; the rest of the figure is left white.
LEAST_MM = 200  # the normal predictor is 2 to 7 degrees worse on crops that show less
SHOW = {"head": None, "ear": None, "neck": None, "nape": None, "upper_arm": ("arm", "elbow"), "elbow": ("arm", "elbow"), "forearm": ("arm", "elbow", "hand"), "hand": ("elbow", "hand"),
        "knee": ("leg", "knee"), "shin": ("leg", "knee", "foot", "toe_base"), "foot": ("knee", "foot", "toe_base")}


def kind(part: str) -> str:
    return part.split("_", 1)[1] if part.split("_")[0] in ("left", "right") else part


def subject(person: str, part: str, view: str) -> str:
    """What this part looks like up close from this side."""
    a, k = ABOUT[person], kind(part)
    behind = view.startswith("back")
    name = {"neck": "nape" if behind else k, "head": "head_back" if behind else k, "elbow": k if behind else "elbow_in", "knee": "knee_back" if behind else k}.get(k, k)
    eyes = "eyes open and looking straight ahead" if view != "above" else "the upper lids lowered almost completely, exactly as in <Picture 1>, so that no iris can be seen, the lashes pointing down"
    text = FORM[name].format(who=a["who"], veins=a["veins"], face=f"The face is at rest, lips closed, {eyes}, with {a['brow']}." if k == "head" else "")
    if k == "foot" and view not in ("front", "back", "above", "below"):  # the two sides of a foot are easily confused
        inner = part.startswith("left") == view.endswith("east")
        text += (". The inner side of the foot faces the camera: the big toe is nearest and the hollow of the arch can be seen" if inner else ". The outer side of the foot faces the camera: the little toe is nearest and the outer edge of the sole can be seen")
    return text


def guided_words(person: str, part: str, view: str) -> str:
    a, k = ABOUT[person], kind(part)
    seen = FROM[view].format(left=f"{a['s']} left side", right=f"{a['s']} right side")
    thing = {"head": "head", "neck": "neck", "nape": "neck"}.get(k, f"{part.split('_')[0]} {k.replace('_', ' ')}")
    return (f"<Picture 1> is a small, blurred, low-resolution photograph of <Subject 1>: the {thing} of {a['who']}, seen {seen}.\n"
            f"The target image is the very same photograph in perfect focus and at very high resolution: a single sharp unretouched colour photograph of the same {thing} at the same instant from the same camera, framed exactly as <Picture 1>. "
            f"The camera angle, the outline, every proportion, the place and depth of every fold, edge and hollow, and the position and size of the {thing} in the frame are exactly those of <Picture 1>. No form is deeper, harder or more swollen than it is there, and the light falls as it does there.\n"
            f"What the sharper lens reveals is the real surface: {subject(person, part, view)}. {a['skin'][0].upper() + a['skin'][1:]}, dry and matte, bare, without make-up, even in colour, without freckles or spots, with visible pores and the finest skin lines. "
            f"120 mm macro lens at f/16, everything in sharp focus from edge to edge. Soft, even, neutral daylight, natural colour, plain white background.")


def colour(person: str, view: str) -> tuple | None:
    """The skin colour this view was drawn with, and the one of the person's portrait."""
    f = PICTURES / person / "refs/refs.json"
    if not f.is_file():
        return None
    r = json.loads(f.read_text())
    return (r.get(view, {}).get("skin before") or r["front"]["skin before"], r["portrait"]["skin"])


def crop(person: str, ws: Path, part: str, view: str, out: Path) -> dict:
    """The start picture: the part's box of the photograph as it is, with whatever is not wanted painted white."""
    info = json.loads((PICTURES / person / "parts/parts.json").read_text())
    p = info["parts"][f"{part}_{view}"]
    x, y, n = p["box"]
    if part == "head":  # with the neck down to the collarbones: 330 mm, 0.08 mm to a pixel of the finished picture
        wide = round(330 * p["px_per_mm"])
        x, y, n = x + (n - wide) // 2, y - (4 if view != "above" else (wide - n) // 2 if wide > n else 0), max(wide, n)
        x = x if n == wide else p["box"][0]
    least = round(LEAST_MM * p["px_per_mm"])
    if kind(part) == "neck":  # from under the chin to just below the collarbones, nothing lower
        low = info["collarbones"][view] + round(28 * p["px_per_mm"])
        x, n = x + (n - least) // 2, least
        y = low - n
    elif n < least:  # normals need to see enough of the body around the part
        x, y, n = x - (least - n) // 2, y - (least - n) // 2, least
    rgb = np.asarray(Image.open(ws / "views" / f"{view}.png").convert("RGB"))
    pad = lambda a, v: np.pad(a, ((n, n), (n, n)) + (((0, 0),) if a.ndim == 3 else ()), constant_values=v)[y + n: y + 2 * n, x + n: x + 2 * n]
    cut = pad(rgb, 250)
    allow = SHOW[kind(part)]
    if kind(part) == "head" and view in ("above", "below"):
        allow = ("head", "neck")
    if allow:
        side = part.split("_")[0]
        bones = info["bones"]
        lab = pad(cv2.imread(str(PICTURES / person / "parts" / f"_{view}_bones.png"), cv2.IMREAD_GRAYSCALE), 0)
        ok = [1 + i for i, b in enumerate(bones) if (b in ("head", "neck", "left_eye", "right_eye") if part == "head" else b.startswith(side + "_") and any(b == f"{side}_{w}" or (w == "hand" and b.startswith(f"{side}_hand")) for w in allow))]
        mine = np.isin(lab, ok)
        keep = cv2.dilate(mine.astype(np.uint8), np.ones((5, 5), np.uint8)) * (1 - ((lab > 0) & ~mine))  # with the soft rim of the outline, without the neighbours
        cut_edge = cv2.dilate(((lab > 0) & ~mine).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0  # where the part was cut from its neighbour: a smooth line instead of triangles
        smooth = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 6) > .5
        keep = np.where(cut_edge, smooth, keep > 0).astype(np.float32)
        keep = cv2.GaussianBlur(keep, (0, 0), 1.0)[..., None]
        beside = np.full(3, 250.0, np.float32)
        if kind(part) == "upper_arm":  # a cut-out arm invites the model to draw the rest of the body, bare. So the whole side towards the body is one flat grey
            # cloth: nothing of the photograph goes into it, neither light nor the outline of the body, only on which side of the arm the body is.
            other = ((lab > 0) & ~mine).astype(np.uint8)
            far = lambda m_: cv2.distanceTransform(1 - m_, cv2.DIST_L2, 5)
            cloth = (far(other) < far(mine.astype(np.uint8)) - 1).astype(np.uint8)
            hull = cv2.convexHull(np.argwhere(cloth > 0)[:, ::-1].astype(np.int32)) if cloth.any() else None
            if hull is not None:
                cloth = cv2.fillConvexPoly(np.zeros_like(cloth), hull, 1) * (far(mine.astype(np.uint8)) > 1).astype(np.uint8) * (cloth | (far(mine.astype(np.uint8)) > 14)).astype(np.uint8)
            cloth = cloth | ((far(other) < 5) & (far(mine.astype(np.uint8)) < 22)).astype(np.uint8)  # it touches the arm along the cut
            cloth = cv2.GaussianBlur(cloth.astype(np.float32), (0, 0), 1.0)[..., None]
            beside = 250 * (1 - cloth) + np.array([154, 155, 159], np.float32) * cloth
        cut = (cut * keep + beside * (1 - keep)).round().clip(0, 255).astype(np.uint8)
        # which pixels are the part itself, away from the line where it was cut off its neighbour
        whole = cv2.erode(mine.astype(np.uint8), np.ones((3, 3), np.uint8)) * (1 - cv2.dilate(((lab > 0) & ~mine).astype(np.uint8), np.ones((9, 9), np.uint8)))
        m = out / "start" / f"{part}_{view}_mask.png"
        m.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(m), whole * 255)
    if opt_colour := colour(person, view):
        cut = crops.recolour(cut, *opt_colour, .5)
    f = out / "start" / f"{part}_{view}.png"
    f.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cut).save(f)
    return {"box": [x, y, n], "px_per_mm": p["px_per_mm"], "start": str(f.relative_to(PICTURES)), "seen": p["seen"]}


def figure(rgb: np.ndarray) -> np.ndarray:
    """The figure against its plain light background."""
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 1.2).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    edge = np.concatenate([lab[:8].reshape(-1, 3), lab[-8:].reshape(-1, 3), lab[:, :8].reshape(-1, 3), lab[:, -8:].reshape(-1, 3)])
    light = edge[edge[:, 0] >= np.percentile(edge[:, 0], 60)]
    d = (lab - np.median(light, 0).astype(np.float32)) * np.array([1, 2, 2], np.float32)
    m = cv2.morphologyEx((np.einsum("ijk,ijk->ij", d, d) > 81).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, l, st, _ = cv2.connectedComponentsWithStats(m)
    return l == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else m > 0


def moved(start: np.ndarray, made: np.ndarray, px: float) -> dict:
    """How far the outline, and everything inside it that can be found again, has moved, in millimetres. Both are compared at four pixels to one of the photograph.
    `inside`: small windows around the clearest corners and edges of the photograph, each looked for in the new picture; windows on plain skin say nothing and are left out."""
    n = start.shape[0] * 4
    a, b = cv2.resize(start, (n, n), interpolation=cv2.INTER_CUBIC), cv2.resize(made, (n, n), interpolation=cv2.INTER_AREA)
    mm, out = 1 / (4 * px), {}
    fa, fb = figure(a), figure(b)
    ca, cb = (cv2.morphologyEx(f.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) for f in (fa, fb))
    ca[:12] = ca[-12:] = ca[:, :12] = ca[:, -12:] = 0
    if ca.sum() > 50 and cb.sum() > 50 and fa.mean() < .97:
        d = cv2.distanceTransform((cb == 0).astype(np.uint8), cv2.DIST_L2, 5)[ca > 0] * mm
        out["outline_mm"] = [round(float(np.percentile(d, p)), 2) for p in (50, 95)]
    g = [cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (0, 0), 3).astype(np.float32) for im in (a, b)]
    inside = cv2.erode(fa.astype(np.uint8), np.ones((9, 9), np.uint8))
    pts = cv2.goodFeaturesToTrack(g[0], 160, .02, 22, mask=inside, blockSize=15)
    r, s, found = 26, 20, []
    for x, y in (pts[:, 0].astype(int) if pts is not None else []):
        if min(x, y) < r + s or max(x, y) >= n - r - s:
            continue
        win = g[0][y - r: y + r + 1, x - r: x + r + 1]
        if win.std() < 4:
            continue
        c = cv2.matchTemplate(g[1][y - r - s: y + r + s + 1, x - r - s: x + r + s + 1], win, cv2.TM_CCOEFF_NORMED)
        _, best, _, (u, v) = cv2.minMaxLoc(c)
        if best > .8:
            found.append(np.hypot(u - s, v - s) * mm)
    if len(found) >= 6:
        out |= {"inside_mm": [round(float(np.percentile(found, p)), 2) for p in (50, 95)], "windows": len(found)}
    return out


def strayed(start: np.ndarray, made: np.ndarray) -> float:
    """Share of the picture where skin was drawn although the start picture has none anywhere near: more of the body than was asked for."""
    def skin(im):
        hsv = cv2.cvtColor(cv2.GaussianBlur(cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA), (0, 0), 1.5), cv2.COLOR_RGB2HSV).astype(int)
        return (((hsv[..., 0] < 26) | (hsv[..., 0] > 160)) & (hsv[..., 1] > 34) & (hsv[..., 2] > 50)).astype(np.uint8)
    near = cv2.dilate(skin(start), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
    return round(float(((skin(made) > 0) & (near == 0)).mean()), 4)


def sharpness(made: np.ndarray, start: np.ndarray) -> float:
    """Fine relief (2 to 8 pixels of a 4096 picture) on the figure, in levels: how much has been drawn that the photograph did not have."""
    m = cv2.resize(figure(start).astype(np.uint8), (made.shape[1], made.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = cv2.erode(m, np.ones((61, 61), np.uint8)) > 0
    g = cv2.cvtColor(made, cv2.COLOR_RGB2GRAY).astype(np.float32)
    d = np.abs(cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 4.0))
    return round(float(np.median(d[m])), 2) if m.any() else 0.0


def start(ws: Path, person: str, parts: list[str], views: list[str], folder: str, opt: dict) -> None:
    info = json.loads((PICTURES / person / "parts/parts.json").read_text())["parts"]
    out, made = PICTURES / person / folder, []
    for part in parts:
        for view in views:
            e = info[f"{part}_{view}"]
            if e["seen"] < (.6 if part == "neck" else .7) or e["pixels"] < 350 or (part == "neck" and view in ("above", "below")):
                continue
            c = crop(person, ws, part, view, out)
            made.append({"name": f"{person}_{folder}_{part}_{view}_M1" + (f"_s{int(opt['--seed']) + 1}" if int(opt.get("--seed", 0)) else ""), "person": person, "folder": f"{person}/{folder}/drafts", "study": folder, "answers": f"{folder}/{part}_{view}", "priority": int(opt.get("--priority", 0)), "order": int(opt.get("--order", 0)),
                         "seed": ask.seed(f"{person}_{part}_{view}", int(opt.get("--seed", 0))), "base": None, "face": False, "prompt": guided_words(person, part, view), "size": SQUARE, "sources": [{"file": c["start"], "as_it_is": True}],
                         "how": dict(SHOWN), "part": part, "view": view, "plan": "M1", "box": c["box"], "px_per_mm": c["px_per_mm"]})
    print(q.add(made), "added")


def check(person: str, folder: str) -> None:
    """Measure every new picture against its photograph. Works on the half-size copy, and on a cut-out of the full one for the fine relief, to go easy on memory."""
    jobs = [j for j in q.read(q.JOBS, {}).values() if j.get("study") == folder and j["person"] == person and j["state"] == "made" and "part" in j]
    at = PICTURES / person / folder / "index.json"
    ix = json.loads(at.read_text()) if at.is_file() else {"about": "", "tried": {}, "pictures": []}
    for k, j in enumerate(jobs):
        if j["name"] in ix["tried"]:
            continue
        a = np.asarray(Image.open(PICTURES / j["sources"][0]["file"]).convert("RGB"))
        full = PICTURES / j["folder"] / f"{j['name']}.png"
        half = np.asarray(Image.open(full.with_name(full.stem + "_half.png")).convert("RGB"))
        ys, xs = np.nonzero(figure(a))
        cx, cy = float(np.median(xs)) / a.shape[1], float(np.median(ys)) / a.shape[0]
        big = Image.open(full if full.is_file() else full.with_name(full.stem + "_half.png"))
        n = big.width // 2
        x0, y0 = (int(np.clip(c * big.width - n / 2, 0, big.width - n)) // 4 * 4 for c in (cx, cy))
        cut = np.asarray(big.crop((x0, y0, x0 + n, y0 + n)).convert("RGB"))
        seen = cv2.resize(a, (big.width // 4, big.width // 4), interpolation=cv2.INTER_CUBIC)[y0 // 4: (y0 + n) // 4, x0 // 4: (x0 + n) // 4]
        ix["tried"][j["name"]] = {"part": j["part"], "view": j["view"], "box": j["box"], "px_per_mm": j["px_per_mm"], "plan": j.get("plan"), "seconds": j.get("seconds"),
                                  **moved(a, half, j["px_per_mm"]), "fine": sharpness(cut, seen)}
        print(j["name"], {k_: v for k_, v in ix["tried"][j["name"]].items() if k_ in ("outline_mm", "inside_mm", "windows", "fine")}, flush=True)
        if k % 8 == 0:
            at.write_text(json.dumps(ix, indent=1))
    at.write_text(json.dumps(ix, indent=1))


def main() -> None:
    a = sys.argv[1:]
    opt = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}
    person, folder = opt["--person"], opt.get("--set", "sharp")
    if a[0] == "start":
        sides = lambda k: [f"{s}_{k}" for s in ("left", "right")] if k not in ("head", "neck") else [k]
        parts = [p for k in opt.get("--parts", "head,neck,ear,upper_arm,elbow,forearm,hand,knee,shin,foot").split(",") for p in ([k] if k.split("_")[0] in ("left", "right") else sides(k))]
        views = opt.get("--views", ",".join(FROM)).split(",")
        start(found(a[1]), person, parts, views, folder, opt)
    else:
        check(person, folder)


if __name__ == "__main__":
    main()
