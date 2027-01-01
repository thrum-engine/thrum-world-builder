"""Cut the head crops the pictures are made from, recoloured to the skin of the person's own portrait.

    crops <person> [<person> ...]

Full-length photographs are only ever read by code here: the head box comes from the outline, and nothing below the
collarbones is written out. Works for anybody with a turnaround and a portrait (people: `ws`, `home`, `portrait`).
Writes <person>/refs/{view}.png, portrait.png and refs.json (boxes, skin colours).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import CRAFT, JOINT, PICTURES, PLAYGROUND, named, people, ways

SIZE = ways.SIDE // 2
SIDE, ABOVE = 0.192, 0.022  # crop side and the space over the scalp, as fractions of standing height
VIEWS = ("front", "front_west", "front_east", "west", "east", "back", "back_west", "back_east", "above", "below")
FACE_VIEWS = ("front", "front_west", "front_east", "above", "below")

_det = None


def load(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"))


def face(rgb: np.ndarray) -> np.ndarray | None:
    """478 face points in pixels, or None."""
    global _det
    import mediapipe as mp
    from mediapipe.tasks import python as tasks
    from mediapipe.tasks.python import vision
    if _det is None:
        _det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=tasks.BaseOptions(model_asset_path=str(CRAFT / ".cache/face_landmarker.task")), num_faces=1,
                                                                                      min_face_detection_confidence=.3, min_face_presence_confidence=.3, output_face_blendshapes=True))
    s = 1024 / max(rgb.shape[:2])
    im = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    r = _det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im)))
    if not r.face_landmarks:
        return None
    face.shapes = {b.category_name: round(b.score, 3) for b in r.face_blendshapes[0]} if r.face_blendshapes else {}
    h, w = rgb.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in r.face_landmarks[0]])


CHEEKS = ([50, 101, 118, 117, 123, 147, 187, 205], [280, 330, 347, 346, 352, 376, 411, 425], [109, 10, 338, 337, 151, 108])  # both cheeks, forehead


def skin(rgb: np.ndarray, pts: np.ndarray | None = None) -> list[float] | None:
    """Median L*, a*, b* of cheeks and forehead."""
    pts = face(rgb) if pts is None else pts
    if pts is None:
        return None
    s = 512 / max(rgb.shape[:2])
    im = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    m = np.zeros(im.shape[:2], np.uint8)
    for loop in CHEEKS:
        cv2.fillConvexPoly(m, cv2.convexHull((pts[loop] * s).astype(np.int32)), 1)
    lab = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[m > 0]
    return [round(float(v), 2) for v in np.median(lab, 0)]


def recolour(rgb: np.ndarray, now: list[float], want: list[float], light: float = 0.0) -> np.ndarray:
    """Shift colour (and, by `light`, brightness) so skin matches; pure white stays white."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    w = np.clip((242 - rgb.min(2).astype(np.float32)) / 24, 0, 1)
    w = w * w * (3 - 2 * w)
    # neutral things (grey shirt, teeth) take a smaller share, in proportion to their own colour
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    share = w * np.clip(chroma / max(np.hypot(now[1], now[2]), 1), 0, 1.2)
    lab[..., 0] += w * light * (want[0] - now[0]) * np.clip(lab[..., 0] / 40, 0, 1)
    lab[..., 1] += share * (want[1] - now[1])
    lab[..., 2] += share * (want[2] - now[2])
    return (np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1) * 255 + .5).astype(np.uint8)


def even_skin(rgb: np.ndarray, pts: np.ndarray | None = None) -> np.ndarray:
    """Take the mauve out of the bare scalp and the rim of the head. The turnarounds leave a cap where the hair was and a
    bluish edge light down the sides. Only the slow part of the colour moves, so freckles, veins, blush and shading stay."""
    pts = face(rgb) if pts is None else pts
    k = 1024 / max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    p = pts * k
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    fg = small.min(2) < 236
    fore = np.zeros(small.shape[:2], np.uint8)
    cv2.fillConvexPoly(fore, cv2.convexHull(p[[107, 336, 9, 151, 108, 337]].astype(np.int32)), 1)
    want = np.median(lab[fore > 0], 0)
    eye = abs(p[263][0] - p[33][0])
    brow = p[[70, 63, 105, 66, 107, 336, 296, 334, 293, 300], 1].min()
    yy = np.arange(small.shape[0], dtype=np.float32)[:, None]
    up = np.clip((brow - .18 * eye - yy) / (.35 * eye), 0, 1)
    w, s = fg.astype(np.float32), .08 * eye
    slow = np.stack([cv2.GaussianBlur(lab[..., c] * w, (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3) for c in range(3)], -1)
    skin_ = np.clip((np.hypot(slow[..., 1], slow[..., 2]) - 5) / 4, 0, 1)  # the grey shirt stays out
    inside = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 5)
    rim = np.clip(1.25 - inside / (.30 * eye), 0, 1)
    shade = np.clip(slow[..., 0] / want[0], .5, 1.1)  # darker skin carries less yellow
    scalp_a, scalp_b = (want[1] - slow[..., 1]) * up, (want[2] - slow[..., 2]) * up
    lift = np.maximum(.85 * want[2] * shade - slow[..., 2], 0) * rim  # only ever towards yellow, never less red
    move = np.stack([scalp_a, np.maximum(np.maximum(scalp_b, 0), lift)], -1) * skin_[..., None]
    move = cv2.GaussianBlur(move, (0, 0), .035 * eye)
    big = cv2.resize(move, rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    out = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    q = np.clip((246 - rgb.min(2).astype(np.float32)) / 30, 0, 1)[..., None]
    out[..., 1:] += big * q
    return (np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2RGB), 0, 1) * 255 + .5).astype(np.uint8)


def even_region(rgb: np.ndarray, poly: list, ref: list) -> np.ndarray:
    """The same for a turned head, where the scalp has to be outlined by hand: inside `poly` the slow part of the colour
    moves to that of the box `ref` on the temple, which is about as bright as the scalp. Both in fractions of the frame."""
    k = 1024 / max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    lab = cv2.cvtColor(small.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    if len(ref) == 3:  # a colour, L* a* b*, instead of a place
        want = np.array(ref, np.float32)
    else:
        x0, y0, x1, y1 = [int(v) for v in np.array(ref) * [w, h, w, h]]
        want = np.median(lab[y0:y1, x0:x1].reshape(-1, 3), 0)
    m = np.zeros((h, w), np.float32)
    cv2.fillPoly(m, [(np.array(poly) * [w, h]).astype(np.int32)], 1)
    m = cv2.GaussianBlur(m, (0, 0), 16)
    fg = (small.min(2) < 236).astype(np.float32)
    slow = np.stack([cv2.GaussianBlur(lab[..., c] * fg, (0, 0), 12) / np.maximum(cv2.GaussianBlur(fg, (0, 0), 12), 1e-3) for c in range(3)], -1)
    skin_ = np.clip((np.hypot(slow[..., 1], slow[..., 2]) - 5) / 4, 0, 1)
    shade = np.clip(want[0] / np.maximum(slow[..., 0], 1), .85, 1.2)  # brighter skin is paler
    move = np.stack([want[1] * shade - slow[..., 1], want[2] * shade - slow[..., 2]], -1) * (m * skin_)[..., None]
    big = cv2.resize(cv2.GaussianBlur(move, (0, 0), 4), rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    out = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    out[..., 1:] += big * np.clip((246 - rgb.min(2).astype(np.float32)) / 30, 0, 1)[..., None]
    return (np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2RGB), 0, 1) * 255 + .5).astype(np.uint8)


def head_box(rgb: np.ndarray) -> tuple[int, int, int]:
    """Left, top and side of the square round the head, from the outline alone."""
    edge = np.concatenate([rgb[0], rgb[:, 0], rgb[:, -1]]).astype(np.float32)
    fg = np.linalg.norm(rgb.astype(np.float32) - np.median(edge, 0), axis=2) > 28
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
    fg = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    ys = np.flatnonzero(fg.any(1))
    tall = ys[-1] - ys[0]
    xs = np.nonzero(fg[ys[0]: ys[0] + int(.10 * tall)])[1]
    cx = (xs.min() + xs.max()) / 2
    side = int(round(SIDE * tall))
    return int(round(cx - side / 2)), int(round(ys[0] - ABOVE * tall)), side


def find_face(rgb: np.ndarray) -> np.ndarray:
    """Face points in a full-length photograph, searched for in the top part only."""
    h, w = rgb.shape[:2]
    s = int(.26 * h)
    x0 = max(0, w // 2 - s // 2)
    for y0 in range(0, h // 4, h // 16):
        p = face(rgb[y0:y0 + s, x0:x0 + s])
        if p is not None:
            return p + [x0, y0]
    raise RuntimeError("no face found")


def face_box(rgb: np.ndarray) -> tuple[int, int, int]:
    """The same square from the face points, for portraits with hair or a grey backdrop. Ends above the collarbones."""
    p = find_face(rgb)
    top, chin = p[10], p[152]
    f = chin[1] - top[1]
    side = int(round(2.15 * f))
    return int(round((top[0] + chin[0]) / 2 - side / 2)), int(round(chin[1] + .45 * f - side)), side


def cut(rgb: np.ndarray, box: tuple[int, int, int], size: int = SIZE) -> np.ndarray:
    x, y, s = box
    k = size / s
    return cv2.warpAffine(rgb, np.float32([[k, 0, -x * k], [0, k, -y * k]]), (size, size), flags=cv2.INTER_LANCZOS4 if k > 1 else cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def sources(person: str) -> tuple[dict[str, Path], Path]:
    """The turnaround the sculpt uses if there is one, otherwise the current one in the playground; and the portrait."""
    r = people.said(person)
    joint, home = JOINT / r["ws"] / "views", PLAYGROUND / (r.get("home") or f"cohort_{person}")
    if joint.is_dir():
        views = {v: joint / f"{v}.png" for v in VIEWS}
    else:
        p = json.loads((home / "project.json").read_text())
        rel = {g["id"]: g["image_relpath"] for g in p["generations"]}
        views = {v: home / rel[p["turnaround_slots"][v]] for v in VIEWS if v in p["turnaround_slots"]}
    portrait = PLAYGROUND / r["portrait"] if r.get("portrait") else home / "refs/casting_studio_grey_front.png"
    if not portrait.is_file():
        raise SystemExit(f"no portrait of {person}: {portrait}")
    return views, portrait


def hand(rgb: np.ndarray, left: bool, front: bool) -> tuple[int, int, int] | None:
    """Square round the person's left (or right) hand in the front or back photograph, found inside the arm's half of the picture."""
    import mediapipe as mp
    from mediapipe.tasks import python as tasks
    from mediapipe.tasks.python import vision
    det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(base_options=tasks.BaseOptions(model_asset_path=str(CRAFT / ".cache/body83/hand_landmarker.task")), num_hands=1, min_hand_detection_confidence=.2, min_hand_presence_confidence=.2))
    edge = np.median(np.concatenate([rgb[0], rgb[:, 0], rgb[:, -1]]).astype(np.float32), 0)
    fg = np.linalg.norm(rgb.astype(np.float32) - edge, axis=2) > 28
    ys, xs = np.nonzero(fg)
    tall = ys.max() - ys.min()
    at_right = left == front  # the person's left hand is on the right of a front photograph
    x = xs.max() if at_right else xs.min()
    y = int(np.median(ys[np.abs(xs - x) < 6]))
    s = int(.2 * tall)
    x0 = int(np.clip(x - (.72 if at_right else .28) * s, 0, rgb.shape[1] - s))
    y0 = int(np.clip(y - s / 2, 0, rgb.shape[0] - s))
    tile = cv2.resize(rgb[y0:y0 + s, x0:x0 + s], (768, 768), interpolation=cv2.INTER_CUBIC)
    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(tile)))
    if not r.hand_landmarks:
        return None
    p = np.array([[a.x * s + x0, a.y * s + y0] for a in r.hand_landmarks[0]])
    lo, hi = p.min(0), p.max(0)
    side = int(1.35 * (hi - lo).max())
    c = (lo + hi) / 2
    return int(c[0] - side / 2), int(c[1] - side / 2), side


def extras(person: str) -> None:
    """Wider head crops with room for hair, and the left hand from both sides."""
    out = PICTURES / person / "refs"
    info = json.loads((out / "refs.json").read_text())
    views, portrait = sources(person)
    want, first = info["portrait"]["skin"], info["front"]["skin before"]
    x, y, s = info["portrait"]["box"]
    big = int(s * 1.25)
    Image.fromarray(cut(load(portrait), (x - (big - s) // 2, y + s - big, big))).save(out / "portrait_wide.png")
    for v, p in views.items():
        x, y, s = info[v]["box"]
        big = int(s * 1.25)
        im = recolour(cut(load(p), (x - (big - s) // 2, y + s - big, big)), info[v]["skin before"] or first, want, .5)
        Image.fromarray(im).save(out / f"{v}_wide.png")
    for v, name in (("front", "hand_palm"), ("back", "hand_back")):
        img = load(views[v])
        box = hand(img, True, v == "front")
        print(person, name, box, flush=True)
        if box:
            Image.fromarray(recolour(cut(img, box, SIZE * 3 // 4), first, want, .5)).save(out / f"{name}.png")
            info[name] = {"from": info[v]["from"], "box": box}
    (out / "refs.json").write_text(json.dumps(info, indent=1))


def make(person: str) -> None:
    out = PICTURES / person / "refs"
    out.mkdir(parents=True, exist_ok=True)
    views, portrait = sources(person)
    info = {"portrait": {"from": named(portrait)}}
    img = load(portrait)
    box = face_box(img)
    hero = cut(img, box)
    want = skin(hero)
    info["portrait"].update(box=box, skin=want)
    Image.fromarray(hero).save(out / "portrait.png")
    shift = None
    for v, p in views.items():
        img = load(p)
        box = head_box(img)
        im = cut(img, box)
        now = skin(im) if v in FACE_VIEWS else None
        if v == "front":
            shift = now
        im = recolour(im, now or shift, want, .5)
        Image.fromarray(im).save(out / f"{v}.png")
        info[v] = {"from": named(p), "box": box, "image": list(img.shape[1::-1]), "skin before": now, "skin after": skin(im) if v in FACE_VIEWS else None}
        print(person, v, box, now, "->", info[v]["skin after"], flush=True)
    (out / "refs.json").write_text(json.dumps(info, indent=1))
    print(person, "portrait skin", want)


def main() -> None:
    for who in sys.argv[1:]:
        make(who)
        extras(who)


if __name__ == "__main__":
    main()
