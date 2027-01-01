"""Measure silhouette, negative space and openings before choosing any construction."""
import cv2
import numpy as np
from PIL import Image, ImageOps

from ..geometry.isolate import bounds, read_subject


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).tolist()


def isolate(path, crop=None, *, single=True):
    box = None
    if crop is not None:
        with Image.open(path) as image:
            w, h = ImageOps.exif_transpose(image).size
        l, t, r, b = np.rint(np.array(crop) * [w, h, w, h]).astype(int)
        box = (l, t, r-l, b-t)
    rgb, alpha, info = read_subject(path, box, single=single, max_edge=2048)
    mask = (alpha > .5).astype("uint8")
    if single:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), "uint8"))
        # Retain negative space connected to the outside, notably a through gate.
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        mask[:] = 0
        cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    return np.rint(rgb * 255).astype("uint8"), mask, info


def components(path):
    """Propose sheet crops in reading order. Never silently cut a combined silhouette."""
    _, mask, _ = isolate(path, single=False)
    h, w = mask.shape
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    boxes = [(int(x), int(y), int(x+u), int(y+v)) for x, y, u, v, n in stats
             if min(u, v) >= 48 and n > .002*w*h]
    if not 1 <= len(boxes) <= 48:
        raise ValueError("Choose one to 48 separate elevations with clear space between them.")
    ordered = []
    while boxes:
        first = min(boxes, key=lambda a: a[3])
        line = [b for b in boxes if b[1] < first[3] - .15*(first[3]-first[1])]
        for b in sorted(line):
            boxes.remove(b)
            pad = max(4, round(.018 * min(b[2]-b[0], b[3]-b[1])))
            q = np.clip((np.array(b) + [-pad, -pad, pad, pad]) / [w, h, w, h], 0, 1)
            ordered.append(q.round(7).tolist())
    return ordered


def skyline(mask, options):
    h, w = mask.shape
    left = mask.argmax(1)
    right = w - mask[:, ::-1].argmax(1)
    rows = slice(round(.61*h), round(.95*h))
    l, r = [int(np.median(v[rows])) for v in (left, right)]
    # A row of alternating blocks must be supported by a continuous parapet.
    merlons = []
    for y in range(max(2, round(.014*h)), round(.16*h)):
        spans = [[a, b] for a, b in runs(mask[y]) if b-a > w*.025]
        if len(spans) >= 2 and spans[-1][1]-spans[0][0] > .73*w:
            merlons = spans
            break
    widths = right - left
    if merlons:
        roof = "battlement"
        levels = np.flatnonzero(mask.mean(1) > .86)
        if not len(levels) or levels[0] > .4*h:
            raise ValueError("Separate the structures or choose a clearer view of the parapet.")
        eave = int(levels[0])
    elif np.median(widths[:max(3, h//40)]) < .84*(r-l):
        top = max(3, round(.012*h))
        roof = "gable" if widths[top] < .16*w else "hip"
        eave = int(np.argmax(widths[:round(h*.88)] >= .99*widths[:round(h*.88)].max()))
    else:
        roof, eave = "flat", 0
    roof = options.get("roof", roof)
    if "eave" in options:
        eave = round(h * options["eave"])
    if roof == "flat":
        eave = 0
    if roof == "battlement" and not merlons:
        raise ValueError("Battlements need visible separated merlons.")
    if roof != "flat" and not .035*h < eave < .88*h:
        raise ValueError("Check the roof silhouette or specify roof and eave.")
    ridge = int(np.median(widths[:max(3, h//80)]))
    return dict(wall_px=[l, r], roof=roof, eave_px=eave, ridge_width_px=ridge,
                merlons_px=merlons if roof == "battlement" else [])


def portal(mask):
    h, w = mask.shape
    gaps = [(l, r) for l, r in runs(mask[round(.92*h)] == 0) if .05*w < l < r < .95*w and r-l > .115*w]
    if not gaps:
        return None
    if len(gaps) > 1:
        raise ValueError("Split multiple through passages into separate references.")
    l, r = gaps[0]
    # Fit the spring line from the upper envelope of the ground-connected void.
    x = np.arange(l+1, r-1)
    head = h - np.argmax(mask[::-1, x], axis=0)
    if np.max(head) > .95*h:
        raise ValueError("The opening must reach the ground.")
    curve = np.sqrt(np.maximum(0, 1-((2*x-l-r)/(r-l))**2))
    spring, rise = np.linalg.lstsq(np.c_[np.ones_like(x), -curve], head, rcond=None)[0]
    if rise < .035 * (r-l):
        spring, rise = np.median(head), 0
    err = np.median(abs(head - (spring-rise*curve)))
    if not 0 < spring-rise <= spring < h or err > .04*h:
        raise ValueError("Use a rectangular or round through arch on plain backing.")
    return dict(px=[l, round(spring-rise), r, h], spring_px=round(spring), residual_px=round(float(err), 2))


def openings(rgb, mask, eave, gable, arch):
    h, w = mask.shape
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    wall = mask.copy()
    wall[:eave//2 if gable else eave] = 0
    median = float(np.median(gray[wall > 0]))
    scale = min(h, w)
    k = max(3, round(scale*.008) | 1)

    def blobs(signal, close):
        a = (signal & (wall > 0)).astype("uint8")
        a = cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((k, k), "uint8"))
        a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones(close, "uint8"))
        for x, y, u, v, n in cv2.connectedComponentsWithStats(a)[2][1:]:
            if .012*scale < u < .53*w and .065*scale < v and .08 < u/v < 2.5 and n > .45*u*v:
                yield [int(x), int(y), int(x+u), int(y+v)]

    # A painted leaf or a dark uninterrupted rectangle terminates at the sill.
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    near = (sat > 93) | (gray < max(25, .48*median))
    doors = [] if arch else [a for a in blobs(near, (k*5, k*3)) if a[3] > .925*h and
             a[2]-a[0] > .075*w and .25 < (a[2]-a[0])/(a[3]-a[1]) < 1.15
             and np.median(gray[a[1]:a[3],a[0]:a[2]]) < .86*median]
    # Group panes separated by one narrow mullion without joining adjacent bays.
    panes = sorted(blobs(gray < np.clip(.32*median, 18, 38), (k, k)))
    windows = []
    for x, y, u, v in panes:
        if gable and (y < eave and (mask[y, max(0,x-k*3)] == 0 or mask[y,min(w-1,u+k*3)] == 0)):
            continue
        if v > .94*h or any(min(u, b) > max(x, a) and min(v, t) > max(y, s) for a, s, b, t in doors):
            continue
        if windows:
            l, t, r, b = windows[-1]
            if 0 <= x-r < .22*(v-y) and abs(y-t)+abs(v-b) < .3*(v-y) and u-l < 1.9*(v-y):
                windows[-1] = [l, min(y,t), u, max(b,v)]
                continue
        windows.append([x, y, u, v])
    return [dict(kind=tag, px=box) for tag, boxes in (("door", doors), ("window", windows)) for box in boxes]


def overlay(rgb, info):
    result = rgb.copy()
    h, w = rgb.shape[:2]
    l, r = info["wall_px"]
    y = info["eave_px"]
    pen = max(1, w//400)
    cv2.rectangle(result, (l, y), (r-1, h-1), (255, 188, 50), pen)
    for a, b in info["merlons_px"]:
        cv2.rectangle(result, (a, 0), (b-1, y), (247, 147, 234), pen)
    for row in info["openings"]:
        x, t, u, b = row["px"]
        ink = (62, 241, 161) if row["kind"] == "door" else (51, 212, 255)
        cv2.rectangle(result, (x, t), (u-1, b-1), ink, pen+1)
    if q := info["portal"]:
        x, t, u, b = q["px"]
        s = q["spring_px"]
        ink = (85, 247, 163)
        cv2.polylines(result, [np.int32([(x,b),(x,s),(u,s),(u,b)])], False, ink, pen+1)
        cv2.ellipse(result, ((x+u)//2, s), ((u-x)//2, s-t), 0, 180, 360, ink, pen+1)
    return result


def solve(task, out):
    rgb, mask, meta = isolate(task.primary, task.options.get("crop"))
    x0, y0, x1, y1 = bounds(mask)
    rgb, mask = rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    h, w = mask.shape
    if min(h, w) < 80:
        raise ValueError("Choose a larger isolated elevation with at least 80 pixels on each axis.")
    obs = skyline(mask, task.options)
    obs.update(crop_px=[x0,y0,x1,y1], image_px=[w,h], matte=meta["matte"], portal=portal(mask))
    if "openings" in task.options:
        obs["openings"] = [dict(kind=q["kind"], px=np.rint(np.array(q["box"])*[w,h,w,h]).astype(int).tolist())
                           for q in task.options["openings"]]
    else:
        obs["openings"] = openings(rgb, mask, obs["eave_px"], obs["roof"] == "gable", obs["portal"])
    notes = ["One upright elevation defines the front. Side and rear construction and surface relief are inferred."]
    review = ["Check the amber eave, cyan windows and green entrances in openings.png before multiplying."]
    if task.views:
        raise ValueError("Use one primary elevation. Reserve obliques for independent review.")
    l, r = obs["wall_px"]
    span = task.span_m or (task.size_m and task.size_m[0])
    doors = [a["px"] for a in obs["openings"] if a["kind"] == "door"]
    if not span:
        span = round(2.24 * (r-l)/(h-doors[0][1]), 3) if doors else 8.
        notes.append("Width assumes a 2.24 m door." if doors else "Width defaults to 8 m.")
        review.append("Confirm the estimated width in metres with span_m.")
    if not 2 <= span <= 64 or (r-l)/span < 10:
        raise ValueError("Use a 2–64 m wall and at least 10 pixels per metre.")
    sx = span/(r-l)
    sy = task.size_m[1]/h if task.size_m else sx
    if not 2.1 <= h*sy <= 80:
        raise ValueError("Check overall height and scale.")
    limit = 0 if obs["roof"] == "gable" else obs["eave_px"]
    for row in obs["openings"]:
        a, t, b, u = row["px"]
        if not l < a < b < r or not limit <= t < u <= h:
            raise ValueError(f"Opening {row} touches the roof or corner. Set options.openings.")
        if row["kind"] == "door" and u < .9*h:
            raise ValueError("An entrance must reach the ground.")
    obs.update(width_m=span, metres_per_px=[sx, sy], opening_source="override" if "openings" in task.options else "image")
    if not doors and not obs["portal"]:
        review.append("No entrance found. Default to scenery unless a measured door is supplied.")
    if not task.size_m:
        notes.append("Depth is inferred unless depth_m is supplied at build time.")
    Image.fromarray(rgb).save(out / "front.png")
    Image.fromarray(mask*255).save(out / "silhouette.png")
    Image.fromarray(overlay(rgb, obs)).save(out / "openings.png")
    return dict(observations=obs, assumptions=notes, review=review, image="front.png", overlay="openings.png")
