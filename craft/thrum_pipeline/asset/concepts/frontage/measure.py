"""Read a street elevation from the supplied image. No style template or model access."""
import math
import cv2
import numpy as np
from PIL import Image, ImageOps

from ....receipts import sha256_file
from .survey import windows, crowns
from .layout import cutlist


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).tolist()


def rectify(task):
    with Image.open(task.primary) as image:
        image = ImageOps.exif_transpose(image)
        if min(image.size) < 96 or image.width * image.height > 64_000_000:
            raise ValueError("Choose a front image with 96 px per side or more and at most 64 megapixels")
        image.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
        rgba = image.convert("RGBA")
        rgb = np.asarray(Image.alpha_composite(Image.new("RGBA", rgba.size, "#d4d7de"), rgba).convert("RGB"))
    h, w = rgb.shape[:2]
    crop, quad = (task.options.get(k) for k in ("crop", "quad"))
    if crop and quad:
        raise ValueError("Use either crop or quad")
    if crop:
        l, t, r, b = np.rint(np.array(crop) * [w, h, w, h]).astype(int)
        rgb = rgb[t:b, l:r]
    if quad:
        src = np.float32(quad) * [w - 1, h - 1]
        if not cv2.isContourConvex(src.astype("f")) or cv2.contourArea(src.astype("f"), oriented=True) < 96**2:
            raise ValueError("Use a convex clockwise image quad, starting at upper left")
        sides = np.linalg.norm(np.roll(src, -1, axis=0) - src, axis=1)
        w, h = np.rint((sides[:2] + sides[2:]) * .5).astype(int)
        if task.size_m:
            h = round(w * task.size_m[1] / task.size_m[0])
        if not 96 <= h <= 4096 or not 96 <= w <= 4096:
            raise ValueError("Choose a larger view of the elevation")
        dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        rgb = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(src.astype("f"), dst), (w, h))
    if min(rgb.shape[:2]) < 96:
        raise ValueError("The chosen elevation is too small")
    return np.ascontiguousarray(rgb)


def envelope(rgb, dx, dy):
    h, w = rgb.shape[:2]
    sky = np.median(rgb[:max(3, h // 45)], axis=(0, 1))
    area = np.max(abs(rgb - sky), axis=2) > 28
    active = cv2.morphologyEx(area.astype("uint8"), cv2.MORPH_OPEN, np.ones((4, 4), "uint8"))
    thick = runs(active.mean(1) > .35)
    if not thick:
        raise ValueError("No substantial elevation found. Mark the front with a crop or quad.")
    ridge, bottom = max(thick, key=lambda row: row[1] - row[0])
    mask = active[ridge + (bottom - ridge) // 10:ridge + (bottom - ridge) * 2 // 3]
    cols = np.flatnonzero(mask.mean(0) > .22)
    if len(cols) < .24 * w:
        raise ValueError("Crop to the main facade and retain the roof line")
    left, right = int(cols[0]), int(cols[-1] + 1)
    # Exclude ground shadows by preferring a broad horizontal termination
    # of the dark foreground at the bottom of the detected wall.
    energy = dy[:, left:right].mean(1)
    y = np.arange(max(ridge, bottom - max(14, (bottom - ridge) // 14)), min(h, bottom + h // 27))
    base = int(y[np.argmax(energy[y] * np.exp(-abs(y - bottom) / (.03 * h)))])
    if energy[base] < 9:
        base = bottom
    if min(right - left, base - ridge) < 72:
        raise ValueError("No measurable vertical elevation")
    return left, ridge, right, base, active


def evidence(rgb, box, ppm):
    l, t, r, b = box
    width = r - l
    q = np.max(rgb, axis=2)
    threshold = np.clip(np.percentile(q[t:b, l:r], 21) * 1.24, 84, 111)
    # Dark, repeated *area*, not thin roof seams, brick joints or railings.
    def kern(x, y):
        return max(3, round(ppm * x) | 1), max(3, round(ppm * y) | 1)
    mask = (cv2.blur((q < threshold).astype("f"), kern(.33, .44)) > .57).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones(kern(.25, .23), "uint8"))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(kern(.56, .31), "uint8"))
    mask[:, :l] = mask[:, r:] = mask[:t] = mask[b:] = 0
    signal = mask.sum(0) / (b - t)
    xs = [[a, z] for a, z in runs(signal > .18) if .33 * ppm < z - a < 3.2 * ppm]
    if not xs or len(xs) > 48:
        raise ValueError("No reliable bay columns. Check the frontage span and use a front crop.")
    signal = mask.sum(1) / width
    ys = [[a, z] for a, z in runs(signal > .144) if z - a > .76 * ppm]
    merged = []
    for pair in ys:
        if merged and pair[0] - merged[-1][1] < .45 * ppm and pair[1] - merged[-1][0] < 3.18 * ppm:
            merged[-1][1] = pair[1]
        else:
            merged.append(pair)
    if (len(merged) >= 2 and b - merged[-1][1] < .22 * ppm and merged[-1][1] - merged[-1][0] < 1.35 * ppm
            and merged[-1][0] - merged[-2][1] < .64 * ppm):
        merged.pop()  # a row of area railings extending down to grade
    if not merged or len(merged) > 12:
        raise ValueError("No reliable storeys. Use a straight view with visible window heads.")
    return xs, merged, mask


def outlines(obs, rgb, path):
    canvas = rgb.copy()
    l, t, r, b = obs["bounds_px"]
    pen = max(1, canvas.shape[1] // 840)
    cv2.rectangle(canvas, (l, t), (r - 1, b - 1), (255, 195, 59), pen)
    for y in [obs["eave_px"], obs["ground_head_px"]]:
        cv2.line(canvas, (l, y), (r, y), (222, 164, 47), pen)
    for x in obs["partitions_px"]:
        cv2.line(canvas, (x, t), (x, b), (255, 164, 40), pen)
    for i, x in enumerate(obs["bays_px"]):
        cv2.putText(canvas, str(i + 1), (round(x - 7), t + 21), cv2.FONT_HERSHEY_SIMPLEX, .64, (255, 219, 94), 2)
    for a in obs["openings"]:
        x, y, x1, y1 = a["px"]
        color = (52, 226, 144) if a["kind"] == "door" else (87, 203, 236)
        cv2.rectangle(canvas, (x, y), (x1, y1), color, pen)
        if a.get("fan"):
            cv2.ellipse(canvas, ((x + x1) // 2, y), ((x1 - x) // 2,) * 2, 0, 180, 360, color, pen)
    for l, t, r, b in obs["stacks_px"]:
        cv2.rectangle(canvas, (l, t), (r, b), (221, 130, 203), pen)
    Image.fromarray(canvas).save(path)


def solve(task, out):
    rgb = rectify(task)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dx, dy = [cv2.Sobel(gray, cv2.CV_32F, u, v) / 4 for u, v in ((1, 0), (0, 1))]
    l, t, r, b, fg = envelope(rgb, abs(dx), abs(dy))
    width = r - l
    span = task.span_m or (task.size_m and task.size_m[0])
    notes, review = [], []
    if not span:
        span = width * 10 / (b - t)
        notes.append("Width assumes a 10 m ridge. Supply span_m to calibrate the actual scale.")
        review.append("Confirm the estimated width before building.")
    if task.views:
        notes.append("Only the selected frontal image was measured. Other image slots are unused.")
    if not 3.4 <= span <= 120 or width / span < 11:
        raise ValueError("Use a 3.4–120 m facade with at least 11 pixels per metre")
    ppm = width / span
    xs, ys, mask = evidence(rgb, (l, t, r, b), ppm)
    scale = float(task.size_m[1] / (b - t)) if task.size_m else 1 / ppm
    depth = task.options.get("depth_m") or (task.size_m and task.size_m[2])
    if not depth:
        depth = round(min(12, max(5.4, span * .32)), 3)
        notes.append(f"Depth of {depth:g} m is an estimate based on frontage span.")
    if not math.isfinite(depth) or not 3.2 <= depth <= 32:
        raise ValueError("Use a depth between 3.2 and 32 m")
    obs = windows(task.options, rgb, (l, t, r, b), ppm, xs, ys, dx, dy, mask)
    obs.update(bounds_px=[l, t, r, b], width_m=span, depth_m=depth, metres_per_px=[1 / ppm, scale],
               image_px=list(rgb.shape[1::-1]), source_sha256=sha256_file(task.primary))
    obs.update(crowns(fg, obs, task.options))
    notes.extend([
        "The measured view is treated as an upright facade. The back, flank returns and ridge depth are inferred.",
        "Service windows, lintels, flues and downpipes on the unseen sides use a quieter inferred rhythm.",
        "Only the ground floor is furnished for entry. Opaque upper sashes and the two street LODs are scenery.",
        "Door thresholds are levelled to the floor. Reveal depth and swing clearance follow the walking probe.",
    ])
    review.extend(["Check the cyan openings and green doors in openings.png.",
                   "Confirm each partition, the inferred roof depth and the interior behind the visible elevation."])
    if obs["guessed_door"]:
        review.append("No distinct entry was measured. Confirm the proposed entrance or specify door_columns.")
    if any(a["confidence"] < .35 for a in obs["openings"]):
        review.append("Check low-contrast or obscured openings. Some extents borrow adjacent frame edges.")
    construction = cutlist(rgb, obs, task.options)
    if "leaf" not in task.options:
        notes.append(f"{construction['leaf'].capitalize()} door leaves are inferred from the opening style.")
    Image.fromarray(rgb).save(out / "front.png")
    silhouette = np.zeros_like(fg)
    silhouette[:b, l:r] = fg[:b, l:r]
    contours = cv2.findContours(silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    silhouette[:] = 0
    cv2.drawContours(silhouette, list(contours), -1, 255, cv2.FILLED)
    Image.fromarray(silhouette).save(out / "silhouette.png")
    outlines(obs, rgb, out / "openings.png")
    return dict(observations=obs, construction=construction, assumptions=notes,
                review=review, image="front.png", overlay="openings.png")
