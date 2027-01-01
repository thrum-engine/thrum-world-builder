"""Use independent frame, pane, arch, sill, pipe and skyline evidence."""
import cv2
import numpy as np


def arch(dx, dy, x, ground, scale):
    """Vote for a semicircle using signed radial gradients instead of just dark fill."""
    step = max(1, round(.031 * scale))
    radius, y, centre = np.meshgrid(np.arange(round(.43 * scale), round(1.05 * scale), step),
        np.arange(round(ground - 3.1 * scale), round(ground - 1.96 * scale), step),
        np.arange(round(x - .13 * scale), round(x + .13 * scale) + 1, step), indexing="ij")
    a = np.arange(.14, 3, .089)
    c, d = np.cos(a), -np.sin(a)
    h, w = dx.shape
    u = np.rint(centre[..., None] + radius[..., None] * c).astype(int).clip(0, w - 1)
    v = np.rint(y[..., None] + radius[..., None] * d).astype(int).clip(0, h - 1)
    along = dx[v, u] * c + dy[v, u] * d
    score = np.maximum(np.clip(along, 0, 79).mean(-1), np.clip(-along, 0, 79).mean(-1))
    i = np.unravel_index(score.argmax(), score.shape)
    return [int(q[i]) for q in (centre, y, radius, score)]


def near(signal, target, spread):
    x = np.arange(max(0, round(target - spread)), min(len(signal), round(target + spread + 1)))
    if not len(x):
        return int(np.clip(round(target), 0, len(signal) - 1))
    prior = 1 - .63 * abs(x - target) / max(1, spread)
    return int(x[np.argmax((signal[x] + 8) * prior)])


def windows(options, rgb, bounds, s, xs, ys, dx, dy, mask):
    left, top, right, base = bounds
    centres = [round((a + b) / 2) for a, b in xs]
    votes = [arch(dx, dy, x, base, s) for x in centres]
    strong = [n for n, (_, _, radius, score) in enumerate(votes) if score > 44]
    continuous = len(strong) >= .64 * len(xs) and len(xs) >= 2
    arcade = options.get("arcade", continuous)
    if continuous:
        centres = [v[0] if v[3] >= 34 else x for x, v in zip(centres, votes, strict=True)]
    if "door_columns" in options:
        doors = [i - 1 for i in options["door_columns"]]
        if not doors or max(doors) >= len(xs) or min(doors) < 0:
            raise ValueError(f"Door columns must be in 1–{len(xs)}")
    else:
        doors = [] if continuous else strong
    score = []
    for a, b in xs:
        sample = rgb[max(0, round(base - 1.25 * s)):round(base - .12 * s), a:b].astype(float)
        colour = np.median(np.ptp(sample, axis=2))
        uniform = np.quantile(sample.max(2), .75)
        score.append(round(float(colour + (145 - uniform) * .28), 2))
    guess = False
    if not doors:
        index = int(np.argmax(score))
        guess = score[index] < 30 or (len(score) > 1 and score[index] < np.median(score) + 7)
        doors = [len(xs) // 2 if guess else index]
    if len(doors) > 16:
        raise ValueError("Crop to at most 16 entrances")
    gx, gy = abs(dx), abs(dy)
    yi = gy[:, left:right].mean(1)
    eave = near(yi, ys[0][0] - .68 * s, .56 * s)
    eave = max(top + 1, eave)
    if len(ys) > 1:
        boundary = (ys[-2][1] + ys[-1][0]) / 2
        ground_head = near(yi, boundary, .34 * s)
    else:
        ground_head = eave
    y = np.concatenate([np.arange(a, b) for a, b in ys])
    strength = gx[y].mean(0)
    # Compare continuity through spandrels too. A drain or party wall is
    # present between storeys where a neighbouring sash bar ends.
    dividers = []
    continuity = (gx[eave:base] > 29).mean(0)
    for (_, a), (b, _) in zip(xs, xs[1:]):
        lo, hi = a + round(.16 * s), b - round(.16 * s)
        if lo < hi:
            x = int(lo + np.argmax(continuity[lo:hi]))
            if continuity[x] > .73:
                dividers.append(x)
    columns = []
    for j, x in enumerate(centres):
        pitch = min(x - centres[j - 1] if j else (x - left) * 2,
                    centres[j + 1] - x if j + 1 < len(xs) else (right - x) * 2)
        half = min(.67 * s, .31 * pitch)
        a = near(strength, x - half, .19 * s)
        b = near(strength, x + half, .19 * s)
        if (b - a) < .83 * s:
            a, b = round(x - half), round(x + half)
        columns.append((max(left + 3, a), min(right - 3, b)))
    edges = np.concatenate([np.arange(a, b) for a, b in columns])
    response = gy[:, edges].mean(1)
    apertures = []
    for floor, (a, b) in enumerate(reversed(ys)):
        upper = near(response, a - .16 * s, .46 * s)
        lower = near(response, b + .14 * s, .26 * s)
        if floor == 0:
            if upper <= ground_head + .055 * s:
                # The gallery/balcony edge can be stronger than a sash head.
                # Resolve the latter again next to the opaque pane transition.
                upper = near(response, a - .108 * s, .121 * s)
            if upper > base - 1.99 * s:
                upper = near(response, base - 2.31 * s, .28 * s)
            if lower > base - .48 * s:
                lower = near(response, base - 1.19 * s, .28 * s)
        if floor == 1:
            lower = min(ground_head - 3, lower)
        for j, (l, r) in enumerate(columns):
            x = round((l + r) / 2)
            door = floor == 0 and j in doors
            fan = door and j in strong and not arcade
            h0, h1 = upper, lower
            if door:
                center, hy, radius, _ = votes[j]
                if fan:
                    x = center
                    h0 = hy
                    l, r = x - radius, x + radius
                else:
                    h0 = near(response, base - 2.25 * s, .26 * s)
                    half = round(min(.81, max(.59, (xs[j][1] - xs[j][0]) / (2 * s))) * s)
                    l, r = x - half, x + half
                h1 = base
            if h1 - h0 < .65 * s:
                raise ValueError("Storey peaks are ambiguous. Check the image crop or width.")
            crop = rgb[h0:h1, l:r]
            cover = float(mask[h0:h1, l:r].mean())
            dark = round(float(np.max(crop, axis=2).mean()), 1)
            split = gx[h0:h1, l:r].mean(0)
            bars = sorted(np.argsort(-split)[:3].tolist())
            apertures.append(dict(kind="door" if door else "window", fan=bool(fan),
                                  floor=floor, bay=j + 1, px=[l, h0, r, h1], bar_votes=bars,
                                  luma=dark, confidence=round(min(1., cover * 1.74), 3)))
    def line(y0, y1):
        v = (rgb[max(0, y0):y1, left:right].max(2) < 87).mean(1)
        return int(y0 + v.argmax()) if v.size and v.max() > .67 else None
    hand = line(round(ground_head - 1.05 * s), round(ground_head - .46 * s))
    fence = line(round(base - 1.34 * s), round(base - .68 * s))
    return dict(bays_px=centres, storeys=len(ys), eave_px=eave, ground_head_px=ground_head,
                partitions_px=dividers, arcade=bool(arcade), arch_votes=votes,
                balcony_px=hand, rail_px=fence,
                door_scores=score, guessed_door=bool(guess), openings=apertures)


def crowns(fg, observation, options):
    l, roof, r, _ = observation["bounds_px"]
    s = 1 / observation["metres_per_px"][0]
    stacks = []
    if roof > .41 * s:
        upper = fg[:max(1, roof - round(.06 * s))].sum(0) > .27 * s
        spans = np.flatnonzero(np.diff(np.r_[False, upper, False])).reshape(-1, 2)
        for x0, x1 in spans.tolist():
            if not (l <= x0 < x1 <= r and .14 * s < x1 - x0 < 2 * s):
                continue
            h = int(np.flatnonzero(fg[:roof, x0:x1].sum(1))[0])
            if roof - h > .34 * s:
                stacks.append([x0, h, x1, roof])
    pitch = observation["eave_px"] - roof
    return dict(stacks_px=stacks, roof=options.get("roof", "pitched" if pitch > s * .69 else "parapet"))
