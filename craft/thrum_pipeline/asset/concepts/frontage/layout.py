"""Translate the image measurements into independently editable construction controls."""
import numpy as np
from .returns import infer


def tint(pixels, default):
    a = pixels.reshape(-1, 3)
    if not len(a):
        return default
    c = np.median(a, axis=0)
    return [int(v) for v in c.clip(12, 240)]


def plaque(rgb, o):
    """Keep the original fascia label as a separate sign face in the private atlas."""
    if not o["arcade"]:
        return None
    s = 1 / o["metres_per_px"][0]
    for row in o["openings"]:
        if row["kind"] == "door":
            l, t, r, _ = row["px"]
            hi, lo = max(0, t - round(s * .43)), t - round(.08 * s)
            if lo <= hi:
                return None
            a = rgb[hi:lo, l:r]
            if a.std() > 19 and a.mean() < 146:
                dx = round(.145 * s)
                return [max(0, l - dx), hi, min(rgb.shape[1], r + dx), lo]
    return None


def cutlist(rgb, o, options):
    l, roof, r, ground = o["bounds_px"]
    sx, sy = o["metres_per_px"]
    x = lambda v: round((v - (l + r) / 2) * sx, 5)
    z = lambda v: round((ground - v) * sy, 5)
    height, ceiling = z(o["eave_px"]), z(o["ground_head_px"])
    w, d = o["width_m"], o["depth_m"]
    if min(ceiling, height) < 2.4 or height > 60:
        raise ValueError("Check scale. The ground storey needs 2.4 m of headroom.")
    plan = dict(width=w, depth=d, eave=height, ridge=z(roof), ceiling=ceiling, arcade=o["arcade"],
                gallery=round(min(.98, .15 * d), 4) if o["arcade"] else 0,
                partitions=[x(v) for v in o["partitions_px"]], roof=o["roof"],
                balcony=z(o["balcony_px"]) if o.get("balcony_px") else None,
                fence=z(o["rail_px"]) if o.get("rail_px") else None,
                stacks=[[x(a), x(c), z(b)] for a, b, c, _ in o["stacks_px"]], sign=plaque(rgb, o))
    openings = []
    typical = "planked" if plan["arcade"] else "panelled" if any(q["fan"] for q in o["openings"]) else "flush"
    plan["leaf"] = options.get("leaf", typical)
    for i, row in enumerate(o["openings"]):
        a, t, b, u = row["px"]
        width = (b - a) * sx
        top, bottom = z(t), z(u)
        floor = row["floor"]
        door = row["kind"] == "door"
        if not floor:
            top = min(ceiling - .26, top)
        if door:
            top = min(ceiling - .15, max(2.16, z(t)))
            bottom = 0.
            width = max(1.19, min(1.95, width))
        else:
            bottom = max(bottom, ceiling + .126 if floor == 1 else .27)
            top = min(top, height - .14)
        if top <= bottom + .39 or width < .37:
            raise ValueError("Too little room around an aperture. Check span or crop.")
        q = rgb[t:u, a:b]
        wide = max(1, round(.115 / sx))
        lens = np.concatenate((q[:, :wide], q[:, -wide:]), axis=1)
        trim = tint(lens, [194, 180, 161])
        if max(trim) < 100:
            trim = [60, 53, 47] if plan["arcade"] else [53, 54, 57]
        elif min(trim) > 101:
            trim = [222, 209, 184]
        if o["arcade"]:
            # The narrow sunlit members of a lattice are often missed by
            # a median swatch dominated by the dark reveal and open shutters.
            trim = np.percentile(q, 94, axis=(0, 1)).clip(45, 217).astype(int).tolist()
        blind = float((q[:max(1, len(q) // 3)].mean(2) > 127).mean())
        flowers = rgb[max(0, u - wide * 2):u + wide, a:b].astype(int)
        bloom = ((flowers[:, :, 0] > flowers[:, :, 1] + 52) & (flowers[:, :, 0] > 137))
        leaf = flowers[:, :, 1] > flowers[:, :, 0] + 14
        # A planter needs both green leaf and coloured petal evidence.
        has_planter = bool(floor and leaf.mean() > .019 and bloom.sum() >= 3)
        shutter = False
        if not door and floor:
            edge = np.concatenate([rgb[t:u, max(0, a - wide * 3):a], rgb[t:u, b:b + wide * 3]], 1).astype(int)
            shutter = bool(edge.size and (edge[:, :, 1] > edge[:, :, 0] + 18).mean() > .26)
        centre = x((a + b) / 2)
        # Provide the measured clear reveal in addition to the outer frame.
        opening = dict(index=i, bay=row["bay"], floor=floor, kind=row["kind"], fan=row["fan"],
                       x=centre, bottom=bottom, top=top, width=round(width, 5), trim=trim,
                       blind=blind > .49, planter=has_planter and not shutter,
                       shutter=shutter, lattice=plan["arcade"])
        if door:
            swatch = q[round(.15 * len(q)):round(.77 * len(q)), wide:-wide]
            opening["paint"] = tint(swatch, [93, 65, 41])
            opening["leaf"] = plan["leaf"]
            if o["arcade"] and swatch.size:
                opening["paint"] = np.percentile(swatch, 81, axis=(0, 1)).clip(15, 224).astype(int).tolist()
        openings.append(opening)
    for row in openings:
        if abs(row["x"]) + row["width"] / 2 > w / 2 - .095:
            raise ValueError("An aperture touches the end of the facade. Widen the crop.")
    plan["openings"] = openings
    plan["returns"] = infer(plan)
    return plan
