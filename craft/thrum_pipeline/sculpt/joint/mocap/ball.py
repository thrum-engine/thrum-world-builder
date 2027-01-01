"""Fit a pick-up from a fixed-camera film of a red ball initially on the floor.

The initial contact with the floor sets the physical radius. A visible
arc of the sphere determines the centre even as fingers cover it. Work
on the fitted body and its skinning weights, in metres throughout the
contact solve. Nothing in this step changes the person's proportions.
"""
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares

from .clip import RAD, Take
from .lay import Lay, brisk, habits
from .rig import FINGERS, SIDES
from .solve import D, GROW, Moves, Rows

T = torch.as_tensor


def red(frame: np.ndarray) -> np.ndarray:
    hue, saturation, light = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    return (((hue < 6) | (hue >= 171)) & (saturation > 103) & (light > 45)).astype(np.uint8)


def initial_ball(frame: np.ndarray) -> tuple[np.ndarray, int]:
    """Find a round connected region. Sample its centre, clear of the shaded rim."""
    h, w = frame.shape[:2]
    mask = cv2.morphologyEx(red(frame), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    best = None
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        area = cv2.contourArea(contour)
        if area < h * w / 1600:
            continue
        hull = cv2.convexHull(contour)
        (x, y), radius = cv2.minEnclosingCircle(hull)
        if not h / 80 < radius < h / 8:
            continue
        fill = area / (np.pi * radius ** 2)
        if fill >= .8 and (best is None or fill > best[0]):
            best = fill, np.array([x, y, radius]), hull[:, 0], contour[:, 0]
    if best is None:
        raise ValueError("The opening frame must show an unobscured red ball")
    _, q, hull, edge = best

    def residual(v, points):
        return np.linalg.norm(points - v[:2], axis=1) - v[2]

    q = least_squares(residual, q, args=(hull,), loss="soft_l1", f_scale=1.5).x
    for _ in range(2):
        rim = edge[abs(residual(q, edge)) < 2.8]
        if len(rim) < 15:
            raise ValueError("The ball is too small to fit")
        q = least_squares(residual, q, args=(rim,), loss="soft_l1", f_scale=1.5).x
    y, x = np.nonzero(mask)
    centre = np.hypot(x - q[0], y - q[1]) < .2 * q[2]
    if not centre.any():
        raise ValueError("No solid red centre in the first frame")
    b, g, r = np.rint(np.median(frame[y[centre], x[centre]], axis=0)).astype(int)
    return q, int((r << 16) | (g << 8) | b)


def arc_fit(edge: np.ndarray, anchor: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Vote for a circle by angular coverage. Fingers can add long edges but few arcs."""
    arc = edge[np.linalg.norm(edge - anchor[:2], axis=1) < 2 * anchor[2]]
    if len(arc) < 10:
        return None
    # Deterministic RANSAC with a continuity prior on the apparent radius.
    rng = np.random.default_rng(42)
    a, b, c = arc[rng.integers(len(arc), size=(3, 200))]
    x, y = b - a, c - a
    cross = x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]
    ok = abs(cross) > anchor[2] ** 2 * .25
    if not ok.any():
        return None
    x, y, a = x[ok], y[ok], a[ok]
    delta = ((x * x).sum(1)[:, None] * y - (y * y).sum(1)[:, None] * x) / cross[ok, None]
    centre = a + .5 * delta[:, ::-1] * [1, -1]
    radius = np.linalg.norm(centre - a, axis=1)
    ok = (abs(radius - anchor[2]) < .17 * anchor[2]) & (np.linalg.norm(centre - anchor[:2], axis=1) < 1.05 * anchor[2])
    if not ok.any():
        return None
    p = np.column_stack([centre, radius])[ok]

    def radial(q):
        return np.linalg.norm(q[:, None, :2] - arc, axis=-1) - q[:, None, 2]

    near = abs(radial(p)) < 2.1
    angles = np.floor(np.arctan2(arc[:, 1] - p[:, None, 1], arc[:, 0] - p[:, None, 0]) * 36 / np.pi).astype(int) % 72
    votes = np.zeros((len(p), 72), bool)
    i, j = np.where(near)
    votes[i, angles[i, j]] = True
    score = votes.sum(1) - 1.5 * abs(p[:, 2] - anchor[2])
    chosen = np.argmax(score)
    q = p[chosen]
    for _ in range(3):
        rim = arc[np.abs(radial(q[None]))[0] < 2.1]
        if len(rim) < 3:
            return None
        q = least_squares(lambda v: np.r_[np.linalg.norm(rim - v[:2], axis=1) - v[2], 2 * (v[2] - anchor[2])],
                          q, loss="soft_l1").x
    return q, float(votes[chosen].mean())


def track(path: Path) -> tuple[np.ndarray, int]:
    """Circle parameters in film pixels and a representative sRGB colour."""
    cap = cv2.VideoCapture(str(path))
    seen = []
    velocity = np.zeros(2)
    try:
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Cannot read the ball in {path}")
        pos, colour = initial_ball(frame)
        seen.append(pos)
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            guess = pos.copy()
            guess[:2] += velocity
            x, y = np.maximum(0, (guess[:2] - 2.5 * guess[2]).astype(int))
            w = int(guess[2] * 5)
            crop = frame[y:y + w, x:x + w]
            edges = cv2.findContours(red(crop), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if crop.size else []
            found = arc_fit(np.concatenate(edges)[:, 0].astype(float) + [x, y], guess) if edges else None
            if found is None or found[1] < .28:
                raise ValueError(f"Ball lost in frame {len(seen)} of {path.name}")
            velocity = .3 * velocity + .7 * (found[0][:2] - pos[:2])
            pos = found[0]
            seen.append(pos)
    finally:
        cap.release()
    if len(seen) < 4:
        raise ValueError(f"No pick-up in {path.name}")
    return np.asarray(seen), colour


def sight(camera: dict, size, xy: np.ndarray):
    """Perspective rays and 3D centres. The bottom of the ball is on y=0 at first."""
    at, right, up, back = (np.array(camera[k]) for k in ("position", "right", "up", "back"))
    lens = size[1] * .5 / np.tan(np.radians(camera["fov_y"]) * .5)
    uv = (xy[:, :2] - np.array(size) * .5) / lens
    rays = -back + uv[:, :1] * right - uv[:, 1:] * up
    scale = xy[:, 2] / lens / np.sqrt(np.linalg.norm(rays, axis=1))
    first = slice(0, max(2, len(xy) // 7))
    if at[1] <= 0 or np.any(scale[first] <= rays[first, 1]) or np.any(scale <= 0):
        raise ValueError("The first frames must show a ball resting on the ground")
    depth = at[1] / (scale[first] - rays[first, 1])
    radius = np.median(scale[first] * depth)
    return radius, at + (radius / scale)[:, None] * rays, at, rays


def ease(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def hand_indices(body):
    return T([[body.at[s + "Hand"]] + [body.at[f"{s}Hand{f}{k}"] for f in FINGERS for k in (1, 2, 3, 4)]
              for s in SIDES])


def grasp(m: Moves, take: Take, info: dict, size, circ: np.ndarray, log=print):
    """Resolve the depth against both palms, with no hand constraint before contact."""
    body, fps = m.body, float(info["fps"])
    r, actual, at, rays = sight(info["camera"], size, circ)
    initial = np.median(circ[:max(3, len(circ) // 7)], axis=0)
    moved = np.flatnonzero(np.linalg.norm(circ[:, :2] - initial[:2], axis=1) >= .25 * initial[2])
    if not len(moved) or moved[0] < 3:
        raise ValueError("A pick-up needs the stationary ball and the lift")
    first = moved[0]
    floor = np.median(actual[:max(3, first // 2)], axis=0)
    floor[1] = r
    sample = np.arange(len(take.th)) * fps * info["rate"] / take.fps + info["from"]
    current = np.arange(len(circ))
    hand = hand_indices(body)
    pose = m.pose(T(CubicSpline(sample, take.th)(current.clip(sample[0], sample[-1]))), torch.zeros(len(GROW), dtype=D))
    h = pose["P"][:, hand].numpy()
    dirs = rays / np.linalg.norm(rays, axis=1)[:, None]
    dv = h - at
    plane = dv - dirs[:, None, None] * np.sum(dirs[:, None, None] * dv, -1, keepdims=True)
    # A hand must overlap the ball on screen and be near it in depth.
    overlap = np.sort(np.linalg.norm(plane, axis=-1), axis=2)[:, :, 3] < r
    close = overlap & (np.linalg.norm(h[:, :, 9] - actual[:, None], axis=-1) < 5 * r)
    grip = np.zeros_like(close, dtype=float)
    for i, side in enumerate(SIDES):
        hits = np.flatnonzero(median_filter(close[:, i].astype(int), 5))
        if len(hits):
            grip[:, i] = ease(hits[0] - .23 * fps, hits[0] + .12 * fps, current)
            log("[ball] touch", side, round(hits[0] / fps, 2))
    if grip[first].sum() <= 0:
        raise ValueError("No hand at the ball when it leaves the ground")
    knuckles = h[:, :, [5, 9, 13, 17]].mean(2)
    palm = np.stack([pose["G"][:, body.at[s + "Hand"]].numpy() @ body.axes[s + "palm"][0] for s in SIDES], axis=1)
    # Apparent diameter determines depth less precisely than the contour
    # determines the ray. Use the hands to refine only the depth along it.
    centres = knuckles + palm * (r + .01)
    depth = np.sum((centres - actual[:, None]) * dirs[:, None], axis=-1)
    offset = np.sum(depth * grip, axis=1) / (grip.sum(1) + .5)
    path = gaussian_filter1d(actual + offset[:, None] * dirs, fps * .066, axis=0, mode="nearest")
    path = floor + ease(first - .20 * fps, first + .22 * fps, current)[:, None] * (path - floor)
    when = sample.clip(0, len(current) - 1)
    path = CubicSpline(current, path)(when)
    path[:, 1] = path[:, 1].clip(r)
    log("[ball] radius", round(r * 1000, 1), "mm, lift", round(first / fps, 2), "s")
    # Preserve the exact zero before contact. A cubic overshoot would
    # otherwise start the hold while the hand is still at the hip.
    return r, path, PchipInterpolator(current, grip)(when).clip(0, 1), hand


def solve_hand(m: Moves, take: Take, prop, rounds: int = 34, log=print, *, skin=None) -> Take:
    """Constrain the skin to the observed sphere. Keep feet fixed, let arms, shoulders and spine share the reach."""
    radius, path, contact, hand = prop
    body, n = m.body, len(take.th)
    lay = Lay(body, m)
    from .apart import Apart
    from . import pads
    if skin is None:
        skin = list(pads.hands(body))
    log("[sphere] contact on " + ("posed soft-body hands" if skin[0].live else "linear hand cache"))
    apart = Apart(body, m, shins=True)
    grow = torch.zeros(len(GROW), dtype=D)
    # Every sample needs contact constraints. Interpolating a correction
    # onto a moving wrist can take a knuckle through the object between solves.
    want = T(take.th)
    th = want.clone()
    frames, width = want.shape
    centre, grip = T(path), T(contact)
    give = lay.gives.copy()
    for name, k in m.slot.items():
        if "Arm" in name:
            give[k] *= 4
        if "Hand" in name:
            give[k] *= 2
        if name.startswith("Spine"):
            give[k] = 1.25 * RAD
        if "Shoulder" in name:
            give[k] = 2 * RAD
    low, high = habits(m)[2:]
    for side in SIDES:
        shoulder, elbow, wrist = (body.pivot[body.at[side + bone]] for bone in ("Arm", "ForeArm", "Hand"))
        arm, fore = elbow - shoulder, wrist - elbow
        axis = body.axes[side + "ForeArm"][0]
        low[m.slot[side + "ForeArm bend"]] = -np.arctan2(np.cross(arm, fore) @ axis, arm @ fore)
    free = np.flatnonzero(give > 0)
    # A straight elbow is a stop inside the contact solve. If the forearm
    # were clipped afterwards the predicted fingertip could move back
    # through the ball or floor, even when the linear step was feasible.
    from .bounds import Lower
    elbows = [m.slot[side + "ForeArm bend"] for side in SIDES]
    straight = Lower([list(free).index(k) for k in elbows])
    preserve = T(np.where(give > 0, give, 1.) ** -2).expand(frames, -1)
    eye = torch.eye(width, dtype=D)[None, free].expand(frames - 1, -1, -1)
    stiffness = brisk(m, take.fps)
    calm = T((np.maximum(give[free], .001) * (5.4 / take.fps)) ** -2).expand(frames - 1, -1)
    # During initial iterations use the knuckles and palm normal. The
    # fingers may initially be on the wrong side of the ball.
    guide = torch.stack([m.pivot[hand[i, [5, 9, 13, 17]]].mean(0) + T(body.axes[s + "palm"][0]) * (radius + .013)
                         for i, s in enumerate(SIDES)])
    index = torch.arange(frames)[:, None]
    bones = hand[:, 0][None, :, None].expand(frames, -1, -1)
    ones = torch.ones(frames, 2, 1, dtype=D)
    for step in range(rounds):
        pose = m.pose(th, grow)
        rows = Rows(frames, width, 1)
        x, jac, _ = m.rows(pose, index.expand(-1, 2), guide[None].expand(frames, -1, -1), bones, ones)
        jac = jac.transpose(2, 3).reshape(frames, 6, width)
        residual = x - centre[:, None]
        strength = .008 if step < 8 else .018
        rows.add("centre", residual.flatten(1), jac, (grip / strength ** 2).repeat_interleave(3, dim=1))
        if step >= 4:
            for i, side in enumerate(SIDES):
                surface = skin[i]
                slots = surface.slots
                points = surface.posed(pose["G"].numpy(), pose["P"].numpy())
                chosen, bottom = surface.closest(points, centre.numpy())
                point, tangent = surface.rows(m, pose, index, points, chosen)
                delta = point - centre[:, None]
                dist = delta.norm(dim=-1).clamp_min(.001)
                slope = torch.einsum("fnki,fni->fnk", tangent, delta / dist[..., None])
                gap = dist - radius
                # All segments resist penetration. Only the active palm
                # and pads are drawn in to support the object.
                force = T(np.array([.15 if k == 0 else .7 if k in (1, 16) else 1. if k % 3 == 0 else .2 for k in slots]))
                w = grip[:, i:i + 1] * force[None] / (.005 if step < 9 else .0028) ** 2
                # Start with a forgiving collision constraint while finding
                # the side of each phalanx. Then enforce the two solid surfaces
                # together as the trust region shrinks.
                contact_sigma = .002 if step < 11 else .00065 if step < 20 else .00020
                w = torch.where(gap < 0, torch.full_like(w, 1 / contact_sigma**2), w)
                rows.add(side, gap, slope, w)
                # The grounded sphere is large enough to hide fingers that
                # would otherwise pass through the floor before it lifts.
                if torch.any(centre[:, 1] < radius * 2):
                    lowpoint, jac = surface.rows(m, pose, index, points, bottom)
                    y = lowpoint[..., 1]
                    rows.add(side + " floor", y, jac[..., 1], (y < 0).to(D) / contact_sigma**2)
        if step >= 2:
            apart.rows(rows, pose, 1, sigma=.002 if step < 10 else .0009)
        rows.plain("film", th - want, preserve)
        over = th - torch.minimum(torch.maximum(th, low), high)
        rows.plain("limit", over, (over != 0).to(D) / RAD ** 2)
        lay.limits.rows(rows, th, .65 * RAD)
        lay.fingers.rows(rows, m, pose, .0006)
        rows.smooth("smooth", th, stiffness * 2)
        rows.pair("calm", torch.diff((th - want)[:, free], dim=0), -eye, eye, calm)
        small = Rows(frames, len(free), 1)
        for key in ("H0", "H1", "H2"):
            setattr(small, key, getattr(rows, key)[:, free][:, :, free])
        small.g = rows.g[:, free]
        # A trust region for each unlocked joint prevents the closest
        # vertex walking back and forth across a knuckle.
        hold = T(np.minimum(give[free], .06) ** -2) * min(18., .2 * 1.22 ** step)
        update = small.solve(hold, torch.ones(1, dtype=D), lower=straight,
                             minimum=low[elbows] - th[:, elbows])[0]
        update = torch.clamp(th[:, free] + update, low[free], high[free]) - th[:, free]
        most = float(update.abs().max())
        if step % 5 == 0:
            log("[ball] round", step, "largest step", round(most / RAD, 2), "degrees")
        th[:, free] += update * min(.86 if step < 10 else .52, 12 * RAD / max(1e-8, most))
    return replace(take, th=th.numpy())


def pick_up(m: Moves, take: Take, info: dict, path: Path, observations: Path, log=print) -> tuple[Take, dict]:
    """Return a fitted motion and the corresponding prop in its own frame clock."""
    if take.loop or len(take.th) < 4:
        raise ValueError("A pick-up requires a complete non-looping gesture")
    circles, colour = track(path)
    with np.load(observations) as seen:
        prop = grasp(m, take, info, seen["size"], circles, log)
    return fit_pickup(m, take, prop, colour, log)


def clearance(skin, pose, centres, radius):
    """Metres the hand can move in any direction before touching the sphere."""
    distances = []
    for hand in skin:
        v = hand.posed(pose["G"].numpy(), pose["P"].numpy())
        delta = v - centres[:, None]
        nearest = np.sqrt(np.einsum("fvi,fvi->fv", delta, delta).min(1))
        distances.append(np.maximum(0., nearest - radius))
    return np.column_stack(distances)


def fit_pickup(m: Moves, take: Take, prop, colour: int, log=print) -> tuple[Take, dict]:
    from . import pads
    skin = list(pads.hands(m.body))
    fitted = solve_hand(m, take, prop, log=log, skin=skin)
    radius, centres, contact, _ = prop
    pose = m.pose(T(fitted.th), torch.zeros(len(GROW), dtype=D))
    free = clearance(skin, pose, centres, radius)
    first = int(np.flatnonzero(contact.max(axis=1) > 0)[0])
    return fitted, {
        "radius": round(float(radius), 6), "centre": centres.round(5).tolist(), "colour": colour,
        "reach": first / take.fps, "grip": contact.round(4).tolist(),
        "clearance": free.round(5).tolist(),
    }
