"""Hair of the head: where it grows, which way it is combed, how it hangs.

What a portrait shows is measured: the hairline, the parting, which way strands run, how far the hair stands off the skull, where it ends,
its waves and its colour. What it does not show is filled in by two rules that hold for any head. Combed hair flows from the parting to the
nape the way water would, around the ears, so its direction is the slope of a harmonic function on the scalp. And hair rooted nearer the
parting lies on top of hair rooted further along, so a strand rises off the scalp in step with how much hair it has passed over.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ...contract import ROOT
from . import film
from .hair_head import Head, Patch, Portrait, cover, ramp, unit
from .hair_optics import absorption_of
from .hair_round import ENOUGH, Room, work

SOURCE = ROOT / "web" / "lab" / "hair"
CACHE = ROOT / "workspace" / "studies" / "hair" / "cache"


@dataclass
class Seen:
    """The hair in one picture of the head, two pixels a millimetre."""

    shot: Portrait
    box: tuple[int, int, int, int]
    f: float  # picture pixels to work pixels
    colour: np.ndarray  # linear
    hair: np.ndarray  # bool
    skull: np.ndarray  # bool, the bald head without its ears
    ears: np.ndarray = None  # bool
    head: Head = None
    turn: np.ndarray = None  # angle of strands, radians, x right and y down
    sure: np.ndarray = None
    skin: np.ndarray = None  # bool, the rest of the person: skin and clothes
    name: str = ""  # of the view

    def to(self, x: np.ndarray) -> np.ndarray:
        return (self.shot.project(x) - np.array(self.box[:2]) + 0.5) * self.f - 0.5

    def read(self, a: np.ndarray, uv: np.ndarray) -> np.ndarray:
        a, uv = a.astype(np.float32), uv.astype(np.float32).reshape(-1, 1, 2)
        parts = [cv2.remap(a, uv[i : i + 30000], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for i in range(0, max(1, len(uv)), 30000)]
        return np.concatenate(parts).reshape(len(uv), -1)


BELOW = 150  # millimetres of a picture looked at below the head: long hair ends on the chest


def find_hair(head: Head, shot: Portrait, scale: float = 2.0) -> Seen:
    """Outline of the hair, by colour: hair is what surrounds the bald skull, skin is what the middle of the face is made of."""
    g, x = head.groups, head.x
    on_head = (g["head"] > 0.3) & (x[:, 1] > head.pivot("Neck")[1])
    uv = shot.project(x[on_head])
    lo, hi, s = uv.min(0), uv.max(0), shot.scale
    h, w = shot.image.shape[:2]
    box = (max(0, int(lo[0] - 130 * s)), max(0, int(lo[1] - 70 * s)), min(w, int(hi[0] + 130 * s)), min(h, int(hi[1] + BELOW * s)))
    f = scale / s
    crop = np.clip(shot.image[box[1] : box[3], box[0] : box[2]], 0, 1).astype(np.float32)
    small = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    H, W = small.shape[:2]
    seen = Seen(shot, box, f, small, None, None, head=head)
    at = seen.to(x)
    front = shot.facing(head.n) > 0

    paint = lambda keep: cover(at, head.quads[(keep & front)[head.quads].all(1)], (H, W))

    body = paint(x[:, 1] > head.pivot("Neck")[1] - 0.25)
    skull, face = paint(on_head & (x[:, 1] > head.pivot("Head")[1] - 0.09)), paint(g["hockey_mask"] > 0.5)
    ears = paint(g["ears"] > 0.5)
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    rgb = (small ** (1 / 2.2) * 255).astype(np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    busy = np.sqrt(cv2.GaussianBlur((grey - cv2.GaussianBlur(grey, (0, 0), 1.6)) ** 2, (0, 0), 4))
    rim = np.concatenate([lab[:6].reshape(-1, 3), lab[: H // 2, :4].reshape(-1, 3), lab[: H // 2, -4:].reshape(-1, 3)])
    person = np.linalg.norm(lab - np.median(rim, 0), axis=2) + 3 * busy > 14
    top = np.flatnonzero(skull.any(1))[0]
    yy = np.mgrid[0:H, 0:W][0]
    m = np.full((H, W), cv2.GC_PR_BGD, np.uint8)
    m[(body == 0) & person] = cv2.GC_PR_FGD
    m[(skull == 1) & (face == 0) & (ears == 0) & (yy < top + 150 * scale / 2)] = cv2.GC_PR_FGD
    m[~person] = cv2.GC_BGD
    m[cv2.erode(face, disc(int(4.5 * scale))) == 1] = cv2.GC_BGD
    around = (cv2.dilate(skull, disc(int(3 * scale))) == 1) & (skull == 0) & (yy < top + 65 * scale) & (cv2.erode(person.astype(np.uint8), disc(3)) == 1)
    m[around] = cv2.GC_FGD
    # An ear is red, but where it looks more like the face than like the hair it is not hair. Each by itself: one may be covered.
    core = cv2.erode(face, disc(int(4.5 * scale))) == 1
    if core.sum() > 400 * scale**2 and around.sum() > 100:
        plain, dark = np.median(lab[core], 0), np.median(lab[around], 0)
        parts, which = cv2.connectedComponents(cv2.erode(ears, disc(int(1.2 * scale))))
        for i in range(1, parts):
            k = which == i
            if k.sum() > 10 * scale**2 and (np.linalg.norm(lab[k] - plain, axis=1) < np.linalg.norm(lab[k] - dark, axis=1)).mean() > 0.5:
                m[k] = cv2.GC_BGD
    tone = np.dstack([lab[..., 1], lab[..., 2], 0.6 * lab[..., 0]]).clip(0, 255).astype(np.uint8)
    cv2.setRNGSeed(1)
    cv2.grabCut(tone, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    hair = cv2.morphologyEx(((m == 1) | (m == 3)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # The hair round the skull, and locks that come out again on the far side of face or neck.
    _, label, stats, _ = cv2.connectedComponentsWithStats(hair)
    whole = np.unique(label[around & (hair == 1)])[-3:] if around.any() else np.arange(1, len(stats))
    apart = 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] > max(60 * scale**2, 0.004 * stats[1:, cv2.CC_STAT_AREA].max(initial=0)))
    seen.hair = np.isin(label, np.union1d(whole, apart)) & (hair == 1)
    seen.skull = paint(on_head & (x[:, 1] > head.pivot("Head")[1] - 0.09) & (g["ears"] < 0.5)) == 1
    seen.ears = (ears == 1) & ~seen.skull
    seen.skin = cv2.morphologyEx((person & ~seen.hair & (yy > top)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) == 1
    # Strand direction: finest detail the picture has, gathered over a couple of millimetres.
    fine = cv2.GaussianBlur(grey, (0, 0), 0.45 * scale) - cv2.GaussianBlur(grey, (0, 0), 1.6 * scale)
    gx, gy = cv2.Sobel(fine, cv2.CV_64F, 1, 0), cv2.Sobel(fine, cv2.CV_64F, 0, 1)
    J = [cv2.GaussianBlur(t * seen.hair, (0, 0), 1.8 * scale) for t in (gx * gx, gx * gy, gy * gy)]
    seen.turn = 0.5 * np.arctan2(2 * J[1], J[0] - J[2]) + np.pi / 2
    seen.sure = np.hypot(J[0] - J[2], 2 * J[1]) / (J[0] + J[2] + 1e-6) * seen.hair
    return seen


# ------------------------------------------------------------------ the scalp


def cotangent(head: Head, tris: np.ndarray) -> sparse.csr_matrix:
    """Stiffness matrix of a smooth function on these triangles."""
    x = head.x[tris]
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j, o = tris[:, k], tris[:, (k + 1) % 3], x[:, (k + 2) % 3]
        a, b = x[:, k] - o, x[:, (k + 1) % 3] - o
        w = 0.5 * np.clip((a * b).sum(1) / np.maximum(np.linalg.norm(np.cross(a, b), axis=1), 1e-12), 0.02, 20)
        rows += [i, j, i, j]
        cols += [j, i, i, j]
        vals += [-w, -w, w, w]
    n = len(head.x)
    return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def neighbours(head: Head, keep: np.ndarray, side: np.ndarray = None) -> sparse.csr_matrix:
    """Row-normalised mean over the kept neighbours of each point, never across a parting when `side` tells which is which."""
    q = head.quads[keep[head.quads].all(1)]
    e = np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)])
    if side is not None:
        e = e[side[e[:, 0]] * side[e[:, 1]] >= 0]
    n = len(head.x)
    A = sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float64)
    return sparse.diags(1 / np.maximum(1, np.asarray(A.sum(1)).ravel())) @ A


@dataclass
class Scalp:
    head: Head
    seen: Seen
    edge: np.ndarray  # metres inside the hairline; negative outside
    keep: np.ndarray
    middle: np.ndarray  # of the skull
    crown: np.ndarray
    part: np.ndarray  # points of the parting on the scalp, front to back; empty without one
    part_at: float  # metres to the character's left
    part_sure: float
    long: bool
    passed: np.ndarray  # 0 at the parting, 1 where hair leaves the scalp
    way: np.ndarray  # direction of growth along the scalp
    plain: np.ndarray  # the same before the picture turned it: along every edge, never across it
    lift: callable  # thickness of the hair over a scalp point, metres
    ends: np.ndarray  # lowest hair on the character's left and right, metres of height
    tucked: tuple[bool, bool]  # left and right ear in plain sight
    wider: callable  # how much further out the outermost hair is laid than the picture has it, by height and side, metres, so that it hangs there
    colour: np.ndarray
    stray: float  # how unruly the hair is: degrees strokes stray from their surroundings
    uneven: float  # and metres the outline goes up and down
    inward: np.ndarray  # at the front hairline, the way into the scalp; nothing elsewhere
    fountain: float  # hair leaves the parting this far back from square to it, radians
    flow: "Flow"  # the way hair runs in the pictures
    curtain: "Curtain"  # and where it hangs beside the face; None for hair that does not hang
    behind: tuple  # left and right: hair falls behind the shoulder
    bare_ear: np.ndarray = None  # points of the ears no hair hangs over
    ear_z: tuple = (0.0, 0.0)  # left and right: hair above an ear falls from behind here
    room: Room = None  # the room hair fills, when pictures from all round have shown it
    fringe: np.ndarray = None  # points of the forehead's edge that short hair hangs over
    notes: dict = field(default_factory=dict)
    cover: np.ndarray = None  # how much of the skin hair covers beside the hairline, 0 to 1, and how far pictures could tell
    sure: np.ndarray = None
    fore: np.ndarray = None  # (left and right, 32 heights) how far forward the hair behind the face comes, see `fore_of`
    brow: np.ndarray = None  # (64 directions) how far hair comes in over the forehead, see `brow_of`
    around: dict = None  # the outline of the hair seen from the front and from the side, see `outlines`


def hairline(head: Head, seen: Seen, sides: list[Seen] = ()) -> np.ndarray:
    """How far inside the growth of hair each point lies. The portrait decides where it can see, anatomy elsewhere. Pictures from the `sides` help it
    where forehead and temples turn away."""
    x, g, shot = head.x, head.groups, seen.shot
    skin = (g["skin_exterior"] > 0.99) & (head.bone_weight("Head") + head.bone_weight("Neck") + head.bone_weight("Jaw") > 0.5)
    ear = x[g["ears"] > 0.5]
    ears = cKDTree(ear)
    to_ear = ears.query(x)[0]
    skull_base = head.pivot("Head")[1]
    nape = skull_base - 0.016 + 0.012 * ramp(0.02, 0.06, np.abs(x[:, 0]))
    face = g["hockey_mask"] > 0.5
    keep = skin & (g["ears"] < 0.01) & (x[:, 1] > nape) & ~face
    keep &= ~((x[:, 1] < ear[:, 1].max() - 0.004) & (x[:, 2] < ear[:, 2].max() - 0.01) & (to_ear < 0.008))
    # In front of the ear hair stops at the middle of it.
    before = (x[:, 2] > np.percentile(ear[:, 2], 70)) & (np.abs(x[:, 0]) > 0.04)
    keep &= ~(before & (x[:, 1] < ear[:, 1].mean() + 0.004))
    # Behind the ear the hairline leaves it at the back and runs down and backward to the nape. Below the lobe the side of the neck is bare.
    low, back = ear[:, 1].mean(), np.percentile(ear[:, 2], 15) - 0.006
    keep &= ~((np.abs(x[:, 0]) > 0.03) & (x[:, 1] < low) & (x[:, 2] > back - 0.6 * (low - x[:, 1])))
    brow = x[(g["left_brow_region"] > 0.5) | (g["right_brow_region"] > 0.5)][:, 1].max()
    shown = skin & (shot.facing(head.n) > 0.22) & (x[:, 1] > brow - 0.012) & (g["ears"] < 0.01)
    past = cKDTree(x[skin & ~face]).query(x)[0]
    mask = cv2.GaussianBlur(seen.hair.astype(np.float32), (0, 0), 1.5)
    votes, weight = np.zeros(len(x)), np.zeros(len(x))
    look = ramp(0.15, 0.6, shot.facing(head.n[shown])) + 1e-3
    votes[shown], weight[shown] = look * seen.read(mask, seen.to(x[shown]))[:, 0], look
    for v in sides:
        k = skin & (v.shot.facing(head.n) > 0.35) & (x[:, 1] > brow - 0.012) & (x[:, 2] > np.percentile(ear[:, 2], 60)) & (g["ears"] < 0.01)
        w = 0.7 * ramp(0.35, 0.8, v.shot.facing(head.n[k]))
        votes[k] += w * v.read(cv2.GaussianBlur(v.hair.astype(np.float32), (0, 0), 1.5), v.to(x[k]))[:, 0]
        weight[k] += w
        shown |= k
    keep[shown] = (votes[shown] > 0.5 * weight[shown]) & (past[shown] < 0.009)
    # Lips and lids belong to no part of the face model's mask, and still no hair grows there: only what hangs together with the scalp counts.
    quads = head.quads[keep[head.quads].all(1)]
    pair = np.concatenate([quads[:, [i, (i + 1) % 4]] for i in range(4)])
    part = csgraph.connected_components(sparse.coo_matrix((np.ones(len(pair)), pair.T), (len(x), len(x))), directed=False)[1]
    keep &= part == np.bincount(part[keep]).argmax()
    inside, outside = x[keep], x[skin & ~keep]
    d = np.where(keep, cKDTree(outside).query(x)[0], -cKDTree(inside).query(x)[0])
    A = neighbours(head, skin)
    for _ in range(14):
        d = np.where(skin, 0.5 * d + 0.5 * (A @ d), d)
    return np.where(skin, d, -1.0)


def over_the_skull(middle: np.ndarray, start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """The plane through the middle of the skull that holds both points: its normal, the way along it from the start, and how far the end is."""
    a, b = unit(start - middle), unit(end - middle)
    normal = unit(np.cross(a, b))
    return normal, np.cross(normal, a), float(np.arccos(np.clip(a @ b, -1, 1)))


def parting(head: Head, seen: Seen, edge: np.ndarray, middle: np.ndarray, crown: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For partings that start so many metres to the character's left and run to this crown: how plainly the picture shows each, by its light and by its slant.

    Strands run on across any other line over the head; at a parting they start. So along each line that could be one, compare the
    fine light and dark on its two sides, and look for the pale skin or dark furrow of the parting itself. That alone is fooled by any deep
    shade beside it. But where hair rises from a parting its strands stand in a V: on either side they lean away from the line.
    """
    x = head.x
    keep = edge > 0
    grey = cv2.cvtColor((seen.colour ** (1 / 2.2)).astype(np.float32), cv2.COLOR_RGB2GRAY)
    fine, soft = grey - cv2.GaussianBlur(grey, (0, 0), 5), cv2.GaussianBlur(grey, (0, 0), 1.0)
    inside = cv2.GaussianBlur(seen.hair.astype(np.float32), (0, 0), 1.0)
    top = x[keep]
    tree = cKDTree(top)
    front = np.flatnonzero(keep & (edge < 0.004) & (x[:, 2] > middle[2] + 0.03) & (x[:, 1] > middle[1]))
    off = np.arange(-12, 13.0)
    c = len(off) // 2
    level = lambda v: (v - v.mean()) / (v.std() + 1e-6)
    grid = np.arange(-0.065, 0.0651, 0.001)
    same, furrow, lean = np.zeros(len(grid)), np.zeros(len(grid)), np.zeros(len(grid))
    slope_, mm = np.sin(2 * seen.turn) * seen.sure, seen.shot.scale * seen.f
    for i, a in enumerate(grid):
        start = x[front[np.abs(x[front, 0] - a).argmin()]] * [0, 1, 1] + [a, 0, 0]
        _, along, span = over_the_skull(middle, start, crown)
        t = np.linspace(0.03, 0.85 * span, 90)[:, None]
        d = np.cos(t) * unit(start - middle) + np.sin(t) * along
        d = d[seen.shot.facing(d) > 0.12]
        if len(d) < 12:
            continue
        r = np.linalg.norm(top[tree.query(middle + d * 0.1)[1]] - middle, axis=1)
        u = seen.to(middle + d * (r[:, None] + 0.008))
        beside = [np.mean([seen.read(slope_, u + [side * o * mm, 0])[:, 0] for o in (3, 5, 7, 9)], 0) for side in (-1, 1)]
        lean[i] = np.minimum(beside[0], -beside[1]).mean()
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(u, axis=0), axis=1))]
        m = int(2 * far[-1])
        if m < 24:
            continue
        v = np.stack([np.interp(np.linspace(0, far[-1], m), far, u[:, k]) for k in (0, 1)], 1)
        ahead = unit(np.gradient(v, axis=0))
        strip = (v[:, None] + np.stack([-ahead[:, 1], ahead[:, 0]], 1)[:, None] * off[None, :, None]).reshape(-1, 2)
        F, S, K = (seen.read(f, strip).reshape(m, -1) for f in (fine, soft, inside))
        ok = K.min(1) > 0.6
        if ok.sum() < 20:
            continue

        def run_on(w):
            best = -1.0
            for shift in range(-8, 9):
                k = np.arange(max(0, -shift), min(m, m - shift))
                k = k[ok[k] & ok[k + shift]]
                if len(k) > 15:
                    best = max(best, float((level(F[k, c - w]) * level(F[k + shift, c + w])).mean()))
            return best

        same[i] = np.mean([run_on(w) for w in (3, 4, 5)])
        dip = S[ok][:, c - 1 : c + 2].mean(1) - (S[ok][:, c - 6 : c - 3].mean(1) + S[ok][:, c + 4 : c + 7].mean(1)) / 2
        furrow[i] = dip.mean() / (dip.std() + 0.02)
    ease = lambda v: np.convolve(np.pad(v, 1, mode="edge"), np.ones(3) / 3, "valid")
    beside = np.array([np.mean([np.median(v) if len(v) else 0.0 for v in (same[max(0, i - 20) : max(0, i - 6)], same[i + 7 : i + 21])]) for i in range(len(grid))])
    score = (np.clip(beside - ease(same), 0, None) + np.abs(ease(furrow))) * np.exp(-((grid / 0.09) ** 2))
    return grid, score, np.clip(ease(lean), 0, None)


# How far before the line one sees the roots of long hair begin over the forehead, metres, and how much further beside the start of a parting: measured on a laid head beside its portrait.
BEFORE = (0.008, 0.005)


def survey(head: Head, seen: Seen, also: list[Seen] = (), round_: dict = {}) -> Scalp:
    """`seen` from the front decides hairline, parting and outline. Other views add strokes on the sides and where the ends are. `round_`: pictures
    from all round by the names of the turnaround's cameras; together they give the room the hair fills."""
    x, shot = head.x, seen.shot
    edge = hairline(head, seen, [v for n, v in round_.items() if n in ("front_west", "front_east", "west", "east")])
    keep = edge > 0
    middle = np.array([0.0, x[keep][:, 1].max() - 0.095, x[keep][:, 2].mean()])
    ray = unit(x - middle)
    # A parting seldom runs straight back. Of the crowns it could run to, the one along whose line the picture shows it most plainly.
    found = []
    for aside in np.arange(-0.028, 0.0281, 0.004):
        crown = np.flatnonzero(keep)[(ray[keep] @ unit(np.array([aside / 0.095, 0.80, -0.60]))).argmax()]
        found.append((aside, crown, *parting(head, seen, edge, middle, x[crown])))
    light, lean = (np.stack([f[k] for f in found]) for k in (3, 4))
    plain = (light / light.max() + lean / max(0.05, lean.max())) * np.exp(-((np.array([f[0] for f in found]) / 0.05) ** 2))[:, None]
    q, i = np.unravel_index(plain.argmax(), plain.shape)
    leans, crown, grid = found[q][:3]
    at, sure = float(grid[i]), float(plain[q, i] / max(1e-6, plain[q][np.abs(grid - grid[i]) > 0.012].max()))
    front = keep & (edge < 0.004) & (x[:, 2] > middle[2] + 0.03) & (x[:, 1] > middle[1])
    start = np.flatnonzero(front)[np.abs(x[front, 0] - at).argmin()]
    # Height of the lowest hair on each side decides between hair that hangs and hair that stands.
    mm = shot.scale * seen.f * 1e3
    ys, xs = np.nonzero(seen.hair)
    axis = seen.to(middle[None])[0]
    level = lambda py: middle[1] - (py - axis[1]) / mm
    ends = np.array([level(np.percentile(ys[(xs > axis[0]) == side], 99.6)) if ((xs > axis[0]) == side).any() else middle[1] for side in (True, False)])
    label, box = cv2.connectedComponentsWithStats(seen.hair.astype(np.uint8))[1:3]
    ys_, xs_ = np.nonzero(label == 1 + int(box[1:, cv2.CC_STAT_AREA].argmax())) if len(box) > 1 else (ys, xs)  # an arm at the lower edge of the picture may look like hair
    from_front = np.array([level(np.percentile(ys_[(xs_ > axis[0]) == side], 99.8)) if ((xs_ > axis[0]) == side).any() else middle[1] for side in (True, False)])
    ear_low = x[head.groups["ears"] > 0.5][:, 1].min()
    long = bool(ends.min() < ear_low - 0.01)
    if long:
        # One sees long hair begin where it covers half of the skin, and over the forehead, where hairs run up from their roots, that takes all that grow on the first `BEFORE` of the scalp. So their
        # roots begin so much before the line one sees. Down the temples hair from further up falls over the edge and hides it.
        into = slope(head, head.patch(edge > -0.02).tris, edge)
        # Where the parting begins hair leaves to both sides, and still less of the skin there is covered from elsewhere.
        before = BEFORE[0] + BEFORE[1] * np.exp(-(((x[:, 0] - at) / 0.012) ** 2)) * (sure > 1.0)
        edge = np.where(edge > -0.5, edge + before * ramp(0.25, 0.55, into[:, 1]) * ramp(0.0, 0.03, x[:, 2] - x[head.groups["ears"] > 0.5][:, 2].max()) * (edge > -0.02), edge)
        keep = edge > 0
        front = keep & (edge < 0.004) & (x[:, 2] > middle[2] + 0.03) & (x[:, 1] > middle[1])
        start = np.flatnonzero(front)[np.abs(x[front, 0] - at).argmin()]
    # From the front, shoulders hide the ends of hair that falls behind them.
    for v in also if long else ():
        a = v.to(middle[None])[0]
        rows = np.flatnonzero(v.hair.sum(1) > 3 * v.shot.scale * v.f)
        ends = np.minimum(ends, middle[1] - (rows.max() - a[1]) / (v.shot.scale * v.f * 1e3) + 0.006)
    drawn_on = [seen, *also]
    whole = max((v for v in drawn_on if v is seen or v.shot.turn[2][2] > 0.97), key=lambda v: (lambda r: r.max() / (v.shot.scale * v.f) if len(r) else 0)(np.flatnonzero(v.hair.any(1)) - v.to(middle[None])[0][1]))
    lift, top = thickness(head, seen, middle)
    room = off = None
    if len(round_) >= ENOUGH:
        front_ = [seen] if whole is seen else [seen, whole]
        room = Room(head, [*front_, *(round_[n] for n in ("back", "west", "east", "front_west", "front_east", "back_west", "back_east", "above", "below") if n in round_)], ends.min() - 0.09, len(front_))
        off = settled_thickness(head, keep, room.thickness(keep))
        tree = cKDTree(x[keep])
        lift = lambda p: (lambda d, k: (off[keep][k] / (d + 1e-4)).sum(1) / (1 / (d + 1e-4)).sum(1))(*tree.query(p, k=3))
        drawn_on = [seen, *round_.values()]
    # The parting runs in a plane from the hairline over the skull to the crown, or part of the way there. Where the outline over the crown
    # stands well clear of the skull even at the parting, hair has closed over it before that.
    far = 1.0 if long and min(top["left"][0], top["right"][0]) < 5 else 0.62
    points = np.zeros((0, 3))
    source = np.zeros(len(x), bool)
    source[np.linalg.norm(x - x[crown], axis=1) < 0.006] = True
    if sure > 1.0:
        normal, along, span = over_the_skull(middle, x[start], x[crown])
        turn = np.arctan2(ray @ along, ray @ ray[start])
        line = keep & (np.abs((x - middle) @ normal) < 0.0022) & (turn > -0.02) & (turn < span * far)
        source = line if line.sum() > 8 else source
        points = x[line][np.argsort(turn[line])]
    ear = x[head.groups["ears"] > 0.5]
    # Hair leaves the scalp where the hairline faces down: along the nape, and on short hair along the ears and sideburns too.
    out = -slope(head, head.patch(edge > -0.004).tris, edge)
    rim = keep & (edge < 0.004)
    sink = rim & (out[:, 1] < -0.6) & (x[:, 2] < np.percentile(ear[:, 2], 60)) & (x[:, 1] < ear[:, 1].mean())
    if not long:
        sink |= rim & (out[:, 1] < -0.4) & (x[:, 1] < ear[:, 1].max() + 0.012)
    # Hair that is swept back starts at the forehead's edge and rises from it. Where it stands thick already right behind that edge it comes from
    # further up and hangs over it.
    fringe_ = None
    if room and not long:
        brink = keep & (edge > 0.002) & (edge < 0.009) & (x[:, 2] > middle[2] + 0.03) & (x[:, 1] > middle[1] + 0.02)
        high_, front_rim = room.thickness(keep), rim & (x[:, 2] > middle[2] + 0.03) & (x[:, 1] > middle[1] + 0.02)
        d, k = cKDTree(x[brink]).query(x[front_rim], k=12)
        stands = np.median(high_[np.flatnonzero(brink)[k]], axis=1)
        fringe_ = np.zeros(len(x), bool)
        fringe_[np.flatnonzero(front_rim)[stands > 0.010]] = True
        sink |= fringe_
        fringe_mm = np.percentile(1e3 * stands, [10, 50, 90]).round(1).tolist()
    # The nape's edge is never quite even; hair leaves it everywhere, also where a notch faces sideways.
    sink |= rim & (x[:, 2] < ear[:, 2].mean()) & (x[:, 1] < np.percentile(ear[:, 1], 25))
    tris = head.patch(keep).tris
    L = cotangent(head, tris)
    used = np.zeros(len(x), bool)
    used[np.unique(tris)] = True
    held = used & (source | sink)
    free = used & ~held
    passed = np.zeros(len(x))
    passed[sink] = 1
    passed[free] = splu(L[free][:, free].tocsc()).solve(-(L[free][:, held] @ passed[held]))
    plain = slope(head, tris, passed)
    # On the edge itself all have arrived and the slope says nothing: there hair goes on the way it came, or down.
    A, known = neighbours(head, keep), used & ~sink
    for _ in range(5):
        m = A @ np.where(known[:, None], plain, 0)
        fresh = sink & ~known & (np.linalg.norm(m, axis=1) > 0.1)
        plain[fresh], known = m[fresh], known | fresh
    plain[sink & ~known] = (0, -1.0, 0)
    plain[sink] = unit(plain[sink] - (plain[sink] * head.n[sink]).sum(1, keepdims=True) * head.n[sink])
    if len(points):
        # On the parting itself the slope has no direction: there hair goes straight to its own side.
        beside = (x - middle) @ normal
        k = (keep & (turn > -0.05) & (turn < span * far)) * (1 - ramp(0.003, 0.009, np.abs(beside)))
        aside = np.where(beside >= 0, 1.0, -1.0)[:, None] * normal
        aside = unit(aside - (aside * head.n).sum(1, keepdims=True) * head.n)
        straight = lambda v: unit(v * (1 - k[:, None]) + aside * k[:, None])
        away = np.cross(normal, ray)
        away = unit(away - (away * head.n).sum(1, keepdims=True) * head.n)
        fountain = springing(drawn_on, aside, away, keep & (edge > 0.003) & (np.abs(beside) > 0.002) & (np.abs(beside) < 0.011) & (turn > 0) & (turn < span * far))
        aside = unit(aside * np.cos(fountain) + away * np.sin(fountain))
        plain = straight(plain)
        flanks = np.where((turn > -0.05) & (turn < span * far), np.where(beside >= 0, 1, -1), 0)
    else:
        straight, flanks, fountain = (lambda v: v), np.zeros(len(x), int), 0.0
    # A stroke has two ends. Along the forehead and temples hair sets out into the scalp, not over the face.
    inward = np.where(((edge > -0.02) & (passed < 0.6))[:, None], -out * (1 - ramp(0.006, 0.022, edge))[:, None], 0) * (x[:, 2] > ear[:, 2].mean())[:, None]
    if fringe_ is not None and fringe_.any():
        inward *= ramp(0.012, 0.03, cKDTree(x[fringe_]).query(x)[0])[:, None]
    drawn = [strokes(v, keep, edge, plain, unit(plain + 1.4 * inward), off) for v in (drawn_on if room else (seen, *also))]
    way, agree = follow_pictures(head, keep, plain, flanks, drawn)
    way = straight(way)
    notes = {"parting_mm_to_left": round(1e3 * at, 1), "parting_leans_mm": round(1e3 * float(leans), 1), "parting_against_next_best": round(sure, 2), "hangs": long, "ends_below_crown_mm": np.round(1e3 * (x[keep][:, 1].max() - ends), 0).tolist(), "parting_reaches": far, "springs_back_deg": round(float(np.degrees(fountain)), 1), "stands_off_mm": top, "strokes_agree_deg": agree}
    colour = tint(head, seen)
    notes["colour"] = colour.round(3).tolist()
    stray, uneven = unruly(seen)
    notes["strokes_stray_deg"], notes["outline_uneven_mm"] = round(stray, 1), round(uneven, 2)
    covered = ears_covered(head, seen)
    notes["ears_covered"] = [round(c, 2) for c in covered]
    # Where hair runs over the upper part of an ear it falls from there on; else from just behind its middle.
    in_sight, over = ears_in_sight(head, drawn_on)
    ear_z = []
    for side in (1, -1):
        own = (head.groups["ears"] > 0.5) & (x[:, 0] * side > 0)
        top = own & over & (x[:, 1] > np.percentile(x[own, 1], 60))
        ear_z.append(float(np.percentile(x[top, 2], 80)) if top.sum() > 0.1 * own.sum() else float(x[own, 2].mean() - 0.004))
    notes["ears_in_sight"] = [round(float(in_sight[(head.groups["ears"] > 0.5) & (x[:, 0] * side > 0)].mean()), 2) for side in (1, -1)]
    front = on_shoulders(head, whole) if long else (1.0, 1.0)
    notes["shoulders_covered"], notes["lowest_from_the_front"] = [round(v, 2) for v in front], np.round(from_front, 3).tolist()
    if fringe_ is not None:
        notes["forehead_edge_stands_mm"], notes["hangs_over_forehead"] = fringe_mm, round(float(fringe_.sum() / max(1, front_rim.sum())), 2)
    if room:
        far = np.array([[0, 1.0, 0.15], [0, 1.0, -0.3], [0.0, 0.5, -0.85], [0.8, 0.6, 0], [-0.8, 0.6, 0]])
        notes["seen_from"] = list(round_)
        notes["thick_mm"] = dict(zip(("top", "crown", "back", "left", "right"), (1e3 * lift(middle + 0.1 * unit(far))).round(1).tolist()))
        notes["pictures_agree_mm"], notes["pictures_gave_way_mm"] = room.agree(), dict(zip([getattr(v, "name", "?") for v in room.views], room.gave))
    return Scalp(head, whole, edge, keep, middle, x[crown], points, at, sure, long, passed, way, plain, lift, ends, (covered[0] < 0.5, covered[1] < 0.5), lambda h, side: 0 * h, colour, stray, 1e-3 * uneven, inward, fountain, Flow(drawn_on, room), Curtain(whole, points, middle) if long and not room else None, (front[0] < 0.35, front[1] < 0.35), in_sight, tuple(ear_z), room, x[fringe_] if fringe_ is not None and fringe_.any() else None, notes)


def springing(views: list[Seen], aside: np.ndarray, away: np.ndarray, near: np.ndarray) -> float:
    """How far back from square to the parting hair sets out, radians, from the strokes beside it."""
    total = 0j
    for v in views:
        right, high, look = v.shot.turn
        k = np.flatnonzero(near & (v.shot.facing(v.head.n) > 0.25))
        if not len(k):
            continue
        n = v.head.n[k]
        t = v.read(np.dstack([np.cos(2 * v.turn), np.sin(2 * v.turn)]) * v.sure[..., None], v.to(v.head.x[k]))
        a = 0.5 * np.arctan2(t[:, 1], t[:, 0])
        d = np.cos(a)[:, None] * right - np.sin(a)[:, None] * high
        d = d - look * ((d * n).sum(1) / np.maximum(0.25, n @ look))[:, None]
        # Strokes have no sign, so average the doubled angle.
        total += (np.hypot(t[:, 0], t[:, 1]) * np.exp(2j * np.arctan2((d * away[k]).sum(1), (d * aside[k]).sum(1)))).sum()
    return float(np.clip(0.5 * np.angle(total), -1.2, 1.2)) if abs(total) > 1e-6 else 0.0


def ridge(head: Head, side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The line along the top of a shoulder: distance from the middle, height and depth."""
    k = np.flatnonzero((head.groups["skin_exterior"] > 0.5) & (head.x[:, 0] * side > 0.055) & (head.x[:, 0] * side < 0.2) & (head.x[:, 1] < head.pivot("Head")[1]))
    across, at = head.x[k, 0] * side, np.arange(0.06, 0.196, 0.005)
    top = np.array([k[near[head.x[k[near], 1].argmax()]] for near in (np.flatnonzero(np.abs(across - a) < 0.004) for a in at)])
    smooth = lambda v: np.convolve(np.pad(v, 3, mode="edge"), np.ones(7) / 7, "valid")
    return at, smooth(head.x[top, 1]), smooth(head.x[top, 2])


def on_shoulders(head: Head, seen: Seen) -> tuple[float, float]:
    """Share of each shoulder's front that hair covers in the picture. Little of it: the hair falls behind."""
    out = []
    for side in (1, -1):
        at, y, _ = ridge(head, side)
        a = head.x[:, 0] * side
        low = np.interp(a, at, y) - head.x[:, 1]
        k = (head.groups["skin_exterior"] > 0.5) & (a > 0.08) & (a < 0.15) & (low > 0.035) & (low < 0.08) & (seen.shot.facing(head.n) > 0.25)
        uv = seen.to(head.x[k])
        k = (uv > 0).all(1) & (uv < np.array(seen.hair.shape[::-1]) - 1).all(1)
        out.append(float(seen.read(seen.hair.astype(np.float32), uv[k]).mean()) if k.sum() > 20 else 1.0)
    return tuple(out)


def ears_covered(head: Head, seen: Seen) -> tuple[float, float]:
    front = (head.groups["ears"] > 0.5) & (seen.shot.facing(head.n) > 0.2)
    on = seen.read(seen.hair.astype(np.float32), seen.to(head.x[front]))[:, 0]
    left = head.x[front, 0] > 0
    return float(on[left].mean()), float(on[~left].mean())


def ears_in_sight(head: Head, views: list[Seen]) -> tuple[np.ndarray, np.ndarray]:
    """Points of the ears that most pictures show, and those that they show covered by hair."""
    ear = np.flatnonzero(head.groups["ears"] > 0.5)
    bare, over = np.zeros(len(ear)), np.zeros(len(ear))
    for v in views:
        uv = v.to(head.x[ear])
        k = (v.shot.facing(head.n)[ear] > 0.25) & (uv > 2).all(1) & (uv < np.array(v.hair.shape[::-1]) - 3).all(1)
        # An ear is seen from its own side of the head.
        if abs(v.shot.turn[2][0]) > 0.1:
            k &= head.x[ear, 0] * v.shot.turn[2][0] > 0
        on = v.read(v.hair.astype(np.float32), uv)[:, 0] > 0.5
        bare, over = bare + (k & ~on), over + (k & on)
    out = np.zeros((2, len(head.x)), bool)
    out[0, ear], out[1, ear] = (bare > over), (over >= bare) & (over > 0)
    return out[0], out[1]


def slope(head: Head, tris: np.ndarray, f: np.ndarray) -> np.ndarray:
    a, b, c = (head.x[tris[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    twice = np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    n = n / twice
    g = sum(f[tris[:, k], None] * np.cross(n, e) for k, e in enumerate((c - b, a - c, b - a)))
    out = np.zeros_like(head.x)
    for k in range(3):
        np.add.at(out, tris[:, k], g)
    out -= (out * head.n).sum(1, keepdims=True) * head.n
    return unit(out)


def strokes(seen: Seen, keep: np.ndarray, edge: np.ndarray, way: np.ndarray, lead: np.ndarray, off: np.ndarray = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points of scalp this picture shows, the direction of its strokes there, and how far to believe them. `off` is how far the hair one sees lies
    above the skin, where that is known."""
    shot, head = seen.shot, seen.head
    k = np.flatnonzero(keep & (shot.facing(head.n) > 0.3) & (edge > 0.003))
    uv = seen.to(head.x[k] if off is None else head.x[k] + head.n[k] * off[k, None])
    t = seen.read(np.dstack([np.cos(2 * seen.turn), np.sin(2 * seen.turn)]), uv)
    a = 0.5 * np.arctan2(t[:, 1], t[:, 0])
    flat = np.stack([np.cos(a), -np.sin(a)], 1)
    flat *= np.sign((flat * (lead[k] @ shot.turn[:2].T)).sum(1, keepdims=True) + 1e-9)
    d = flat[:, :1] * shot.turn[0] + flat[:, 1:] * shot.turn[1]
    n = head.n[k]
    # The strand lies in the surface: tilt the drawn direction into it along the line of sight.
    look = shot.turn[2]
    d = unit(d - look * ((d * n).sum(1, keepdims=True) / np.maximum(0.25, (look * n).sum(1, keepdims=True))))
    w = seen.read(seen.sure, uv)[:, 0] * ramp(0.3, 0.6, shot.facing(n)) * ramp(0.1, 0.5, (d * lead[k]).sum(1)) * (seen.read(seen.hair.astype(np.float32), uv)[:, 0] > 0.5)
    return k, d, w


def follow_pictures(head: Head, keep: np.ndarray, way: np.ndarray, flanks: np.ndarray, drawn: list) -> tuple[np.ndarray, float]:
    """Turn the combed direction to the strokes seen in the pictures, and ease that into the parts they do not show."""
    total, pull = np.zeros(len(way)), np.zeros_like(way)
    apart = []
    for k, d, w in drawn:
        total[k] += w
        pull[k] += d * w[:, None]
        apart.append(np.degrees(np.arccos(np.clip((d * way[k]).sum(1), -1, 1)))[w > 0.2])
    k = total > 0
    sure = np.minimum(1, total)
    want = way.copy()
    want[k] = unit(way[k] * (1 - sure[k, None]) + unit(pull[k]) * sure[k, None])
    trust = np.where(keep, 0.06, 0.0)
    trust[k] = np.maximum(trust[k], 0.5 * sure[k])
    A = neighbours(head, keep, flanks)
    v = want.copy()
    for _ in range(40):
        m = A @ v
        v = np.where(keep[:, None], m * (1 - trust[:, None]) + want * trust[:, None], v)
        v -= (v * head.n).sum(1, keepdims=True) * head.n
        # Where directions cancel, as in a crown, the comb decides.
        weak = np.linalg.norm(v, axis=1) < 0.45
        v = np.where((weak & keep)[:, None], want, unit(v))
    apart = np.concatenate(apart)
    return v, round(float(np.median(apart)), 1) if len(apart) else 0.0


class Flow:
    """The way hair runs in the pictures of a person. It can be asked at any point in space, so hair can be laid along what the camera saw. With
    `room` (pictures from all round) each place is read in the picture that looks at it most squarely, and only as deep as one can see."""

    def __init__(self, views: list[Seen], room: Room = None) -> None:
        soft = lambda a, r: cv2.GaussianBlur(a.astype(np.float32), (0, 0), r)
        self.views, self.room = [(v, soft(np.dstack([np.cos(2 * v.turn), np.sin(2 * v.turn)]) * v.sure[..., None], 1.2), soft(v.hair, 1.5)) for v in views], room

    def ask(self, p: np.ndarray, way: np.ndarray, up: np.ndarray = None) -> tuple[np.ndarray, np.ndarray]:
        """Where hair at p, heading `way`, goes on to, and how far to believe that. `up` is the normal of the skin it lies on, if it does."""
        best, trust = way.copy(), np.zeros(len(p))
        firm = np.ones(len(p))
        if up is None and self.room is not None:
            up, firm = self.room.outward(p)
        said, total = np.zeros_like(way), np.zeros(len(p))
        for i, (v, field, hair) in enumerate(self.views):
            right, high, look = v.shot.turn
            uv = v.to(p) if self.room is None else work(v, p)
            t = v.read(field, uv)
            a = 0.5 * np.arctan2(t[:, 1], t[:, 0])
            flat = np.stack([np.cos(a), -np.sin(a)], 1)
            own = np.stack([way @ right, way @ high], 1)
            size = np.linalg.norm(own, axis=1)
            agree = (flat * own).sum(1) / np.maximum(size, 1e-6)
            flat *= np.where(agree < 0, -1.0, 1.0)[:, None]
            w = ((uv > 3) & (uv < np.array(hair.shape[::-1]) - 4)).all(1) * ramp(0.12, 0.4, np.hypot(t[:, 0], t[:, 1])) * (v.read(hair, uv)[:, 0] > 0.5) * ramp(0.2, 0.55, np.abs(agree)) * ramp(0.05, 0.3, size)
            d = flat[:, :1] * right + flat[:, 1:] * high
            free = d * np.sqrt(1 - np.clip(way @ look, -0.8, 0.8) ** 2)[:, None] + look * np.clip(way @ look, -0.8, 0.8)[:, None]
            if up is not None:
                facing = up @ look
                laid = unit(d - look * ((d * up).sum(1) / np.maximum(0.25, facing))[:, None])
                d = unit(laid * firm[:, None] + free * (1 - firm)[:, None])
                w = w * (ramp(0.1, 0.35, facing) * firm + (1 - firm))
            else:
                d = free
            if self.room is None:
                more = w * (1 - trust)
                best = unit(best * (1 - more[:, None]) + d * more[:, None])
                trust = trust + more
            else:
                w = w * np.exp(-((np.clip(self.room.buried(i, p) - 0.004, 0, None) / 0.016) ** 2))
                heavy = (w * np.clip(facing, 0.15, 1)) ** 4
                said, total, trust = said + d * heavy[:, None], total + heavy, np.maximum(trust, w)
        if self.room is not None:
            k = total > 1e-12
            best[k] = unit(way[k] * (1 - trust[k, None]) + unit(said[k]) * trust[k, None])
        return best, trust


class Curtain:
    """Hair seen from the front as one curtain on each side of the face. Every point of it gets a number that stays the same along a strand and
    grows from 0 beside the face to 1 at the outline, so that hairs which keep their number run the way the strokes run and still fill all of it."""

    PER = 1.0  # pixels a millimetre

    def __init__(self, seen: Seen, part: np.ndarray, middle: np.ndarray) -> None:
        self.seen, mm = seen, seen.shot.scale * seen.f
        self.k = k = self.PER / mm
        small = lambda a: cv2.resize(a.astype(np.float32), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        hair = (small(seen.hair) > 0.5).astype(np.uint8)
        H, W = hair.shape
        hair = cv2.morphologyEx(cv2.copyMakeBorder(hair, 9, 9, 9, 9, cv2.BORDER_REPLICATE), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))[9:-9, 9:-9]
        # Where background shows through between locks, hair hangs all the same.
        holes, label, stats, _ = cv2.connectedComponentsWithStats(1 - hair)
        for i in range(1, holes):
            x, y, w, h, area = stats[i]
            if x > 0 and y > 0 and x + w < W and y + h < H and area < 1500:
                hair[label == i] = 1
        skin = small(seen.skin) > 0.5
        t = np.dstack([small(np.cos(2 * seen.turn) * seen.sure), small(np.sin(2 * seen.turn) * seen.sure)])
        t = cv2.GaussianBlur(t, (0, 0), 1.2)
        a, sure = 0.5 * np.arctan2(t[..., 1], t[..., 0]), np.clip(np.hypot(t[..., 0], t[..., 1]) / 0.5, 0, 1)
        dx, dy = np.cos(a), np.sin(a)
        yy, xx = np.mgrid[0:H, 0:W]
        ear = seen.to(seen.head.x[seen.head.groups["ears"] > 0.5]) * k
        self.ear_top, axis = ear[:, 1].min(), seen.to(middle[None])[0] * k
        # The parting divides the two sides down to the hairline, the face does below.
        line = seen.to(part) * k if len(part) else axis[None]
        line = line[np.argsort(line[:, 1])]
        split = np.interp(np.arange(H), line[:, 1], line[:, 0])
        self.number, self.at = np.zeros((2, H, W), np.float32), np.zeros((2, H, 33), np.float32)
        self.rows = np.zeros((2, H), bool)
        for j, side in enumerate((1, -1)):  # the character's left is picture right
            keep = (hair == 1) & ((xx - split[:, None]) * side > 0)
            n, label, stats, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=4)
            keep = label == 1 + stats[1:, cv2.CC_STAT_AREA].argmax() if n > 1 else keep
            soft = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 3)
            gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0) * side, cv2.Sobel(soft, cv2.CV_32F, 0, 1)
            rim = keep & (cv2.erode(keep.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=1) == 0)
            beside = cv2.dilate(skin.astype(np.uint8), np.ones((5, 5), np.uint8)) == 1
            inner = rim & beside & (gx > 0.8 * np.abs(gy)) & (yy > self.ear_top)
            outer = rim & ~beside & ((gx < 0) | (gy > np.abs(gx))) & (gy > -1.5 * np.abs(gx)) & (yy < H - 4)
            of = np.full((H, W), -1)
            of[keep] = np.arange(keep.sum())
            rows, cols, vals, right, n = [], [], [], [], 0

            def add(which, terms, value=0.0):
                nonlocal n
                m = len(which)
                for pixel, weight in terms:
                    rows.append(np.arange(n, n + m)), cols.append(pixel), vals.append(np.broadcast_to(weight, m))
                right.append(np.full(m, value))
                n += m

            y, x = np.nonzero(keep[:-1, :-1] & keep[1:, :-1] & keep[:-1, 1:])
            o, r, d = of[y, x], of[y, x + 1], of[y + 1, x]
            w, u, v = np.sqrt(0.03 + sure[y, x]), dx[y, x], dy[y, x]
            add(o, [(o, -w * (u + v)), (r, w * u), (d, w * v)])  # nothing changes along a strand
            add(o, [(o, np.full(len(o), -0.10)), (r, np.full(len(o), 0.10))])  # and otherwise it changes evenly
            add(o, [(o, np.full(len(o), -0.10)), (d, np.full(len(o), 0.10))])
            for where, value in ((inner, 0.0), (outer, 1.0)):
                k_ = of[where]
                add(k_, [(k_, np.full(len(k_), 1.0))], value)
            A = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, keep.sum()))
            f = splu((A.T @ A + 1e-9 * sparse.eye(keep.sum())).tocsc()).solve(A.T @ np.concatenate(right))
            self.number[j][keep] = np.clip(f, 0, 1)
            # Row by row, where each number is found.
            for i in range(H):
                c = np.flatnonzero(keep[i])
                if len(c) < 4:
                    continue
                c = c[::side]  # from the face outward
                q = np.maximum.accumulate(self.number[j][i, c])
                q = q + 1e-5 * np.arange(len(c))
                self.at[j][i] = np.interp(np.linspace(0, 1, 33), (q - q[0]) / max(1e-6, q[-1] - q[0]), c)
                self.rows[j][i] = True
            for a_ in range(33):
                col = self.at[j][:, a_]
                ok = np.flatnonzero(self.rows[j])
                self.at[j][:, a_] = np.interp(np.arange(H), ok, np.convolve(np.pad(col[ok], 2, mode="edge"), np.ones(5) / 5, "valid")) if len(ok) else col

    def ask(self, p: np.ndarray, number: np.ndarray, side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How far to its right in the picture, metres, hair at p with this number belongs; and whether the picture knows."""
        uv = self.seen.to(p) * self.k
        j, H = np.where(side > 0, 0, 1), self.number.shape[1]
        row = np.clip(uv[:, 1], 0, H - 1.001)
        r, f = row.astype(int), np.clip(number, 0, 1) * 32
        c = np.minimum(f.astype(int), 31)
        a = (row - r)
        get = lambda rr: self.at[j, rr, c] * (1 - (f - c)) + self.at[j, rr, c + 1] * (f - c)
        x = get(r) * (1 - a) + get(np.minimum(r + 1, H - 1)) * a
        return 1e-3 * (x - uv[:, 0]) / self.PER, self.rows[j, r] & (uv[:, 1] < H - 2) & (uv[:, 1] > 1)


def unruly(seen: Seen) -> tuple[float, float]:
    """How far strokes stray from their surroundings, degrees, and how uneven the outline is, millimetres."""
    s = seen.shot.scale * seen.f
    d = np.dstack([np.cos(2 * seen.turn), np.sin(2 * seen.turn)]) * (seen.hair & (seen.sure > 0.3))[..., None]
    broad = cv2.GaussianBlur(d, (0, 0), 9 * s)
    ok = cv2.erode(seen.hair.astype(np.uint8), np.ones((5, 5), np.uint8)) == 1
    ok &= (seen.sure > 0.4) & (np.linalg.norm(broad, axis=2) > 0.3)
    off = 0.5 * np.arctan2(d[..., 1] * broad[..., 0] - d[..., 0] * broad[..., 1], (d * broad).sum(2))[ok]
    stray = float(np.degrees(1.4826 * np.median(np.abs(off)))) if len(off) else 0.0
    H, W = seen.hair.shape
    top = np.where(seen.hair.any(0), seen.hair.argmax(0), np.nan)
    c = np.flatnonzero(~np.isnan(top))
    mid = c[(c > np.percentile(c, 25)) & (c < np.percentile(c, 75))]
    line = top[mid]
    smooth = cv2.GaussianBlur(line.reshape(1, -1).astype(np.float32), (0, 0), 12 * s, borderType=cv2.BORDER_REFLECT)[0]
    return stray, float(1.4826 * np.median(np.abs(line - smooth)) / s)


def thickness(head: Head, seen: Seen, middle: np.ndarray) -> tuple[callable, dict]:
    """How far the hair's outline stands off the skull's, by angle from straight up, on each side."""
    c = seen.to(middle[None])[0]
    mm = seen.shot.scale * seen.f
    tilt = np.radians(np.arange(0, 111, 3.0))
    r = np.arange(20, 220, 0.25) * mm
    out = []
    for side in (1, -1):  # the character's left is picture right
        d = np.stack([side * np.sin(tilt), -np.cos(tilt)], 1)
        p = c + d[:, None] * r[None, :, None]
        inside = lambda m: seen.read(m.astype(np.float32), p.reshape(-1, 2)).reshape(len(tilt), -1) > 0.5
        skull, hair = inside(seen.skull), inside(cv2.GaussianBlur(seen.hair.astype(np.float32), (0, 0), 2.0))
        # Hair behind an ear goes on beyond it: look past the ear, but do not count an ear with no hair behind it.
        past = hair | inside(cv2.dilate(seen.ears.astype(np.uint8), np.ones((5, 5), np.uint8)))
        last = lambda m: np.where(m.any(1), len(r) - 1 - m[:, ::-1].argmax(1), 0)
        # First gap beyond the skull ends the hair, so hair further out that belongs to a lock below is not counted.
        rs = last(skull)
        t = np.zeros(len(tilt))
        for i, r0 in enumerate(rs):
            end = r0 + (len(r) - r0 if past[i, r0:].all() else int((~past[i, r0:]).argmax()))
            own = np.flatnonzero(hair[i, r0:end])
            t[i] = 0.25 * (own[-1] + 1) if len(own) else 0
        t = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(t, 2, mode="edge"), 5), axis=1)
        out.append(np.clip(np.convolve(np.pad(t, 2, mode="edge"), np.ones(5) / 5, "valid"), 1.5, 60) * 1e-3)
    left, right = out

    def lift(p: np.ndarray) -> np.ndarray:
        d = unit(p - middle)
        a = np.arccos(np.clip(d[:, 1], -1, 1))
        s = np.clip(d[:, 0] / np.maximum(np.sin(a), 0.05), -1, 1)
        return (1 + s) / 2 * np.interp(a, tilt, left) + (1 - s) / 2 * np.interp(a, tilt, right)

    pick = lambda a: [round(1e3 * float(np.interp(np.radians(d), tilt, a)), 1) for d in (0, 45, 90)]
    return lift, {"left": pick(left), "right": pick(right)}


def unfilmed(c: np.ndarray) -> np.ndarray:
    """How much light a colour in a photograph stands for. The page shows its own light through the same curve."""
    return film.scene(c)


def tint(head: Head, seen: Seen) -> np.ndarray:
    """Colour of the hair as thick hair in even light, on the scale of the character's own skin colour."""
    x, g, shot = head.x, head.groups, seen.shot
    lum = np.array([0.2126, 0.7152, 0.0722])
    cheek = (shot.facing(head.n) > 0.6) & (g["left_cheek_region"] + g["right_cheek_region"] + g["forehead_region"] > 0.6)
    lit = np.median(unfilmed(seen.read(seen.colour, seen.to(x[cheek]))) @ lum) / (head.bare_skin() @ lum)
    h = unfilmed(seen.colour[cv2.erode(seen.hair.astype(np.uint8), np.ones((5, 5), np.uint8)) == 1]) / lit
    l = h @ lum
    between = lambda a, b: np.median(h[(l > np.percentile(l, a)) & (l < np.percentile(l, b))], axis=0)
    # Well lit hair, short of its highlights, which are partly white. Darker hair is redder than it is, because its light has passed other hairs first.
    bright, hue = between(55, 88), between(58, 82)
    return hue * (bright @ lum) / (hue @ lum)


def tint_of(head: Head, views: list[Seen]) -> np.ndarray:
    """The same from every picture that shows enough of the hair: the hue they agree on, and a middle brightness, since the cheek it is compared with is not lit alike in all."""
    t = np.array([tint(head, v) for v in views if v.hair.sum() > 4000 and v.shot.turn[2][2] > -0.2])
    return np.exp(np.log(t / t[:, 1:2]).mean(0)) * np.median(t[:, 1])


def hue_range(views: list[Seen]) -> list[float]:
    """How far below and above its middle the brightness of hair goes in the pictures, in light, as natural logarithms: the law above was measured in between."""
    out = []
    for v in views:
        p = v.colour[cv2.erode(v.hair.astype(np.uint8), np.ones((3, 3), np.uint8)) == 1]
        if len(p) > 4000:
            a, m, b = np.log(np.maximum(unfilmed(np.percentile(p[:, 1], [8, 50, 92])), 1e-6))
            out.append([m - a, b - m])
    return np.median(np.array(out), 0).round(3).tolist() if out else [1.2, 0.8]


MIRRORED = 0.154  # what the surface of thick hair mirrors on the page, white, as a share of its green: pigment is what is left of a colour without it.


def hue_follows(views: list[Seen]) -> list[float]:
    """Hair in the shade is redder and stronger in colour, since its light has passed other hairs first. With which powers of the green red over green and blue over green
    change from shade to light, over all pictures of the hair, in light and not as the film shows it."""
    out = []
    for v in views:
        p = v.colour[cv2.erode(v.hair.astype(np.uint8), np.ones((3, 3), np.uint8)) == 1]
        if len(p) < 4000:
            continue
        q = np.percentile(p[:, 1], np.linspace(3, 98, 25))
        i = np.digitize(p[:, 1], q)
        m = np.array([p[i == j].mean(0) for j in range(1, 25) if (i == j).sum() > 20])
        clear = m[:, 2] > 0.003  # darker blue is lost in the picture's own steps
        m = unfilmed(m)
        x = np.log(m[:, 1])
        out.append([np.polyfit(x, np.log(m[:, 0] / m[:, 1]), 1)[0], np.polyfit(x[clear], np.log(m[clear, 2] / m[clear, 1]), 1)[0] if clear.sum() > 8 else np.nan])
    return np.nanmedian(np.array(out), 0).round(3).tolist() if out else [0.0, 0.0]


# ------------------------------------------------------------------ guide hairs

STEP = 0.004


@dataclass
class Guides:
    rest: np.ndarray  # (guides, points, 3), the combed shape before gravity
    side: np.ndarray  # a direction square to each root, to carry a frame along the hair
    rank: np.ndarray  # (guides, points) 0 next to the skin, 1 on the outside
    lying: np.ndarray  # (guides, points) 1 where the hair rests on the scalp, 0 where it hangs free
    root: np.ndarray
    flank: np.ndarray  # which side of the parting, -1 or 1
    neck: np.ndarray  # how far the root follows the neck rather than the head
    length: np.ndarray
    start: np.ndarray = None  # the same hairs settled under gravity on the body
    lock: np.ndarray = None  # guides of one lock share a number here; they wave together and each lock by itself
    wave: np.ndarray = None  # (guides, WAVE, 2) what the smooth guide lacks of the hair's course, to its first side and its second, metres
    shown: np.ndarray = None  # (guides, WAVE) how far a picture decided that course
    laid: np.ndarray = None  # (guides, points, 3) where they were to come to rest, for checks


class Comb:
    """Follows the direction of growth over the scalp, for many hairs at once."""

    def __init__(self, s: Scalp) -> None:
        h = s.head
        self.s = s
        near = s.edge > -0.02
        self.patch = h.patch(near)
        # Directions carry on a little past the hairline, for hair that hangs over it.
        A, v, known = neighbours(h, near), np.where(s.keep[:, None], s.way, 0), s.keep.copy()
        for _ in range(8):
            m = A @ v
            fresh = near & ~known & (np.linalg.norm(m, axis=1) > 1e-6)
            v[fresh] = unit(m[fresh])
            known |= fresh
        ear = h.x[h.groups["ears"] > 0.5]
        near_ear = 1 - ramp(0.012, 0.024, cKDTree(ear).query(h.x)[0])
        if s.long:
            # Hair tucked behind an ear that is in plain sight runs along its edge and over its top.
            seen_ear = np.where(h.x[:, 0] > 0, s.tucked[0], s.tucked[1])
            inward = -slope(h, h.patch(s.edge > -0.004).tris, -s.edge)
            k = (near_ear * seen_ear)[:, None]
            v = np.where(s.keep[:, None], unit(v * (1 - k) + k * (s.plain + 0.35 * inward * (1 - ramp(0.003, 0.009, s.edge))[:, None])), v)
        self.way, self.free = v, np.where(s.keep[:, None], s.way, v)  # `free`: as if there were no ear to go round
        self.high = np.zeros(len(h.x))  # how far hair stands off the skin at each point
        self.high[s.keep] = s.lift(h.x[s.keep])
        self.far = self.march()
        self.left = self.march(back=True)
        self.over = self.lying_over()

    def lying_over(self, steep: float = 3.0) -> np.ndarray:
        """Length of scalp crossed by the hair that lies uppermost at each point. Where two streams meet, as behind the temples, the one that has come
        further lies over the other, and the other dips under it: `steep` is how fast, in length crossed for each length toward the meeting line. Hair
        that runs the same way side by side does neither."""
        k = np.flatnonzero(self.s.keep)
        x, way, far, over = self.s.head.x[k], self.way[k], self.far[k], np.zeros(len(self.far))
        for i in np.array_split(np.arange(len(k)), max(1, len(k) // 500)):
            across = ramp(0.94, 0.75, way[i] @ way.T)
            over[k[i]] = (far[i, None] + across * (far - steep * np.linalg.norm(x[i, None] - x, axis=2) - far[i, None])).max(1)
        A = neighbours(self.s.head, self.s.keep)
        for _ in range(3):
            over = np.where(self.s.keep, 0.5 * over + 0.5 * (A @ over), over)
        return over

    def read(self, field: np.ndarray, t: np.ndarray, bary: np.ndarray) -> np.ndarray:
        return np.einsum("nk,nk...->n...", bary, field[self.patch.tris[t]])

    def along(self, t: np.ndarray, bary: np.ndarray, flank: np.ndarray = None) -> np.ndarray:
        """The way hair is combed. Beside the parting the two sides point against each other and their average means nothing, so there the
        side a hair belongs to decides."""
        w = unit(self.read(self.way, t, bary))
        d, runs, normal = beside_parting(self.s, self.read(self.s.head.x, t, bary))
        k = runs & (np.abs(d) < 0.005)
        if k.any():
            n = unit(self.read(self.s.head.n, t, bary))[k]
            at = self.read(self.s.head.x, t, bary)[k] - self.s.middle
            side = (np.sign(d) if flank is None else np.where(flank == 0, np.sign(d), flank))[k, None] * normal
            side = unit(side - (side * n).sum(1, keepdims=True) * n)
            back = np.cross(normal, at)
            back = unit(back - (back * n).sum(1, keepdims=True) * n)
            w[k] = unit(side * np.cos(self.s.fountain) + back * np.sin(self.s.fountain))
        return w

    def march(self, back: bool = False) -> np.ndarray:
        """Length of scalp a strand crosses between the parting and each point, or with `back` from there to where hair leaves the scalp."""
        s, h = self.s, self.s.head
        value, way = (1 - s.passed, -s.way) if back else (s.passed, s.way)
        used = np.unique(h.patch(s.keep).tris)
        order = used[np.argsort(value[used])]
        A = neighbours(h, s.keep)
        A.sort_indices()
        far = np.zeros(len(h.x))
        # March along the flow: each point takes the average of the neighbours before it plus the way travelled since.
        for i in order:
            k = A.indices[A.indptr[i] : A.indptr[i + 1]]
            k = k[value[k] < value[i]]
            if len(k):
                d = h.x[i] - h.x[k]
                l = np.linalg.norm(d, axis=1)
                w = np.clip((d @ way[i]) / np.maximum(l, 1e-9), 0, 1) ** 2 + 1e-4
                far[i] = (w * (far[k] + np.clip(d @ way[i], 0, None))).sum() / w.sum()
        for _ in range(6):
            far = np.where(s.keep, 0.5 * far + 0.5 * (A @ far), far)
        return far


def loners(s: Scalp, g: Guides, nearest: np.ndarray, away: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """How far each clump swings out of the mass, millimetres. Along the outline of wavy hair a few locks curl by themselves, and there the
    background shows between them."""
    out = np.zeros(len(nearest))
    if not s.long:
        return out
    wavy = float(np.clip(1e3 * np.sqrt((g.wave[..., :2] ** 2).sum(2).mean()) / 5, 0, 1.5))
    out_ = np.abs(g.start[:, -1, 0])
    free = np.flatnonzero((g.lying[:, -1] < 0.5) & (g.rank[:, -1] > 0.55) & (out_ > np.median(out_)))
    for i in rng.choice(free, len(free) // 3, replace=False):
        own = np.flatnonzero(nearest == i)
        own = own[np.argsort(away[own])[: rng.integers(1, 5)]]
        out[own] = wavy * rng.uniform(5, 17)
    return out


def density_of(s: Scalp, comb: "Comb" = None, full: float = 2.2e6) -> np.ndarray:
    """Hairs a square metre. Toward the hairline they are finer (`fringe`) and fewer. Along the parting no hair from elsewhere covers the skin, so where
    fewer hairs are drawn than grow, more of them are spent there."""
    d = np.where(s.edge > -0.003, full * ramp(-0.004, 0.012 if s.long else 0.002, s.edge) ** (1.5 if s.long else 1), 0)
    if comb is None:
        return d
    # Short hairs overlap less, so skin shows sooner between them.
    short = 1 if s.long else np.clip(0.05 / cropped(s, s.head.x, comb.left + 0.0085), 1, 2.2)
    return d * short * (1 + 1.6 * (1 - ramp(0.002, 0.016, comb.far)) * (len(s.part) > 1))


def fringe(s: Scalp, p: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """How fine the hair at `p` is, 1 at the hairline and 0 where all of it is full grown, a centimetre or so further in; here more, there less."""
    rng = np.random.default_rng(5)
    way = unit(rng.normal(size=(12, 3))) * 6.2832 / rng.uniform(0.009, 0.03, (12, 1))
    uneven = np.cos(p @ way.T + 6.2832 * rng.random(12)).sum(1) / np.sqrt(6)
    return 1 - ramp(-0.003, 0.012, edge + 0.0035 * uneven)


def cover_seen(head: Head, views: list[Seen], edge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much of the skin the hair covers beside the hairline, 0 to 1, for every point of the head, and how far pictures could tell. Hair does not begin at a line: over a
    centimetre and more it grows thicker, and its colour takes over from the skin's. Skin and hair are each taken from close by, so shade and blush do not count as hair."""
    x, total, sure = head.x, np.zeros(len(head.x)), np.zeros(len(head.x))
    near, skin, hair = np.flatnonzero((edge > -0.018) & (edge < 0.016)), (edge > -0.034) & (edge < -0.017), (edge > 0.010) & (edge < 0.022)
    bare = head.groups["ears"] < 0.5
    for v in views:
        faces = v.shot.facing(head.n)
        soft = cv2.GaussianBlur(np.log(np.maximum(v.colour, 0.002)).astype(np.float32), (0, 0), 0.7 * v.shot.scale * v.f)
        inside = lambda k: (lambda uv: (uv > 4).all(1) & (uv < np.array(v.hair.shape[::-1]) - 5).all(1))(v.to(x[k]))
        some = lambda k: (lambda i: i[inside(i)])(np.flatnonzero(k & bare & (faces > 0.3)))
        a, b, k = some(skin), some(hair), near[(faces[near] > 0.3) & bare[near]]
        k = k[inside(k)] if len(k) else k
        if len(a) < 40 or len(b) < 40 or not len(k):
            continue
        read = lambda i: v.read(soft, v.to(x[i]))
        A, B, C = read(a), read(b), read(k)
        # Hair of the mass is what is coloured like hair: a parting or a bald temple is no measure of it.
        B_, b_ = B[(m := v.read(v.hair.astype(np.float32), v.to(x[b]))[:, 0] > 0.5)], b[m]
        if len(b_) < 40:
            continue
        s_, h_ = (np.median(V[cKDTree(x[i]).query(x[k], k=24)[1]], axis=1) for V, i in ((A, a), (B_, b_)))
        d = h_ - s_
        d = d - 0.6 * d.mean(1, keepdims=True)  # light and shade count for less than colour
        part = np.clip(((C - s_) * d).sum(1) / np.maximum(((h_ - s_) * d).sum(1), 1e-3), 0, 1)
        w = ramp(0.3, 0.7, faces[k])
        total[k] += w * part
        sure[k] += w
    told = sure > 0.15
    cover = np.where(told, total / np.maximum(sure, 1e-6), 0)
    # Even out what single points say, over two or three millimetres.
    A = neighbours(head, np.isin(np.arange(len(x)), near))
    w = told.astype(float)
    for _ in range(2):
        cover, w = 0.5 * cover + 0.5 * (A @ cover), 0.5 * w + 0.5 * (A @ w)
    return np.where(w > 0.05, cover / np.maximum(w, 1e-6), 0), w


def grown(s: Scalp, comb: Comb, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Evenly spaced roots for guides and clumps, right up to the hairline."""
    return spread(comb.patch, np.where(s.keep, 1e6, 0) * (1 + 1.2 * (1 - ramp(0.002, 0.016, comb.far)) * (len(s.part) > 1)), count, rng)


def spread(patch: Patch, density: np.ndarray, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """`count` roots, evenly spaced by dropping the most crowded of a larger random set."""
    t, b = patch.scatter(density * 4 * count / max(1.0, (density[patch.tris].mean(1) * patch.area).sum()), rng, 0.3)
    p = np.einsum("nk,nkc->nc", b, patch.head.x[patch.tris[t]])
    d, near = cKDTree(p).query(p, k=12)
    r = 2.2 * np.median(d[:, 4])
    crowd = np.clip(1 - d[:, 1:] / r, 0, None) ** 4
    total, alive = crowd.sum(1), np.ones(len(p), bool)
    import heapq

    heap = [(-v, i) for i, v in enumerate(total)]
    heapq.heapify(heap)
    left = len(p)
    while left > count:
        v, i = heapq.heappop(heap)
        if not alive[i]:
            continue
        if -v > total[i] + 1e-9:
            heapq.heappush(heap, (-total[i], i))
            continue
        alive[i] = False
        left -= 1
        for j, c in zip(near[i, 1:], crowd[i]):
            total[j] -= c
    return t[alive], b[alive]


def lengths(s: Scalp, comb: Comb, t: np.ndarray, b: np.ndarray, p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Length of each hair. Hanging hair is cut level with where it ends in the portrait. For short hair the pile tells: hair lies
    about a fifth of its own length deep, because each strand rests on those that start further along. Around ears and nape it is cut to
    the hairline."""
    return np.full(len(p), 9.0) if s.long else cropped(s, p, comb.read(comb.left, t, b) + 0.007 + 0.003 * rng.random(len(p)))


def cropped(s: Scalp, p: np.ndarray, line: np.ndarray) -> np.ndarray:
    full = np.clip(s.lift(p) / 0.2, 0.012, 0.16)
    low = ramp(s.middle[1] + 0.045, s.middle[1] + 0.015, p[:, 1]) if s.fringe is None else 1.0
    return full * (1 - low) + np.minimum(full, line) * low


CLOSE = 0.45  # how steeply hair may rise that grows out of a temple or the nape; from any less, the hair behind the ear stands off like a step


def lay_guides(s: Scalp, comb: Comb, t: np.ndarray, b: np.ndarray, points: int, rng: np.random.Generator, body: Patch) -> Guides:
    """Follow each hair from its root: over the scalp as it is combed, then down. Wherever a picture shows hair, it goes the way the strokes there go."""
    h = s.head
    root = np.einsum("nk,nkc->nc", b, h.x[comb.patch.tris[t]])
    N = len(root)
    want = lengths(s, comb, t, b, root, rng)
    behind = comb.read(comb.far, t, b)
    n0 = unit(np.einsum("nk,nkc->nc", b, h.n[comb.patch.tris[t]]))
    flank = flank_of(s, root)
    way0 = comb.along(t, b, flank)
    at, way, normal = root.copy(), way0.copy(), n0.copy()
    travelled, off = np.zeros(N), np.zeros(N, bool)
    level = 0.5 + 0.5 * np.clip(root[:, 0] / 0.06, -1, 1)
    floor = s.ends[1] * (1 - level) + s.ends[0] * level
    floor = floor + rng.normal(0, 0.012, N) + 0.03 * rng.random(N) ** 3
    path, rank, lying, shown = [root.copy()], [np.zeros(N)], [np.ones(N)], [np.zeros(N)]
    ear_z = np.where(root[:, 0] > 0, *s.ear_z)
    # Locks that wander as much as the strokes in the picture do, each its own way.
    phase, bend, high_ = rng.random((N, 2)) * 6.2832, 0.045 * (0.8 + 0.5 * rng.random((N, 2))), np.clip(rng.normal(0, 1, N), -2, 2) * s.uneven
    clear = np.where(root[:, 0] > 0, s.tucked[0], s.tucked[1])
    steep = CLOSE + (1.8 - CLOSE) * ramp(0.2, 0.65, n0[:, 1])
    left = np.full(N, 10**6)  # the step at which each hair left the scalp
    fringe_ = cKDTree(s.fringe) if s.fringe is not None else None
    for k in range(1, 100 if s.long else 170):
        on = ~off
        q = at + way * STEP
        tt, bb, _ = comb.patch.nearest(q, 10)
        q, n = comb.patch.at(tt, bb)
        # At the rim of the scalp a hair can go no further on it, whatever the hairline says. In a crown it can: down.
        stuck = np.linalg.norm(q - at, axis=1) < 0.4 * STEP
        w = comb.along(tt, bb, flank)
        if s.long:
            # What lies far out passes over an ear without noticing it.
            above = ramp(0.35, 0.8, rank[-1])[:, None]
            w = unit(w * (1 - above) + unit(comb.read(comb.free, tt, bb)) * above)
        inside = comb.read(s.edge, tt, bb)
        lost = stuck & (inside > 0.012)
        w[lost] = unit(np.array([0, -1.0, 0]) + n[lost] * n[lost, 1:2])
        stuck &= ~lost
        yaw = np.radians(s.stray) * (np.sin(6.2832 * travelled / bend[:, 0] + phase[:, 0]) + 0.5 * np.sin(6.2832 * travelled / bend[:, 1] * 2 + phase[:, 1])) * ramp(0.002, 0.02, inside)
        w = np.cos(yaw)[:, None] * w + np.sin(yaw)[:, None] * np.cross(n, w)
        said, trust = s.flow.ask(path[-1], unit(w + way + 2 * comb.read(s.inward, tt, bb)), n)
        w = unit(w * (1 - trust[:, None]) + said * trust[:, None])
        at = np.where(on[:, None], q, at)
        way = np.where(on[:, None], w, way)
        normal = np.where(on[:, None], n, normal)
        travelled += STEP
        up = np.maximum(behind + travelled, comb.read(comb.over, tt, bb))
        if s.long:
            # Hair that has crossed more scalp has more hair beneath it.
            r = travelled / (up + 0.004)
            # On top hair is combed against the way it grows and stands up from its root; on temples and nape it grows down and lies close.
            high = 0.0016 + np.minimum(((1.12 if s.room else 1.0) * s.lift(at) + high_) * r, steep * travelled)
        else:
            # Leave the skin at an angle, then lie down onto the hair ahead.
            r = np.clip(travelled / (0.6 * want), 0, 1)
            over_brow = fringe_.query(at)[0] < 0.02 if fringe_ else False
            # Toward the hairline the pile runs out: cropped hair has no cliff at its edge.
            high = 0.001 + np.minimum(s.lift(at) + high_ * 1.4, np.where(over_brow, 0.02, 0.003) + 0.55 * np.maximum(inside, 0)) * (1 - (1 - r) ** 1.7)
        p = np.where(on[:, None], at + normal * high[:, None], path[-1])
        # Combed hair stays on the head until the skull curves away beneath it; from there it falls.
        under = (normal[:, 1] < -0.12) & (way[:, 1] < -0.4) & (r > 0.25) & (~clear | (at[:, 2] < ear_z))
        gone = comb.read(s.passed, tt, bb) > 0.97
        goes = on & (gone | under | stuck) if s.long else on & ((inside < -0.004) | stuck)
        # Short hair past the hairline carries on the way it was going and turns down under its own weight.
        i = np.flatnonzero(off)
        if len(i) and not s.long:
            q = path[-1][i]
            d = q - path[-2][i]
            d = np.where(np.linalg.norm(d, axis=1, keepdims=True) > 0.4 * STEP, unit(d), way[i])
            d, trust_ = s.flow.ask(q, unit(d * 0.94 + np.array([0, -0.06, 0])))
            trust = trust.copy()
            trust[i] = trust_
            p[i] = clear_of(body, q + d * STEP, 0.003 + 0.004 * rank[-1][i])
        path.append(p)
        rank.append(np.where(on, np.clip(r, 0, 1), rank[-1]))
        lying.append(np.where(on & ~goes, 1.0, 0.0))
        shown.append(trust)
        left[goes] = k
        off |= goes
        if s.long and off.all() or not s.long and k * STEP > want.max() * 1.35:
            break
    path, rank, lying, shown = (np.stack(a, 1) for a in (path, rank, lying, shown))
    lock = cKDTree(root[rng.choice(N, N // 4, replace=False)]).query(root)[1]
    if s.long:
        path, rank, lying, shown, lock = (fill if s.room else fall)(s, path, rank, lying, shown, np.minimum(left, path.shape[1] - 1), way, root, rng, body)
        if s.room:
            path, s.notes["hangs_forward_lacks_mm"] = brought_forward(s, framed(s, path, lying, body), rank, body)
            path = round_ears(s, path, body)
    # The solver moves the smooth course of a hair; its waves ride on that. Smooth first and measure then: a path that trembles over the skin is
    # longer than the hair that follows it.
    fine = smoothed(path, 0.009 if s.long else 0.004)
    if s.long:
        # Near the root hair rises and bends over within a centimetre.
        near = ramp(0.03, 0.06, np.arange(path.shape[1]) * STEP)[None, :, None]
        fine = near * fine + (1 - near) * smoothed(path, 0.003)
    path = smoothed(path, 0.018 if s.long else 0.006)
    if s.long:
        flat = ironed(path, BRIDGE, body)
        fine, path = fine + flat - path, flat
    run = np.concatenate([np.zeros((N, 1)), np.cumsum(np.linalg.norm(np.diff(path, axis=1), axis=2), axis=1)], 1)
    if s.long:
        below = path[:, :, 1] < floor[:, None]
        below[:, -1] = True
        free = lying < 0.5
        cut = np.where(below & free, 1, 0).argmax(1)
        cut = np.where((below & free).any(1), cut, path.shape[1] - 1)
        want = run[np.arange(N), cut]
        if s.room:
            want = run[:, -1] * (1 - 0.05 * rng.random(N))
        want = np.maximum(want, 0.05)
    else:
        # Cut tidy around ears and nape: a hair ends soon after it crosses the hairline there. Over the forehead it may hang.
        crossed = lying < 0.5
        crossed[:, -1] = True
        low = path[:, :, 1] < s.middle[1] + 0.03
        cut = run[np.arange(N), np.where(crossed & low, 1, 0).argmax(1)]
        want = np.where((crossed[:, :-1] & low[:, :-1]).any(1), np.minimum(want, cut + 0.004), want)
        # Stubble has no swing worth solving; the drawn hair is cut shorter than its guide instead.
        want = np.maximum(want, 0.03)
    want = np.minimum(want, run[:, -1])

    def at_(a: np.ndarray, count: int) -> np.ndarray:
        """`a`, given step by step, at `count` even places along each hair."""
        flat = a.reshape(N, a.shape[1], -1)
        out = np.stack([np.stack([np.interp(np.linspace(0, want[i], count), run[i], flat[i, :, c]) for c in range(flat.shape[2])], 1) for i in range(N)])
        return out.reshape((N, count) + a.shape[2:])

    rest, rk, ly = at_(path, points), at_(rank, points), at_(lying, points)
    # Equal steps along each hair, which is what the solver keeps.
    for _ in range(3):
        e = np.diff(rest, axis=1)
        l = np.linalg.norm(e, axis=2, keepdims=True)
        rest[:, 1:] = rest[:, :1] + np.cumsum(e / l * l.mean(1, keepdims=True), axis=1)
    neck = comb.read(h.bone_weight("Neck"), t, b)
    g = Guides(rest, way0, rk, ly, root, flank, neck, np.linalg.norm(np.diff(rest, axis=1), axis=2).mean(1))
    g.wave, g.shown, g.lock = swing(g, at_(fine, WAVE)), at_(shown, WAVE), lock
    return g


def framed(s: Scalp, path: np.ndarray, lying: np.ndarray, body: Patch) -> np.ndarray:
    """Combed over the scalp alone, hair would end at the hairline. In front of forehead and temples it hangs over that line, and how far the locked picture shows."""
    seen, m, x = s.seen, s.middle, path.copy()
    mm, axis, right = seen.shot.scale * seen.f, seen.to(m[None])[0], seen.shot.turn[0]
    run = np.arange(x.shape[1])[None] * STEP * np.ones((len(x), 1))
    ear = s.head.x[s.head.groups["ears"] > 0.5][:, 1]
    y = np.arange(s.head.x[s.keep][:, 1].max(), ear.mean(), -STEP)
    rows = np.rint(seen.to(np.stack([np.full(len(y), m[0]), y, np.full(len(y), m[2] + 0.06)], 1))[:, 1]).astype(int)
    H, W = seen.hair.shape
    for _ in range(4):
        uv = seen.to(x.reshape(-1, 3)).reshape(x.shape[:2] + (2,))
        fore = (x[..., 2] > m[2] + 0.012) & (run > 0.012) & (lying > 0.5)
        for sign in (1, -1):
            out = sign * (uv[..., 0] - axis[0]) / mm  # millimetres from the middle of the face
            lack, edge = np.zeros(len(y)), np.full(len(y), np.nan)
            for j, r in enumerate(rows):
                if not 0 <= r < H:
                    continue
                line = seen.hair[r, int(axis[0]) :] if sign > 0 else seen.hair[r, : int(axis[0]) + 1][::-1]
                own = np.sort(out[fore & (np.abs(uv[..., 1] - r) < 4 * mm) & (out > 0)])
                if line.any() and not line[: int(4 * mm)].any() and len(own) > 12:
                    edge[j] = own[4]
                    lack[j] = np.clip(own[4] - np.argmax(line) / mm, 0, 14)
            known = np.isfinite(edge)
            if known.sum() < 6:
                continue
            edge = np.interp(np.arange(len(y)), np.flatnonzero(known), edge[known])
            lack = ndimage.gaussian_filter1d(ndimage.median_filter(lack, 3), 2.0)
            at = np.clip((y[0] - x[..., 1]) / STEP, 0, len(y) - 1)
            here = lambda a: np.interp(at.ravel(), np.arange(len(y)), a).reshape(at.shape)
            much = 1.5 * here(lack) * np.exp(-np.maximum(out - here(edge), 0) / 16) * ramp(0.012, 0.04, run) * fore * (out > 0)
            i, k = np.nonzero(much > 0.05)
            before = body.nearest(x[i, k], 10)[2]
            moved = x[i, k] - sign * 1e-3 * much[i, k][:, None] * right
            x[i, k] = clear_of(body, moved, np.clip(before, 0.002, 0.02))
    # What hangs further down follows, less and less.
    d = x - path
    for k in range(1, x.shape[1]):
        d[:, k] = np.where((np.abs(d[:, k]).max(1) < 1e-6)[:, None], 0.9 * d[:, k - 1], d[:, k])
    return path + d


@dataclass
class Ear:
    """One ear seen squarely from its side, as fields over (z, y) in cells of half a millimetre."""

    lo: np.ndarray  # millimetres
    bare: np.ndarray  # how deep inside the part that lies bare each cell is, millimetres, negative outside
    level: np.ndarray  # how far out the head and the ear on it reach there, metres from the middle
    side: int
    CELL = 0.5

    def ask(self, a: np.ndarray, p: np.ndarray, fill: float) -> np.ndarray:
        g = (1e3 * p[..., [2, 1]].reshape(-1, 2) - self.lo).T / self.CELL
        return ndimage.map_coordinates(a, g, order=1, cval=fill).reshape(p.shape[:-1])

    def before(self, p: np.ndarray, near: float = 0.003) -> np.ndarray:
        """How deep before the bare part of the ear points in space are, millimetres; far below nought for what passes behind the ear."""
        return np.where(p[..., 0] * self.side > self.ask(self.level, p, 1.0) - near, self.ask(self.bare, p, -1e3), -1e3)


def ear_in_sight(s: Scalp, side: int) -> Ear | None:
    """What the pictures show of the ear on this side (1 is the character's left); None when hair covers it. Hair may lie over any part they show covered."""
    h, x = s.head, s.head.x
    ear = (h.groups["ears"] > 0.5) & (x[:, 0] * side > 0)
    face = ear & (h.n[:, 0] * side > 0.1)
    if not s.tucked[0 if side > 0 else 1] or (ear & s.bare_ear).sum() < 50:
        return None
    q = 1e3 * x[:, [2, 1]]
    lo = q[ear].min(0) - 30
    size = tuple(np.ceil((q[ear].max(0) + 30 - lo) / Ear.CELL).astype(int))
    grid = lambda k, w=None: np.histogram2d(*((q[k] - lo) / Ear.CELL).T, bins=size, range=((-0.5, size[0] - 0.5), (-0.5, size[1] - 0.5)), weights=w)[0]
    every, shown = (ndimage.gaussian_filter(grid(k), 1.2 / Ear.CELL) for k in (face, face & s.bare_ear))
    near = ndimage.distance_transform_edt(grid(face) == 0) < 2.5 / Ear.CELL
    bare = ndimage.binary_opening(near & (shown > 0.5 * every), ndimage.generate_binary_structure(2, 1), 3)
    label, count = ndimage.label(bare)
    if not count:
        return None
    bare = ndimage.binary_fill_holes(label == np.bincount(label.ravel())[1:].argmax() + 1)
    inside = Ear.CELL * (ndimage.distance_transform_edt(bare) - ndimage.distance_transform_edt(~bare))
    # The outermost skin there, with the gaps between its points closed.
    skin = np.flatnonzero((h.groups["skin_exterior"] > 0.5) & (x[:, 0] * side > 0.02) & (np.abs(q - (lo + np.array(size) * Ear.CELL / 2)) < np.array(size) * Ear.CELL / 2).all(1))
    level = np.zeros(size)
    np.maximum.at(level, tuple(np.clip(np.rint((q[skin] - lo) / Ear.CELL).astype(int), 0, np.array(size) - 1).T), x[skin, 0] * side)
    return Ear(lo, inside, ndimage.gaussian_filter(ndimage.maximum_filter(level, int(5 / Ear.CELL) + 1), 1.5 / Ear.CELL), side)


def front_edge(s: Scalp, side: int) -> tuple[np.ndarray, np.ndarray]:
    """How far forward the hair that falls behind the face reaches on this side, from the picture taken squarely from there: heights in even steps from
    the top of the ear down, and z, metres. Empty without such a picture."""
    h, x = s.head, s.head.x
    look = [v for v in (s.room.views if s.room else ()) if v.shot.turn[2][0] * side > 0.85]
    own = (h.groups["ears"] > 0.5) & (x[:, 0] * side > 0)
    if not look:
        return np.zeros(0), np.zeros(0)
    v = max(look, key=lambda v: v.shot.turn[2][0] * side)
    top, ahead = x[own, 1].max(), np.percentile(x[own, 2], 85)
    y, z = np.arange(top - 0.004, s.ends.min() + 0.01, -STEP), np.arange(ahead, ahead - 0.12, -0.0005)
    p = np.stack(np.broadcast_arrays(side * np.percentile(x[own, 0] * side, 80), y[:, None], z[None]), -1).reshape(-1, 3)
    uv = v.to(p)
    H, W = v.hair.shape
    on = np.where((uv > 1).all(1) & (uv < [W - 2, H - 2]).all(1), v.read(v.hair.astype(np.float32), uv)[:, 0], np.nan).reshape(len(y), -1)
    edge, width = np.full(len(y), np.nan), 20
    for j, row in enumerate(on):
        if not np.isfinite(row).all() or row[:6].mean() > 0.5:
            continue
        full = np.convolve(row, np.ones(width) / width, "valid") > 0.8
        if full.any():
            i = full.argmax()
            edge[j] = z[i + (row[i:] > 0.5).argmax()]
    known = np.flatnonzero(np.isfinite(edge))
    if len(known) < 6:
        return np.zeros(0), np.zeros(0)
    y = y[: known[-1] + 1]
    edge = np.interp(np.arange(len(y)), known, edge[known])
    return y, ndimage.gaussian_filter1d(ndimage.median_filter(edge, 5, mode="nearest"), 1.2, mode="nearest")


def fore_of(s: Scalp, views: list) -> np.ndarray:
    """How far forward the hair that falls behind the face comes, for her left and her right: millimetres before the middle of the skull at 32 heights five millimetres apart
    from the top of the ear down; -999 where no picture tells. Below the ear from the picture taken squarely from that side. Where it crosses the ear every picture tells
    that shows it from the side or half from it, and the one with the most hair over the ear counts: no two pictures of a head have it lie the same."""
    out = np.full((2, 32), -999.0)
    for row, side in zip(out, (1, -1)):
        own = (s.head.groups["ears"] > 0.5) & (s.head.x[:, 0] * side > 0)
        top, low = s.head.x[own, 1].max(), s.head.x[own, 1].min()
        at = top - 0.005 * np.arange(32)
        y, z = front_edge(s, side)
        if len(y):
            row[:] = np.where((at < y[0] + 0.006) & (at > y[-1] - 0.003), 1e3 * (np.interp(-at, -y, z) - s.middle[2]), -999.0)
        ear = ear_in_sight(s, side)
        if ear is None or not len(y):
            continue
        over = np.full(32, np.nan)
        z = np.arange(np.percentile(s.head.x[own, 2], 97), s.head.x[own, 2].min() - 0.02, -0.0005)
        for v in views:
            if v.shot.turn[2][0] * side < 0.5:
                continue
            for j in np.flatnonzero(at > low + 0.008):
                p = np.stack([0 * z, np.full(len(z), at[j]), z], 1)
                p[:, 0] = side * (ear.ask(ear.level, p, 0.0) + 0.003)  # hair lies on the ear, not in it
                hair = v.read(v.hair.astype(np.float32), v.to(p))[:, 0] > 0.5
                full = np.convolve(hair, np.ones(14) / 14, "valid") > 0.8
                if full.any() and not hair[:4].all():
                    over[j] = np.fmax(over[j], 1e3 * (z[full.argmax()] - s.middle[2]))
        known = np.flatnonzero(np.isfinite(over))
        if len(known) < 3:
            continue
        over = ndimage.median_filter(np.interp(np.arange(32), known, over[known]), 5, mode="nearest")
        on = ramp(low + 0.004, low + 0.016, at)
        row[:] = np.where(row > -900, on * np.maximum(over, row) + (1 - on) * row, np.where(on > 0.5, over, row))
        row[row > -900] = ndimage.gaussian_filter1d(row[row > -900], 1.0, mode="nearest")
    return out


BROW = np.radians(np.linspace(-110, 110, 64))  # directions seen from the front, from her right ear over the top of the head to her left one


def brow_of(s: Scalp, views: list[tuple[Seen, float]]) -> np.ndarray:
    """How far hair comes in over the forehead and before the temples, seen from the front: how far from the middle of the skull it closes, millimetres, for 64 directions
    from ear to ear over the top; 0 where no picture tells. No two pictures have it fall alike, so it is their mean, each with its weight."""
    h, x, m = s.head, s.head.x, s.middle
    front = (h.groups["skin_exterior"] > 0.5) & (h.groups["ears"] < 0.5) & (h.groups["head"] > 0.5) & (h.n[:, 2] > 0.05)
    tree, z = cKDTree(x[front][:, :2]), x[front][:, 2]
    r = np.arange(25, 100, 0.5)
    p = np.stack([m[0] + 1e-3 * r[None] * np.sin(BROW)[:, None], m[1] + 1e-3 * r[None] * np.cos(BROW)[:, None], np.zeros((64, len(r)))], 2)
    p[..., 2] = z[tree.query(p[..., :2])[1]]
    rows, weights = [], []
    for v, weight in views:
        if v.shot.turn[2][2] < 0.93:
            continue
        uv = v.to(p.reshape(-1, 3))
        H, W = v.hair.shape
        inside = ((uv > 1) & (uv < [W - 2, H - 2])).all(1).reshape(64, -1)
        hair = v.read(v.hair.astype(np.float32), uv)[:, 0].reshape(64, -1) > 0.5
        row = np.full(64, np.nan)
        for i in range(64):
            full = np.convolve(hair[i] & inside[i], np.ones(12) / 12, "valid") > 0.8  # six millimetres of it: a strand by itself is no edge
            if full.any():
                k = full.argmax() + hair[i][full.argmax() :].argmax()
                row[i] = r[k] if k > 2 else np.nan
        if np.isfinite(row).sum() > 24:
            rows.append(ndimage.median_filter(np.where(np.isfinite(row), row, 0), 5, mode="nearest"))
            weights.append(weight)
    if not rows:
        return np.zeros(64)
    a, w = np.array(rows), np.array(weights)[:, None] * (np.array(rows) > 0)
    out = np.where(w.sum(0) > 0, (a * w).sum(0) / np.maximum(w.sum(0), 1e-6), 0)
    known = out > 0
    out = np.interp(np.arange(64), np.flatnonzero(known), out[known])
    return np.where(ndimage.binary_dilation(known, iterations=2), ndimage.gaussian_filter1d(out, 1.2, mode="nearest"), 0)


def wave_length(views: list[Seen]) -> float:
    """How far it is from one crest of the waves to the next, metres. The course of the strands is followed in the pictures, and what is slower than a few centimetres
    taken off; where the rest has turned round most is half a wave."""
    lags, found = np.arange(16, 60, 2.0), []
    for v in views:
        if v.turn is None or v.hair.sum() < 20000:
            continue
        mm = v.shot.scale * v.f  # pixels a millimetre
        on = cv2.erode(v.hair.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32) * (v.sure > 0.3)
        soft = lambda a, b: cv2.GaussianBlur(a * on, (0, 0), b * mm) / (cv2.GaussianBlur(on, (0, 0), b * mm) + 1e-4)
        c, q = soft(np.cos(2 * v.turn).astype(np.float32), 1.5), soft(np.sin(2 * v.turn).astype(np.float32), 1.5)
        C, Q = soft(c, 22.0), soft(q, 22.0)
        turn, way = 0.5 * np.arctan2(q * C - c * Q, c * C + q * Q), 0.5 * np.arctan2(Q, C)
        ys, xs = np.nonzero(on > 0)
        low = ys > np.percentile(ys, 45)
        k = np.random.default_rng(3).choice(np.flatnonzero(low), min(30000, low.sum()), replace=False)
        y, x_, t, w = ys[k].astype(np.float32), xs[k].astype(np.float32), turn[ys[k], xs[k]], way[ys[k], xs[k]]
        if len(k) < 4000 or np.degrees(t.std()) < 6:
            continue
        row = []
        for d in lags:
            X, Y = (x_ + d * mm * np.cos(w)).astype(np.float32)[None], (y + d * mm * np.sin(w)).astype(np.float32)[None]
            there, known = cv2.remap(turn.astype(np.float32), X, Y, cv2.INTER_NEAREST)[0], cv2.remap(on, X, Y, cv2.INTER_NEAREST, borderValue=0)[0] > 0
            row.append((t[known] * there[known]).mean() / t.var() if known.sum() > 1500 else np.nan)
        row = ndimage.gaussian_filter1d(np.nan_to_num(np.array(row), nan=0.0), 1.2)
        if row.min() < -0.06:
            found.append((2e-3 * lags[row.argmin()], -row.min()))
    if not found:
        return 0.0
    a = np.array(found)
    return float((a[:, 0] * a[:, 1]).sum() / a[:, 1].sum())


def in_rhythm(g: "Guides", far: float, rest: float = 0.35) -> None:
    """Waves keep most of their strength near the length that was measured; what is much shorter or longer only frays them. They stay as steep as they were."""
    K, P = g.wave.shape[1], g.rest.shape[1]
    a = np.concatenate([g.wave, g.wave[:, ::-1]], 1)
    f = np.abs(np.fft.fftfreq(2 * K))[None] / np.maximum(g.length[:, None] * (P - 1) / (K - 1), 1e-4)
    keep = rest + (1 - rest) * np.exp(-0.5 * ((f * far - 1) / 0.32) ** 2)
    out = np.real(np.fft.ifft(np.fft.fft(a, axis=1) * keep[..., None], axis=1))[:, :K]
    steep = lambda w: np.sqrt((np.diff(w, axis=1) ** 2).sum((1, 2)) + 1e-12)
    out *= np.minimum(steep(g.wave) / steep(out), 1.8)[:, None, None]
    g.wave = (out - out[:, :1]) * ramp(0.0, 0.02, g.length[:, None] * (P - 1) * np.linspace(0, 1, K))[..., None]


def ears_of(s: Scalp) -> tuple[np.ndarray, dict]:
    """How far out the ears and the head around them stand, seen from the side, for her left and her right: 64 rows of 48 cells of two millimetres, millimetres
    from the middle of the skull; and where these cells and the ears lie. The page needs it to lay hair over an ear, so it is a cloth over them, not the skin: hair that
    falls over an ear leaves the head well above it and comes back to it by and by."""
    CELL = 2.0
    level, about = np.zeros((2, 64, 48)), {"low": [], "top": [], "bottom": []}
    m = 1e3 * s.middle
    for i, side in enumerate((1, -1)):
        own = (s.head.groups["ears"] > 0.5) & (s.head.x[:, 0] * side > 0)
        q = 1e3 * s.head.x[own]
        lo = np.array([(q[:, 2].min() + q[:, 2].max()) / 2 - 24 * CELL, (q[:, 1].min() + q[:, 1].max()) / 2 - 32 * CELL])
        ear = ear_in_sight(s, side)
        if ear is not None:
            yy, zz = np.mgrid[0:64, 0:48] * CELL
            p = np.stack([0 * zz, yy + CELL / 2 + lo[1], zz + CELL / 2 + lo[0]], 2) * 1e-3
            a = np.maximum(0, 1e3 * ear.ask(ear.level, p, 0.0) - side * m[0])
            for k in range(46, -1, -1):
                a[:, k] = np.maximum(a[:, k], a[:, k + 1] - 0.3 * CELL)
            for k in range(1, 64):
                a[k] = np.maximum(a[k], a[k - 1] - 0.4 * CELL)
            for k in range(62, -1, -1):
                a[k] = np.maximum(a[k], a[k + 1] - 0.5 * CELL)
            level[i] = ndimage.gaussian_filter(a, 1.0, mode="nearest")
        about["low"].append((lo - m[[2, 1]]).round(1).tolist())
        about["top"].append(round(float(q[:, 1].max() - m[1]), 1))
        about["bottom"].append(round(float(q[:, 1].min() - m[1]), 1))
    return level, about


def brought_forward(s: Scalp, path: np.ndarray, rank: np.ndarray, body: Patch) -> tuple[np.ndarray, dict]:
    """The pictures from the front leave open how far forward hair hangs beside the neck, and whether it covers a part of the ear; those from the sides show it.
    What hangs outermost comes forward until its edge lies there, over the ear where it covers it. Hair behind the ear stays behind it."""
    x, told = path.copy(), {}
    run = np.arange(x.shape[1]) * STEP
    blur = np.exp(-0.5 * ((run[:, None] - run[None]) / 0.010) ** 2)
    blur /= blur.sum(1, keepdims=True)
    for side, name in ((1, "left"), (-1, "right")):
        y, edge = front_edge(s, side)
        ear = ear_in_sight(s, side)
        if not len(y) or ear is None:
            continue
        if s.fore is not None and (told_ := s.fore[0 if side > 0 else 1] > -900).sum() > 5:
            own = (s.head.groups["ears"] > 0.5) & (s.head.x[:, 0] * side > 0)
            at = s.head.x[own, 1].max() - 0.005 * np.arange(32)
            edge = np.interp(-y, -at[told_], s.middle[2] + 1e-3 * s.fore[0 if side > 0 else 1][told_])
        own = (s.head.groups["ears"] > 0.5) & (s.head.x[:, 0] * side > 0)
        low, high = s.head.x[own, 1].min(), s.head.x[own, 1].max()
        far_out = np.percentile(s.head.x[own, 0] * side, 80)
        def lacks() -> tuple:
            on = (x[..., 0] * side > 0.03) & (x[..., 1] < y[0] + 0.5 * STEP) & (x[..., 1] > y[-1] - 0.5 * STEP) & (x[..., 2] < edge.max() + 0.02)
            # Beside the ear only what hangs outside it is seen.
            aside = np.where(x[..., 1] > low, ramp(far_out - 0.012, far_out - 0.005, x[..., 0] * side), 1.0)
            j = np.clip(np.rint((y[0] - x[..., 1]) / STEP).astype(int), 0, len(y) - 1)
            front = np.full(len(y), np.nan)
            for q in range(len(y)):
                z = np.sort(x[..., 2][on & (aside > 0.5) & (np.abs(j - q) < 2)])
                if len(z) > 30:
                    front[q] = z[-max(6, len(z) // 40)]
            return on, aside, j, front
        for turn_ in range(5):
            on, aside, j, front = lacks()
            known = np.flatnonzero(np.isfinite(front))
            if len(known) < 5:
                break
            if turn_ == 0:
                told[name] = [round(1e3 * float(v), 1) for v in np.nanpercentile(edge - front, [10, 50, 90])]
            full = np.interp(np.arange(len(y)), known, front[known])
            lack = ndimage.gaussian_filter1d(np.clip(edge - full, -0.006, 0.03), 1.5, mode="nearest")
            much = 0.8 * lack[j] * np.exp(-np.maximum(full[j] - x[..., 2], 0) / 0.022) * aside * on
            much *= ramp(0.0, 0.03, run)[None]
            # What hangs further down follows, less and less.
            for k in range(1, x.shape[1]):
                much[:, k] = np.where(~on[:, k], 0.9 * much[:, k - 1], much[:, k])
            much = much @ blur.T
            before = body.nearest(x.reshape(-1, 3), 10)[2].reshape(much.shape)
            x[..., 2] += much
            # Over the ear and clear of it.
            beside = aside * on * ramp(low - 0.012, low, x[..., 1]) * (x[..., 2] > edge.min() - 0.03)
            out = np.clip(ear.ask(ear.level, x, 0.0) + 0.002 + 0.003 * rank - x[..., 0] * side, 0, 0.015) * beside
            x[..., 0] += side * (out @ blur.T)
            k = np.abs(much) + out > 2e-5
            x[k] = clear_of(body, x[k], np.clip(before[k], 0.002, 0.012))
        front = lacks()[3]
        told[name] += [round(1e3 * float(v), 1) for v in np.nanpercentile(edge - front, [10, 50, 90])]
    return x, told


def round_ears(s: Scalp, path: np.ndarray, body: Patch, clear: float = 1.0, far: float = 0.035) -> np.ndarray:
    """An ear in plain sight has no hair before it. What would cross it goes over its top and down behind it, and the rest of that hair bends along."""
    path = path.copy()
    for side in (1, -1):
        ear = ear_in_sight(s, side)
        if ear is None:
            continue
        ring = np.concatenate([c[:, 0] for c in cv2.findContours((ear.bare > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]])[:, ::-1]
        smooth = ndimage.gaussian_filter(ear.bare, 2.0 / Ear.CELL)
        out = -np.stack([ndimage.map_coordinates(g, ring.T, order=1) for g in np.gradient(smooth)], 1)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
        rim = ear.lo + ring * Ear.CELL
        ways = out @ unit(np.array([-1.0, 0.7])) > 0.35  # backward and up, never to the face or down past the lobe
        rim, out = rim[ways], out[ways]
        tree = cKDTree(rim)
        for _ in range(4):
            q = 1e3 * path[..., [2, 1]]
            deep = np.where(path[..., 0] * side > 0.03, ear.before(path), -1e3)
            i, k = np.nonzero(deep > -clear)
            if not len(i) or deep.max() < 0.5 - clear:
                break
            near = tree.query(q[i, k])[1]
            move = np.zeros(q.shape)
            move[i, k] = rim[near] + out[near] * clear - q[i, k]
            much = np.linalg.norm(move, axis=2)
            for m in np.unique(i):
                w = much[m][None] * np.exp(-(((np.arange(path.shape[1])[:, None] - np.arange(path.shape[1])[None]) * STEP / far) ** 2))
                lead = w.argmax(1)
                move[m] = move[m, lead] / np.maximum(much[m, lead], 1e-6)[:, None] * w.max(1)[:, None]
            rows = np.unique(i)
            before = body.nearest(path[rows].reshape(-1, 3), 10)[2]
            path[rows] += np.stack([np.zeros(move[rows].shape[:2]), move[rows][..., 1], move[rows][..., 0]], 2) * 1e-3 * (np.arange(path.shape[1]) > 0)[None, :, None]
            path[rows] = clear_of(body, path[rows].reshape(-1, 3), np.clip(before, 0.0, 0.02)).reshape(path[rows].shape)
    return path


BRIDGE = 0.036  # metres: the tightest bend a lock takes round anything on the head


def ironed(path: np.ndarray, least: float, body: Patch) -> np.ndarray:
    """Paths (hairs, steps, 3) without bends tighter than `least`. Hair two centimetres up in the pile does not follow the crease between skull and ear: it bridges it."""
    x, m = path.copy(), 3
    for r in range(240):
        a, c, b = x[:, : -2 * m], x[:, m:-m], x[:, 2 * m :]
        tight = np.linalg.norm(a - 2 * c + b, axis=2) / np.maximum(((np.linalg.norm(c - a, axis=2) + np.linalg.norm(b - c, axis=2)) / 2) ** 2, (0.5 * m * STEP) ** 2)
        w = np.pad(np.clip(2 * (tight * least - 1), 0, 1), ((0, 0), (2, 2)))
        w = np.maximum.reduce([w[:, i : i + tight.shape[1]] for i in range(5)])  # what lies beside a tight bend gives way with it
        x[:, m:-m] += 0.45 * w[..., None] * (0.5 * (a + b) - c)
        if r % 40 == 39:
            i, j = np.nonzero(np.pad(w, ((0, 0), (m, m))) > 0.02)
            if not len(i):
                break
            x[i, j] = clear_of(body, x[i, j], np.full(len(i), 0.0025))
    return x


def clear_of(body: Patch, p: np.ndarray, need: np.ndarray) -> np.ndarray:
    t, b, gap = body.nearest(p, 10)
    # Far off, the sign of the gap says nothing: the body is cut open where nobody needs it.
    return p + body.at(t, b)[1] * np.where(gap > -0.03, np.clip(need - gap, 0, 0.02), 0)[:, None]


def settled_thickness(head: Head, keep: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Thickness of the hair over the scalp without the holes and spikes of single pictures. It runs out toward the hairline by itself."""
    A = neighbours(head, keep)
    known = keep & (off > 0)
    v, w = np.where(known, off, 0.0), known.astype(float)
    for _ in range(25):
        v, w = np.where(keep, 0.5 * v + 0.5 * (A @ v), 0), np.where(keep, 0.5 * w + 0.5 * (A @ w), 0)
    return np.clip(v / np.maximum(w, 1e-6), 0.0015, 0.07)


BEYOND = (0.045, 0.060)  # how far single guides go on below where pictures agree that the mass of the hair ends, metres: at the least, and up to so much more


PARTS_AT = 0.055  # metres above the top of a shoulder where it is settled which hair comes down before it
SOME = 0.12  # of the front of a shoulder: less than that covered are single hairs


def fill(s: Scalp, path, rank, lying, shown, left, way, root, rng: np.random.Generator, body: Patch) -> tuple:
    """Hair from where it leaves the scalp to its end, when pictures from all round have shown the room it takes. All of it falls level by level: each
    hair goes on the way it was going, or the way the strokes go where one can see it, and moves aside until it has as much of the room as the next.
    Where the room runs out, hair ends."""
    room, N = s.room, len(path)
    each = np.arange(N)
    start = path[each, left]
    ago = path[each, np.maximum(left - 2, 0)]
    heading = unit(start - ago)
    heading = np.where(np.linalg.norm(start - ago, axis=1, keepdims=True) > 0.4 * STEP, heading, way)
    outer = rank[each, left]
    levels = np.arange(start[:, 1].max(), room.lo[1] + 0.004, -STEP)
    gx, gz = (room.lo[c] + room.CELL * np.arange(room.count[c]) for c in (0, 2))
    cells = np.stack(np.meshgrid(gx, gz, indexing="ij"), -1).reshape(-1, 2)
    lie = path[np.arange(path.shape[1])[None] < left[:, None]]
    low_ear = s.head.x[s.head.groups["ears"] > 0.5][:, 1].min()
    now, done, begun = start.copy(), np.zeros(N, bool), np.zeros(N, bool)
    tail, told, share = np.repeat(start[:, None], len(levels), 1), np.zeros((N, len(levels))), []
    hangs = np.zeros((N, len(levels)), bool)
    further, bottom = BEYOND[0] + BEYOND[1] * rng.random(N) ** 1.4, -np.inf
    # Hair that reaches the shoulders parts there: as much of it as the picture from the front shows lying on a shoulder comes down before it, and ends where it ends there. Left to itself
    # all of it slides off behind.
    tops = {q: ridge(s.head, q) for q in (1, -1)}
    before, asked, number, floor = np.zeros(N, bool), set(), rng.random(N), np.zeros(N)
    for j, y in enumerate(levels):
        begun |= start[:, 1] > y
        k = np.flatnonzero(begun & ~done)
        if j:
            tail[:, j], told[:, j] = tail[:, j - 1], told[:, j - 1]
        if not len(k):
            continue
        hangs[k, j] = True
        for q_, (across_, high_, deep_) in tops.items():
            top, share_ = float(np.interp(0.1, across_, high_)), s.notes["shoulders_covered"][0 if q_ > 0 else 1]
            if q_ in asked or y > top + PARTS_AT:
                continue
            asked.add(q_)
            mine = k[now[k, 0] * q_ > 0.045]
            if share_ > SOME and len(mine):
                mine = mine[np.argsort(-now[mine, 2])[: int(round(min(0.9 * share_, 0.5) * len(mine)))]]
                before[mine] = True
                low = min(s.notes["lowest_from_the_front"][0 if q_ > 0 else 1], top - 0.01)
                floor[mine] = low + (top - low) * rng.random(len(mine)) ** 1.5  # the lower, the fewer
        mine = k[before[k]]
        if len(mine):
            side_ = np.sign(now[mine, 0])
            of_ = lambda c: np.where(side_ > 0, *(np.interp(np.abs(now[mine, 0]), tops[q_][0], tops[q_][c]) for q_ in (1, -1)))
            top, deep_ = of_(1), of_(2)
            d = unit(heading[mine] * 0.8 + np.array([0, -0.2, 0]))
            d[:, 1] = np.minimum(d[:, 1], -0.42)
            q = now[mine] + d * ((now[mine, 1] - y) / -d[:, 1])[:, None]
            q[:, 2] += np.clip(deep_ + 0.010 + 0.022 * number[mine] - q[:, 2], 0, 0.0034)
            q = clear_of(body, q, 0.003 + 0.004 * outer[mine])
            heading[mine], now[mine], tail[mine, j] = unit(q - now[mine]), q, q
            done[mine[y < floor[mine]]] = True
            k = k[~before[k]]
            if not len(k):
                continue
        d = unit(heading[k] * 0.84 + np.array([0, -0.16, 0]))
        said, trust = s.flow.ask(now[k], d)
        d = unit(d * (1 - trust[:, None]) + said * trust[:, None])
        d[:, 1] = np.minimum(d[:, 1], -0.42)
        q = now[k] + d * ((now[k, 1] - y) / -d[:, 1])[:, None]
        # Which cells of this level hair may use, and which of them lie nearest to each hair.
        f = np.clip((y - room.lo[1]) / room.CELL, 0, room.count[1] - 1.001)
        i, f = int(f), f % 1
        of = lambda a: a[:, i] * (1 - f) + a[:, i + 1] * f
        inner = of(room.deep).ravel()
        usable = (inner > -0.001) & (of(room.gap).ravel() > 0.004)
        C = cells[usable]
        # Drawn hair lies between guides, never beyond the outermost. So those keep close to the rim instead of in the middle of their share.
        heavy = 1 + 20 * np.exp(-np.maximum(inner[usable], 0) / 0.003)
        if len(C) < 8:
            # Pictures agree on where the mass of the hair ends. Single hairs go on beyond it, one more than the next.
            if y < low_ear:
                bottom = max(bottom, y)
                done[k] = bottom - y > further[k]
            q = clear_of(body, q, 0.003 + 0.004 * outer[k])
            heading[k], now[k], tail[k, j] = unit(q - now[k]), q, q
            continue
        posts = lie[np.abs(lie[:, 1] - y) < 0.5 * STEP][:, [0, 2]]
        went = np.zeros((len(k), 2))
        for _ in range(4):
            seeds = q[:, [0, 2]]
            own = cKDTree(np.r_[seeds, posts]).query(C)[1]
            cells_of = np.bincount(own, minlength=len(k) + len(posts))[: len(k)]
            mean = np.stack([np.bincount(own, C[:, c] * heavy, minlength=len(k) + len(posts))[: len(k)] for c in (0, 1)], 1) / np.maximum(np.bincount(own, heavy, minlength=len(k) + len(posts))[: len(k)], 1e-9)[:, None]
            away, near = cKDTree(C).query(seeds)
            to = np.where((cells_of > 0)[:, None], 0.22 * (mean - seeds), 0.5 * (C[near] - seeds))
            out = away > 0.75 * room.CELL
            to[out] = 0.6 * (C[near[out]] - seeds[out])
            # Neighbours move aside together, and none faster than hair turns outward as it falls.
            kin_ = cKDTree(seeds).query(seeds, k=min(7, len(seeds)))[1].reshape(len(seeds), -1)
            to = went + 0.4 * to + 0.6 * to[kin_].mean(1)
            size = np.linalg.norm(to, axis=1)
            to *= (np.minimum(size, np.where(out, 0.0032, 0.0024)) / np.maximum(size, 1e-9))[:, None]
            q[:, [0, 2]] += to - went
            went = to
        q = clear_of(body, q, 0.003 + 0.004 * outer[k])
        heading[k], now[k] = unit(q - now[k]), q
        tail[k, j], told[k, j] = q, trust
        # Less room than hair needs: some of it ends here, first what is most crowded.
        if y < low_ear - 0.01:
            each_ = len(C) / (len(k) + len(posts))
            share.append(each_)
            usual = np.median(share[:15])
            surplus = int(len(k) - len(C) / (0.6 * usual)) if len(share) > 8 else 0
            if surplus > 0:
                done[k[np.argsort(cells_of + rng.normal(0, 0.7, len(k)))[:surplus]]] = True
    path, tail = spread_out(s, path, left, tail, hangs, levels, start, body, outer)
    # One path in even steps for each hair, from what lay on the scalp and what hangs.
    M = 0
    whole = []
    for i in range(N):
        a = np.r_[path[i, : left[i] + 1], tail[i][levels < start[i, 1]]]
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
        b = np.r_[np.c_[rank[i, : left[i] + 1], lying[i, : left[i] + 1], shown[i, : left[i] + 1]], np.c_[np.full((levels < start[i, 1]).sum(), outer[i]), np.zeros((levels < start[i, 1]).sum()), told[i][levels < start[i, 1]]]]
        t = np.arange(0, run[-1], STEP)
        whole.append((np.stack([np.interp(t, run, a[:, c]) for c in range(3)], 1), np.stack([np.interp(t, run, b[:, c]) for c in range(3)], 1)))
        M = max(M, len(t))
    grow_ = lambda a: np.concatenate([a, np.repeat(a[-1:], M - len(a), 0)])
    P, B = np.stack([grow_(a) for a, _ in whole]), np.stack([grow_(b) for _, b in whole])
    # Hairs that hang side by side at the jaw wave together.
    mid = tail[each, np.abs(levels - (low_ear - 0.03)).argmin()]
    where = np.c_[start[:, [0, 2]], mid[:, [0, 2]]]
    lock = cKDTree(where[rng.choice(N, N // 5, replace=False)]).query(where)[1]
    return P, B[..., 0], (B[..., 1] > 0.5).astype(float), B[..., 2], lock


def spread_out(s: Scalp, path: np.ndarray, left: np.ndarray, tail: np.ndarray, hangs: np.ndarray, levels: np.ndarray, start: np.ndarray, body: Patch, outer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Guides that share the room evenly keep clear of its rim, and drawn hair never lies beyond them. So all of them move outward, the outermost most, until
    at every height and in every direction these come to the room's own outline."""
    room, mid = s.room, s.head.pivot("Head")[[0, 2]]
    turn = np.arange(24) * 2 * np.pi / 24
    n = np.stack([np.sin(turn), np.cos(turn)])
    gx, gz = (room.lo[c] + room.CELL * np.arange(room.count[c]) for c in (0, 2))
    cells = np.stack(np.meshgrid(gx, gz, indexing="ij"), -1).reshape(-1, 2) - mid
    # What lies on the head counts below its top, where the outline is the side of the hair.
    crown = s.head.x[s.keep][:, 1].max()
    lies = np.arange(path.shape[1])[None] <= left[:, None]
    lying = path[lies]
    lack, reach = np.full((len(levels), 24), np.nan), np.full((len(levels), 24), np.nan)
    for j, y in enumerate(levels):
        i = int(np.clip(np.rint((y - room.lo[1]) / room.CELL), 0, room.count[1] - 1))
        C, k = cells[((room.deep[:, i] > 0) & (room.gap[:, i] > 0.004)).ravel()], hangs[:, j]
        own = np.r_[tail[k, j], lying[np.abs(lying[:, 1] - y) < 0.5 * STEP]]
        if len(C) > 8 and len(own) > 40:
            reach[j] = np.sort((own[:, [0, 2]] - mid) @ n, axis=0)[-5:].mean(0)
            lack[j] = (C @ n).max(0) - reach[j]
    ok = np.flatnonzero(np.isfinite(lack[:, 0]))
    if len(ok) < 5:
        return path, tail
    even = lambda a: ndimage.gaussian_filter(np.stack([np.interp(np.arange(len(levels)), ok, a[ok, c]) for c in range(24)], 1), (2.0, 0.8), mode=("nearest", "wrap"))
    lack, reach = np.clip(even(lack), -0.004, 0.028), np.maximum(even(reach), 0.03)
    def outward(p: np.ndarray) -> np.ndarray:
        q = p[..., [0, 2]] - mid
        size = np.linalg.norm(q, axis=-1)
        where = [np.clip((levels[0] - p[..., 1]) / STEP, 0, len(levels) - 1), (np.arctan2(q[..., 0], q[..., 1]) % (2 * np.pi)) / (2 * np.pi) * 24]
        ask = lambda a: ndimage.map_coordinates(np.c_[a, a[:, :1]], where, order=1, mode="nearest")
        out = ask(lack) * np.clip(size / ask(reach), 0, 1.1) ** 2 * ramp(crown - 0.045, crown - 0.085, p[..., 1])
        p = p.copy()
        p[..., [0, 2]] += q / np.maximum(size, 1e-6)[..., None] * out[..., None]
        return p

    moved, path = outward(tail), path.copy()
    # On the head only what lies on the outside: beneath it hair keeps to the skin.
    path = path + (outward(path) - path) * lies[..., None] * ramp(0.003, 0.012, body.nearest(path.reshape(-1, 3), 10)[2].reshape(lies.shape))[..., None]
    k = np.flatnonzero(hangs.ravel())
    flat = moved.reshape(-1, 3)
    flat[k] = clear_of(body, flat[k], 0.003 + 0.004 * np.repeat(outer, len(levels))[k])
    moved = flat.reshape(tail.shape)
    for j in range(1, len(levels)):  # what has ended stays where it ended
        moved[:, j] = np.where((hangs[:, j] | (levels[j] > start[:, 1]))[:, None], moved[:, j], moved[:, j - 1])
    return path, moved


LAYERS = 3


def fall(s: Scalp, path, rank, lying, shown, left, way, root, rng: np.random.Generator, body: Patch) -> tuple:
    """Hair from where it leaves the scalp to its end. What hangs beside the neck fills the curtain the picture shows, in a few layers one behind the
    other: each hair keeps its number there. What hangs behind the neck falls down the back."""
    h, N = s.head, len(path)
    each = np.arange(N)
    start = path[each, left]
    seen = s.curtain.seen
    right = seen.shot.turn[0]
    neck_x = h.pivot("Head")[0]
    side = np.where(start[:, 0] > neck_x, 1, -1)
    # The third of the hair that leaves the scalp nearest to the middle of the back stays behind the neck.
    middling = np.abs(start[:, 0] - neck_x) + 0.6 * np.clip(start[:, 2] - h.pivot("Head")[2] + 0.02, 0, None)
    beside = middling > np.quantile(middling, 0.30)
    number, layer = np.zeros(N), np.zeros(N, int)
    for q in (1, -1):
        k = np.flatnonzero(beside & (side == q))
        k = k[np.argsort(-start[k, 2])]
        for j, group in enumerate(np.array_split(k, LAYERS)):
            layer[group] = j
            # Hair that lies on the outside of the head hangs on the outside of the curtain.
            order = np.argsort(np.argsort(rank[group, left[group]] + 6 * np.abs(start[group, 0]) + rng.normal(0, 0.05, len(group))))
            number[group] = np.clip((order + 0.5 + rng.normal(0, 0.3, len(group))) / len(group), 0.01, 0.99)
    # Neighbouring locks wave out of step, deeper ones more so.
    where = np.c_[root, 0.12 * number, 0.05 * layer, 0.1 * side]
    lock = cKDTree(where[rng.choice(N, N // 5, replace=False)]).query(where)[1]
    out_of_step = np.clip(rng.normal(0, 1, N // 5), -1.6, 1.6)[lock] * np.array([0.006, 0.014, 0.02])[layer]
    # Only below the ears is hair that hangs in plain sight from the front.
    sight = h.x[h.groups["ears"] > 0.5][:, 1].max()
    tops = [ridge(h, q) for q in (1, -1)]
    aback = np.where(side > 0, s.behind[0], s.behind[1])
    ago = path[each, np.maximum(left - 2, 0)]
    heading = unit(start - ago)
    heading = np.where(np.linalg.norm(start - ago, axis=1, keepdims=True) > 0.4 * STEP, heading, way)
    now, tail = start.copy(), []
    outer = rank[each, left]
    for k in range(1, 130):
        d = unit(heading * 0.84 + np.array([0, -0.16, 0]))
        over = np.zeros(N)
        for q, top in zip((1, -1), tops):
            j = np.flatnonzero(aback & (side == q))
            across = np.abs(now[j, 0])
            above = now[j, 1] - np.interp(across, top[0], top[1])
            # The curtain bends back toward the nape beside the neck.
            depth = np.array([0.008, 0.024, 0.042])[layer[j]] + 0.02 * ~beside[j] + 0.035 * (1 - number[j]) ** 2 * beside[j]
            back = np.clip(now[j, 2] - np.interp(across, top[0], top[2]) + depth, 0, None)
            over[j] = np.minimum(back / np.maximum(above - 0.015, 0.015), 1.5) * ramp(0.16, 0.09, above)
        d[:, 2] -= over * np.clip(-d[:, 1], 0.2, 1)
        d = unit(d)
        said, trust = s.flow.ask(now, d)
        below = ramp(0.0, 0.025, sight - now[:, 1])
        trust = trust * beside * below
        d = unit(d * (1 - trust[:, None]) + said * trust[:, None])
        p = now + d * STEP
        aside, known = s.curtain.ask(p + np.array([0, 1.0, 0]) * out_of_step[:, None], number, side)
        aside = aside + side * number * s.wider(p[:, 1], side)
        pull = np.where(known & beside, aside, 0) * below * min(0.45, 0.06 + 0.025 * k)
        p = p + right * np.clip(pull, -0.0035, 0.0035)[:, None]
        p = clear_of(body, p, 0.003 + 0.012 * outer)
        heading, now = unit(p - now), p
        tail.append((p, np.where(known & beside, np.maximum(trust, 0.9 * below), trust)))
        if (p[:, 1] < s.ends.min() - 0.07).all():
            break
    # Join what lay on the scalp to what hangs, hair by hair.
    M = path.shape[1] + len(tail)
    hung, hung_shown = np.stack([a for a, _ in tail], 1), np.stack([a for _, a in tail], 1)
    after = np.arange(M)[None] - left[:, None] - 1
    from_tail = after >= 0
    after = np.clip(after, 0, len(tail) - 1)
    before = np.minimum(np.arange(M), path.shape[1] - 1)
    pick = lambda first, then: np.where(from_tail.reshape(from_tail.shape + (1,) * (first.ndim - 2)), np.take_along_axis(then, after.reshape(after.shape + (1,) * (first.ndim - 2)), 1), first[:, before])
    still = np.repeat(rank[each, left][:, None], len(tail), 1)
    return pick(path, hung), pick(rank, still), pick(lying, 0 * still), pick(shown, hung_shown), lock


WAVE = 41  # places along a hair where its waves are kept


def smoothed(path: np.ndarray, far: float) -> np.ndarray:
    """Paths of even steps blurred over `far` metres. The root and the way it sets out stay."""
    r = int(np.ceil(3 * far / STEP))
    w = np.exp(-0.5 * (np.arange(-r, r + 1) * STEP / far) ** 2)
    long_ = np.concatenate([2 * path[:, :1] - path[:, r:0:-1], path, np.repeat(path[:, -1:], r, 1)], 1)
    return sum(wi * long_[:, i : i + path.shape[1]] for i, wi in enumerate(w / w.sum()))


def drawn(x: np.ndarray, side: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points of hairs as the page draws them, at `u` (hairs, places) from root to tip, and there the frame waves are measured in: along the first
    direction of `side`, across it, and along the hair."""
    N, P = x.shape[:2]
    # Carry the root's side vector along each hair by the smallest turn, as the solver does.
    way = unit(np.diff(x, axis=1))
    way = np.concatenate([way, way[:, -1:]], 1)
    sides = np.zeros_like(x)
    n = unit(side - way[:, 0] * (side * way[:, 0]).sum(1, keepdims=True))
    sides[:, 0] = n
    for i in range(1, P):
        a, b = way[:, i - 1], way[:, i]
        m = n - (a + b) * ((b * n).sum(1) / np.maximum(1 + (a * b).sum(1), 0.05))[:, None]
        n = unit(m - b * (m * b).sum(1, keepdims=True))
        sides[:, i] = n
    f = np.clip(u, 0, 1) * (P - 1)
    i = np.minimum(f.astype(int), P - 2)
    t = (f - i)[..., None]
    pick = lambda a, k: np.take_along_axis(a, np.clip(k, 0, P - 1)[..., None], 1)
    b, c = pick(x, i), pick(x, i + 1)
    a = np.where((i > 0)[..., None], pick(x, i - 1), 2 * b - c)
    e = np.where((i < P - 2)[..., None], pick(x, i + 2), 2 * c - b)
    q, r = 0.5 * (c - a), 0.5 * (e - b)
    v, y = 2 * (b - c) + q + r, 3 * (c - b) - 2 * q - r
    p, d = ((v * t + y) * t + q) * t + b, unit((3 * v * t + 2 * y) * t + q)
    s = pick(sides, i) * (1 - t) + pick(sides, i + 1) * t
    s = unit(s - d * (s * d).sum(2, keepdims=True))
    return p, np.stack([s, np.cross(d, s), d], 2)


def ride(wave: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Waves (hairs, WAVE, 2) at `u` (hairs, places), as a smooth curve through what is kept. The page does the same."""
    f = np.clip(u, 0, 1) * (WAVE - 1)
    i = np.minimum(f.astype(int), WAVE - 2)
    t = (f - i)[..., None]
    a, b, c, e = (np.take_along_axis(wave, np.clip(i + k, 0, WAVE - 1)[..., None], 1) for k in (-1, 0, 1, 2))
    return b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - e + t * (3 * (b - c) + e - a)))


def swing(g: "Guides", fine: np.ndarray) -> np.ndarray:
    """What the page's smooth curve through a guide's points lacks of the hair's real course: to its first side and to its second."""
    p, frame = drawn(g.rest, g.side, np.repeat(np.linspace(0, 1, fine.shape[1])[None], len(fine), 0))
    return np.einsum("nkij,nkj->nki", frame[:, :, :2], fine - p)


def beside_each(g: "Guides") -> tuple[np.ndarray, np.ndarray]:
    """Metres along each guide where its waves are kept, and how far apart those places are."""
    run = g.length[:, None] * (g.rest.shape[1] - 1) * np.linspace(0, 1, WAVE)
    return run, run[:, :, None] - run[:, None]


def only_waves(g: "Guides", far: float = 0.045) -> np.ndarray:
    """The waves without what is slower than they are: that is where a guide lies, and the guide itself knows it better."""
    run, apart = beside_each(g)
    w = np.exp(-0.5 * (apart / far) ** 2)
    out = g.wave - (w / w.sum(2, keepdims=True)) @ g.wave
    return out - out[:, :1] * np.exp(-run / 0.02)[..., None]


def capped(g: "Guides", most: float, far: float = 0.05) -> np.ndarray:
    """No wave higher than `most` metres; where one is, the hair around it calms down with it."""
    _, apart = beside_each(g)
    high = (np.linalg.norm(g.wave, axis=2)[:, None] * np.exp(-((apart / far) ** 2))).max(2)
    return g.wave / np.maximum(1, high / most)[..., None]


def waved(g: "Guides", u: np.ndarray, k: np.ndarray = slice(None)) -> np.ndarray:
    """Points of guides `k` at `u` (guides, places) as they hang, waves and all."""
    p, frame = drawn(g.start[k], g.side[k], u)
    return p + np.einsum("nkij,nki->nkj", frame[:, :, :2], ride(g.wave[k], u))


def beside_parting(s: Scalp, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distance from the parting's plane, metres, positive on one side; whether the parting runs as far back as that; the plane's normal."""
    if len(s.part) < 2:
        return np.ones(len(p)), np.zeros(len(p), bool), np.array([1.0, 0, 0])
    first = unit(s.part[0] - s.middle)
    normal = unit(np.cross(first, unit(s.part[-1] - s.middle)))
    ahead, r = np.cross(normal, first), p - s.middle
    # Round the skull from the front. The same plane cuts through the nape, half a turn on or more, and there is no parting there.
    turn = np.arctan2(r @ ahead, r @ first)
    last = s.part[-1] - s.middle
    return r @ normal, (turn > -0.8) & (turn < np.arctan2(last @ ahead, last @ first) + 0.05), normal


def flank_of(s: Scalp, p: np.ndarray) -> np.ndarray:
    """Which side of the parting a root is on. Behind the crown there are no sides."""
    d, runs, _ = beside_parting(s, p)
    return np.where(runs, np.sign(d), 0)


def distance_field(head: Head, cell: float = 0.005) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Signed distance to the head and ears on a grid in the resting pose. The neck fades out of it, because the neck bends."""
    x = head.x
    skin = (head.groups["skin_exterior"] > 0.5) | (head.groups["ears"] > 0.5)
    stiff = head.bone_weight("Head") + head.bone_weight("Jaw")
    for name in head.bones:
        if name.startswith(("Eye", "Lid", "Brow", "Cheek", "Lip", "Tongue")):
            stiff = stiff + head.bone_weight(name)
    near = skin & (x[:, 1] > head.pivot("Neck")[1] - 0.02) & (np.abs(x[:, 0]) < 0.12)
    p = x[near & (stiff > 0.5)]
    lo, hi = p.min(0) - 0.035, p.max(0) + 0.035
    count = np.ceil((hi - lo) / cell).astype(int) + 1
    g = np.stack(np.meshgrid(*[lo[c] + cell * np.arange(count[c]) for c in range(3)], indexing="ij"), -1).reshape(-1, 3)
    patch = head.patch(near)
    d = np.zeros(len(g))
    for i in range(0, len(g), 40000):
        t, b, dist = patch.nearest(g[i : i + 40000], 8)
        firm = (b * stiff[patch.tris[t]]).sum(1)
        d[i : i + 40000] = dist + 0.05 * (1 - ramp(0.25, 0.75, firm))
    return d.reshape(count).transpose(2, 1, 0).astype(np.float32), lo, tuple(int(c) for c in count)


def stout(head: Head) -> list:
    """Neck and shoulders as three round bars between two bones each, with their thickness in metres: enough to know what they shade."""
    skin = head.x[head.groups["skin_exterior"] > 0.5]
    out = []
    for a, b in (("Neck", "Head"), ("Neck", "LeftArm"), ("Neck", "RightArm")):
        p, d = head.pivot(a), head.pivot(b) - head.pivot(a)
        t = (skin - p) @ d / (d @ d)
        near = np.linalg.norm(skin - p - np.clip(t, 0, 1)[:, None] * d, axis=1)[(t > 0.1) & (t < 0.8)]
        out.append([a, b, round(float(np.percentile(near[near < 0.12], 35)), 4)])
    return out


def shell(head: Head, reach: float, space: float = 0.011) -> tuple[np.ndarray, np.ndarray]:
    """Points of the body model that hair may land on below the head, evenly spaced, with the eight around each to walk between."""
    x = head.x
    arms = sum(head.bone_weight(b) for b in head.bones if any(k in b for k in ("ForeArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Pinky", "Leg", "Foot", "Toe")))
    keep = (head.groups["skin_exterior"] > 0.5) & (head.groups["ears"] < 0.5) & (arms < 0.5) & (x[:, 1] < head.pivot("Head")[1] + 0.005) & (x[:, 1] > reach) & (head.glb_of >= 0)
    keep &= ~((head.bone_weight("Head") + head.bone_weight("Jaw") > 0.6) & (x[:, 2] > head.pivot("Head")[2] + 0.03))
    k = np.flatnonzero(keep[: len(head.skin.index)])
    rng = np.random.default_rng(3)
    k = k[rng.permutation(len(k))]
    tree = cKDTree(x[k])
    gone = np.zeros(len(k), bool)
    chosen = []
    for i in range(len(k)):
        if not gone[i]:
            chosen.append(k[i])
            gone[tree.query_ball_point(x[k[i]], space)] = True
    chosen = np.array(chosen)
    ring = cKDTree(x[chosen]).query(x[chosen], k=9)[1][:, 1:]
    return chosen, ring


# ------------------------------------------------------------------ settling, with the solver the page runs


class Solver:
    """hair.rs as a native library. Same code, same numbers as in the browser."""

    ROOM = {n: i for i, n in enumerate("knobs rest start trait guide side bones field skin skin_up skin_ring air out out_side near wall lead hand".split())}

    def __init__(self) -> None:
        lib, src = CACHE / "libhair.dylib", SOURCE / "hair.rs"
        CACHE.mkdir(parents=True, exist_ok=True)
        if sys.platform == "linux":  # a rented machine has no Rust: `build.sh linux libhair.a` was run before the files were sent
            lib = CACHE / "libhair.so"
            subprocess.run(["gcc", "-shared", "-o", str(lib), "-Wl,--whole-archive", str(CACHE / "libhair.a"), "-Wl,--no-whole-archive", "-lpthread", "-ldl", "-lm"], check=True, capture_output=True)
        elif not lib.is_file() or lib.stat().st_mtime < src.stat().st_mtime:
            subprocess.run([str(SOURCE / "build.sh"), str(lib)], check=True, capture_output=True)
        c = self.lib = ctypes.CDLL(str(lib))
        c.room.restype = ctypes.c_void_p
        c.room.argtypes = [ctypes.c_size_t, ctypes.c_size_t]
        c.ready.argtypes = [ctypes.c_size_t] * 3
        c.frame.argtypes = [ctypes.c_float]
        self.view = {}

    def put(self, name: str, a: np.ndarray) -> np.ndarray:
        a = np.ascontiguousarray(a)
        kind = np.uint32 if a.dtype.kind in "iu" else np.float32
        at = self.lib.room(self.ROOM[name], a.size)
        v = np.ctypeslib.as_array(ctypes.cast(at, ctypes.POINTER(ctypes.c_uint32 if kind is np.uint32 else ctypes.c_float)), (a.size,)).reshape(a.shape)
        v[...] = a.astype(kind)
        self.view[name] = v
        return v


KNOBS = dict(gravity=9.81, drag=4.0, pace=180, rub=0.35, top=6.0, together=0.12, stiff=1.0, hold=1.0, calm=0.3, least=0.002, cushion=900.0, volume=1.0, angles=1.0, grip=5.0)


def knobs(grid_lo, cell, grid_n, **change) -> np.ndarray:
    k = np.zeros(32, np.float32)
    k[: len(KNOBS)] = list({**KNOBS, **change}.values())
    k[16:19], k[19], k[20:23] = grid_lo, cell, grid_n
    return k


BODY = 260.0  # how firmly hanging hair keeps its shape where it leaves the head, 1/s2: a sway of two and a half a second, clear of anybody's step
ENDS = 110.0  # the same at its ends


def traits(s: Scalp, g: Guides, body: Patch) -> np.ndarray:
    """What the solver needs to know of each point: how firmly it is held in place and in shape, the gap it keeps, how much air reaches it."""
    N, P = g.rest.shape[:2]
    left = g.length[:, None] * np.arange(P - 1, -1, -1)
    # A single hair springs back at 12.4 EI / (mass x length^4); what keeps combed hair in place on the scalp is the hair it lies in.
    bend = np.clip(0.0113 / np.maximum(left, 1e-3) ** 4, 40 if s.long else 260, 3200)
    if s.long:
        # Hanging hair stands out by itself a little: its waves push against each other. Weak enough that it still swings.
        hold = 4000 * g.lying * (1 - 0.5 * g.rank) + (BODY + (ENDS - BODY) * ramp(0.25, 1.0, np.linspace(0, 1, P))[None]) * (1 - g.lying)
    else:
        u = np.linspace(0, 1, P)[None]
        hold = 700 * (1 - 0.6 * u) * np.ones((N, 1))
    flat = g.rest.reshape(-1, 3)
    gap = np.concatenate([body.nearest(flat[i : i + 40000], 10)[2] for i in range(0, len(flat), 40000)]).reshape(N, P)
    gap = np.clip(gap * np.where(g.lying > 0.5, 0.55, 0.85), 0.0016, 0.07)
    air = (0.25 + 0.75 * g.rank) * (1 - 0.6 * g.lying)
    return np.stack([hold, bend, gap, air], 2)


def kin(g: Guides) -> np.ndarray:
    """Four neighbours of each guide on its own side of the parting, nearest at root and tip together."""
    f = np.concatenate([g.root, 0.5 * g.rest[:, g.rest.shape[1] // 2], 0.5 * g.rest[:, -1], 0.05 * g.flank[:, None]], 1)
    return cKDTree(f).query(f, k=5)[1][:, 1:]


def leaders(g: Guides, some: int) -> tuple[np.ndarray, np.ndarray]:
    """An order that puts an even sample of `some` guides first, and for every guide the nearest of those. A phone works out only the sample and
    lets the rest follow."""
    f = np.concatenate([g.root, 0.35 * g.rest[:, g.rest.shape[1] // 2], 0.35 * g.rest[:, -1], 0.05 * g.flank[:, None]], 1)
    first, d = [int(np.argmax(g.length))], np.full(len(f), np.inf)
    while len(first) < some:
        d = np.minimum(d, np.linalg.norm(f - f[first[-1]], axis=1))
        first.append(int(d.argmax()))
    order = np.r_[first, np.setdiff1d(np.arange(len(f)), first)]
    return order, cKDTree(f[order[:some]]).query(f[order])[1]


def outline_gap(seen: Seen, x: np.ndarray, around: float = 0.005) -> tuple[callable, float]:
    """How much wider the portrait's hair is than these hairs, metres, by height and side, seen from the portrait's camera; and the typical
    (root mean square) distance between the two outlines, millimetres. `around` is what the drawn hair adds to a guide."""
    s = seen.shot.scale * seen.f
    uv, y = seen.to(x.reshape(-1, 3)), x.reshape(-1, 3)[:, 1]
    mid = seen.to(seen.head.x[seen.head.groups["ears"] > 0.5]).mean(0)[0]
    heights = np.arange(y.min(), y.max() - 0.012, 0.006)
    out, off = [], []
    for side in (1, -1):
        away, gap = (uv[:, 0] - mid) * side, np.full(len(heights), np.nan)
        for i, h in enumerate(heights):
            k = np.flatnonzero((np.abs(y - h) < 0.012) & (away > 0))
            if len(k) < 20:
                continue
            # The edge of the bulk: a few strays always stand further out.
            k = k[np.argsort(away[k])[-max(3, len(k) // 30) :]]
            row = int(np.median(uv[k, 1]))
            c = (np.flatnonzero(seen.hair[max(0, row - 2) : row + 3].any(0)) - mid) * side if 0 <= row < len(seen.hair) else []
            if len(c) and c.max() > 0:
                gap[i] = 1e-3 * (c.max() - away[k[0]]) / s - around
        ok = np.flatnonzero(~np.isnan(gap))
        gap = np.interp(np.arange(len(gap)), ok, gap[ok]) if len(ok) else np.zeros(len(gap))
        off.extend(np.abs(gap[ok]))
        out.append(np.convolve(np.pad(gap, 2, mode="edge"), np.ones(5) / 5, "valid"))
    left, right = out
    return (lambda h, side: np.where(side > 0, np.interp(h, heights, left), np.interp(h, heights, right))), 1e3 * float(np.sqrt(np.mean(np.square(off)))) if off else 0.0


def settle(s: Scalp, g: Guides, field, skin: np.ndarray, ring: np.ndarray, body: Patch, seconds: float = 0.7, rounds: int = 26) -> tuple[Guides, np.ndarray, dict]:
    """Let the hair hang on the resting body, then bend its resting shape until it stands under gravity where it was laid."""
    d, lo, n = field
    z = Solver()
    pad = lambda a: np.concatenate([a, np.zeros(a.shape[:-1] + (4 - a.shape[-1],))], -1)
    trait = traits(s, g, body)
    z.put("knobs", knobs(lo, 0.005, n))
    rest = z.put("rest", pad(g.rest))
    start = z.put("start", pad(g.rest))
    z.put("trait", trait)
    z.put("guide", np.stack([g.length, g.neck, 0 * g.neck, 0 * g.neck], 1))
    z.put("side", pad(g.side))
    z.put("bones", np.tile(np.eye(4).ravel(), 2))
    z.put("field", d)
    z.put("skin", pad(s.head.x[skin]))
    z.put("skin_up", pad(s.head.n[skin]))
    z.put("skin_ring", ring)
    z.put("near", kin(g))
    out = z.put("out", np.zeros(g.rest.shape[:2] + (4,)))
    z.put("out_side", np.zeros(g.rest.shape[:2] + (4,)))
    z.lib.ready(len(g.rest), g.rest.shape[1], len(skin))
    z.lib.reset()
    frames = int(seconds * 60)
    moved = []
    combed = g.rest.copy()
    run_ = unit(np.gradient(combed, axis=1))
    # How far a held point sags under its own weight and the pull of the hair hanging from it. A point that ends up further off than that was
    # pushed, by skin or by other hair, and aiming ever higher would only fold the hair up.
    sag = np.minimum(1.5 * 9.81 * (1 + 0.16 * np.arange(g.rest.shape[1] - 1, -1, -1)) / np.maximum(trait[..., 0], 40), 0.18)
    for r in range(rounds):
        for _ in range(frames):
            z.lib.frame(1 / 60)
        gone = out[..., :3] - combed
        moved.append([round(1e3 * float(np.sqrt((gone[k] ** 2).sum(-1).mean())), 1) for k in (g.lying > 0.5, g.lying <= 0.5) if k.any()])
        if r < rounds - 1:
            # Aim higher by as much as it sank. Only what is new is smoothed: blurring all of it every time would undo as much as is won.
            # And only square to the hair: a hair has its length, and no pull on it brings its end higher.
            more = 0.7 * (gone - run_ * (gone * run_).sum(-1, keepdims=True)) * (1 if s.long else g.lying[..., None])
            more[:, 1:-1] = 0.5 * more[:, 1:-1] + 0.25 * (more[:, :-2] + more[:, 2:])
            aim = rest[..., :3] - combed - more
            aim[:, 1:-1] += 0.02 * (aim[:, :-2] + aim[:, 2:] - 2 * aim[:, 1:-1])
            size = np.linalg.norm(aim, axis=2)
            aim *= (np.minimum(size, sag) / np.maximum(size, 1e-9))[..., None]
            aim[:, :2] = 0
            rest[..., :3] = combed + aim
            z.lib.reshape()
    g.start, g.laid = out[..., :3].astype(np.float64).copy(), combed
    g.rest = rest[..., :3].astype(np.float64).copy()
    return g, trait, {"lying_and_hanging_off_mm": moved[:: max(1, len(moved) // 8)] + moved[-1:]}


TURNS = {"left": (0, 50, 0), "right": (0, -50, 0), "down": (32, 0, 0), "up": (-25, 0, 0), "to the left": (0, 0, -25), "to the right": (0, 0, 25)}  # degrees about x, y and z


def tried(s: Scalp, g: Guides, trait: np.ndarray, field, skin: np.ndarray, ring: np.ndarray) -> tuple[np.ndarray, dict]:
    """Turns the head every way it goes and lets the hair follow. Which guides stand that: none that ends up in the skin, folds, or loses those it hangs with."""
    d, lo, n = field
    h, z = s.head, Solver()
    pad = lambda a, last=0.0: np.concatenate([a, np.full(a.shape[:-1] + (4 - a.shape[-1],), last)], -1)
    N, P = g.rest.shape[:2]
    z.put("knobs", knobs(lo, 0.005, n))
    z.put("rest", pad(g.rest)), z.put("start", pad(g.laid if g.laid is not None else g.start)), z.put("trait", trait)
    z.put("guide", np.stack([g.length, g.neck, 0 * g.neck, 0 * g.neck], 1)), z.put("side", pad(g.side)), z.put("field", d)
    bones, own, up = z.put("bones", np.tile(np.eye(4).ravel(), 2)), z.put("skin", pad(h.x[skin])), z.put("skin_up", pad(h.n[skin]))
    z.put("skin_ring", ring), z.put("near", kin(g))
    out = z.put("out", np.zeros((N, P, 4)))
    z.put("out_side", np.zeros((N, P, 4)))
    z.lib.ready(N, P, len(skin))
    lower, upper = h.pivot("Neck"), h.pivot("Head")
    much, some = h.bone_weight("Head")[:, None], h.bone_weight("Neck")[:, None]
    near = (h.groups["skin_exterior"] > 0.5) & (h.x[:, 1] > g.start[..., 1].min() - 0.05)

    def about(pivot: np.ndarray, turn: np.ndarray) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = cv2.Rodrigues(turn)[0]
        m[:3, 3] = pivot - m[:3, :3] @ pivot
        return m

    def pose(turn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        first = about(lower, 0.4 * turn)
        second = first @ about(upper, 0.6 * turn)
        place = lambda a, w: much * (a @ second[:3, :3].T + w * second[:3, 3]) + some * (a @ first[:3, :3].T + w * first[:3, 3]) + (1 - much - some) * a
        return second, first, place(h.x, 1), unit(place(h.n, 0))

    fine, said, kin_ = np.ones(N, bool), {}, cKDTree(g.start[:, P // 2]).query(g.start[:, P // 2], k=7)[1][:, 1:]
    for name, turn in TURNS.items():
        turn = np.radians(np.array(turn, float))
        bones[...] = np.tile(np.eye(4).ravel(), 2).reshape(bones.shape)
        own[..., :3], up[..., :3] = h.x[skin], h.n[skin]
        z.lib.reset()
        for f in range(84):
            second, first, x, nn = pose(turn * float(ramp(0, 24, np.float64(f + 1))))
            bones[...] = np.concatenate([second.T.ravel(), first.T.ravel()]).reshape(bones.shape)
            own[..., :3], up[..., :3] = x[skin], nn[skin]
            z.lib.frame(1 / 60)
        p = out[..., :3].astype(np.float64)
        w = cKDTree(x[near]).query(p.reshape(-1, 3))
        over = ((p.reshape(-1, 3) - x[near][w[1]]) * nn[near][w[1]]).sum(1)
        within = np.where(w[0] < 0.03, over, 1.0).reshape(N, P)[:, 3:].min(1) < -0.003
        way = unit(np.diff(p, axis=1))
        # Between ear and shoulder hair may well fold.
        folds = (way[:, 1:] * way[:, :-1]).sum(2)[:, 1:].min(1) < np.cos(np.radians(110 if turn[2] else 60))
        aside = np.linalg.norm(p[:, -1] - np.median(p[kin_, -1], axis=1), axis=1) > 0.09
        said[name] = [int(within.sum()), int(folds.sum()), int(aside.sum())]
        fine &= ~(within | folds | aside)
    return fine, said


def hang(s: Scalp, comb: Comb, t: np.ndarray, b: np.ndarray, points: int, seed: int, body: Patch, field, skin: np.ndarray, ring: np.ndarray, tries: int = 3) -> tuple[Guides, np.ndarray, dict]:
    """Lay the guides and let them settle. How far out hanging hair must be laid to come to rest where the picture shows it is found by trying:
    whatever the settled outline lacks is added, and they settle again."""
    best, tried = None, []
    for _ in range(tries if s.long and not s.room else 1):
        g = lay_guides(s, comb, t, b, points, np.random.default_rng(seed), body)
        g, trait, how = settle(s, g, field, skin, ring, body)
        laid_off = outline_gap(s.seen, g.laid)[1]
        gap, off = outline_gap(s.seen, g.start)
        tried.append(round(off, 1))
        if best is None or off < best[0]:
            best = off, g, trait, how
        s.wider = (lambda was, more: lambda h, side: np.clip(was(h, side) + 0.8 * more(h, side), -0.01, 0.05))(s.wider, gap)
    _, g, trait, how = best
    return g, trait, {**how, "outline_off_mm": tried, "outline_off_as_laid_mm": round(laid_off, 1)}


# ------------------------------------------------------------------ what is drawn


def borrow(g: Guides, tall: list[float], rng: np.random.Generator) -> int:
    """Hair no picture shows waves like the hair that is shown: each lock of a few guides takes over the waves of one that was seen. Without any,
    waves of the measured height are made up. Returns how many could be asked."""
    N, K = g.wave.shape[:2]
    u = np.linspace(0, 1, K)
    lent = np.flatnonzero(g.shown[:, K // 3 :].mean(1) > 0.6)
    lock = g.lock
    if len(lent) >= 12:
        pick = rng.choice(lent, lock.max() + 1)[lock]
        other = g.wave[pick].copy()
        other[..., 0] *= rng.choice([-1, 1], lock.max() + 1)[lock][:, None]
    else:
        far = u[None] * g.length[:, None] * (g.rest.shape[1] - 1)
        other = np.zeros_like(g.wave)
        for size, wide in zip(tall[:2], (0.056, 0.028)):
            turn = 6.2832 * far / (wide * (1 + 0.3 * (rng.random(lock.max() + 1)[lock] - 0.5)))[:, None] + (6.2832 * rng.random(lock.max() + 1))[lock][:, None]
            other[..., 0] += 1e-3 * size * np.sin(turn)
            other[..., 1] += 0.7e-3 * size * np.cos(1.04 * turn)
    hidden = 1 - np.apply_along_axis(lambda v: np.convolve(np.pad(v, 3, mode="edge"), np.ones(7) / 7, "valid"), 1, g.shown)
    g.wave = g.wave + other * (hidden * ramp(0.08, 0.35, u))[..., None]
    return len(lent)


def hung(g: Guides) -> np.ndarray:
    """How far down from where it leaves the head each place along a guide lies, metres; negative on the head."""
    K, P, u = g.wave.shape[1], g.rest.shape[1], np.linspace(0, 1, g.wave.shape[1])
    free = np.stack([np.interp(u, np.linspace(0, 1, P), a) for a in g.lying]) < 0.5
    first = np.where(free.any(1), free.argmax(1), K - 1)
    run = g.length[:, None] * (P - 1) * u
    return run - run[np.arange(len(run)), first][:, None]


def restless(s: Scalp, g: Guides, tall: list[float], low: float, rng: np.random.Generator, reached: float = 1.0) -> None:
    """Waves for all long hair that no picture shows, as high at each length as those that were measured. Locks that hang side by side wave almost
    together, and the less so the further apart they are; no two keep in step for long. Each turns in a flat spiral: as it swings to one side it is a
    quarter of a wave behind in coming out and going in. `reached`: how far, of what was measured, the waves that were followed in pictures swing; the rest
    is made up by these."""
    N, K, P = len(g.wave), g.wave.shape[1], g.rest.shape[1]
    each, u = np.arange(N), np.linspace(0, 1, K)
    p, frame = drawn(g.start, g.side, np.repeat(u[None], N, 0))
    run = g.length[:, None] * (P - 1) * u
    first = lambda k: np.where(k.any(1), k.argmax(1), K - 1)
    beside = first(p[..., 1] < low - 0.03)
    along, q = run - run[each, beside][:, None], p[each, beside]
    out = (p - s.middle) * (1, 0, 1)
    out = unit(out)
    side = np.stack([out[..., 2], 0 * out[..., 0], -out[..., 0]], 2)
    apart = np.linalg.norm(q[:, None] - q[None], axis=2)
    waves_ = np.zeros((N, K), complex)
    # Whole locks share the long waves. The measured octave is taken at its long end, where the eye reads the wave, and as steep as it was measured.
    for size, c in zip((1.25 * tall[0], tall[1]), (0.070, 0.028)):
        near = np.exp(-0.5 * (apart / (0.28 * c)) ** 2)
        near /= np.sqrt((near**2).sum(1, keepdims=True))
        for f in np.exp(rng.uniform(np.log(1 / (1.3 * c)), np.log(1 / (0.78 * c)), 12)):
            z = near @ (rng.normal(size=N) + 1j * rng.normal(size=N))
            waves_ += 1e-3 * size / np.sqrt(24) * z[:, None] * np.exp(6.2832j * f * along)
    # Some locks swing far and others hardly at all, as far on the whole as was measured.
    own = np.exp(0.45 * rng.normal(size=g.lock.max() + 1))[g.lock]
    waves_ *= (own / np.sqrt((own**2).mean()))[:, None]
    # They begin where hair leaves the head and grow toward the ends.
    waves_ *= (0.7 + 0.3 * ramp(0.0, 0.06, hung(g))) * (0.75 + 0.5 * u)
    hidden = np.sqrt(1 - min(1.0, reached) ** 2 * np.clip(np.apply_along_axis(lambda v: np.convolve(np.pad(v, 3, mode="edge"), np.ones(7) / 7, "valid"), 1, g.shown), 0, 1))
    way = waves_.real[..., None] * side + 0.6 * waves_.imag[..., None] * out
    w = np.einsum("nkij,nkj->nki", frame[:, :, :2], way) * hidden[..., None]
    g.wave = g.wave + w - w[:, :1]


def turned_out(g: Guides, much: float, rng: np.random.Generator) -> None:
    """A picture shows only how waves swing across it. Hair waves in a flat spiral, so as it swings one way it is a quarter of a wave behind in coming
    toward the eye or going from it; each lock turns left or right as a whole."""
    N, K = g.wave.shape[:2]
    # The quarter of a wave: every frequency shifted by ninety degrees. Mirrored at the ends, so that nothing jumps there.
    a = np.concatenate([g.wave, g.wave[:, ::-1]], 1)
    f = np.fft.fft(a, axis=1)
    turn = -1j * np.sign(np.fft.fftfreq(2 * K))
    late = np.real(np.fft.ifft(f * turn[None, :, None], axis=1))[:, :K]
    hand = rng.choice([-1, 1], g.lock.max() + 1)[g.lock][:, None]
    out = np.stack([-late[..., 1] * hand, late[..., 0] * hand], 2)
    g.wave = g.wave + much * (out - out[:, :1]) * ramp(0.0, 0.06, hung(g))[..., None]


def waves(seen: Seen, long: bool, below: float, rng: np.random.Generator) -> dict:
    """Height of the waves at three lengths, millimetres, from how strokes swing to and fro as they are followed.

    Hair has no single wavelength: it swings at every scale. So follow many strokes and split their swing into octaves.
    """
    mm = seen.shot.scale * seen.f
    where = seen.hair & (seen.sure > 0.35)
    if long:
        where &= np.arange(where.shape[0])[:, None] > below
    ys, xs = np.nonzero(cv2.erode(where.astype(np.uint8), np.ones((5, 5), np.uint8)))
    n = 56 if long else 28  # millimetres followed each way
    if len(ys) < 200:
        return {"length_mm": [56, 28, 14], "height_mm": [0.0, 0.0, 0.0], "lines": 0}
    k = rng.choice(len(ys), min(2500, len(ys)), replace=False)
    c, s_ = np.cos(2 * seen.turn), np.sin(2 * seen.turn)
    lines = []
    for sign in (1, -1):  # both ways from where it starts
        p = np.stack([xs[k], ys[k]], 1).astype(float)
        a = seen.turn[ys[k], xs[k]]
        d = sign * np.stack([np.cos(a), np.sin(a)], 1)
        track = []
        for _ in range(n):
            t = seen.read(np.dstack([c, s_]), p)
            a = 0.5 * np.arctan2(t[:, 1], t[:, 0])
            e = np.stack([np.cos(a), np.sin(a)], 1)
            e *= np.sign((e * d).sum(1, keepdims=True) + 1e-9)
            inside = seen.read(seen.hair.astype(np.float32), p)[:, 0] > 0.6
            track.append(np.where(inside, np.arctan2(e[:, 1], e[:, 0]), np.nan))
            d, p = e, p + e * mm
        lines.append(np.array(track).T)
    ahead, behind = lines
    a = np.concatenate([behind[:, ::-1] + np.pi, ahead[:, 1:]], 1)
    a = np.unwrap(a[~np.isnan(a).any(1)], axis=1)
    if len(a) < 20:
        return {"length_mm": [56, 28, 14], "height_mm": [0.0, 0.0, 0.0], "lines": len(a)}
    swing_ = swings(a)
    height = [round(float(np.sqrt(2) * np.tan(min(v, 0.6)) * c / 6.2832), 2) for v, c in zip(swing_, (56, 28, 14))]
    return {"length_mm": [56, 28, 14], "height_mm": height, "swing_deg": [round(float(np.degrees(v)), 1) for v in swing_], "lines": len(a)}


def swings(a: np.ndarray) -> list[float]:
    """How far lines swing to and fro in three octaves (56, 28 and 14 mm), radians, root mean square. `a` is their direction, one number a millimetre."""
    m = a.shape[1]
    u = np.linspace(-1, 1, m)
    V = np.stack([np.ones_like(u), u], 1)
    a = a - (V @ (np.linalg.pinv(V) @ a.T)).T
    win = np.hanning(m)
    power = (np.abs(np.fft.rfft(a * win, axis=1)) ** 2).mean(0) * 2 / (m * (win**2).sum())
    long_ = m / np.maximum(np.arange(len(power)), 1e-9)
    return [float(np.sqrt(power[(long_ > c / 1.42) & (long_ <= c * 1.42)].sum())) for c in (56, 28, 14)]


def least_turn(g: "Guides") -> np.ndarray:
    """The narrowest circle a lock turns on, metres, by guide and place: wide waves above, curls only toward the ends."""
    left = g.length[:, None] * (g.rest.shape[1] - 1) * (1 - np.linspace(0, 1, WAVE)[:-1])
    return 0.010 + 0.009 * ramp(0.05, 0.16, left)


def eased(g: "Guides", far: float, tight: float | np.ndarray, ease: float = 0.0, rounds: int = 4) -> None:
    """Blur the waves over `far` metres of hair, and more so wherever a guide would turn on less than `tight` metres: no lock does."""
    run = g.length[:, None] * (g.rest.shape[1] - 1) * np.linspace(0, 1, WAVE)
    apart = run[:, :, None] - run[:, None]
    soft = lambda size: (lambda w: (w / w.sum(2, keepdims=True)) @ g.wave)(np.exp(-0.5 * (apart / size) ** 2))
    g.wave = soft(far)
    u = np.repeat(np.linspace(0, 1, 4 * WAVE - 3)[None], len(g.wave), 0)
    for _ in range(rounds):
        e = np.diff(waved(g, u), axis=1)
        l = np.maximum(np.linalg.norm(e, axis=2), 1e-9)
        d = e / l[..., None]
        bend = np.zeros(u.shape)
        bend[:, 1:-1] = np.arccos(np.clip((d[:, 1:] * d[:, :-1]).sum(2), -1, 1)) / (0.5 * (l[:, 1:] + l[:, :-1]))
        much = np.clip(tight * bend[:, :-1].reshape(len(u), WAVE - 1, 4).max(2) - 1, 0, 1)
        much = np.concatenate([much, much[:, -1:]], 1)
        much = np.maximum(much, 0.8 * np.maximum(np.roll(much, 1, 1), np.roll(much, -1, 1)))
        if much.max() < 0.05:
            break
        g.wave = g.wave * (1 - much[..., None]) + soft(ease or 1.6 * far) * much[..., None]


def swing_seen(seen: Seen, x: np.ndarray, below: float) -> float:
    """How far lines (lines, places, 3) swing in the picture's own view below a row of it, radians, at the longest of the three wavelengths; nan if too few reach down there."""
    mm, lines = 1 / (seen.shot.scale * seen.f), []
    for line in seen.to(x.reshape(-1, 3)).reshape(len(x), -1, 2) * mm:
        step = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        y = np.interp(np.arange(0, step[-1], 1.0), step, line[:, 1])
        first = int(np.argmax(y > below * mm)) if (y > below * mm).any() else len(y)
        if len(y) - first >= 114:
            even = np.stack([np.interp(np.arange(first, first + 114), step, line[:, c]) for c in range(2)], 1)
            d = np.diff(even, axis=0)
            lines.append(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))
    return swings(np.array(lines))[0] if len(lines) >= 20 else np.nan


def liven(g: "Guides", seen: Seen, below: float, asked: list[float], as_drawn: callable = None, most_: float = 0.012) -> list:
    """Raise the waves of the guides until they swing in the picture as far as its strokes do. Laying, smoothing and mixing each took a little off.
    `as_drawn` gives the hair as it is drawn between the guides, once there is any: where neighbours wave out of step, half of it is lost there."""
    want, done, u = np.radians(asked[0]), [], np.repeat(np.linspace(0, 1, 241)[None], len(g.start), 0)
    more, most = 1.0, 2.2 if as_drawn else 3.0
    shown = g.shown[:, WAVE // 2 :].mean(1) > 0.6
    for _ in range(4 if want > 0.02 else 0):
        have = swing_seen(seen, as_drawn() if as_drawn else waved(g, u)[shown], below)
        if not np.isfinite(have):
            return done
        done.append(round(float(np.degrees(have)), 1))
        # Nothing at the root, all of it from where the hair hangs; and never so much that it would be raising noise.
        by = np.clip(want / max(have, 1e-3), 0.7, most / more)
        more *= by
        g.wave = g.wave * (1 + (by - 1) * ramp(-0.035, 0.03, hung(g)))[..., None]
        g.wave = capped(g, most_)
        eased(g, 0.001 if as_drawn else 0.003, least_turn(g) if as_drawn else 0.009, 0.006 if as_drawn else 0.0)
    return done


@dataclass
class Clumps:
    guides: np.ndarray
    share: np.ndarray
    offset: np.ndarray  # from the blended guide to the clump's own root, in the guide's frame at the root
    look: np.ndarray  # cut length, how close to the hairline 0..1, how far it swings out of the mass (millimetres), tone
    uv: np.ndarray
    root: np.ndarray
    frame: np.ndarray
    way: np.ndarray
    length: np.ndarray
    wrong: np.ndarray = None  # starts across the hair around it
    past_ear: np.ndarray = None  # by how much it passes the part of an ear that is in plain sight, metres; negative if it hangs over it
    rise: np.ndarray = None  # how much higher it stands `RISE` from its root than its guides have it there, metres
    out: np.ndarray = None  # away from the middle of the skull at the root
    arch: np.ndarray = None  # how far it stands aside of its guides near its root, metres: into the scalp where they run along the hairline, up beside a parting
    reach: np.ndarray = None  # how far from the root that is most
    lock: np.ndarray = None  # of combed hair on the head: which, how far across it (-1 to 1), half its width in millimetres


def frames_at_root(g: Guides) -> tuple[np.ndarray, np.ndarray]:
    x = g.start
    t = unit(x[:, 1] - x[:, 0])
    return t, unit(g.side - t * (g.side * t).sum(1, keepdims=True))


def bind(s: Scalp, comb: Comb, g: Guides, p: np.ndarray, way: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Three guides for each root, near it, on its side of the parting and combed the same way; their shares; and the offset that puts it
    back on its root."""
    flank = flank_of(s, p)
    d, k = cKDTree(g.root).query(p, k=24)
    same = (way[:, None] * g.side[k]).sum(2)
    apart = (flank[:, None] * g.flank[k] < 0) * 0.03 + 0.014 * np.clip(0.8 - same, 0, None)
    size = np.abs(np.log(np.maximum(g.length[k] * (g.rest.shape[1] - 1), 1e-3) / np.maximum(own[:, None], 1e-3))) * (0.0 if s.long else 0.008)
    order = np.argsort(d + apart + size, axis=1)[:, :3]
    k, d, apart = (np.take_along_axis(a, order, 1) for a in (k, d, apart))
    w = 1 / ((d + 2 * apart) ** 2 + 0.005**2)
    w = np.where(d + apart > 0.022, 1e-3 * w, w)
    w *= np.where(g.lock[k] == g.lock[k[:, :1]], 1, 0.35)
    # Points of a short hair and a long one do not match; between the two a clump would crumple.
    w *= 1 - 0.999 * ramp(0.35, 0.8, np.abs(np.log(g.length[k] / g.length[k[:, :1]])))
    w /= w.sum(1, keepdims=True)
    t, side = frames_at_root(g)
    T = unit((w[..., None] * t[k]).sum(1))
    S = (w[..., None] * side[k]).sum(1)
    S = unit(S - T * (S * T).sum(1, keepdims=True))
    F = np.stack([T, S, np.cross(T, S)], 1)
    off = np.einsum("nij,nj->ni", F, p - (w[..., None] * g.start[k, 0]).sum(1))
    return k, w, off, F


def clumps(s: Scalp, comb: Comb, g: Guides, count: int, rng: np.random.Generator) -> Clumps:
    t, b = grown(s, comb, count, rng)
    p = np.einsum("nk,nkc->nc", b, s.head.x[comb.patch.tris[t]])
    own = lengths(s, comb, t, b, p, rng)
    way = comb.along(t, b)
    k, w, off, F = bind(s, comb, g, p, way, own)
    full = (w * g.length[k]).sum(1) * (g.rest.shape[1] - 1)
    cut = np.ones(len(p)) if s.long else np.clip(own / full, 0.12, 1.0)
    edge = comb.read(s.edge, t, b)
    # Along a parting new hairs come through as well, not as fine as those of the hairline.
    beside_, there, _ = beside_parting(s, p)
    young = 0.42 * there * (1 - ramp(0.0015, 0.006, np.abs(beside_)))
    look = np.stack([cut, np.maximum(fringe(s, p, edge), young), loners(s, g, k[:, 0], np.linalg.norm(off, axis=1), rng), rng.normal(0, 1, len(p))], 1)
    c = Clumps(k, w, off, look, comb.read(s.head.uv, t, b), p, F, way, full * cut)
    c.rise, c.out = rising(s, comb, g, c, t, b), unit(p - s.middle)
    c.arch, c.reach = arching(s, comb, p, t, b, np.random.default_rng(11)), np.full(len(p), ARCH)
    if s.long and len(s.part) > 1:
        # As in the page: beside the parting straight up first, and over the line where it runs out.
        aside, _, normal = beside_parting(s, p)
        first, r = unit(s.part[0] - s.middle), p - s.middle
        ahead, last = np.cross(normal, first), s.part[-1] - s.middle
        turn, span = np.arctan2(r @ ahead, r @ first), np.arctan2(last @ ahead, last @ first)
        lean = (0.6 + 1.1 * ramp(0.3, 0.75, turn / span)) * (1 - ramp(0.006, 0.014, np.abs(aside))) * ((turn > -0.15) & (turn < span + 0.1))
        flat = way - c.out * (way * c.out).sum(1, keepdims=True)
        c.out = c.out - lean[:, None] * unit(flat)
    return c


RISE = 0.0055
ARCH = 0.013


def arching(s: Scalp, comb: Comb, p: np.ndarray, t: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Along forehead and temples long hair rises into the scalp before it bends over and falls to its side, one small group further than the next. The
    guides are combed from the parting along the hairline; this is what they lack, seen from the root."""
    if not s.long:
        return np.zeros((len(p), 3))
    n, into, edge = unit(p - s.middle), comb.read(s.inward, t, b), comb.read(s.edge, t, b)
    much = np.linalg.norm(into, axis=1)
    into = unit(into - (into * n).sum(1, keepdims=True) * n + 1e-9)
    wave = unit(rng.normal(size=(14, 3))) * 6.2832 / rng.uniform(0.012, 0.04, (14, 1))
    group = np.cos(p @ wave.T + 6.2832 * rng.random(14)).sum(1) / np.sqrt(7)
    high = 0.007 * (1 - ramp(0.003, 0.018, edge)) * np.minimum(1, 3 * much) * np.clip(1 + 0.45 * group, 0.2, 2) * np.exp(0.2 * rng.normal(size=len(p)))
    return high[:, None] * (into + 0.25 * n)


def closed(seen: Seen, middle: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """How far from the middle of the skull the picture's hair stands as one mass, millimetres, in directions of the picture (degrees from the top, right positive):
    where it hides just more than half of the wall. Colour decides, between that of the wall and that of the hair, so single hairs count for what they cover."""
    c, up = seen.to(np.stack([middle, middle + [0, 0.1, 0]]))
    mm, a, d = 100 / np.linalg.norm(up - c), seen.colour.astype(np.float32), np.arange(70, 175, 0.25)
    out = []
    for t in dirs:
        w = np.radians(t + np.linspace(-1.4, 1.4, 9))[:, None]
        uv = np.stack([c[0] + d / mm * np.sin(w), c[1] - d / mm * np.cos(w)], 2).astype(np.float32)
        p = cv2.remap(a, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inside = cv2.remap(seen.hair.astype(np.float32), uv, None, cv2.INTER_NEAREST) > 0.5
        if inside.sum() < 50:
            out.append(np.nan)
            continue
        wall, hair = np.median(p[:, d > d.max() - 12].reshape(-1, 3), 0), np.median(p[inside], 0)
        share = ((wall - p) @ (wall - hair) / max(1e-6, ((wall - hair) ** 2).sum())).clip(0, 1).mean(0)
        k = np.flatnonzero(np.convolve(share, np.ones(5) / 5, "same") > 0.55)
        out.append(d[k[-1]] if len(k) else np.nan)
    return np.array(out)


def as_drawn(s: Scalp, g: Guides, c: Clumps, points: int = 60) -> np.ndarray:
    """Clumps with what the page adds to them near the root."""
    x = curves(g, c, points, waves=False)
    r = np.concatenate([np.zeros((len(x), 1)), np.cumsum(np.linalg.norm(np.diff(x, axis=1), axis=2), axis=1)], 1)[..., None]
    bump = lambda far: r / far * np.exp(1 - r / far)
    return x + c.out[:, None] * c.rise[:, None, None] * bump(RISE) + c.arch[:, None] * bump(c.reach[:, None, None])


def crest(s: Scalp, seen: Seen, g: Guides, c: Clumps, rng: np.random.Generator) -> dict:
    """Beside a parting hair can stand much higher than it does a few centimetres on, and each side by itself. Compares the outline over the parting with the portrait's
    and lifts the hairs that start there by what is missing, uneven along the line as hair is."""
    aside, there, normal = beside_parting(s, c.root)
    if not s.long or not there.any():
        return {}
    dirs = np.arange(-40.0, 41.0, 2)
    want = closed(seen, s.middle, dirs)
    mid, up = seen.to(np.stack([s.middle, s.middle + [0, 0.1, 0]]))
    mm = 100 / np.linalg.norm(up - mid)
    polar = lambda x: (lambda d: (np.degrees(np.arctan2(d[..., 0], -d[..., 1])), mm * np.hypot(d[..., 0], d[..., 1])))((seen.to(x.reshape(-1, 3)) - mid).reshape(*x.shape[:-1], 2))
    # How far from the parting the scalp is that makes the outline of the bald head in each direction.
    k = s.edge > 0
    th, r = polar(s.head.x[k])
    top = np.array([np.flatnonzero(np.abs(th - t) < 2)[np.argmax(r[np.abs(th - t) < 2])] for t in dirs])
    off = 1e3 * ((s.head.x[k][top] - s.middle) @ normal)
    # One of our clumps stands for some twenty hairs, so where the third highest passes, half of the wall is hidden.
    def have() -> np.ndarray:
        a, b = polar(as_drawn(s, g, c)[~c.wrong])
        return np.array([np.sort(np.where(np.abs(a - t) < 1.6, b, 0).max(1))[-3] + 0.6 for t in dirs])
    n, notes = unit(c.root - s.middle), {}
    before = have()
    for side in (1, -1):
        gap, d = want - before, side * off
        ok = np.isfinite(gap) & (d > 2) & (d < 34)
        if ok.sum() < 4:
            continue
        best = (np.inf, 0.0, 0.004)
        for far in (0.0035, 0.0045, 0.006, 0.008):
            f = 1e-3 * d[ok] / far * np.exp(1 - 1e-3 * d[ok] / far)
            a = float(np.clip((f * gap[ok]).sum() / (f * f).sum(), 0, 13))
            miss = float(((gap[ok] - a * f) ** 2).sum())
            best = min(best, (miss, a, far))
        _, a, far = best
        wave = np.exp(np.clip(0.2 * rng.normal(size=int(c.lock[:, 0].max()) + 1), -0.4, 0.4))[c.lock[:, 0].astype(int)] * (1 - 0.25 * np.minimum(1, np.abs(c.lock[:, 1])) ** 2)
        w = (side * aside > -0.0005) * there * (1 - ramp(0.003, 0.024, np.abs(aside))) * a * 1e-3 * wave * np.exp(0.08 * rng.normal(size=len(aside)))
        more = w > np.linalg.norm(c.arch, axis=1)
        c.arch = c.arch + w[:, None] * n
        c.reach = np.where(more, far * np.exp(np.clip(0.3 * rng.normal(size=int(c.lock[:, 0].max()) + 1), -0.6, 0.6))[c.lock[:, 0].astype(int)], c.reach)
        notes["her left" if (side * normal[0]) > 0 else "her right"] = {"mm": round(a, 1), "reach_mm": round(1e3 * far, 1)}
    after = have()
    near = np.isfinite(want) & (np.abs(off) < 30)
    notes["outline_beside_parting_mm"] = {"aside": off[near].round().tolist(), "portrait": (want[near] - before[near]).round(1).tolist(), "left_over": (want[near] - after[near]).round(1).tolist()}
    return notes


LOCK = 0.0095


def combed(s: Scalp, g: Guides, c: Clumps, rng: np.random.Generator) -> np.ndarray:
    """Which lock of combed hair a clump belongs to where it lies on the head, how far across it (-1 to 1), and half the lock's width in millimetres. Hairs that pass the
    widest height of the skull side by side ran side by side all the way from the parting, so that is where they are counted off, in locks of uneven width."""
    r = as_drawn(s, g, c) - s.middle
    under = r[..., 1] < 0
    k = np.where(under.any(1), under.argmax(1), r.shape[1] - 1)
    at = r[np.arange(len(r)), k]
    round_ = np.arctan2(at[:, 0], at[:, 2]) * 0.088
    edges = [-np.pi * 0.088]
    while edges[-1] < np.pi * 0.088:
        edges.append(edges[-1] + LOCK * float(np.exp(np.clip(0.35 * rng.normal(), -0.6, 0.6))))
    edges = np.array(edges)
    i = np.clip(np.searchsorted(edges, round_) - 1, 0, len(edges) - 2)
    half = 0.5 * (edges[i + 1] - edges[i])
    return np.c_[i, (round_ - edges[i]) / half - 1, 1e3 * half]


def outline_of(s: Scalp, seen: Seen, gaps: bool = True) -> tuple[np.ndarray, dict]:
    """The portrait's outline, millimetres from the middle of the skull, for her left and her right (rows): in 32 directions from straight up round to the widest place,
    then sideways at 32 heights from there to 150 mm below. The page lays its own hair on this once it has come to rest, since only there it hangs on what she wears.
    With it goes the camera of the portrait, so that the page sees its hair the same way."""
    turn, near, c = Rotation.from_rotvec(seen.shot.q[:3]).as_matrix(), seen.shot.q[6], seen.shot.centre
    mid, up = seen.to(np.stack([s.middle, s.middle + [0, 0.1, 0]]))
    mm, a, d = 100 / np.linalg.norm(up - mid), seen.colour.astype(np.float32), None
    rows = []
    for side in (1, -1):  # her left is right in the picture
        beside, d = [], np.arange(40, min(185, mm * ((a.shape[1] - mid[0]) if side > 0 else mid[0]) - 1), 0.25)
        for h in np.linspace(0, 150, 32):
            uv = np.stack(np.broadcast_arrays(mid[0] + side * d / mm, mid[1] + (h + np.linspace(-2.4, 2.4, 9)[:, None]) / mm), 2).astype(np.float32)
            p = cv2.remap(a, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            inside = cv2.remap(seen.hair.astype(np.float32), uv, None, cv2.INTER_NEAREST) > 0.5
            if inside.sum() < 50 or inside[:, d > d.max() - 8].mean() > 0.3:  # hair as far as the picture goes
                beside.append(np.nan)
                continue
            wall, hair = np.median(p[:, d > d.max() - 8].reshape(-1, 3), 0), np.median(p[inside], 0)
            share = ((wall - p) @ (wall - hair) / max(1e-6, ((wall - hair) ** 2).sum())).clip(0, 1).mean(0)
            k = np.flatnonzero(np.convolve(share, np.ones(5) / 5, "same") > 0.55)
            beside.append(d[k[-1]] if len(k) else np.nan)
        rows.append(np.concatenate([closed(seen, s.middle, side * np.linspace(0, 90, 32)), beside]))
    out = np.array(rows)
    for r in out:
        ok = np.isfinite(r)
        r[:] = np.interp(np.arange(64), np.flatnonzero(ok), r[ok]) if ok.sum() > (20 if gaps else 6) else 0
        r[:] = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(r, 2, mode="edge"), 5), 1)
        if not gaps:  # where there is no hair there is no outline to lay hair on, as before the face
            r[ndimage.binary_opening(~ok, np.ones(3))] = 0
    return out, {"right": turn[0].round(5).tolist(), "up": turn[1].round(5).tolist(), "toward": turn[2].round(5).tolist(), "near": round(float(near), 5), "centre": np.round(c, 5).tolist()}


def bare_outline(s: Scalp, seen: Seen, tilt: np.ndarray) -> np.ndarray:
    """How far the head itself reaches in these directions of the picture (degrees from the top, right positive), millimetres from the middle of the skull."""
    head = (s.head.groups["skin_exterior"] > 0.5) & (s.head.groups["head"] > 0.5)
    mid, up = seen.to(np.stack([s.middle, s.middle + [0, 0.1, 0]]))
    q = (seen.to(s.head.x[head]) - mid) * 100 / np.linalg.norm(up - mid) * [1, -1]
    a, r = np.degrees(np.arctan2(q[:, 0], q[:, 1])), np.linalg.norm(q, axis=1)
    return np.array([r[k].max() if (k := np.abs(a - t) < 2.5).any() else np.nan for t in tilt])


def outlines(s: Scalp, seen: Seen, views: list[Seen]) -> dict:
    """The outline of the hair from the front, and from the side if there are pictures taken squarely from there: her back in the first row and her front in the second, both
    sides of her head taken together. No two pictures of a head have its hair stand equally high, so how thick it lies on top is the median of them all."""
    front, camera = outline_of(s, seen)
    also = [outline_of(s, v)[0][:, :32] for v in views if v is not seen and v.shot.turn[2][2] > 0.95 and abs(v.shot.turn[2][1]) < 0.2]
    front[:, :32] = np.mean([front[:, :32], *also], axis=0)
    up = np.linspace(-25, 25, 11)
    top = lambda v: float(np.nanmedian(closed(v, s.middle, up) - bare_outline(s, v, up)))
    thick = np.array([top(v) for v in [seen, *views] if abs(v.shot.turn[2][1]) < 0.35 and v.hair.sum() > 4000])
    thick = thick[np.isfinite(thick) & (thick > 0) & (thick < 45)]
    most = float(np.median(thick)) if len(thick) else top(seen)
    fade = np.r_[np.cos(np.radians(np.linspace(0, 90, 32))) ** 2, np.zeros(32)]
    angles = np.linspace(0, 90, 32) < 25
    lies = lambda rows, v, turned: np.nanmedian([np.where(r[:32][angles] > 0, r[:32][angles] - bare_outline(s, v, t * np.linspace(0, 90, 32)[angles]), np.nan) for r, t in zip(rows, turned)])
    front += (most - lies(front, seen, (1, -1))) * fade
    out = {"front": front, "front_from": camera, "thick": thick.round(1).tolist()}
    sides = []
    for v in views:
        if abs(v.shot.turn[2][0]) > 0.85:
            o, cam = outline_of(s, v, gaps=False)
            sides.append((o if v.shot.turn[2][0] > 0 else o[::-1], cam, v))
    if sides:
        o = np.array([a for a, _, _ in sides])
        side = np.where((o > 0).any(0), o.sum(0) / np.maximum((o > 0).sum(0), 1), 0)
        _, cam, v = max(sides, key=lambda a: a[2].shot.turn[2][0])
        if v.shot.turn[2][0] > 0:
            side = np.where(side > 0, side + (most - lies(side, v, (1, -1))) * fade, 0)
            # Before the face there is no hair to lay on anything: over the forehead the outline ends with the scalp.
            x = s.head.x - s.middle
            line = (np.abs(x[:, 0]) < 0.010) & (s.head.groups["skin_exterior"] > 0.5) & (x[:, 2] > 0)
            last = np.degrees(np.arctan2(x[line, 2], x[line, 1]))[s.edge[line] > 0.004].max(initial=0)
            side[1, :32][np.linspace(0, 90, 32) > last] = 0
            side[1, 32:] = 0
            out |= {"side": side, "side_from": cam}
    # From between front and side, one outline for each picture. Whoever stands opposite sees the same one with left and right changed, so what is told from there counts as well.
    out["turned"], out["turned_from"] = [], []
    for v in views:
        x, y, z = v.shot.turn[2]
        if z < 0.3 or not 0.35 < abs(x) < 0.85 or abs(y) > 0.35:
            continue
        o, cam = outline_of(s, v, gaps=False)
        known = o > 0
        if known[:, :32].sum() < 24:
            continue
        for w in views:
            if np.dot(w.shot.turn[2], v.shot.turn[2]) < -0.9:
                back = outline_of(s, w, gaps=False)[0][::-1]
                o = np.where(known & (back > 0) & (np.abs(o - back) < 12), 0.5 * (o + back), o)  # further apart than that they see different hair
        out["turned"].append(np.where(known, o + (most - lies(o, v, (1, -1))) * fade, 0))
        out["turned_from"].append(cam)
    return out


def staggered(s: Scalp, c: Clumps, rng: np.random.Generator) -> None:
    """No two locks bend over at the same height and distance. If they did, their light would join into one band as on satin."""
    if not s.long:
        return
    i = c.lock[:, 0].astype(int)
    of = lambda spread: np.exp(np.clip(spread * rng.normal(size=i.max() + 1), -2 * spread, 2 * spread))[i]
    c.rise = np.minimum(c.rise * of(0.12), 2 * RISE)
    c.arch = c.arch * of(0.35)[:, None]
    c.reach = c.reach * of(0.28)


def in_company(s: Scalp, g: Guides, c: Clumps) -> int:
    """A clump that goes on by itself where all its neighbours have ended hangs there like a wire. It is cut where it is left alone. Returns how many were."""
    if not s.long:
        return 0
    n, half = 60, 30
    x = curves(g, c, n)
    tree, owner = cKDTree(x[:, ::2].reshape(-1, 3)), np.r_[np.repeat(np.arange(len(x)), half), -1]
    near = tree.query(x[:, half:].reshape(-1, 3), k=26, distance_upper_bound=0.012, workers=2)[1]
    others = ((near < len(owner) - 1) & (owner[near] != np.repeat(np.arange(len(x)), half)[:, None])).sum(1).reshape(-1, half)
    held = others >= 10  # points of four or five others
    last = half - 1 - held[:, ::-1].argmax(1)
    last = np.where(held.any(1), last, 0)
    k = last < half - 2
    share = np.where(k, (half + last + 1.5) / (n - 1), 1.0)
    c.look[:, 0] *= share
    c.length = c.length * share
    return int(k.sum())


def rising(s: Scalp, comb: Comb, g: Guides, c: Clumps, t: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Beside a parting, and along the forehead, hair stands up from the skin and bends over within a centimetre, which is finer than guides are. How
    much each clump lacks of that, `RISE` from its root."""
    if not s.long:
        return np.zeros(len(c.root))
    n = unit(comb.read(s.head.n, t, b))
    behind = comb.read(comb.far, t, b)
    want = 0.0016 + np.minimum(comb.read(comb.high, t, b) * RISE / (behind + RISE + 0.004), (CLOSE + (1.8 - CLOSE) * ramp(0.2, 0.65, n[:, 1])) * RISE)
    x = curves(g, c, 80)
    run = np.concatenate([np.zeros((len(x), 1)), np.cumsum(np.linalg.norm(np.diff(x, axis=1), axis=2), axis=1)], 1)
    i = np.clip((run < RISE).sum(1), 1, 79)
    each = np.arange(len(x))
    f = np.clip((RISE - run[each, i - 1]) / np.maximum(run[each, i] - run[each, i - 1], 1e-6), 0, 1)[:, None]
    have = comb.patch.nearest(x[each, i - 1] * (1 - f) + x[each, i] * f, 10)[2]
    return np.clip(want - have, 0, 0.012)


def tidy(s: Scalp, g: Guides, c: Clumps) -> int:
    """Marks clumps that no hair shall join: those that would hang over a part of an ear that is in plain sight, because their guides pass on both
    sides of it; those that set out across the hair around them; and those that run through the body between their guides. Returns how many hang over
    an ear."""
    h, K = s.head, 40
    x = curves(g, c, K, waves=False)  # the page keeps the waves off the skin
    c.wrong = (unit(x[:, 3] - x[:, 0]) * c.way).sum(1) < 0.55
    skin = (h.groups["skin_exterior"] > 0.5) & (h.x[:, 1] > x[..., 1].min() - 0.03) & (np.abs(h.x[:, 0]) < 0.3)
    d, k = cKDTree(h.x[skin]).query(x.reshape(-1, 3), distance_upper_bound=0.03)
    near = np.flatnonzero(np.isfinite(d))
    r, n = x.reshape(-1, 3)[near] - h.x[skin][k[near]], h.n[skin][k[near]]
    up = (r * n).sum(1)
    deep = np.zeros(len(d))
    deep[near] = np.where((r * r).sum(1) - up * up < 0.006**2, -up, 0)
    c.wrong |= (deep.reshape(len(x), K)[:, 3:] > 0.003).any(1)
    ended, c.past_ear = 0, np.full(len(x), 1.0)
    for side in (1, -1):
        ear = ear_in_sight(s, side) if s.long else None
        if ear is None:
            continue
        near = np.flatnonzero((x[..., 0] * side > 0.03).any(1))
        within = ear.before(x[near]).max(1)
        c.past_ear[near] = np.minimum(c.past_ear[near], -1e-3 * within)
        c.wrong[near[within > 2.5]] = True
        ended += int((within > 2.5).sum())
    # What grows before the ears is led round them afterwards, up along their front and over the top (`round` in lay.mjs), so it may grow whatever its guides do.
    ears = h.x[h.groups["ears"] > 0.5]
    before = s.long & (x[:, 0, 2] > ears[:, 2].max() - 0.004) & (x[:, 0, 1] < ears[:, 1].max() + 0.010)
    c.wrong[before], c.past_ear[before] = False, 0.0015
    return ended


def beside(g: Guides, c: Clumps, rng: np.random.Generator) -> np.ndarray:
    """For each clump two others that hang 3 to 16 mm from it all the way down, for hairs that change over; itself where there are none."""
    x = curves(g, c, 24, waves=False)
    at = np.concatenate([x[:, 13], 0.7 * x[:, 20]], 1)
    d, k = cKDTree(at).query(at, k=48)
    fit = (d > 0.003) & (d < 0.016) & ~c.wrong[k] & (np.linalg.norm(x[k, 6] - x[:, None, 6], axis=2) < 0.03)
    pick = np.argsort(np.where(fit, rng.random(k.shape), 2), axis=1)[:, :2]
    return np.where(np.take_along_axis(fit, pick, 1), np.take_along_axis(k, pick, 1), np.arange(len(k))[:, None])


def at_the_edge(s: Scalp) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hair does not begin at a line. First come short fine ones, singly, then more, and from among them the long ones rise, few at first. For every point of the head: how
    many times over the fine ones cover the skin there; which share of the long ones grows, so that both together cover as much as the pictures show covered; and how far
    the skin counts as scalp."""
    scalp = ramp(-0.008, 0.008, s.edge) ** 2
    if s.cover is None:
        few = ramp(-0.009, 0.002, s.edge + 0.004 * (0.6 * fringe(s, s.head.x, np.full(len(s.head.x), 0.0045)) - 0.3)) ** 1.5
        return 0.7 * few * (1 - ramp(0.007, 0.016, s.edge)) * (s.edge > -0.011), 0.15 + 0.85 * ramp(0.0, 0.010, s.edge), scalp
    told = np.clip(1.15 * s.cover - 0.10, 0, 0.95)
    known = ramp(0.05, 0.6, s.sure) * (1 - ramp(0.012, 0.016, s.edge))
    all_, long_ = -np.log(1 - told), ramp(0.55, 0.97, told)
    return np.where(s.sure > 0.2, all_, 0) * (1 - long_) * (s.edge > -0.017) * (1 - ramp(0.010, 0.016, s.edge)), 1 - known * (1 - np.clip(all_ * long_ / 2.2, 0.0, 1)), scalp + known * (told**2 - scalp)


def strands(s: Scalp, comb: Comb, c: Clumps, count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Root of every drawn hair as its clump and an offset in the clump's frame, in random order so that any first part is a fair sample."""
    d, share = density_of(s, comb), at_the_edge(s)[1]
    if s.long:
        # Over the forehead and down the temples to the ears long hair lies along the edge, and what one sees there has come from further up: as many grow at the first
        # millimetre as anywhere, before the ears wherever the pictures show the skin covered. Only behind them and at the nape, where hair falls straight down from its edge, does it begin thinly.
        ears = s.head.x[s.head.groups["ears"] > 0.5]
        above = ramp(ears[:, 1].max() - 0.004, ears[:, 1].max() + 0.004, s.head.x[:, 1])
        covered = ramp(-0.001, 0.003, s.edge) if s.cover is None else np.where(s.sure > 0.2, ramp(0.2, 0.9, s.cover), ramp(-0.001, 0.003, s.edge))
        ahead = np.maximum(above * ramp(-0.005, -0.001, s.edge), (s.head.x[:, 2] > ears[:, 2].max() - 0.004) * covered)
        # No hair from further up covers the skin there either, so more of the hairs that are drawn grow along that edge, as beside the parting.
        crowd = 1 + 1.6 * ahead * (1 - ramp(0.003, 0.014, s.edge))
        d, share = np.maximum(d, ahead * np.median(d[s.edge > 0.02])) * crowd, np.maximum(share, ahead)
    d = d * count / (d[comb.patch.tris].mean(1) * comb.patch.area).sum()
    d = d * share
    t, b = comb.patch.scatter(d, rng, 0.45)
    p = np.einsum("nk,nkc->nc", b, s.head.x[comb.patch.tris[t]])
    dist, k = cKDTree(c.root).query(p, k=8)
    way = comb.along(t, b)
    apart = (flank_of(s, p)[:, None] * flank_of(s, c.root)[k] < 0) * 0.03 + 0.006 * np.clip(0.8 - (way[:, None] * c.way[k]).sum(2), 0, None)
    k = k[np.arange(len(p)), (dist + apart + 1.0 * c.wrong[k]).argmin(1)]
    off = np.einsum("nij,nj->ni", c.frame[k], p - c.root[k])
    order = rng.permutation(len(p))
    order = order[np.linalg.norm(off[order], axis=1) < 0.007]
    # No single hair of a clump that passes close by an ear hangs over it. What grows before it is led round it afterwards (lay.mjs).
    order = order[0.85 * np.linalg.norm(off[order, 1:], axis=1) < c.past_ear[k[order]] + 0.002]
    return k[order], off[order]


def wisps(s: Scalp, comb: Comb, c: Clumps, most: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The fine short hairs of the hairline and the parting: the clump each moves with; its root as seen from the root of that clump, in the head's own directions; its length
    in millimetres, how the skin falls away under it by the square of the way and by the way itself, and its width; which way it starts out on the skin (`on_skin`), how it
    curves there (1/m), how far it stands off (millimetres), and whether it stands singly. Each is worked out to its end here, so that what is checked is what is drawn.
    There are as many as it takes to cover as much skin as the pictures show covered. Beside the ears they lie the way hair is combed there; over the forehead they grow
    forward out of the scalp and fan out from the parting, and only some are drawn back with the rest."""
    h, x = s.head, s.head.x
    ears = h.groups["ears"] > 0.5
    low, top, back = x[ears, 1].min(), x[ears, 1].max(), x[ears, 2].mean()
    ahead_of = lambda y: ramp(0.5 * (low + top) + 0.012, 0.5 * (low + top) + 0.042, y)  # 0 beside the ears, 1 over the forehead
    mix = lambda a, b, t: a + (b - a) * t
    beside_, there, _ = beside_parting(s, x)
    uneven = 0.7 + 0.6 * fringe(s, x, np.full(len(x), 0.0045))  # here more, there less
    need = at_the_edge(s)[0]
    # An ear and what hangs behind it have no such edge.
    need = np.where(ears | (x[:, 2] < back) & (x[:, 1] < top + 0.01), 0, need)
    ahead = ahead_of(x[:, 1])
    each = mix(0.0185, 0.0105, ahead) * mix(0.040e-3, 0.046e-3, ahead)  # what one of them covers
    density = need * uneven / each + 6e5 * there * (s.edge > 0) * (1 - ramp(0.001, 0.0055, np.abs(beside_)))
    density *= min(1.0, most / max(1.0, (density[comb.patch.tris].mean(1) * comb.patch.area).sum()))
    t, b = comb.patch.scatter(density, rng, 0.3)
    if s.long:
        # Where long hair is put behind the ears, a few always slip out before them and hang on the cheek.
        slips = np.where((s.edge > -0.009) & (s.edge < -0.001) & (x[:, 1] < top - 0.006) & (x[:, 1] > top - 0.024) & (x[:, 2] > back) & ~ears, 1e6, 0)
        t_, b_ = comb.patch.scatter(slips * 18 / max(1e-9, (slips[comb.patch.tris].mean(1) * comb.patch.area).sum()), rng, 1.0) if slips.any() else (t[:0], b[:0])
    else:
        t_, b_ = t[:0], b[:0]
    slip = np.r_[np.zeros(len(t), bool), np.ones(len(t_), bool)]
    t, b = np.r_[t, t_], np.r_[b, b_]
    p = np.einsum("nk,nkc->nc", b, x[comb.patch.tris[t]])
    k = cKDTree(c.root).query(p)[1]
    order = np.argsort(k, kind="stable")
    k, p, t, b, slip = k[order], p[order], t[order], b[order], slip[order]
    N, r = len(p), rng.random((9, len(p)))
    n, into, edge, ahead = unit(p - s.middle), comb.read(s.inward, t, b), comb.read(s.edge, t, b), ahead_of(p[:, 1])
    flat = lambda v: unit(v - (v * n).sum(1, keepdims=True) * n)
    fall = np.tile([0.0, -1.0, 0.0], (N, 1))
    aside, along_part, normal = beside_parting(s, p)
    parting = along_part & (np.abs(aside) < 0.006) & (edge > 0.012)
    # The way hair is combed at a place and a little further on.
    sound = np.flatnonzero(~c.wrong)
    tree, ways = cKDTree(c.root[sound]), unit(c.way[sound] + np.e / c.reach[sound][:, None] * c.arch[sound])

    def combed_at(q: np.ndarray) -> np.ndarray:
        d, i = tree.query(q, k=8)
        return flat(((1 / (d + 0.003) ** 2)[..., None] * ways[i]).sum(1))

    single = (ahead > 0.3) & ~parting & (r[0] > 0.94)
    long_ = np.where(parting, 0.007 + 0.014 * r[1], mix(0.010 + 0.016 * r[1] + 0.012 * r[2] * (r[0] > 0.85), 0.005 + 0.009 * r[1] + 0.018 * r[2] * single, ahead))
    outer = ramp(-0.012, 0.0, edge)
    long_ *= mix(0.65, 1.0, outer)
    way = combed_at(p)
    way = flat(way + 0.5 * (1 - outer)[:, None] * (1 - ahead)[:, None] * fall)
    turn_to = lambda a, b: np.arctan2((np.cross(a, b) * n).sum(1), (a * b).sum(1))
    bow = turn_to(way, combed_at(p + 0.7 * long_[:, None] * way)) / (0.7 * long_)
    bow, off = np.clip(bow, -90, 90) + 14 * (2 * r[3] - 1), 0.5 * (r[4] - 0.5)
    # Nobody combs those of the forehead.
    fan = flat(-into + 1e-9 * way) + np.where(aside > 0, 1, -1)[:, None] * flat(np.tile(normal, (N, 1))) * (0.3 + 1.5 * ramp(0.0, 0.045, np.abs(aside)))[:, None]
    free_ = ~parting & (np.linalg.norm(into, axis=1) > 0.3) & (r[5] < 0.32 * ahead * (1 - ramp(0.008, 0.017, edge)))
    bend_ = np.where(turn_to(flat(fan), way) > 0, 1, -1) * np.where(r[6] < 0.75, 1, -1) / np.where(single, 0.018 + 0.02 * r[3], 0.007 + 0.02 * r[3])
    way = np.where(free_[:, None], flat(fan), way)
    bow, off = np.where(free_, bend_, bow), np.where(free_, 1.1 * (r[4] - 0.5) * np.where(r[7] > 0.7, 2, 1), off)
    # Those that slipped out hang, and curl back toward the ear.
    ear_way = flat(np.tile([0.0, 0.0, -1.0], (N, 1)))
    hang = flat(fall - ear_way * (0.1 + 0.5 * r[4])[:, None])
    way, long_, off = np.where(slip[:, None], hang, way), np.where(slip, 0.020 + 0.018 * r[1], long_), np.where(slip, 0, off)
    bow = np.where(slip, np.sign(turn_to(hang, ear_way)) / (0.012 + 0.02 * r[3]), bow)
    aside_ = np.cross(n, way)
    way = way * np.cos(off)[:, None] + aside_ * np.sin(off)[:, None]
    aside_ = np.cross(n, way)
    bow = np.where(np.abs(bow) < 1, 1.0, bow)
    place = lambda far: p + way * (np.sin(bow * far) / bow)[:, None] + aside_ * ((1 - np.cos(bow * far)) / bow)[:, None]
    # None grows on over an ear, and none lies alone out on the forehead.
    hulls = [cv2.convexHull((1e3 * x[ears & (x[:, 0] * side > 0)][:, [2, 1]]).astype(np.float32)) for side in (1, -1)]
    over = lambda q: np.array([cv2.pointPolygonTest(hulls[int(a[0] < 0)], (float(1e3 * a[2]), float(1e3 * a[1])), True) > -1.0 for a in q])
    clear, left = ~over(p), np.zeros(N)
    for f in np.linspace(0.1, 1, 10):
        q = place(f * long_)
        clear &= ~over(q) & (slip | (comb.read(s.edge, *comb.patch.nearest(q, 8)[:2]) > -0.0085 - 0.0015 * r[8]))
        left[clear] = f
    long_ *= left
    keep = long_ > 0.003
    long_ = np.maximum(long_, 0.001)
    # How the skin falls away under a hair: from the nearest skin half-way and where it ends.
    drop = lambda far: -((comb.patch.at(*comb.patch.nearest(place(far), 10)[:2])[0] - p) * n).sum(1)
    half, whole = drop(0.5 * long_), drop(long_)
    bends = np.clip(2 * (whole - 2 * half) / long_**2, -8.0, 40.0)
    leans = np.clip((whole - bends * long_**2) / long_, -0.6, 0.6)
    wide = np.where(parting, 0.05, mix(0.04, 0.046, ahead)) * mix(0.6, 1.0, outer) * (0.75 + 0.5 * r[8])
    up = np.where(slip, 1.5 + 3 * r[6], np.where(parting, 0.5 + 3.2 * r[6], mix(0.3 + 0.9 * r[6], 0.4 + 1.6 * r[6], ahead)))
    e1, e2 = on_skin(n)
    aim = np.arctan2((way * e2).sum(1), (way * e1).sum(1))
    alone = np.where(slip, 1.0, np.where(parting, 0.35, ahead))
    lean, curl = np.c_[1e3 * long_, bends, leans, wide], np.c_[aim, bow, up, alone]
    return k[keep], (p - c.root[k])[keep], lean[keep].astype(np.float32), curl[keep].astype(np.float32)


def on_skin(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two directions along the skin whose way out is `n`, the same here as in the shader. They are undefined only where it points sideways, and there are the ears."""
    e1 = unit(np.cross([1.0, 0.0, 0.0], n))
    return e1, np.cross(n, e1)


@dataclass
class Laid:
    """A head of guides that hang at rest, before anything is drawn along them."""

    scalp: Scalp
    comb: Comb
    guides: Guides
    trait: np.ndarray
    lead: np.ndarray
    leaders: int
    field: tuple
    skin: np.ndarray
    ring: np.ndarray
    how: dict


def grow(head: Head, seen: Seen, also: list[Portrait], brows: np.ndarray, rng: np.random.Generator, guides: int = 560, clump_count: int = 5000, round_: dict = {}, close: list[Seen] = ()) -> tuple[dict, dict]:
    """A head of hair from what a portrait shows of it, and from other views of the same person if there are any: `also` for one or two, `round_` for
    the ten of a turnaround. `brows` are the roots of the brow hairs. Returns the arrays the page loads and what was measured."""
    return dress(lay(head, seen, also, rng, guides, round_, close), seen, brows, rng, clump_count)


def lay(head: Head, seen: Seen, also: list[Portrait], rng: np.random.Generator, guides: int = 560, round_: dict = {}, close: list[Seen] = ()) -> Laid:
    others = [find_hair(head, a) for a in also]
    s = survey(head, seen, others, round_)
    s.notes["hue_follows"] = hue_follows([seen, *others, *round_.values()])
    s.notes["hue_range"] = hue_range([seen, *others, *round_.values()])
    s.colour = tint_of(head, [seen, *others, *round_.values()])
    s.notes["colour"] = s.colour.round(3).tolist()
    s.cover, s.sure = cover_seen(head, [seen, *others, *round_.values(), *close], s.edge)
    s.fore = fore_of(s, [seen, *others, *round_.values()])
    if s.long:
        s.brow = brow_of(s, [(seen, 1.0), *((v, 1.0) for v in round_.values()), *((v, 2.0) for v in close)])
        s.notes["wave_mm"] = round(1e3 * wave_length([seen, *others, *round_.values()]), 1)
    s.around = outlines(s, seen, [*others, *round_.values()]) if s.long else None
    comb = Comb(s)
    points = 20 if s.long else 12
    t, b = grown(s, comb, guides, rng)
    reach = s.ends.min() - 0.12 if s.long else head.pivot("Neck")[1] - 0.04
    body = head.patch((head.groups["skin_exterior"] > 0.5) & (head.x[:, 1] > reach - 0.04) & (np.abs(head.x[:, 0]) < 0.26))
    field, (skin, ring) = distance_field(head), shell(head, reach)
    g, trait, how = hang(s, comb, t, b, points, int(rng.integers(1 << 30)), body, field, skin, ring)
    # A guide that came out as a stump, squeezed between ear, jaw and neck, only crumples there; hair around it follows its neighbours instead.
    whole = g.length * (points - 1) > (0.25 * np.median(g.length) * (points - 1) if s.long else 0.02)
    # And one that ends far from all that hang beside it lost its way.
    near = cKDTree(g.rest[:, points // 2]).query(g.rest[:, points // 2], k=9)[1][:, 1:]
    whole &= np.linalg.norm(g.start[:, -1] - np.median(g.start[near, -1], axis=1), axis=1) < 0.1
    # So did one that folds.
    d = unit(np.diff(g.start, axis=1))
    whole &= (d[:, 1:] * d[:, :-1]).sum(2).min(1) > np.cos(np.radians(75))
    if s.long:
        stands, how["in_the_skin_folded_astray_when_turned"] = tried(s, g, trait, field, skin, ring)
        whole &= stands
    how["guides_dropped"] = int((~whole).sum())
    g, trait = replace(g, **{f.name: getattr(g, f.name)[whole] for f in fields(g)}), trait[whole]
    some = 4 * (guides // 12)
    order, lead = leaders(g, some)
    g, trait = replace(g, **{f.name: getattr(g, f.name)[order] for f in fields(g)}), trait[order]
    return Laid(s, comb, g, trait, lead, some, field, skin, ring, how)


def dress(laid: Laid, seen: Seen, brows: np.ndarray, rng: np.random.Generator, clump_count: int = 5000) -> tuple[dict, dict]:
    """Waves, clumps and single hairs along the guides, and everything as the page loads it."""
    s, comb, g, trait, lead, some, field, skin, ring = (getattr(laid, k) for k in ("scalp", "comb", "guides", "trait", "lead", "leaders", "field", "skin", "ring"))
    head, points, how = s.head, g.rest.shape[1], dict(laid.how)
    if "hue_follows" not in s.notes:
        how["hue_follows"], how["hue_range"] = hue_follows([seen]), hue_range([seen])
    g = replace(g, wave=g.wave.copy())
    ear = seen.to(head.x[head.groups["ears"] > 0.5])
    wave = waves(seen, s.long, float(np.median(ear[:, 1])), rng)
    if s.long:
        # First what the pictures show, as high as it stands there, and then the same for all the hair behind.
        how["guides_shown"] = int((g.shown[:, WAVE // 3 :].mean(1) > 0.6).sum())
        high = 4e-3 * wave["height_mm"][0]  # the highest of many waves against the usual one
        g.wave = only_waves(g)
        eased(g, 0.005, 0.009)
        how["swing_deg_as_raised"] = liven(g, seen, float(np.median(ear[:, 1])), wave.get("swing_deg", [0.0]), most_=high)
        turned_out(g, 0.6, rng)
        raised, asked = how["swing_deg_as_raised"], wave.get("swing_deg", [0.0])
        restless(s, g, wave["height_mm"], head.x[head.groups["ears"] > 0.5][:, 1].min(), rng, raised[-1] / max(asked[0], 1e-3) if raised else 1.0)
        if s.notes.get("wave_mm", 0) > 0:
            in_rhythm(g, 1e-3 * s.notes["wave_mm"])
        eased(g, 0.001, least_turn(g), 0.009, 7)
    else:
        how["guides_shown"] = borrow(g, wave["height_mm"], rng)
        eased(g, 0.003, 0.009)
    c = clumps(s, comb, g, clump_count, rng)
    how["clumps_over_ear"], how["clumps_set_aside"] = tidy(s, g, c), int(c.wrong.sum())
    how["clumps_cut_where_alone"] = in_company(s, g, c)
    c.lock = combed(s, g, c, np.random.default_rng(13))
    staggered(s, c, np.random.default_rng(14))
    how["crest"] = crest(s, seen, g, c, np.random.default_rng(12))
    fit = np.zeros((2, 64))
    if s.long:
        show = np.flatnonzero(~c.wrong & (g.shown[c.guides[:, 0], WAVE // 2 :].mean(1) > 0.5))
        show = show[:: max(1, len(show) // 700)]
        how["swing_deg_as_drawn"] = liven(g, seen, float(np.median(ear[:, 1])), wave.get("swing_deg", [0.0]), lambda: curves(g, c, 241, show), high)
        around = s.around or outlines(s, seen, [])
        fit, how["portrait_from"] = around["front"], around["front_from"]
        if "side" in around:
            how["side_from"] = around["side_from"]
        if around.get("turned"):
            how["turned_from"] = around["turned_from"]
        level, how["ears"] = ears_of(s)
        how["highest_waves_mm"] = np.percentile(1e3 * np.linalg.norm(g.wave, axis=2).max(1), [50, 90, 100]).round(1).tolist()
    own, off = strands(s, comb, c, 56000 if s.long else 90000, rng)  # short hairs have fewer points, so more of them cost the same
    new_, new_off, new_lean, new_curl = wisps(s, comb, c, 9000, rng)
    how["fine_hairs"] = len(new_)
    # Long hairs need more points to look smooth than short ones, so they are drawn in three groups.
    span = c.length[own] / c.length.max()
    group = np.where(span > 0.5, 0, np.where(span > 0.25, 1, 2))
    # Within each group, any first part is still a fair sample, give or take a thirtieth; inside those parts clump follows clump, which packs
    # small and spares the graphics card's cache.
    part = np.empty(len(own), int)
    for i in range(3):
        k = np.flatnonzero(group == i)
        part[k] = np.arange(len(k)) * 32 // max(1, len(k))
    order = np.lexsort((own, part, group))
    own, off, sizes = own[order], off[order], np.bincount(group, minlength=3)
    d, lo, n = field
    ends = np.linalg.norm(np.diff(g.start, axis=1), axis=2).sum(1)
    line = {}
    if len(s.part) > 1:
        first, last = unit(s.part[0] - s.middle), s.part[-1] - s.middle
        normal = unit(np.cross(first, unit(last)))
        ahead = np.cross(normal, first)
        line = {"parting": {"normal": normal.round(5).tolist(), "first": first.round(5).tolist(), "span": round(float(np.arctan2(last @ ahead, last @ first)), 4)}}
    about = {**s.notes, **how, **line, "waves": wave, "absorbs": absorption_of(s.colour - MIRRORED * s.colour[1]).round(4).tolist(), "long": s.long, "guides": len(g.root), "leaders": some, "points": points, "clumps": len(c.root), "strands": len(own), "groups": sizes.tolist(),
             "length_mm": np.percentile(ends * 1e3, [5, 50, 95]).round().tolist(), "field": {"corner": lo.round(5).tolist(), "cell": 0.005, "count": list(n)}, "middle": s.middle.round(4).tolist(),
             "skin_points": len(skin), "bars": stout(head),
             # Short segments leave their length sooner in a gale. With fewer points, five steps a frame cost what three do for long hair.
             "knobs": KNOBS if s.long else {**KNOBS, "pace": 300}}
    arrays = {
        "guide.rest": (g.rest, "f4", 2e-5), "guide.start": (g.laid if s.long else g.start, "f4", 2e-5), "guide.trait": (trait, "f2"), "guide.side": (g.side, "f4", 1e-4), "guide.look": (np.stack([g.length, g.neck], 1), "f4", 1e-6),
        "guide.wave": (g.wave, "f4", 1e-4), "guide.near": (kin(g), "u2"), "guide.lead": (lead, "u2"), "guide.rank": (np.stack([g.rank, g.lying], 2), "f2", 0.005),
        "field": (np.clip(d, -0.06, 0.06), "f4", 1e-4), "skin.point": (skin, "u4"), "skin.vertex": (head.glb_of[skin], "u4"), "skin.ring": (ring, "u2"), "skin.scalp": (np.rint(np.c_[255 * at_the_edge(s)[2], 127 * bare(head, s.edge, brows)])[head.of], "u1"),
        "clump.guides": (c.guides, "u2"), "clump.share": (c.share, "f2", 1 / 255), "clump.offset": (1e3 * c.offset, "f2", 0.02), "clump.look": (c.look, "f2"), "clump.uv": (c.uv, "f4", 1 / 4096), "clump.other": (beside(g, c, rng), "u2"), "clump.calm": (np.clip(1e4 * c.past_ear, 0, 255), "u1"), "clump.rise": (np.clip(2e4 * c.rise, 0, 255), "u1"), "clump.arch": (np.c_[1e3 * c.arch, 1e3 * c.reach], "f2", 0.05), "clump.lock": (c.lock, "f2", 0.02), "fit.outline": (fit, "f2", 0.1),
        "strand.clump": (own, "u2"), "strand.offset": (1e3 * off, "f2", 0.05), "wisp.clump": (new_, "u2"), "wisp.offset": (1e3 * new_off, "f2", 0.05), "wisp.lean": (new_lean, "f2", 0.001), "wisp.curl": (new_curl, "f2", 0.01),
    }
    if s.long and s.fore is not None:
        arrays["fit.front"], arrays["fit.ear"] = (s.fore, "f2", 0.1), (level.reshape(128, 48), "f2", 0.1)
    if s.long and s.around and "side" in s.around:
        arrays["fit.side"] = (s.around["side"], "f2", 0.1)
        if s.around.get("turned"):
            arrays["fit.turned"] = (np.array(s.around["turned"]), "f2", 0.1)
    if getattr(s, "brow", None) is not None and s.brow.any():
        arrays["fit.brow"] = (s.brow, "f2", 0.1)
    about["check"] = {**clearance(head, g), "clump_from_guide_mm": np.percentile(1e3 * np.linalg.norm(c.offset, axis=1), [50, 99, 100]).round(1).tolist(), "outline": outline(seen, curves(g, c))}
    return arrays, about


def curves(g: Guides, c: Clumps, points: int = 24, which: np.ndarray = None, waves: bool = True) -> np.ndarray:
    """Clumps as they hang at rest. Where its guides part, a clump goes with the nearest, as on the page."""
    which = np.arange(len(c.root)) if which is None else which
    v = np.linspace(0, 1, points)[None] * c.look[which, :1]
    along = []
    for j in range(3):
        k = c.guides[which, j]
        along.append(waved(g, v, k) if waves else drawn(g.start[k], g.side[k], v)[0])
    along = np.stack(along, 2)
    root = g.start[c.guides[which], 0]
    part = np.linalg.norm(along - along[:, :, :1], axis=3) - np.linalg.norm(root - root[:, :1], axis=2)[:, None]
    w = c.share[which, None] * (1 - ramp(0.015, 0.045, part))
    x = ((w / w.sum(2, keepdims=True))[..., None] * along).sum(2)
    if c.rise is not None:
        far = v * (c.share[which] * g.length[c.guides[which]]).sum(1)[:, None] * (g.rest.shape[1] - 1) / RISE
        x = x + (c.rise[which, None] * far * np.exp(1 - far))[..., None] * c.out[which, None]
    return x + np.einsum("nij,ni->nj", c.frame[which], c.offset[which])[:, None]


def outline(seen: Seen, x: np.ndarray) -> dict:
    """The hair's outline seen from where the portrait was taken, against the portrait's: millimetres too wide, by height below the crown."""
    s = seen.shot.scale * seen.f
    uv = seen.to(x.reshape(-1, 3))
    mid = seen.to(seen.head.x[seen.head.groups["ears"] > 0.5]).mean(0)[0]
    rows = np.arange(seen.hair.any(1).argmax(), seen.hair.shape[0])
    rows = rows[seen.hair[rows].any(1)]
    out = {}
    for name, side in (("left", 1), ("right", -1)):
        away = (uv[:, 0] - mid) * side
        gap = []
        for y in np.arange(rows[0] + 8 * s, rows[-1] - 6 * s, 5 * s):
            band = away[np.abs(uv[:, 1] - y) < 4 * s]
            r = (np.flatnonzero(seen.hair[int(y)]) - mid) * side
            if len(band) > 20 and (r > 0).any():
                gap.append([(y - rows[0]) / s, (np.percentile(band, 99.5) - r.max()) / s])
        gap = np.array(gap)
        at = np.linspace(0, gap[-1, 0], 9)
        out[name] = {"at_mm": at.round().tolist(), "too_wide_mm": np.interp(at, gap[:, 0], gap[:, 1]).round(1).tolist(), "median_off_mm": round(float(np.median(np.abs(gap[:, 1]))), 1)}
    return out


def bare(head: Head, edge: np.ndarray, brows: np.ndarray) -> np.ndarray:
    """What to multiply the skin's colour with, per point, to undo what the photographs left on it: the bluish stubble of a shaven head, and the
    brows, which are hairs of their own now. There the colour is filled in from the skin around. `brows` are the roots of the brow hairs, or empty
    if the skin of the page has no painted brows any more."""
    g, x = head.groups, head.x
    skin = (g["skin_exterior"] > 0.5) & (g["ears"] < 0.5) & (g["upper_lip"] + g["lower_lip"] < 0.5) & (edge > -0.12)
    colour = np.ones((len(x), 3))
    colour[skin] = head.colour(skin)
    A = neighbours(head, skin)
    smooth = colour.copy()
    for _ in range(3):
        smooth[skin] = 0.5 * smooth[skin] + 0.5 * (A @ smooth)[skin]
    blue = np.log(np.maximum(smooth[:, 2], 1e-3) / np.maximum(smooth[:, 0], 1e-3))
    own = head.bare_skin()
    plain = np.log(own[2] / own[0])
    crown = np.median(blue[skin & (edge > 0.04) & (x[:, 1] > np.percentile(x[skin][:, 1], 70))])
    shaven = (blue - plain) / max(0.08, crown - plain) > 0.3
    # What is darker than the skin round about, near the hairs of a brow and not on its way down to the eye, is painted brow.
    light = np.log(np.maximum(smooth, 1e-3)) @ [0.2126, 0.7152, 0.0722]
    around = light.copy()
    for _ in range(160):
        around[skin] = (A @ around)[skin]
    brows = brows if len(brows) else np.full((1, 3), 9.0)
    d, k = cKDTree(brows).query(x)
    away = x - brows[k]
    painted = (d < 0.004) | ((d < 0.012) & (away[:, 1] > -0.001 - 0.6 * np.abs(away[:, 0])) & (around - light > 0.04))
    # The colour around flows into the hole until it is even.
    hole = skin & ((edge > -0.006) | (shaven & (edge > -0.05)) | painted)
    D = sparse.identity(len(x), format="csr") - A
    keep = np.flatnonzero(hole)
    fill = splu(D[keep][:, keep].tocsc()).solve(-(D[keep][:, ~hole] @ smooth[~hole]))
    gain = np.ones((len(x), 3))
    gain[keep] = np.clip(fill / np.maximum(smooth[keep], 0.02), 0.5, 1.98)
    for _ in range(2):  # no visible rim
        gain[skin] = (A @ gain)[skin]
    return gain


def clearance(head: Head, g: Guides) -> dict:
    """Deepest any guide sits inside head or shoulders once settled, in millimetres; negative is clear of the skin."""
    x = g.start[:, 2:].reshape(-1, 3)
    near = head.patch((head.groups["skin_exterior"] > 0.5) & (head.x[:, 1] > x[:, 1].min() - 0.05) & (np.abs(head.x[:, 0]) < 0.3))
    d = np.concatenate([near.nearest(x[i : i + 40000], 12)[2] for i in range(0, len(x), 40000)])
    return {"deepest_mm": round(float(-d.min() * 1e3), 2), "points_inside": int((d < 0).sum()), "points": len(d)}
