"""Hair seen from all round. Ten pictures of one head, taken by the turnaround's cameras, give together what no single one can: the room the hair
fills, how thick it lies on every part of the scalp, and which way it runs on its outside.

The pictures are generated one by one, so they agree on the shape but not on single locks. Shape is therefore fitted to all of them, while the
run of the locks is read at each place from the picture that sees it best.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage, sparse
from scipy.optimize import least_squares
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .hair_head import Head, Portrait, cover, ramp, unit

# Where each camera of the turnaround stands, degrees round the head: 0 in front, 90 on the character's left.
ROUND = {"front": 0, "front_west": 45, "front_east": -45, "west": 90, "east": -90, "back_west": 135, "back_east": -135, "back": 180, "above": 0, "below": 0}
ASTRAY = 9.0, 0.04  # degrees and natural log of the size: further than that from where its camera should stand no picture of a turnaround was drawn
ENOUGH = 4  # views besides the front from which the room hair fills can be told
FACELESS = {"back": "front", "back_west": "front_east", "back_east": "front_west"}  # and the view from the opposite side


# What the same views were called in pictures asked for one by one, `<person>_hair_<name>.png`.
NAMES = {"front_west": "left45", "front_east": "right45", "west": "left90", "east": "right90", "back_west": "backleft45", "back_east": "backright45", "back": "back", "above": "above", "below": "below"}


def views_of(home: Path, person: str) -> dict:
    """The pictures there are of a person's hair from all round: those of the turnaround's own cameras, else those asked for one by one."""
    stems = lambda n: [home / "head" / f"hair_{n}", *([home / f"{person}_hair_{NAMES[n]}"] if n in NAMES else [])]
    found = {n: next((p for s in stems(n) for p in (s.with_name(s.name + "_half.png"), s.with_name(s.name + ".png")) if p.is_file()), None) for n in ROUND}
    return {n: p for n, p in found.items() if p}


def look_round(head: Head, files: dict, cache: Path, find: callable, front=None) -> dict:
    """The pictures of the head from all round (`files`, by view), each with the sculpt laid under it and its hair found (`find`). `front`: what
    stands in for the front view."""
    files = {n: p for n, p in files.items() if n != "front" or front is None}
    find_, find = find, lambda head, shot: light(find_(head, shot))
    seen = {n: find(head, placed(head, p, cache / f"landmarks_{p.stem}.npz")) for n, p in files.items() if n not in FACELESS}
    size = float(np.median([s.shot.scale for s in seen.values()])) if seen else 5.0
    facing = {"front": front, **seen} if front else seen
    for n, other in FACELESS.items():
        if n in files and other in facing:
            keep = cache / f"placed_{files[n].stem}.npz"
            key = mark(head, files[n])
            if keep.is_file() and str(np.load(keep)["key"]) == key:
                d = np.load(keep)
                shot = replace(Portrait.behind(head, files[n], ROUND[n], size), q=d["q"], centre=d["centre"], scale=float(d["scale"]))
            else:
                shot = from_behind(head, files[n], ROUND[n], size, facing[other], find)
                np.savez(keep, key=key, q=shot.q, centre=shot.centre, scale=shot.scale)
            seen[n] = find(head, shot)
    for n, s in seen.items():
        s.name = n
    return seen


def light(seen):
    """Without the full picture, which nobody asks for again."""
    seen.shot = replace(seen.shot, image=seen.shot.image[:1, :1])
    return seen


def mark(head: Head, path: Path) -> str:
    return hashlib.sha256(b"2" + head.x[::97].tobytes() + path.name.encode() + str(path.stat().st_size).encode()).hexdigest()


def placed(head: Head, path: Path, cache: Path) -> Portrait:
    return Portrait.of(head, path, cache, turned=True)


def upper_rim(seen, down: int) -> np.ndarray:
    """Outline of hair and head together, pixels of the picture, down to work row `down`."""
    m = cv2.morphologyEx((seen.hair | seen.skull | seen.ears).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    found, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    p = max(found, key=len)[:, 0].astype(float)
    p = p[(p[:, 1] < down) & (p[:, 0] > 2) & (p[:, 0] < m.shape[1] - 3)]
    return (p + 0.5) / seen.f - 0.5 + np.array(seen.box[:2])


def from_behind(head: Head, path: Path, yaw: float, size: float, other, find) -> Portrait:
    """Lay the head under a picture without a face. The outline over the crown is the one seen from the opposite side; which way exactly the head
    is turned shows in the ear and the cheek that are still in sight."""
    x, ears = head.x, head.x[head.groups["ears"] > 0.5]
    low, centre = ears[:, 1].min(), ears.mean(0)
    shot = Portrait.behind(head, path, yaw, size)
    first = find(head, shot)
    right, high, _ = other.shot.turn
    c = other.shot.project(centre[None])[0]
    q = (upper_rim(other, int(other.to(np.array([[0, low, 0]]))[0, 1])) - c) / (other.shot.scale * 1e3)
    over = (centre + q[:, :1] * right - q[:, 1:] * high)[::7]
    shot = shot.against(over, upper_rim(first, int(first.to(np.array([[0, low, 0]]))[0, 1])))
    if abs(yaw) == 180:
        return shot
    now = find(head, shot)
    # Everything that is neither hair nor background is skin, down to the chin.
    lab = cv2.cvtColor((now.colour ** (1 / 2.2) * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    person = np.linalg.norm(lab - np.median(np.concatenate([lab[:6].reshape(-1, 3), lab[: len(lab) // 2, :4].reshape(-1, 3), lab[: len(lab) // 2, -4:].reshape(-1, 3)]), 0), axis=2) > 18
    skin = cv2.morphologyEx((person & ~now.hair).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) == 1
    into = ndimage.distance_transform_edt(~skin) / (now.shot.scale * now.f)
    outward = -np.sign(yaw)  # which way in the picture the face looks: left when the camera stands on her left
    ear = np.flatnonzero((head.groups["ears"] > 0.5) & (x[:, 0] * np.sign(yaw) > 0) & (now.shot.facing(head.n) > 0.1))[::5]
    face = np.flatnonzero((head.groups["hockey_mask"] > 0.5) & (x[:, 1] > low + 0.01) & (x[:, 1] < head.pivot("Head")[1] + 0.13))
    tree = cKDTree(upper_rim(now, int(now.to(np.array([[0, low, 0]]))[0, 1])))
    levels = np.linspace(low + 0.012, head.pivot("Head")[1] + 0.12, 14)

    # Steps in which each may change while searching: degrees, size, metres right and down, degrees; counted from ten so that all are of one size.
    steps = np.array([1.0, 0.01, 0.001, 0.001, 0.5])
    usual = np.log(size * 1e3)
    start = np.clip(now.shot.q[3], usual - ASTRAY[1], usual + ASTRAY[1])
    # Long hair hides ear and cheek from behind, and what is left in sight fits a head that is turned far too much and too large.
    most = np.array([ASTRAY[0], 0.0, 0.04, 0.04, 4.0]) / steps
    low_, high_ = 10 - most, 10 + most
    low_[1], high_[1] = 10 + (usual - ASTRAY[1] - 1e-4 - start) / steps[1], 10 + (usual + ASTRAY[1] + 1e-4 - start) / steps[1]

    def at(u):
        v = (u - 10) * steps
        turn = Rotation.from_euler("yx", [-(yaw + v[0]), v[4]], degrees=True).as_rotvec()
        return np.r_[turn, start + v[1], now.shot.q[4:6] + v[2:4] * now.shot.scale * 1e3, now.shot.q[6]]

    def miss(v):
        p, v = at(v), (v - 10) * steps
        work = lambda X: (Portrait.camera(p, X, shot.centre) - np.array(now.box[:2]) + 0.5) * now.f - 0.5
        a = now.read(into, work(x[ear]))[:, 0]
        u = work(x[face])
        edge = []
        for y in levels:
            k = np.abs(x[face, 1] - y) < 0.004
            row = int(np.clip(np.median(u[k, 1]), 0, len(skin) - 1))
            c = np.flatnonzero(skin[max(0, row - 1) : row + 2].any(0))
            edge.append(((u[k, 0] * outward).max() - (c * outward).max()) / (now.shot.scale * now.f) if len(c) and k.any() else 0.0)
        o = tree.query(Portrait.camera(p, over, shot.centre))[0] / now.shot.scale
        return np.r_[1.5 * a * np.sqrt(60 / max(1, len(ear))), np.array(edge) * np.sqrt(60 / max(1, len(edge))), 0.6 * o * np.sqrt(60 / len(o)), v[0] / 6, (start + v[1] - usual) / 0.01, v[4] / 2]

    best = min((least_squares(miss, [10 + turn, 10, 10, 10, 10], bounds=(low_, high_), loss="soft_l1", f_scale=2.0, diff_step=0.02, max_nfev=30) for turn in (-6.0, 0.0, 6.0)), key=lambda f: f.cost)
    at_end = np.minimum(best.x - low_, high_ - best.x)[[0, 1, 4]] < 0.05 * (high_ - low_)[[0, 1, 4]]
    if at_end.any():  # it only stopped where it had to: this picture does not say how it was taken, so it was taken as it should have been
        still = np.array([0.0, (usual - start) / steps[1], 0.0, 0.0, 0.0]) + 10
        loose = np.array([1e-3, 1e-3, *most[2:4], 1e-3])
        best = least_squares(miss, still, bounds=(still - loose, still + loose), loss="soft_l1", f_scale=2.0, diff_step=0.02, max_nfev=30)
    q = at(best.x)
    off, by = miss(best.x), (best.x - 10) * steps
    return replace(shot, q=q, scale=float(np.exp(q[3]) / 1e3), fit={**shot.fit, "pixels_a_mm": round(float(np.exp(q[3]) / 1e3), 2), "turn_deg": [round(float(by[4]), 1), round(float(-(yaw + by[0])), 1), 0.0], "ear_mm": round(float(np.abs(off[: len(ear)]).mean() / 1.5 / np.sqrt(60 / max(1, len(ear)))), 2)})


def work(seen, x: np.ndarray) -> np.ndarray:
    """Where points in space lie in a picture's work pixels, by its camera alone."""
    p = np.concatenate([Portrait.camera(seen.shot.q, x[i : i + 400000], seen.shot.centre) for i in range(0, len(x), 400000)])
    return (p - np.array(seen.box[:2]) + 0.5) * seen.f - 0.5


class Room:
    """The room hair fills, from pictures all round: a grid that holds how deep inside the hair each point is, metres, negative outside.

    Pictures made one by one do not hang their hair in quite the same place, so cutting away whatever any of them rules out leaves next to nothing.
    Instead one smooth, rounded outline is sought for every height that comes as near as possible to what all of them show there, left and right.
    The first pictures are locked: their outline is met exactly, and where that asks for more room than another picture has, the other gives way.
    Where two of the others see the same side and disagree, the one taken nearer the front is believed.
    Inside that outline, places where a picture shows skin, cloth or background are cut out, unless its hair hangs elsewhere at that height.
    In soft light what is dark lies deep: where hair is much darker than the rest, as beside the neck, its front is moved back."""

    CELL = 0.004
    TURNS = 4  # how many times an outline may swing in and out on its way round
    LOCK = 100.0  # what a locked picture counts for, against 1
    HOLE = 0.006  # half the width of the narrowest gap worth cutting out, metres
    SLACK = 0.004  # how far the edge of such a gap may be off
    LEAST = 0.008  # how deep hair is at the least wherever a locked picture shows it
    HOLLOW = 0.016  # how far back hair lies for each time it is 2.7 times darker, beyond half as bright as usual
    APART = 0.015  # two pictures whose outlines are further apart than this do not show the same hair there

    def __init__(self, head: Head, views: list, low: float, first: int = 1) -> None:
        self.head, self.views = head, views
        x = head.x
        top = x[(head.groups["head"] > 0.5) & (head.groups["skin_exterior"] > 0.5)][:, 1].max()
        mid = head.pivot("Head")
        lo, hi = np.array([mid[0] - 0.2, low, mid[2] - 0.21]), np.array([mid[0] + 0.2, top + 0.06, mid[2] + 0.15])
        self.lo, self.count = lo, np.ceil((hi - lo) / self.CELL).astype(int) + 1
        gx, gy, gz = (lo[c] + self.CELL * np.arange(self.count[c]) for c in range(3))
        P = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
        J, axis = len(gy), np.c_[np.full(len(gy), mid[0]), gy, np.full(len(gy), mid[2])]
        says, rows, there = np.full((len(views), len(P)), 0.05, np.float32), [], np.full((len(views), J), np.nan)
        shows = []  # where a locked picture shows hair: how deep inside its outline
        for i, v in enumerate(views):
            H, W = v.hair.shape
            mm = v.shot.scale * v.f * 1e3
            round_ = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            mass = cv2.morphologyEx(v.hair.astype(np.uint8), cv2.MORPH_OPEN, round_(max(1, int(round(1.5e-3 * mm)))))  # without single hairs
            body = self.body(v)
            # The outermost hair of each line of the picture.
            some = mass.any(1)
            ends_of = lambda m: (np.where(m.any(1), m.argmax(1), W), np.where(m.any(1), W - 1 - m[:, ::-1].argmax(1), -1))
            left, right = ends_of(mass)
            # And of the whole person: beyond that there is no hair either.
            person = cv2.erode((v.hair | v.skull | v.skin | v.ears).astype(np.uint8), round_(max(1, int(round(2.5e-3 * mm)))), borderValue=1)
            least, most = ends_of(person)
            if abs(v.shot.turn[2][1]) < 0.3:
                uv = work(v, axis)
                r = np.rint(uv[:, 1]).astype(int)
                for j in np.flatnonzero((r > 2) & (r < H - 3)):
                    there[i, j] = some[r[j]]
                    if not some[r[j]]:
                        continue
                    for edge, rim, sign in ((right[r[j]], most[r[j]], 1), (left[r[j]], least[r[j]], -1)):
                        next_ = edge + sign * int(round(3e-3 * mm))
                        if not 3 < next_ < W - 4:  # at the rim of the picture hair may go on
                            continue
                        n = sign * v.shot.turn[0]
                        # So it may where the body stands before it, but not further than the body. That is so on the far side of the head only: on the
                        # near side nothing stands before hair, and where it ends in the picture it ends.
                        hidden = body[r[j], next_] > -5 and n[0] * v.shot.turn[2][0] < -0.3
                        if hidden and not 3 < rim < W - 4:
                            continue
                        rows.append((i, j, np.arctan2(n[0], n[2]), sign * ((rim if hidden else edge) - uv[j, 0]) / mm + 0.5 / mm, hidden))
            # Gaps inside that outline, and the body where it is bare or clothed. A picture that is not locked may be a little off with it.
            c = np.arange(W)[None]
            hole = ((((c > left[:, None]) & (c < right[:, None])) | (body > -5)) & ~v.hair).astype(np.uint8)
            if i >= first:
                hole = cv2.morphologyEx(hole, cv2.MORPH_OPEN, round_(max(1, int(round(self.HOLE * mm)))))
                hole = cv2.erode(hole, round_(max(1, int(round(self.SLACK * mm)))), borderValue=1)
            far = ndimage.distance_transform_edt(1 - hole) - ndimage.distance_transform_edt(hole)
            uv = work(v, P)
            within = (uv[:, 0] > 1) & (uv[:, 0] < W - 2) & (uv[:, 1] > 1) & (uv[:, 1] < H - 2) & (P @ v.shot.turn[2] >= v.read(body, uv)[:, 0] - 0.001)
            says[i] = np.where(within, v.read(far, uv)[:, 0] / mm, 0.05)
            if i < first:
                line = np.floor(uv[:, 0] / mm / self.CELL).astype(np.int32)
                shows.append((np.where(within, v.read(ndimage.distance_transform_edt(np.pad(v.hair, 1, mode="edge"))[1:-1, 1:-1], uv)[:, 0] / mm, 0), line - line.min(), int(np.ptp(line)) + 1))
        i, j, turn, reach, atmost = (np.array(a) for a in zip(*rows))
        self.rows = i, j, turn, reach, atmost
        # A locked picture speaks alone where it can: another locked one only where that has nothing to say.
        told = {(b, round(float(np.sin(t)))) for a, b, t, m in zip(i, j, turn, atmost) if a == 0 and not m}
        weight = np.array([self.LOCK if a == 0 else (self.LOCK if (b, round(float(np.sin(t)))) not in told else 0.0) if a < first else 1.0 for a, b, t in zip(i, j, turn)])
        ahead = np.array([v.shot.turn[2][2] for v in views])[i]
        for b in np.flatnonzero((i >= first) & ~atmost):
            rival = (j == j[b]) & ~atmost & (i >= first) & (ahead > ahead[b] + 0.1) & (np.cos(turn - turn[b]) > 0.9)
            if rival.any() and np.abs(reach[rival] - reach[b]).min() > self.APART:
                weight[b] = 0.0
        n = np.arange(1, self.TURNS + 1)
        wave = lambda t: np.concatenate([np.ones((len(t), 1)), np.cos(t[:, None] * n), np.sin(t[:, None] * n)], 1)
        M = 2 * self.TURNS + 1
        turns = np.r_[0, n, n].astype(float)
        smooth = sparse.vstack([
            sparse.kron(sparse.identity(J), sparse.diags(np.where(turns > 1, 0.1 * turns**2, 0))),
            20.0 * sparse.kron(sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], (J - 2, J)), sparse.identity(M)),
            2.5 * sparse.kron(sparse.diags([1.0, -1.0], [0, 1], (J - 1, J)), sparse.identity(M))])
        read = sparse.csr_matrix((wave(turn).ravel(), (np.repeat(np.arange(len(j)), M), (j[:, None] * M + np.arange(M)).ravel())), (len(j), J * M))
        fair = np.ones(len(j))
        for _ in range(12):
            w = (np.where(atmost, 1.0, weight) * fair) ** 2
            c = splu((read.T @ sparse.diags(w) @ read + smooth.T @ smooth + 1e-6 * sparse.identity(J * M)).tocsc()).solve(read.T @ (w * reach))
            off = reach - read @ c
            # A picture that is far off the others here counts for less.
            fair = np.where((i < first) & ~atmost, 1.0, 1 / np.sqrt(1 + (off / 0.008) ** 2)) * (~atmost | (off < 0.001))
        c = c.reshape(J, M)
        t = np.arange(64) * 2 * np.pi / 64
        outline = c @ wave(t).T
        # Where the locked outline touches, a round lock must fit into the outline seen from everywhere else.
        for t0 in (np.pi / 2, -np.pi / 2):
            m = c @ wave(np.array([t0])).T
            slope = c @ np.r_[0, -n * np.sin(t0 * n), n * np.cos(t0 * n)]
            touch = m * np.array([[np.sin(t0), np.cos(t0)]]) + slope[:, None] * np.array([[np.cos(t0), -np.sin(t0)]])
            n0, r = np.array([np.sin(t0), np.cos(t0)]), 0.022
            outline = np.maximum(outline, (touch - r * n0) @ np.stack([np.sin(t), np.cos(t)]) + r)
        # What a picture shows between its outlines counts only at heights where these come near the ones agreed on.
        astray = np.zeros((len(views), J), bool)
        k = (i >= first) & ~atmost & (np.abs(off) > self.APART)
        astray[i[k], j[k]] = True
        astray = ndimage.binary_dilation(ndimage.binary_opening(astray, np.ones((1, 3))), np.ones((1, 5)))
        height = np.broadcast_to(np.arange(J)[None, :, None], self.count).ravel()
        says[astray[:, height]] = 0.05
        says = says.min(0)
        off *= 1e3
        self.gave = [round(float(np.sqrt((off[(i == a) & ~atmost] ** 2).mean())), 1) if ((i == a) & ~atmost).any() else None for a in range(len(views))]
        # No hair at heights where the first picture that can tell shows none, or most of the others.
        votes = np.nan_to_num(there[first:]).sum(0) / np.maximum(1, np.isfinite(there[first:]).sum(0)) if len(views) > first else np.zeros(J)
        any_ = votes
        for a in reversed(range(first)):
            any_ = np.where(np.isfinite(there[a]), there[a], any_)
        X = np.stack(np.meshgrid(gx - mid[0], gz - mid[2], indexing="ij"), -1).reshape(-1, 2) @ np.stack([np.sin(t), np.cos(t)])
        hull = np.stack([(outline[j] - X).min(1) if any_[j] >= 0.5 else np.full(len(X), -0.05) for j in range(J)], 1).reshape(len(gx), len(gz), J).transpose(0, 2, 1).ravel()
        deep = np.minimum(hull, says)
        near = head.patch((head.groups["skin_exterior"] > 0.5) & (x[:, 1] > low - 0.04) & (np.abs(x[:, 0]) < 0.27))
        self.gap, k = np.full(len(P), -0.05, np.float32), np.flatnonzero(hull > -0.012)
        self.gap[k] = np.concatenate([near.nearest(P[k[j : j + 40000]], 8)[2] for j in range(0, len(k), 40000)])
        # Wherever a locked picture shows hair there is some, at the place the others object to least.
        for inner, line, wide in shows:
            k = np.flatnonzero((inner > 0) & (self.gap > 0.003) & (hull > -0.01))
            best = np.full((J, wide), -1.0)
            np.maximum.at(best, (height[k], line[k]), deep[k])
            give = ndimage.gaussian_filter(ndimage.maximum_filter(np.where(best > -1, np.clip(self.LEAST - best, 0, 0.05), 0), 3), 1.0)
            deep[k] = np.maximum(deep[k], np.minimum(deep[k] + give[height[k], line[k]], inner[k]))
        self.gap, deep = self.gap.reshape(self.count), deep.reshape(self.count)
        self.finish(deep, P)
        on_skull = (self.gap.ravel() < 0.010) & (P[:, 1] > x[head.groups["ears"] > 0.5][:, 1].min())
        for i, v in enumerate(views):
            if v.shot.turn[2][2] < 0.5:
                continue
            back = v.read(self.hollow(v), work(v, P))[:, 0] * ~astray[i, height] * ~on_skull
            k = np.flatnonzero(back > 0.002)
            deep.reshape(-1)[k] = np.minimum(deep.reshape(-1)[k], self.buried(i, P[k]) - back[k])
        self.finish(deep, P)

    def finish(self, deep: np.ndarray, P: np.ndarray) -> None:
        # What hangs somewhere by itself is no hair of this head, only a place no picture could rule out.
        label, _ = ndimage.label((deep > 0) & (self.gap > 0.002))
        deep = np.where((label == np.bincount(label.ravel())[1:].argmax() + 1) | (deep <= 0), deep, -0.01)
        # From the outlines of single heights to the true distance, up and down too.
        edge = self.CELL * (ndimage.distance_transform_edt(deep > 0) - ndimage.distance_transform_edt(deep <= 0))
        near = 1.5 * self.CELL
        deep = np.where(np.abs(edge) < near, np.clip(deep, -near, near), edge)
        self.deep = ndimage.gaussian_filter(np.clip(deep, -0.03, 0.05), 0.9).astype(np.float32)
        self.out = np.stack([-ndimage.gaussian_filter(self.deep, 1.5, order=[int(c == a) for a in range(3)]) for c in range(3)], -1)
        solid = P[self.deep.ravel() > 0]
        self.front = {}
        for i, v in enumerate(self.views):
            # The face of the hair toward each camera, as a coarse depth picture.
            f = 0.5  # work pixels to cells of this picture
            H, W = (int(np.ceil(n * f)) for n in v.hair.shape)
            uv = np.rint(work(v, solid) * f).astype(int)
            k = (uv >= 0).all(1) & (uv < [W, H]).all(1)
            a = np.full((H, W), -9.0, np.float32)
            np.maximum.at(a, (uv[k, 1], uv[k, 0]), (solid[k] @ v.shot.turn[2]).astype(np.float32))
            self.front[i] = cv2.GaussianBlur(cv2.dilate(a, np.ones((5, 5), np.uint8)), (0, 0), 1.0), f

    def hollow(self, v) -> np.ndarray:
        """How far the front of the hair lies back at each work pixel, metres, from how dark it is there."""
        size = 4e-3 * v.shot.scale * v.f * 1e3
        on = cv2.erode(v.hair.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        tone = np.log(v.colour @ np.array([0.2126, 0.7152, 0.0722], np.float32) + 0.002)
        tone = cv2.GaussianBlur(tone * on, (0, 0), size) / np.maximum(cv2.GaussianBlur(on, (0, 0), size), 1e-3)
        usual = np.median(tone[on > 0])
        return self.HOLLOW * np.clip(usual - np.log(2.0) - tone, 0, 2.2).astype(np.float32) * on

    def body(self, v) -> np.ndarray:
        """How near the body comes to the camera of `v` at each work pixel; far away where there is none. Clothes add a little."""
        x, look = self.head.x, v.shot.turn[2]
        d = x @ look + 0.010 * ramp(self.head.pivot("Neck")[1] + 0.02, self.head.pivot("Neck")[1] - 0.03, x[:, 1])
        k = (v.shot.facing(self.head.n) > 0) & (self.head.groups["skin_exterior"] > 0.5) & (x[:, 1] > self.lo[1] - 0.05)
        return cover(work(v, x), self.head.quads[k[self.head.quads].all(1)], v.hair.shape, d)

    def slim(self) -> "Room":
        """Without the pictures it was made from."""
        self.views, self.front, self.head, self.rows = [], {}, None, None
        return self

    def ask(self, field: np.ndarray, p: np.ndarray, fill: float = -0.03) -> np.ndarray:
        g = ((p - self.lo) / self.CELL).T
        if field.ndim == 3:
            return ndimage.map_coordinates(field, g, order=1, cval=fill)
        return np.stack([ndimage.map_coordinates(field[..., c], g, order=1) for c in range(field.shape[-1])], -1)

    def inside(self, p: np.ndarray) -> np.ndarray:
        return self.ask(self.deep, p)

    def outward(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The way out of the hair, and how clear that is."""
        d = self.ask(self.out, p)
        size = np.linalg.norm(d, axis=1)
        return d / np.maximum(size, 1e-9)[:, None], ramp(0.25, 0.7, size / self.CELL)

    def buried(self, i: int, p: np.ndarray) -> np.ndarray:
        """How much hair lies between point and camera `i`, metres."""
        a, f = self.front[i]
        v = self.views[i]
        return np.clip(v.read(a, work(v, p) * f)[:, 0] - p @ v.shot.turn[2], 0, None)

    def thickness(self, keep: np.ndarray) -> np.ndarray:
        """How far hair stands off each point of the scalp, along its normal."""
        x, n = self.head.x[keep], self.head.n[keep]
        t = np.arange(0.002, 0.09, 0.002)
        deep = np.stack([self.inside(x + n * a) for a in t], 1) > 0
        first = np.where(deep[:, :5].any(1), deep[:, :5].argmax(1), 0)
        on = deep | (np.arange(len(t)) < first[:, None])
        end = np.where(on.all(1), len(t), (~on).argmax(1))
        out = np.zeros(len(self.head.x))
        out[keep] = np.where(deep[:, :5].any(1), 0.002 * end, 0.0)
        return out

    def agree(self) -> dict:
        """Millimetres between each picture's outline and the outline of the room as its camera would see it: middle and nine in ten."""
        solid = np.stack(np.nonzero(self.deep > 0), 1) * self.CELL + self.lo
        out = {}
        for v in self.views:
            mm = v.shot.scale * v.f
            H, W = v.hair.shape
            m = np.zeros((H, W), np.uint8)
            uv = np.rint(work(v, solid)).astype(int)
            k = (uv >= 0).all(1) & (uv < [W, H]).all(1)
            m[uv[k, 1], uv[k, 0]] = 1
            r = int(np.ceil(self.CELL * 1e3 * mm * 0.75))
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
            hidden = v.skin | ~cv2.erode(np.ones((H, W), np.uint8), np.ones((9, 9), np.uint8), borderValue=0).astype(bool)
            edge = v.hair & ~ndimage.binary_erosion(v.hair) & ~ndimage.binary_dilation(hidden, iterations=3)
            away = np.abs(ndimage.distance_transform_edt(m) - ndimage.distance_transform_edt(1 - m)) / mm
            out[getattr(v, "name", None) or len(out)] = np.percentile(away[edge], [50, 90]).round(1).tolist() if edge.sum() > 50 else None
        return out
