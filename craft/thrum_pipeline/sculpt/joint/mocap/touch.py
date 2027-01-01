"""A hand that comes to rest on her own body arrives there.

A film is read to a few centimetres in depth, and the filmed person's chest is not quite ours. So a hand that was laid on a heart ends up in the air in
front of it, or inside. Where a hand has come from somewhere else, faces the body, is near it and has nearly stopped, it is meant to touch. How near is near
depends: nobody holds a hand quite still and flat towards the chest without laying it there, so such a hand may be read a hand's breadth off, while one that is
half turned away or moves has to be close. Then the heel of the hand, the pads under the knuckles and the pad of every finger lie on what is under them, on this
body and in this picture, and arm and fingers do what is needed for it. What lies under the hand may be chest, face, hip, thigh or the other arm.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial import cKDTree

from .feet import tidy
from .rig import FINGERS, SIDES, Body
from .solve import D, Moves, Rows

NEAR, MORE = 0.050, (0.055, 0.030)  # metres off the body for any hand that faces it; so much more for one that is still, and for one that is flat towards it as well
CREEPS = 0.18  # metres a second over the skin under it: slower than that a hand that lay there still does
FLAT, STILL = (0.65, 0.90), (0.10, 0.04)  # how squarely the palm faces the skin (1 fully), and metres a second against it: from nothing to all of MORE
SLOW, LEAST, FAR, SAME = 0.20, 0.20, 0.10, 0.02  # metres a second at most, seconds, metres that the hand has come from, metres that its reading may change meanwhile
TOGETHER = 5.0  # degrees between two fingers that lie side by side
GAP = -0.001  # metres between the lowest skin of a pad and the skin under it: cloth is thin and flesh gives way
SOFT = 0.002
LEAVES, BRAKE = 0.70, 8.0  # seconds before and after a touch in which the film still says how far off the hand is, and how much a hand can be braked or sped up, metres a second every second
LOOSE = 0.010  # metres to which a hand keeps to what the film says of that
SLIDES = 0.045  # metres along an arm or a leg by which a touched spot may give way on somebody of other lengths


def swell(u):
    """From 0 to 1, starting and ending gently."""
    u = u.clip(0, 1)
    return u * u * (3 - 2 * u)


class Touch:
    def __init__(self, body: Body, m: Moves) -> None:
        self.body, self.m = body, m
        lead = np.array([body.names[i] for i in body.j[np.arange(len(body.v)), body.w.argmax(1)]])
        starts = np.char.startswith
        self.pads, self.group, self.core = {}, {}, {}
        for s in SIDES:
            palm, across, along = body.axes[s + "palm"]
            faces = body.n @ palm
            at = body.v - body.pivot[body.at[s + "Hand"]]
            long = np.linalg.norm(body.pivot[body.at[s + "HandMiddle1"]] - body.pivot[body.at[s + "Hand"]])
            hand, far = lead == s + "Hand", at @ along / long
            groups = [hand & (faces > 0.55) & (far > 0.05) & (far < 0.50), (hand | starts(lead, s + "HandMiddle1") | starts(lead, s + "HandIndex1") | starts(lead, s + "HandRing1")) & (faces > 0.55) & (far > 0.72) & (far < 1.15)]
            for f in FINGERS:
                a, b = body.pivot[body.at[f"{s}Hand{f}3"]], body.pivot[body.at[f"{s}Hand{f}4"]]
                along_f = (body.v - a) @ (b - a) / max(1e-9, float((b - a) @ (b - a)))
                groups.append((starts(lead, f"{s}Hand{f}3") | starts(lead, f"{s}Hand{f}4")) & (faces > (0.45 if f != "Thumb" else 0.1)) & (along_f > 0.25))
            idx = [np.flatnonzero(g) for g in groups]
            idx = [i[:: max(1, len(i) // 14)] for i in idx]
            self.pads[s] = np.concatenate(idx)
            self.group[s] = np.concatenate([np.full(len(i), k) for k, i in enumerate(idx)])
            self.core[s] = np.flatnonzero(~starts(lead, s + "Hand") & ~starts(lead, s + "ForeArm") & ~starts(lead, s + "Arm") & ~starts(lead, s + "Shoulder"))
        # How wide each finger is where it lies beside the next one.
        self.wide = {}
        for s in SIDES:
            across = body.axes[s + "palm"][1]
            for f in FINGERS[1:]:
                a, b = (body.pivot[body.at[f"{s}Hand{f}{k}"]] for k in (3, 4))
                along_f = (b - a) / np.linalg.norm(b - a)
                q = body.v[lead == f"{s}Hand{f}3"]
                self.wide[s + f] = float(np.ptp(q @ (across - (across @ along_f) * along_f)))
        self.on: dict[str, np.ndarray] = {}
        self.off: dict[str, np.ndarray] = {}  # metres that each hand is off her body before and after a touch, by the film
        self.spots: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []  # hand, how much in every picture, skin under each group of pads, how far beside it

    def under(self, x: np.ndarray, n: np.ndarray, s: str, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For every pad point in these pictures the skin under it, and how far off it is along the way that skin faces."""
        pads, core = self.pads[s], self.core[s]
        c, d = np.zeros((len(frames), len(pads)), int), np.zeros((len(frames), len(pads)))
        for k, f in enumerate(frames):
            i = core[cKDTree(x[f, core]).query(x[f, pads])[1]]
            c[k], d[k] = i, ((x[f, pads] - x[f, i]) * n[f, i]).sum(1)
        return c, d

    def find(self, p: dict, fps: float, always: bool = False) -> dict[str, list]:
        """When each hand touches. `always`: a loop, in which a hand may lie somewhere without ever having come there."""
        x, n = (q.numpy() for q in self.m.skin(p))
        P, G, at = p["P"].numpy(), p["G"].numpy(), self.body.at
        F, out, self.fps = len(x), {}, float(fps)
        for s in SIDES:
            mid = x[:, self.pads[s][self.group[s] < 2]].mean(1)
            seen = np.arange(0, F, max(1, int(fps / 30)))
            c, d = self.under(x, n, s, seen)
            palm = self.group[s] < 2
            off = np.interp(np.arange(F), seen, np.median(d[:, palm], 1))
            facing = np.interp(np.arange(F), seen, np.einsum("fnc,fc->fn", n[seen[:, None], c][:, palm], G[seen, at[s + "Hand"]] @ self.body.axes[s + "palm"][0]).mean(1))
            # Against whatever is under it, for that moves too: a chest that breathes, thighs that stay while the back bends forward over them.
            bones = np.array([np.bincount(self.body.j[k[palm], self.body.w[k[palm]].argmax(1)]).argmax() for k in c])
            bones = bones[np.abs(np.arange(F)[:, None] - seen[None]).argmin(1)]
            local = np.zeros((F, 3))
            speed = np.zeros(F)
            for q in np.unique(bones):
                own = gaussian_filter1d(np.einsum("fba,fb->fa", G[:, q], mid - P[:, q]), 0.03 * fps, axis=0, mode="nearest")
                k = bones == q
                speed[k] = np.linalg.norm(np.gradient(own, 1 / fps, axis=0), axis=1)[k]
                local[k] = own[k] + self.body.pivot[q]
            low = np.degrees(np.arccos(np.clip((P[:, at[s + "ForeArm"], 1] - P[:, at[s + "Hand"], 1]) / np.linalg.norm(P[:, at[s + "ForeArm"]] - P[:, at[s + "Hand"]], axis=1), -1, 1)))
            # A hand that keeps to one spot of a chest that breathes lies on it: nobody holds a hand that still in the air before her. How far off it seems to be, and
            # which way the palm looks, is what a film from the front shows worst.
            still = ((STILL[0] - speed) / (STILL[0] - STILL[1])).clip(0, 1)
            may = (facing < -0.35 + 0.20 * still) & (speed < SLOW) & (low > 38)  # a hanging arm touches a thigh by chance only
            near = NEAR + still * (MORE[0] + MORE[1] * ((-facing - FLAT[0]) / (FLAT[1] - FLAT[0])).clip(0, 1))
            on = tidy((may & (off < near))[:, None], int(0.15 * fps), int(LEAST * fps))[:, 0]
            # What the reading is off by does not change while the hand lies there: as long as it stays the same, she still touches.
            e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
            for a, b in zip(e[::2], e[1::2]):
                known = np.median(off[a:b])
                same = (may & (np.abs(off - known) < SAME)) | ((speed < CREEPS) & (low > 38) & (off < NEAR + sum(MORE)))  # or while it hardly moves over what is under it
                while a > 0 and same[a - 1]:
                    a -= 1
                while b < F and same[b]:
                    b += 1
                on[a:b] = True
            on = tidy(on[:, None], int(0.25 * fps), 1)[:, 0]
            e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
            for a, b in zip(e[::2], e[1::2]):
                before, after = local[max(0, a - int(1.2 * fps)) : a + 1], local[b - 1 : b + int(1.2 * fps)]
                came = max(np.linalg.norm(before - local[a], axis=1).max(), np.linalg.norm(after - local[b - 1], axis=1).max())
                if came < FAR and not always:
                    on[a:b] = False
            self.on[s], self.off[s] = on, np.zeros(F)
            e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
            if len(e):
                # While she touched, the reading was off by so much. It does not become right at one stroke when she lets go.
                gone, near = distance_transform_edt(~on, return_indices=True)
                was = np.zeros(F)
                for a, b in zip(e[::2], e[1::2]):
                    was[a:b] = np.median(off[a:b])
                self.off[s] = np.clip(off - was[near[0]] * (1 - swell(gone / fps / LEAVES)), 0, None)
            for a, b in zip(e[::2], e[1::2]):
                k = (seen >= a) & (seen < b)
                what = self.body.names[int(np.bincount(self.body.j[c[k][:, palm].ravel(), 0]).argmax())] if k.any() else "?"
                out.setdefault(s.lower(), []).append(dict(start=round(a / fps, 2), end=round(b / fps, 2), on=what, off_mm=round(float(np.median(off[a:b]) * 1000))))
        return out

    @property
    def along(self) -> torch.Tensor:
        """For every bone of an arm or a leg the way it goes, at rest; nothing for the others."""
        if not hasattr(self, "_along"):
            self._along = torch.zeros(len(self.body.names), 3, dtype=D)
            for i, n in enumerate(self.body.names):
                limb = n.split("Twist")[0]
                if limb.endswith(("Arm", "Leg")) and limb in self.body.axes:
                    self._along[i] = torch.as_tensor(self.body.axes[limb][2], dtype=D)
        return self._along

    def keep(self, p: dict, at: np.ndarray, fps: float) -> dict[str, list]:
        """What is touched in a film, for a clip on other lengths. With a shorter arm the same angles take the hand to another place, but a hand that was laid on the
        heart belongs on the heart: so each group of pads remembers the skin it lay on. `at`: which picture of the film every picture of the clip is; fps of the film."""
        found = self.find(p, fps)
        self.fps = float(fps / max(1e-6, np.median(np.diff(at))))  # of the clip
        x, n = (q.numpy() for q in self.m.skin(p))
        G, lead = p["G"].numpy(), self.m.j[np.arange(len(self.m.v)), self.m.w.argmax(1)].numpy()
        self.spots = []
        for s in SIDES:
            on = self.on[s]
            e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
            for a, b in zip(e[::2], e[1::2]):
                X = np.stack([x[a:b][:, self.pads[s][self.group[s] == k]].mean(1) for k in range(7)], 1)
                f = int(np.linalg.norm(X - np.median(X, 0), axis=2).sum(1).argmin())  # the picture in which she lies there as she mostly does
                v = self.core[s][cKDTree(x[a + f, self.core[s]]).query(X[f])[1]]
                d = X[f] - x[a + f, v]
                d -= (d * n[a + f, v]).sum(1, keepdims=True) * n[a + f, v]
                # Comes and goes within a tenth of a second.
                inside = ((np.minimum(at - a, b - 1 - at) / fps + 0.02) / 0.10).clip(0, 1)
                # Fingers that point the same way in the film, seen from above the hand, lie side by side.
                P, at_ = p["P"][a + f].numpy(), self.body.at
                ways = np.stack([P[at_[f"{s}Hand{k}4"]] - P[at_[f"{s}Hand{k}1"]] for k in FINGERS[1:]])
                up = G[a + f, at_[s + "Hand"]] @ self.body.axes[s + "palm"][0]
                ways -= (ways @ up)[:, None] * up
                ways /= np.linalg.norm(ways, axis=1, keepdims=True)
                side = np.degrees(np.arccos((ways[1:] * ways[:-1]).sum(1).clip(-1, 1))) < TOGETHER
                self.spots.append((s, inside * inside * (3 - 2 * inside), v, np.einsum("nba,nb->na", G[a + f, lead[v]], d), side))
            self.on[s] = np.interp(at, np.arange(len(on)), on.astype(float)) > 0.5
            self.off[s] = np.interp(at, np.arange(len(on)), self.off[s])
        return found

    def eases(self, pick: np.ndarray) -> np.ndarray:
        """By how many metres each hand may lie deeper in her skin than others do (pictures × sides): any while it touches, and before and after that less and less, so that nothing is thrown out at one stroke."""
        gone = np.stack([distance_transform_edt(~self.on[s])[pick] / self.fps if self.on[s].any() else np.full(len(pick), 9.0) for s in SIDES], 1)
        return np.where(gone == 0, 1.0, 0.025 * (1 - swell(gone / 0.4)))

    @property
    def any(self) -> bool:
        return any(on.any() for on in self.on.values())

    def arm(self, s: str) -> list[int]:
        """The unknowns of this arm that may give way for a touch."""
        return [k for n, k in self.m.slot.items() if n.startswith((s + "Shoulder", s + "Arm", s + "ForeArm", s + "Hand")) or any(n.startswith(s + f) for f in FINGERS)]

    def rows(self, R: Rows, p: dict, pick: np.ndarray, weight: float, shared: int, sigma: float = 0.0025) -> dict:
        """The lowest skin of every pad on the skin under it. `pick`: which picture of the clip each of these is."""
        x, n = p.get("skin") or self.m.skin(p)
        T, off = torch.as_tensor, []
        for s, on in self.on.items():
            if not on.any():
                continue
            # A hand neither lands nor leaves at one stroke: before and after a touch it is as far off as the film has it, and only so far as it may be by then.
            gone = distance_transform_edt(~on)[pick] / self.fps
            f = np.flatnonzero(gone < LEAVES)
            if not len(f):
                continue
            past = T(gone[f])[:, None]
            most = 0.5 * BRAKE * past**2
            lets = torch.minimum(most, T(self.off[s][pick[f]])[:, None])
            i, g = self.pads[s], torch.nn.functional.one_hot(T(self.group[s]), 7).to(D)
            c, d = self.under(x.numpy(), n.numpy(), s, f)
            ff = T(f)[:, None].expand(-1, len(i))
            _, Ja, _ = self.m.rows(p, ff, self.m.v[T(i)][None].expand(len(f), -1, -1), self.m.j[T(i)][None].expand(len(f), -1, -1), self.m.w[T(i)][None].expand(len(f), -1, -1))
            _, Jb, _ = self.m.rows(p, ff, self.m.v[T(c)], self.m.j[T(c)], self.m.w[T(c)])
            N = n[ff, T(c)]
            share = torch.zeros(len(f), len(i), dtype=D)
            for k in range(7):
                q = self.group[s] == k
                share[:, q] = torch.softmax(-T(d)[:, q] / SOFT, 1)
            r = (share * T(d)) @ g - GAP - lets
            A = torch.einsum("fn,fnkc,fnc,ng->fgk", share, Ja - Jb, N, g)
            # The trunk does not come to meet the hand.
            stay = torch.ones(A.shape[-1], dtype=D)
            stay[[k for k in range(A.shape[-1]) if k not in set(self.arm(s))]] = 0
            touches = past == 0
            w = torch.where(touches | (r + lets > most), 1 / sigma**2, (1 - swell(past / LEAVES)) / LOOSE**2).expand(-1, 7).clone() * weight
            w[:, 2:] *= torch.where(touches[:, 0], 0.3, 0.1)[:, None]  # fingers follow
            R.add("touch", r, A * stay, w, None, T(f))
            off.append(float(r[touches[:, 0], :2].abs().mean() * 1000) if touches.any() else 0.0)
        aside = [self._place(R, p, x, n, spot, pick, weight, shared) for spot in self.spots]
        aside = {"place_mm": round(max(q for q in aside if q is not None), 1)} if any(q is not None for q in aside) else {}
        return aside | {"touch_mm": round(max(off), 1)} if off else {}

    def _place(self, R: Rows, p: dict, x: torch.Tensor, n: torch.Tensor, spot: tuple, pick: np.ndarray, weight: float, shared: int, sigma: float = 0.005) -> float | None:
        """Every group of pads over the spot of skin on which it lay in the film; along the skin only, how near is another rule's business."""
        s, much, v, beside, side = spot
        f = np.flatnonzero(much[pick] > 0.01)
        if not len(f):
            return None
        T, i, F = torch.as_tensor, self.pads[s], len(f)
        ff = T(f)[:, None].expand(-1, len(i))
        g = torch.nn.functional.one_hot(T(self.group[s]), 7).to(D)
        g = g / g.sum(0)
        _, Ja, _ = self.m.rows(p, ff, self.m.v[T(i)][None].expand(F, -1, -1), self.m.j[T(i)][None].expand(F, -1, -1), self.m.w[T(i)][None].expand(F, -1, -1))
        f7 = T(f)[:, None].expand(-1, 7)
        c = T(v)[None].expand(F, -1)
        _, Jb, _ = self.m.rows(p, f7, self.m.v[c], self.m.j[c], self.m.w[c])
        lead = self.m.j[torch.arange(len(self.m.v)), self.m.w.argmax(1)][T(v)]
        want = x[f7, c] + torch.einsum("fnab,nb->fna", p["G"][f7, lead], T(beside))
        d = torch.einsum("fnc,ng->fgc", x[ff, T(i)], g) - want
        N = n[f7, c]
        flat = torch.eye(3, dtype=D) - N[..., :, None] * N[..., None, :]
        J = torch.einsum("fnkc,ng->fgkc", Ja, g) - Jb
        stay = torch.ones(J.shape[2], dtype=D)
        stay[[k for k in range(J.shape[2]) if k not in set(self.arm(s))]] = 0
        # Along an arm or a leg the spot gives way by a few centimetres: whoever has shorter arms than the person in the film lays her hands higher up on her thighs.
        a = torch.einsum("fgab,gb->fga", p["G"][f7, lead], self.along[lead])
        flat = (torch.eye(3, dtype=D) - (1 - sigma / SLIDES) * a[..., :, None] * a[..., None, :]) @ flat
        r = torch.einsum("fgab,fgb->fga", flat, d)
        A = torch.einsum("fgab,fgkb->fgak", flat, J) * stay
        w = (weight / sigma**2 * T(much[pick][f])[:, None] * torch.tensor([1.0, 1.0, 0.1, 0.2, 0.2, 0.2, 0.2], dtype=D))[..., None].expand(-1, -1, 3)
        R.add("place", r.reshape(F, 21), A.reshape(F, 21, -1), w.reshape(F, 21), None, T(f))
        if side.any():
            names, at_ = [f"{s}Hand{k}" for k in FINGERS[1:]], self.body.at
            x3, j3 = self.m.pivot[[at_[k + "3"] for k in names]], T([at_[k + "2"] for k in names])
            X, Jx, _ = self.m.rows(p, T(f)[:, None].expand(-1, 4), x3[None].expand(F, -1, -1), j3[None, :, None].expand(F, -1, 1), torch.ones(F, 4, 1, dtype=D))
            across = p["G"][T(f), at_[s + "Hand"]] @ T(self.body.axes[s + "palm"][1])
            far = torch.einsum("fgc,fc->fg", X[:, 1:] - X[:, :-1], across)
            sign = torch.sign(far.median())
            want = T([0.5 * (self.wide[a[: len(s)] + a[len(s) + 4 :]] + self.wide[b[: len(s)] + b[len(s) + 4 :]]) for a, b in zip(names[:-1], names[1:])])
            only = torch.zeros(Jx.shape[2], dtype=D)
            only[[k for n_, k in self.m.slot.items() if n_.startswith(tuple(s + q for q in FINGERS)) and "spread" in n_]] = 1
            Js = sign * torch.einsum("fgkc,fc->fgk", Jx[:, 1:] - Jx[:, :-1], across) * only
            R.add("fingers", sign * far - want, Js, (weight / 0.0015**2 * T(much[pick][f])[:, None] * T(side.astype(float))).expand(F, 3), None, T(f))
        return float(r[:, :2].norm(dim=2).mean() * 1000)
