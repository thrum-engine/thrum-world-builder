"""Wear a packed outfit through a walk and a wind, and measure it against the skin that is drawn.

    python -m thrum_pipeline.sculpt.joint.clothing.check ciara workspace/joint/ciara2 --tag v6
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from ....contract import ROOT
from . import pack, sew
from .body import CACHE, Form, normals

PACKED = ROOT / "web/public/lab/clothing"
TYPE = {"f4": "<f4", "u4": "<u4", "u2": "<u2", "u1": "<u1"}


def opened(folder: Path) -> tuple[dict, dict[str, np.ndarray]]:
    head = json.loads((folder / "outfit.json").read_text())
    return head, pack.loosen(head, (folder / "outfit.bin").read_bytes())


def play(folder: Path, poses: np.ndarray, frames: list[dict], dt: float = 1 / 60, **more) -> tuple[dict, dict[str, np.ndarray]]:
    with tempfile.TemporaryDirectory(prefix="thrum-clothing-") as tmp:
        t = Path(tmp)
        (t / "job.bin").write_bytes(poses.astype("<f4").tobytes())
        (t / "job.json").write_text(json.dumps({"arrays": {"poses": {"type": "f4", "offset": 0, "count": poses.size}}, "frames": frames, "dt": dt} | more))
        done = subprocess.run(["node", str(sew.LAB / "wear.mjs"), str(folder), *(str(t / f) for f in ("job.json", "job.bin", "out.json", "out.bin"))], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"The outfit stopped: {done.stderr[-2000:]}")
        head, blob = json.loads((t / "out.json").read_text()), (t / "out.bin").read_bytes()
    return head, {k: np.frombuffer(blob, "<f4", a["count"], a["offset"]) for k, a in head["arrays"].items()}


class Skin:
    """The drawn skin in any pose, with what the clothes press into it."""

    def __init__(self, form: Form, points: np.ndarray) -> None:
        self.form, self.points = form, points
        amid = form.top["amid"]
        self.amid, self.many = np.where(amid >= 0, amid, 0), (amid >= 0)
        self.w = form.weight / form.weight.sum(1, keepdims=True)
        self.base = int(form.top["base_quads"].max()) + 1

    def at(self, J: np.ndarray, dent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = self.form
        M = np.einsum("nk,nkij->nij", self.w, J[f.bone])
        x = np.einsum("nij,nj->ni", M[:, :3, :3], f.x) + M[:, :3, 3]
        n = self.normals(x)
        d = np.zeros(self.base)
        d[self.points] = dent
        d = np.where(self.many, d[self.amid], 0).sum(1) / self.many.sum(1)
        x = x - n * d[:, None]
        return x, self.normals(x)

    def normals(self, x: np.ndarray) -> np.ndarray:
        return normals(x, self.form.quads)


def depth(p: np.ndarray, x: np.ndarray, n: np.ndarray, tris: np.ndarray, of: list[np.ndarray], tree: cKDTree) -> np.ndarray:
    """Signed distance of points to the drawn skin, below zero inside. `of`: the triangles around each skin point."""
    d, j = tree.query(p, k=3)
    best = np.full(len(p), np.inf)
    sign = np.ones(len(p))
    for c in range(3):
        T = tris[of[j[:, c]]]  # (points, up to 8, 3)
        a, b, e = x[T[:, :, 0]], x[T[:, :, 1]], x[T[:, :, 2]]
        q = closest(p[:, None], a, b, e)
        v = p[:, None] - q
        l = np.linalg.norm(v, axis=2)
        k = l.argmin(1)
        r = np.arange(len(p))
        g = np.cross(b[r, k] - a[r, k], e[r, k] - a[r, k])
        nearer = l[r, k] < best
        best = np.where(nearer, l[r, k], best)
        side = np.sign((v[r, k] * (n[T[r, k]].sum(1))).sum(1))
        sign = np.where(nearer, np.where(side == 0, 1, side), sign)
        del g
    return best * sign


class Wrap:
    """How many times the skin closes around a point: about 1 inside, 0 outside, 2 where two parts overlap (after Barill and others 2018).

    The nearest skin alone cannot tell which side a point is on where that skin is folded, as in the crook of a bent elbow."""

    def __init__(self, x: np.ndarray, quads: np.ndarray, leaf: int = 32) -> None:
        self.tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        c = x[self.tris].mean(1)
        groups = [np.arange(len(c))]
        while len(groups[0]) > leaf:  # halve along the longest side, which keeps every group the same size
            groups = [h for g in groups for h in np.array_split(g[np.argsort(c[g, np.ptp(c[g], axis=0).argmax()], kind="stable")], 2)]
        most = max(map(len, groups))
        self.groups = np.stack([np.r_[g, np.full(most - len(g), -1)] for g in groups])

    def at(self, x: np.ndarray) -> "Wrap":
        t = np.concatenate([x[self.tris], np.zeros((1, 3, 3))])  # the last one is empty and adds nothing
        self.t = t[self.groups].astype(np.float32)  # (groups, triangles, 3, 3)
        area = 0.5 * np.cross(self.t[:, :, 1] - self.t[:, :, 0], self.t[:, :, 2] - self.t[:, :, 0])
        size = np.linalg.norm(area, axis=2)
        self.push = area.sum(1)
        self.c = (self.t.mean(2) * size[..., None]).sum(1) / size.sum(1)[:, None]
        self.reach = np.where(self.groups[..., None] >= 0, np.linalg.norm(self.t - self.c[:, None, None], axis=3), 0).max((1, 2))
        return self

    def __call__(self, p: np.ndarray) -> np.ndarray:
        out = np.zeros(len(p))
        dot = lambda u, w: np.einsum("...j,...j->...", u, w)
        for i in range(0, len(p), 512):
            q = p[i : i + 512].astype(np.float32)
            r = self.c[None] - q[:, None]
            l = np.linalg.norm(r, axis=2)
            near = l < 2.5 * self.reach
            out[i : i + 512] = np.where(near, 0, dot(r, self.push[None]) / np.maximum(l, 1e-9) ** 3).sum(1) / (4 * np.pi)
            a, g = np.nonzero(near)
            for s in range(0, len(a), 4096):
                k, v = a[s : s + 4096], self.t[g[s : s + 4096]] - q[a[s : s + 4096], None, None]
                n = np.linalg.norm(v, axis=3)
                A, B, C = v[:, :, 0], v[:, :, 1], v[:, :, 2]
                turn = 2 * np.arctan2(dot(A, np.cross(B, C)), n.prod(2) + dot(A, B) * n[:, :, 2] + dot(B, C) * n[:, :, 0] + dot(C, A) * n[:, :, 1])
                turn[self.groups[g[s : s + 4096]] < 0] = 0
                np.add.at(out, i + k, turn.sum(1) / (4 * np.pi))
        return out


def closest(p, a, b, c):
    """The nearest point of a triangle (Ericson, Real-Time Collision Detection)."""
    ab, ac, ap = b - a, c - a, p - a
    dot = lambda u, v: (u * v).sum(-1)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    d3, d4 = dot(ab, p - b), dot(ac, p - b)
    d5, d6 = dot(ab, p - c), dot(ac, p - c)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    s = np.maximum(va + vb + vc, 1e-30)
    out = a + ab * (vb / s)[..., None] + ac * (vc / s)[..., None]
    put = lambda m, v: np.where(m[..., None], v, out)
    out = put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), b + (c - b) * ((d4 - d3) / np.maximum(d4 - d3 + d5 - d6, 1e-30))[..., None])
    out = put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * (d2 / np.maximum(d2 - d6, 1e-30))[..., None])
    out = put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * (d1 / np.maximum(d1 - d3, 1e-30))[..., None])
    out = put((d6 >= 0) & (d5 <= d6), c)
    out = put((d3 >= 0) & (d4 <= d3), b)
    return put((d1 <= 0) & (d2 <= 0), a)


def around(tris: np.ndarray, n: int, most: int = 8) -> np.ndarray:
    v, t = tris.ravel(), np.repeat(np.arange(len(tris)), 3)
    o = np.argsort(v, kind="stable")
    v, t = v[o], t[o]
    start = np.searchsorted(v, np.arange(n))
    out = np.zeros((n, most), np.int64)
    at = np.arange(len(v)) - start[v]
    ok = at < most
    out[:] = t[np.minimum(start, len(t) - 1)][:, None]
    out[v[ok], at[ok]] = t[ok]
    return out


SINK = 0.012  # as in web/lab/clothing.js: how far the page draws skin back where cloth hides it
PARTS = ("stand", "walk", "walk in wind", "strong wind")


def movements(form: Form, joints: int, frames: int = 12) -> tuple[np.ndarray, dict[str, list[dict]]]:
    """Every pose needed, and for each part the poses in order with the wind that blows, the last ones marked to be kept."""
    idle, walk = sew.poses(form, "Idle", 0), sew.poses(form, "Walk", 0)
    size = 16 * joints
    ni, nw = len(idle) // size, len(walk) // size
    # Eases from standing into the walk by blending the matrices, which is what a cross-fade nearly does over a third of a second.
    fade = np.concatenate([(idle[(f * size) : (f + 1) * size] * (1 - u) + walk[(f % (nw - 1)) * size : (f % (nw - 1) + 1) * size] * u) for f in range(24) for u in [(f + 1) / 24]])
    stand, ease = [f for f in range(60)], [ni + nw + f for f in range(24)]
    walking = lambda sec: [ni + (f + 24) % (nw - 1) for f in range(int(60 * sec))]
    out = {}
    for name, order, wind in (("stand", stand + stand, None), ("walk", stand + ease + walking(4), None), ("walk in wind", stand + ease + walking(4), [3.5, 0.0, -4.5]), ("strong wind", stand + stand + stand, [-2.0, 0.3, -8.5])):
        every = 5 if name == "stand" else 11  # 11 frames apart, so that no part of the stride is left out
        kept = {len(order) - 1 - every * k for k in range(frames)}
        out[name] = [{"pose": p, "wind": wind if i >= 60 or name == "strong wind" else None, "keep": i in kept} for i, p in enumerate(order)]
    return np.concatenate([idle, walk, fade]), out


def check(form: Form, folder: Path, only: list[str], flesh: str | None = None) -> dict:
    head, a = opened(folder)
    skin = Skin(form, a["skinPoint"].astype(np.int64))
    poses, frames = movements(form, head["joints"])
    J = poses.reshape(-1, head["joints"], 4, 4).transpose(0, 1, 3, 2).astype(float)
    parts = {}
    for name in only:
        info, got = play(folder, poses, frames[name], **({"flesh": flesh} if flesh else {}))
        parts[name] = measure(form, skin, head, a, J, [f["pose"] for f in frames[name] if f["keep"]], got) | {"ms": info["ms"]}
    return {"character": head["character"], "points": head["points"], "triangles": int((a["tri"].size) // 12 + a["taut"].size // 16), "skin_points": head["skin"], "soft_body": bool(flesh), "parts": parts}


def drawn(head: dict, a: dict, at: np.ndarray) -> list[np.ndarray]:
    """Cloth as it is drawn, garment by garment: each triangle split in four, points mixed from the solver's."""
    return [(at[a[f"{g['name']}.mix"].reshape(-1, 8).astype(np.int64)] * (a[f"{g['name']}.share"].reshape(-1, 8) / 65535.0)[:, :, None]).sum(1) for g in head["garments"]]


def through(under: np.ndarray, over: np.ndarray, tris: np.ndarray, rim: np.ndarray, centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which points of a garment beneath the one above covers, and which of those stand out through it."""
    n = np.zeros_like(over)
    f = np.cross(over[tris[:, 1]] - over[tris[:, 0]], over[tris[:, 2]] - over[tris[:, 0]])
    for k in range(3):
        np.add.at(n, tris[:, k], f)
    n /= np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))
    away = over - np.c_[np.full(len(over), centre[0]), over[:, 1], np.full(len(over), centre[2])]
    n *= np.where((n * away).sum(1) < 0, -1, 1)[:, None]
    d, j = cKDTree(over).query(under)
    near = (d < 0.05) & ~rim[j]
    v = under - over[j]
    high = (v * n[j]).sum(1)
    side = np.linalg.norm(v - n[j] * high[:, None], axis=1)
    beneath = near & (side < 0.012)
    return beneath, beneath & (high > 0.0005)


def measure(form: Form, skin: Skin, head: dict, a: dict, J: np.ndarray, shown: list[int], got: dict) -> dict:
    n = head["points"]
    at, dent = got["at"].reshape(len(shown), n, 4)[:, :, :3].astype(float), got["dent"].reshape(len(shown), -1)
    soft = got["skin"].reshape(len(shown), -1, 4)[:, :, :3].astype(float) if "skin" in got else None
    # The soft body is measured on the model's own points, which lie on the drawn surface; the plain one on the drawn surface itself.
    count, quads = (skin.base, form.top["base_quads"]) if soft is not None else (len(form.x), form.quads)
    tris = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    ids = np.flatnonzero(~form.top["cavity"][:count])  # the skin must stay closed, or points beyond an edge look as if they were inside
    around_, wrap = around(tris, count)[ids], Wrap(form.x[: skin.base], form.top["base_quads"])
    limb = form.held("ForeArm", "Hand")[:count] > 0.5  # these push with rounded shapes, not with their skin, so they are counted apart
    veil = got["veil"].reshape(len(shown), -1).astype(float)
    amid = form.top["amid"][:count]
    names = [g["name"] for g in head["garments"]]
    lead = np.concatenate([a[f"{g}.mix"].reshape(-1, 8)[np.arange(len(a[f"{g}.mix"]) // 8), a[f"{g}.share"].reshape(-1, 8).argmax(1)] for g in names]).astype(np.int64)
    taut = np.unique(a["taut"].reshape(-1, 16)[:, :3])
    touch, holds = a["touch"].reshape(-1, 4), got["hold"].reshape(len(shown), -1).astype(np.int64)
    own = np.flatnonzero(touch[:, 2] < sew.BESIDE)
    hips = form.rig.names.index("Hips")
    index = {g: a[f"{g}.index"].reshape(-1, 3).astype(np.int64) for g in names}
    now = got["now"].reshape(len(shown), n, 4)[:, :, :3].astype(float) if "now" in got else at
    rims = {}
    for g, f in index.items():
        u, c = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0, return_counts=True)
        rims[g] = np.isin(np.arange(f.max() + 1), u[c == 1])
    r = {k: [] for k in ("inside", "caught", "limb", "seen", "deep", "seen deep", "cross", "sink")}
    sides = cut(a)
    longer = np.linalg.norm(now[:, sides[0]] - now[:, sides[1]], axis=2) - sides[2]
    for k, p in enumerate(shown):
        if soft is not None:
            x, nn = soft[k], normals(soft[k], quads)
        else:
            x, nn = skin.at(J[p], dent[k])
        cloth, tree = drawn(head, a, at[k]), cKDTree(x[ids])
        every = np.concatenate(drawn(head, a, now[k]))
        d = depth(every, x, nn, tris, around_, tree)
        # Which side a point is on is settled by the whole body, not by the nearest skin.
        wrap.at(x[: skin.base])
        solver = wrap(now[k]) > 0.5
        doubt = np.flatnonzero(((d < -0.002) | (solver[lead] & (d > -0.002))) & (abs(d) > 0.002))
        d[doubt] = np.where(wrap(every[doubt]) > 0.5, -abs(d[doubt]), abs(d[doubt]))
        bad = np.flatnonzero(d < -0.0005)
        near = ids[tree.query(every[bad])[1]]
        hand = limb[near]
        r["limb"].append(hand.sum() / len(d))
        bad, near = bad[~hand], near[~hand]
        # Cloth on skin that is itself inside another part of the body has nowhere to go.
        s = holds[k][own]
        order = np.lexsort((np.linalg.norm(now[k][touch[own, 0]] - x[skin.points[s]], axis=1), touch[own, 0]))
        first = np.full(n, -1, np.int64)
        first[touch[own, 0][order][::-1]] = s[order][::-1]
        q = skin.points[first[lead[bad]]]
        lost = wrap(x[q] + nn[q] * 0.003) > 0.5 if len(bad) else np.zeros(0, bool)
        r["caught"].append(lost.sum() / len(d))
        r["inside"].append((~lost).sum() / len(d))
        r["deep"].append(d[bad[~lost]].min() if (~lost).any() else 0.0)
        # As the page draws it: the cloth a frame late, skin it lies over taken back, a garment under another drawn in. Cloth that the
        # skin of a forearm or a hand hides is not counted, nor cloth where the body passes through itself.
        centre = (J[p][hips] @ np.r_[form.joint("Hips"), 1.0])[:3]
        visible = np.ones(len(d), bool)
        start = np.cumsum([0] + [len(c) for c in cloth])
        for i in range(len(names) - 1):
            under, out = through(cloth[i], cloth[i + 1], index[names[i + 1]], rims[names[i + 1]], centre)
            r["cross"].append(out.sum() / max(1, under.sum()))
            visible[start[i] : start[i + 1]] &= ~under | out
        cover = np.zeros(skin.base)
        cover[skin.points] = veil[k]
        shown_skin = x - nn * (SINK * np.where(amid >= 0, cover[amid], 0).sum(1) / (amid >= 0).sum(1))[:, None]
        every = np.concatenate(cloth)
        tree = cKDTree(shown_skin[ids])
        d = depth(every, shown_skin, nn, tris, around_, tree)
        bad = np.flatnonzero((d < -0.0005) & visible)
        near = ids[tree.query(every[bad])[1]]
        wrap.at(shown_skin[: skin.base])
        ok = ~limb[near] & (wrap(every[bad]) > 0.5) & ~(wrap(x[skin.points[first[lead[bad]]]] + nn[skin.points[first[lead[bad]]]] * 0.003) > 0.5)
        r["seen"].append(ok.sum() / visible.sum())
        r["seen deep"].append(d[bad[ok]].min() if ok.any() else 0.0)
    band = taut[taut < head["garments"][0]["points"][1]]
    press = got["pressed"].reshape(len(shown), n)[:, band]
    low = np.array([(J[p][hips] @ np.r_[form.joint("Hips"), 1.0])[1] for p in shown])
    percent, mm = lambda v, f=np.mean: round(100 * float(f(v)), 3), lambda v: round(1000 * float(v), 1)
    return {
        "through_skin_percent": percent(r["inside"]), "worst_frame_percent": percent(r["inside"], np.max), "deepest_mm": mm(np.min(r["deep"])),
        "as_the_page_draws_it_percent": percent(r["seen"]), "as_the_page_draws_it_worst_frame_percent": percent(r["seen"], np.max), "as_the_page_draws_it_deepest_mm": mm(np.min(r["seen deep"])),
        "caught_where_the_body_passes_through_itself_percent": percent(r["caught"]), "in_forearm_or_hand_percent": percent(r["limb"]),
        "shorts_through_shirt_percent": percent(r["cross"]), "shorts_through_shirt_worst_frame_percent": percent(r["cross"], np.max),
        "threads_over_12mm_too_long": int((longer > 0.012).sum(1).max()), "longest_overlong_mm": mm(max(0.0, longer.max())),
        "band_kpa": round(float(press.mean()) / 1000, 2), "band_above_hips_mm": [round(1000 * float(v), 0) for v in ((at[:, band, 1].mean(1) - low).min(), (at[:, band, 1].mean(1) - low).max())],
        "band_presses_in_mm": None if soft is not None else {"most": mm(dent.max()), "mean_of_frames": mm(dent.max(1).mean())}, "finite": bool(np.isfinite(at).all())}


def cut(a: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every side of every triangle, and how long it is on the cutting table."""
    ends = {}
    for name, wide in (("tri", 12), ("taut", 16)):
        t = a[name].reshape(-1, wide)
        if not len(t):
            continue
        sides = np.linalg.inv(t[:, 4:8].copy().view("<f4").reshape(-1, 2, 2).astype(float))
        b, c = sides[:, :, 0], sides[:, :, 1]
        for (p, q), v in (((0, 1), b), ((0, 2), c), ((1, 2), c - b)):
            for i, j, l in zip(t[:, p], t[:, q], np.linalg.norm(v, axis=1)):
                ends[min(i, j), max(i, j)] = l
    k = np.array(list(ends), np.int64)
    return k[:, 0], k[:, 1], np.array(list(ends.values()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("id")
    p.add_argument("character", type=Path)
    p.add_argument("--tag", required=True)
    p.add_argument("--only", nargs="+", choices=PARTS, default=PARTS, help="some of the parts; the others keep their last result")
    p.add_argument("--stiff", action="store_true", help="on the skeleton's pose alone, without the soft body")
    o = p.parse_args()
    form = Form(o.character / o.tag / "actor/character.glb", CACHE)
    form.measure()
    flesh = None if o.stiff or not (ROOT / f"web/public/lab/softbody/{o.id}/flesh.json").is_file() else o.id
    r = check(form, PACKED / o.id, o.only, flesh)
    out = ROOT / "workspace/studies/clothing" / f"check_{o.id}{'' if flesh else '_stiff'}.json"
    made = json.loads((PACKED / o.id / "outfit.json").read_text())["points"], int((PACKED / o.id / "outfit.bin").stat().st_mtime)
    r["outfit"] = list(made)
    if out.is_file() and (old := json.loads(out.read_text())).get("outfit") == r["outfit"]:  # results of another sewing are dropped
        r["parts"] = {k: (old["parts"] | r["parts"])[k] for k in PARTS if k in old["parts"] | r["parts"]}
    out.write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
