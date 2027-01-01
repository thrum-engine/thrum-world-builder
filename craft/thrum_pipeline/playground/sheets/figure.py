"""A character's own proportions for the clay, read from one picture of them from the front.

    python -m thrum_pipeline.playground.sheets.figure <picture.png> <out.npz> [--side left.png --back back.png]      about two minutes on the Mac, five with all three

An average mannequin hands its own shoulders, waist and jaw to whoever is drawn from it. So the body model is first fitted to the outline and the
surface directions of the picture that says who the character is. Where hair lies, neither counts. A front view does not say how deep a chest, a belly or a seat is; the whole
figures from the left side and from behind, which a casting sheet has, do. `<out>.npz` holds the body model's description of the
person (`beta`) and its points at rest (`rest`, metres), so the clay can take any stance; `<out>.jpg` shows the fit beside the picture, `<out>.json` how well it sits.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .parts import IS, Parts

TALL = 1664  # the picture's height while it is measured
LIMITS = {"outline_mm": 6.0, "normal_deg": 12.0, "widths_pct": 4.0}
ALL_SIDES = {"widths_pct": 6.0}  # one body for the front, the side and the back is a compromise, for she moved between those photographs: 6% of a chest is 8 mm a side, about what the outline may be off
BANDS = {"shoulders": 0.815, "chest": 0.735, "waist": 0.635, "hips": 0.505, "thigh": 0.42, "calf": 0.20}  # heights at which widths are compared, as shares of the figure's


def border(labels: np.ndarray, a: str, b: str) -> np.ndarray | None:
    """The middle of the line where two parts of the body meet."""
    r = max(2, labels.shape[0] // 250)
    near = lambda n: cv2.dilate((labels == IS[n]).astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)) > 0
    y, x = np.nonzero(near(a) & near(b))
    return np.array([x.mean(), y.mean()]) if len(x) > 2 * r else None


def look(picture: Path):
    """The picture, what each pixel shows, and its surface directions."""
    from ...sculpt.joint.estimate import Sapiens
    from .maps import depth, normals

    with Image.open(picture) as im:
        im = im.convert("RGB")
        rgb = np.asarray(im.resize((round(im.width * TALL / im.height), TALL), Image.LANCZOS))
    seg = Parts()
    labels = seg.read(rgb)
    seg.close()
    on = labels > 0
    _, islands, stats, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8))
    on = islands == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    net = Sapiens("normal", "1b")
    n, _ = normals(net, rgb, on, {"w": rgb.shape[1], "h": TALL, "mm_per_px": 1900 / TALL}, False)
    net.close()
    net = Sapiens("points", "1b")
    z = depth(net, rgb, on, 1900 / TALL)
    net.close()
    return rgb, np.where(on, labels, 0), n, z


AROUND = {"front": ("front", 0.0), "side": ("west", 90.0), "back": ("back", 180.0)}  # what the body fit calls each picture, and from where it looks


def as_view(labels: np.ndarray, normal: np.ndarray, tall: int, height_m: float, which: str = "front"):
    """The picture as evidence for the fit: outline and directions, both without the hair; the feet count with their outline only, since the front hardly shows their shape."""
    from scipy.spatial import cKDTree

    from ...sculpt.joint.model import View, contour_points

    k = tall / labels.shape[0]
    size = (round(labels.shape[1] * k), tall)
    small = lambda m: cv2.resize(m.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.5
    on, hair = small(labels > 0), small(labels == IS["hair"])
    feet = small(np.isin(labels, [IS["left_foot"], IS["right_foot"]]))
    n = cv2.resize(normal, size, interpolation=cv2.INTER_AREA)
    n /= np.maximum(1e-6, np.linalg.norm(n, axis=2, keepdims=True))
    r = max(2, tall // 200)
    blind = cv2.dilate(hair.astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)) > 0
    p, pn = contour_points(on)
    at = np.clip(np.rint(p).astype(int), 0, [size[0] - 1, size[1] - 1])
    keep = ~blind[at[:, 1], at[:, 0]]
    inside = cv2.distanceTransform((on & ~blind & ~feet).astype(np.uint8), cv2.DIST_L2, 5)
    ys = np.flatnonzero(on.any(1))
    top = ys[0] + (0.012 * np.ptp(ys) if hair[ys[0] + 2].any() else 0)  # hair stands off the skull
    wide = height_m * size[0] / (ys[-1] - top)
    return View(AROUND[which][0], *size, on, n.astype(np.float32), p[keep], pn[keep], cKDTree(p[keep]), inside, AROUND[which][1], 0.0, wide)


def stand(skin, view, labels: np.ndarray, log=print):
    """Put the model's arms and legs where the picture's are: joints from where its parts meet, elbows bending the way elbows do."""
    import torch

    from ...sculpt.joint.fit import State, camera
    from ...sculpt.joint.hand_marks import posed_joints, project

    k = view.height / labels.shape[0]
    want = {}
    for side in ("left", "right"):
        for joint, (a, b) in {"elbow": ("upper_arm", "lower_arm"), "hand": ("lower_arm", "hand"), "knee": ("upper_leg", "lower_leg"), "foot": ("lower_leg", "foot")}.items():
            p = border(labels, f"{side}_{a}", f"{side}_{b}")
            if p is not None:
                want[skin.joint[f"{side}_{joint}"]] = p * k
        y, x = np.nonzero(labels == IS[f"{side}_hand"])
        if len(x) > 50:
            want[skin.joint[f"{side}_hand_middle_1"]] = np.array([x.mean(), y.mean()]) * k
    ids, q = torch.as_tensor(list(want)), torch.as_tensor(np.array(list(want.values()))).float()
    mm = 1000 * view.scale0 / view.width
    rest = skin.j0
    free = [skin.joint[f"{s}_{j}"] for s in ("left", "right") for j in ("shoulder", "arm", "hand", "leg", "knee")]
    stiff = torch.tensor([4.0, 0.15, 0.6, 0.6, 1.5] * 2)[:, None]
    elbow, bend, along = [], [], []
    for s in ("left", "right"):
        d = rest[skin.joint[f"{s}_hand"]] - rest[skin.joint[f"{s}_elbow"]]
        d = d / d.norm()
        a = torch.linalg.cross(d, torch.tensor([0.0, 0.0, 1.0]))
        elbow.append(skin.joint[f"{s}_elbow"]), bend.append(a / a.norm()), along.append(d)
    bend, along = torch.stack(bend), torch.stack(along)
    best = (np.inf, None, 0)
    for start in (5.0, 50.0, 100.0):
        turn = torch.zeros(len(free), 3, requires_grad=True)
        flex = torch.full((2,), float(np.radians(start)), requires_grad=True)
        twist = torch.zeros(2, requires_grad=True)
        cam = torch.zeros(3, requires_grad=True)
        opt = torch.optim.Adam([turn, flex, twist, cam], lr=0.03)
        for _ in range(260):
            st = State.initial(skin, 1)
            pose = torch.zeros_like(st.pose).index_add(0, torch.as_tensor(free), turn)
            pose = pose.index_add(0, torch.as_tensor(elbow), bend * flex.clamp(0, 2.6)[:, None] + along * twist[:, None])
            c = torch.zeros(1, 6).index_add(1, torch.tensor([3, 4, 5]), cam[None])
            s = State(st.beta, pose, st.view_pose, c, st.offset, st.lens)
            e = ((project(posed_joints(skin, s, 0)[ids], camera(s, view, 0), view, s.lens) - q) * mm / 10).pow(2).sum(1)
            loss = (torch.sqrt(1 + e) - 1).mean() + (stiff * turn**2).sum() * 0.1 + 0.05 * (twist**2).sum() + 40 * cam[0] ** 2
            opt.zero_grad()
            loss.backward()
            opt.step()
        if float(loss) < best[0] - 0.02:
            best = (float(loss.detach()), State(*(getattr(s, f).detach() for f in ("beta", "pose", "view_pose", "cam", "offset", "lens"))), start)
            off = float(e.detach().sqrt().median()) * 10
    log(f"[figure] Stance found, joints {off:.0f} mm off")
    return best[1]


def relief(skin, view, st, labels: np.ndarray, z: np.ndarray, *, rounds: int = 3, log=print):
    """Give the trunk the depth the picture shows, where the body model has too little of it (a bust, a belly). Only shapes broader than about
    three centimetres count, so folds and hems of cloth stay out, and it fades toward the outline, which already fits."""
    import torch
    from scipy import sparse
    from scipy.sparse.linalg import spsolve

    from ...sculpt.joint.fit import _freeze, seen
    from ...sculpt.joint.model import raster
    from ...sculpt.joint.surface import frames, graph_laplacian

    small = cv2.resize(labels, (view.width, view.height), interpolation=cv2.INTER_NEAREST)
    trunk = np.isin(small, [IS[n] for n in ("torso", "upper_clothing", "lower_clothing")]) & (view.inside > 0)
    part = np.array(skin.parts)[skin.part] == "torso"
    L = graph_laplacian(skin.quads, len(part))
    D = sparse.diags(1.0 / L.diagonal()) @ L
    offset = st.offset.numpy().astype(np.float64).copy()
    for turn in range(rounds):
        rest, joints = skin.rest(st.beta)
        now = type(st)(st.beta, st.pose, st.view_pose, st.cam, torch.as_tensor(offset).float(), st.lens)
        body, true, cam = seen(skin, now, view, 0, rest + now.offset, joints)
        cam = _freeze(cam)
        body = body.numpy().astype(np.float64)
        model, (tid, far) = raster(body, skin.tris, *cam, view.width, view.height)
        mm = 1000 / cam[3]
        on = trunk & (tid >= 0) & np.isfinite(z)
        gap = np.where(on, z + far * 1000, 0.0)
        y, x = np.nonzero(on)
        A, w = np.stack([x / 1000, y / 1000, np.ones(len(x))], 1), np.ones(len(x))
        for _ in range(8):  # where the picture's depth starts and how it leans is unknown, its shape is what counts
            plane = np.linalg.lstsq(A * w[:, None], gap[on] * w, rcond=None)[0]
            w = 1 / (1 + ((gap[on] - A @ plane) / 12.0) ** 2)
        gap[on] -= A @ plane
        wide = 13.0 / mm
        soft = cv2.GaussianBlur(gap.astype(np.float32), (0, 0), wide) / np.maximum(0.05, cv2.GaussianBlur(on.astype(np.float32), (0, 0), wide))
        deep = cv2.distanceTransform(on.astype(np.uint8), cv2.DIST_L2, 5) * mm
        uv, depth = model.project(body)
        at = np.clip(np.rint(uv).astype(int), 0, [view.width - 1, view.height - 1])
        share = np.clip((deep[at[:, 1], at[:, 0]] - 4) / 28, 0, 1)
        free = part & on[at[:, 1], at[:, 0]] & (depth < far[at[:, 1], at[:, 0]] + 0.004)
        want = np.where(free, soft[at[:, 1], at[:, 0]] * share, 0.0)
        pin = np.where(free, 1.0, np.where(part, 0.02, 1e4))
        push = spsolve((sparse.diags(pin) + 40.0 * (D.T @ D)).tocsc(), pin * want)
        M, _ = frames(skin, now, 0)
        offset += np.linalg.solve(M, (np.clip(push, -45, 45) / 1000)[:, None, None] * np.asarray(cam[2])[None, :, None])[..., 0]
        log(f"[figure] Shape of the trunk, {np.abs(want[free]).mean():.1f} mm to go")
    return type(st)(st.beta, st.pose, st.view_pose, st.cam, torch.as_tensor(offset).float(), st.lens)


def even(skin, rest: np.ndarray, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same figure with its two sides made alike: what one photograph says of one side only is mostly stance and error."""
    from ...sculpt.joint.surface import mirror_of

    flip = np.array([-1.0, 1.0, 1.0])
    other = np.array([skin.joint[n.replace("left", "right") if "left" in n else n.replace("right", "left")] for n in skin.names])
    out = []
    for now, usual, pair in ((rest, skin.v0.numpy(), mirror_of(skin)), (joints, skin.j0.numpy(), other)):
        d = now - usual
        out.append(usual + (d + d[pair] * flip) / 2)
    return out[0], out[1]


def below_the_arms(whole: list[np.ndarray], arms: list[np.ndarray], top: float, foot: float) -> float:
    """The highest place at which the trunk stands free of both arms in every one of these masks, as a share of the figure's height. Heavier people have it lower."""
    for share in np.arange(0.80, 0.64, -0.005):
        y = int(round(foot - share * (foot - top)))
        free = True
        for on, arm in zip(whole, arms):
            row = on[y]
            x = int(np.median(np.nonzero(row)[0])) if row.any() else 0
            left, right = x, x
            while left > 0 and row[left - 1]:
                left -= 1
            while right < len(row) - 1 and row[right + 1]:
                right += 1
            free &= bool(row[x]) and not arm[y, left:right + 1].any()
        if free:
            return float(share) - 0.005
    return BANDS["chest"]


def beyond(report: dict) -> dict[str, float]:
    """What is further off than it may be, each with its limit. Asked anew every time, so a reading that is kept goes by the limits of today."""
    limits = {**LIMITS, **(ALL_SIDES if len(report.get("sides_mm") or {}) > 1 else {})}
    return {q: limit for q, limit in limits.items() if report[q] > limit}


def widths(on: np.ndarray, top: float, foot: float, bands: dict[str, float]) -> dict[str, float]:
    """Width of the trunk or of both legs at a few heights, as a share of the figure's height."""
    out = {}
    for name, share in bands.items():
        y = int(round(foot - share * (foot - top)))
        x = np.nonzero(on[y])[0]
        out[name] = float((x.max() - x.min() + 1) / (foot - top)) if len(x) else 0.0
    return out


def outline_off(skin, st, view, k: int) -> np.ndarray:
    """How far the fitted body's outline is from every point of the picture's, millimetres."""
    from ...sculpt.joint.fit import _freeze, seen
    from ...sculpt.joint.model import raster

    rest, joints = skin.rest(st.beta)
    body, _, cam = seen(skin, st, view, k, rest + st.offset, joints)
    cam = _freeze(cam)
    _, (tid, _) = raster(body.numpy().astype(np.float64), skin.tris, *cam, view.width, view.height)
    far = cv2.distanceTransform(1 - cv2.Canny((tid >= 0).astype(np.uint8) * 255, 50, 150) // 255, cv2.DIST_L2, 5)
    at = np.clip(np.rint(view.contour).astype(int), 0, [view.width - 1, view.height - 1])
    return far[at[:, 1], at[:, 0]] * 1000 / cam[3]


def from_all_sides(skin, st, seen_: dict[str, tuple], tall: float, face, hands, usual: float, log=print):
    """Carry on from the front with the side and the back: one body for all three, and a little freedom of stance in each, since she moved between the photographs."""
    import torch

    from ...sculpt.joint.newton import fit_newton, place

    names = ["front", *(n for n in ("side", "back") if n in seen_)]
    more = len(names) - 1
    grown = lambda t: torch.cat([t, torch.zeros(more, *t.shape[1:])])
    st = type(st)(st.beta, st.pose, grown(st.view_pose), grown(st.cam), st.offset, st.lens)
    small = [as_view(*seen_[n], 832, tall, n) for n in names]
    for k in range(1, len(names)):
        st = place(skin, st, small, k, rounds=6)
    for height, rounds, w_shape, w_pose, reach in ((832, 8, 2 * usual, 0.5, (30.0, 8.0)), (1248, 6, usual, 0.3, (14.0, 6.0))):
        views = small if height == 832 else [as_view(*seen_[n], height, tall, n) for n in names]
        st = fit_newton(skin, views, st, landmarks=face, marks=hands or None, rounds=rounds, w_shape=w_shape, w_pose=w_pose, reach=reach, log=lambda s: None)
    off = {n: round(float(np.median(outline_off(skin, st, v, k))), 1) for k, (n, v) in enumerate(zip(names, views))}
    log("[figure] Read from all sides, outline off by " + ", ".join(f"{v} mm ({n})" for n, v in off.items()))
    return st, views, off


def fit(picture: Path, out: Path, *, more: dict[str, Path] | None = None, threads: int = 6, usual: float = 3e-2, log=lambda s: print(s, flush=True)) -> dict:
    import torch

    from ...sculpt.joint.fit import State, _freeze, camera, fit_body, pose_body, seen, view_rotvec
    from ...sculpt.joint.hand_marks import detect as find_hands
    from ...sculpt.joint.landmarks import detect as find_face
    from ...sculpt.joint.model import Skin, raster, vertex_normals
    from ...sculpt.joint.newton import fit_newton

    torch.set_num_threads(threads)
    t0 = time.monotonic()
    rgb, labels, normal, z = look(picture)
    log("[figure] Fitting the body model to the picture")
    skin = Skin()
    tall = float(np.ptp(skin.v0[:, 1].numpy()))
    with tempfile.TemporaryDirectory() as tmp:
        ws = Path(tmp)
        (ws / "views").mkdir(), (ws / "maps").mkdir()
        with Image.open(picture) as im:  # the face at the picture's own fineness
            im.convert("RGB").save(ws / "views/front.png")
            Image.fromarray(((labels > 0) * 255).astype(np.uint8)).resize(im.size, Image.NEAREST).save(ws / "maps/front_mask.png")
        face = find_face(skin, ws, ("front",))
        v = as_view(labels, normal, 832, tall)
        st = stand(skin, v, labels, log)
        st = fit_body(skin, [v], st, steps=150, landmarks=face, reach=(40.0, 12.0), log=lambda s: None)
        hands = find_hands(skin, ws, st, [v], log=lambda s: None)
    v = as_view(labels, normal, 1248, tall)
    st = fit_newton(skin, [v], st, landmarks=face, marks=hands or None, rounds=10, w_shape=2 * usual, w_pose=0.5, log=lambda s: None)
    st = fit_newton(skin, [v], st, landmarks=face, marks=hands or None, rounds=8, w_shape=usual, w_pose=0.3, reach=(16.0, 6.0), log=lambda s: None)
    sides = {}
    if more:
        looks = {n: look(p) for n, p in more.items()}
        st, views, sides = from_all_sides(skin, st, {"front": (labels, normal), **{n: (l, d) for n, (_, l, d, _) in looks.items()}}, tall, face, hands, usual, log)
        v = views[0]
    seen_z = cv2.resize(np.nan_to_num(z, nan=-1e6), (v.width, v.height), interpolation=cv2.INTER_NEAREST) * (1000 * v.scale0 / v.width) / (1900 / v.height)
    st = relief(skin, v, st, labels, np.where(seen_z > -1e5, seen_z, np.nan), log=log)
    log(f"[figure] Proportions read, {time.monotonic() - t0:.0f} s")

    # How well it sits, away from the hair.
    rest, joints = skin.rest(st.beta)
    seen_, true, cam = seen(skin, st, v, 0, rest + st.offset, joints)
    cam = _freeze(cam)
    _, (tid, _) = raster(seen_.numpy().astype(np.float64), skin.tris, *cam, v.width, v.height)
    hit = tid >= 0
    mm = 1000 / cam[3]
    far = cv2.distanceTransform(1 - cv2.Canny(hit.astype(np.uint8) * 255, 50, 150) // 255, cv2.DIST_L2, 5)
    at = np.clip(np.rint(v.contour).astype(int), 0, [v.width - 1, v.height - 1])
    edge = far[at[:, 1], at[:, 0]] * mm
    n = vertex_normals(true, skin.tris_t).numpy()[skin.tris[tid[hit]]].mean(1) @ np.stack(cam[:3], 1)
    n /= np.maximum(1e-9, np.linalg.norm(n, axis=1, keepdims=True))
    inner = (v.inside > 3)[hit]
    lean = np.degrees(np.arccos(np.clip((n * v.normal[hit]).sum(1), -1, 1)))[inner]
    arm = np.isin(np.array(skin.parts)[skin.part], [p for p in skin.parts if any(q in p for q in ("arm", "elbow", "hand"))])
    ours = np.zeros_like(hit)
    ours[hit] = ~arm[skin.tris[tid[hit]]].any(1)
    k = v.height / labels.shape[0]
    arms = np.isin(labels, [IS[f"{s}_{p}"] for s in ("left", "right") for p in ("upper_arm", "lower_arm", "hand")])
    theirs = cv2.resize(((labels > 0) & ~arms & (labels != IS["hair"])).astype(np.float32), (v.width, v.height), interpolation=cv2.INTER_AREA) > 0.5
    all_theirs = cv2.resize(((labels > 0) & (labels != IS["hair"])).astype(np.float32), (v.width, v.height), interpolation=cv2.INTER_AREA) > 0.5
    ys = np.flatnonzero(hit.any(1))
    bands = {**BANDS, "chest": below_the_arms([hit, all_theirs], [hit & ~ours, all_theirs & ~theirs], ys[0], ys[-1])}
    a, b = (widths(m, ys[0], ys[-1], bands) for m in (ours, theirs))
    report = {"outline_mm": round(float(np.median(edge)), 1), "outline_mm_p90": round(float(np.percentile(edge, 90)), 1), "normal_deg": round(float(np.median(lean)), 1),
              "widths": {q: [round(a[q], 3), round(b[q], 3)] for q in BANDS}, "widths_pct": round(100 * max(abs(a[q] / max(1e-6, b[q]) - 1) for q in BANDS if q != "shoulders"), 1),
              "beta_size": round(float(st.beta[[i for i, q in enumerate(skin.identity) if skin.adapter.identity_names[q].startswith("body")]].pow(2).mean().sqrt()), 2), "seconds": round(time.monotonic() - t0), **({"sides_mm": sides} if sides else {})}
    report["ok"] = not beyond(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    points, bones = even(skin, (rest + st.offset).numpy().astype(np.float64), joints.numpy().astype(np.float64))
    np.savez(out, beta=st.beta.numpy(), rest=points.astype(np.float32), joints=bones.astype(np.float32))
    st.save(out.with_name(out.stem + "_fit.npz"))
    out.with_suffix(".json").write_text(json.dumps(report, indent=1))

    # The fit beside the picture: her outline in red over the clay.
    shade = np.full((v.height, v.width, 3), 255, np.uint8)
    shade[hit] = (np.clip(0.35 + 0.65 * n[:, 2:3], 0, 1) * 215).astype(np.uint8)
    p = v.contour.round().astype(int)
    for q in p:
        cv2.circle(shade, tuple(int(c) for c in q), 1, (220, 40, 30), -1)
    left = cv2.resize(rgb, (v.width, v.height), interpolation=cv2.INTER_AREA)
    Image.fromarray(np.hstack([left, shade])).save(out.with_suffix(".jpg"), quality=90)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("picture", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--side", type=Path)
    ap.add_argument("--back", type=Path)
    a = ap.parse_args()
    r = fit(a.picture, a.out, more={n: p for n, p in (("side", a.side), ("back", a.back)) if p})
    print(json.dumps(r))
    print("GOOD" if r["ok"] else f"NOT GOOD, beyond these limits: {beyond(r)}")
    sys.exit(0)
