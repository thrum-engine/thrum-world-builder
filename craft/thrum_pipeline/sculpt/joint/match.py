"""Stand a finished sculpt in any other photograph of the same person: its pose there, and the camera that took it.

    python -m thrum_pipeline.sculpt.joint.match workspace/joint/ciara2 --tag v7 --picture dressed_full.png --as master

The person may be dressed and have hair: only bare skin counts as evidence, and the shape of the body never changes. Writes
`<ws>/match/<name>/` with `pose.npz` (a `State` with one view, "front"), `camera.json`, `skin.png` (where the photograph shows
bare skin) and the maps it used.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

from ..normal_depth import encode_normal_map
from . import hand_marks, landmarks
from .fit import State, _freeze, camera, correspond, evidence_loss, hand_loss, landmark_loss, seen, view_rotvec
from .model import VIEW_JOINTS, Skin, View, contour_points, load_view, raster, vertex_normals

POSE_MODEL = Path(__file__).resolve().parents[3] / ".cache/body83/pose_landmarker_full.task"
BODY = {11: "left_arm", 12: "right_arm", 13: "left_elbow", 14: "right_elbow", 15: "left_hand", 16: "right_hand", 23: "left_leg", 24: "right_leg",
        25: "left_knee", 26: "right_knee", 27: "left_foot", 28: "right_foot"}


def figure(rgb: np.ndarray, height: int = 1248) -> tuple[np.ndarray, np.ndarray]:
    """The person against any backdrop, and where their joints are: (mask at full size, 33 rows of x, y in pixels and sureness)."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    H, W = rgb.shape[:2]
    small = cv2.resize(rgb, None, fx=height / H, fy=height / H, interpolation=cv2.INTER_AREA)
    det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(POSE_MODEL)), output_segmentation_masks=True))
    r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)))
    if not r.pose_landmarks:
        raise RuntimeError("nobody found in the picture")
    soft = r.segmentation_masks[0].numpy_view().squeeze()
    disc = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    g = np.where(soft > 0.5, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    g[cv2.erode((soft > 0.6).astype(np.uint8), disc(13)) > 0] = cv2.GC_FGD
    g[cv2.dilate((soft > 0.3).astype(np.uint8), disc(35)) == 0] = cv2.GC_BGD
    cv2.grabCut(small[..., ::-1].copy(), g, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    on = np.isin(g, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    _, lab, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    on = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.float32)
    mask = cv2.resize(cv2.GaussianBlur(on, (0, 0), 0.8), (W, H), interpolation=cv2.INTER_CUBIC) > 0.5
    return mask, np.array([[p.x * W, p.y * H, p.visibility] for p in r.pose_landmarks[0]])


def bare_skin(rgb: np.ndarray, mask: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """Skin, as against hair and cloth. The face says what this person's skin looks like."""
    from .skin import _faces

    mp, finder = _faces()
    c, half = joints[:11, :2].mean(0), 2.2 * np.ptp(joints[[7, 8], 0])  # a square round the ears, since a face is small in a whole figure
    x0, y0 = (int(max(0, q - half)) for q in c)
    head = rgb[y0 : int(c[1] + half), x0 : int(c[0] + half)]
    s = 768 / max(head.shape[:2])
    found = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.resize(head, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)))).face_landmarks
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 1.5).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    ys = np.flatnonzero(mask.any(1))
    if found:
        p = np.array([[x0 + q.x * head.shape[1], y0 + q.y * head.shape[0]] for q in found[0]])
    else:
        raise RuntimeError("no face found, so nothing says what this person's skin looks like")
    side = max(4, int(0.05 * np.ptp(p[:, 0])))
    spots = np.concatenate([lab[int(y) - side : int(y) + side, int(x) - side : int(x) + side].reshape(-1, 3) for x, y in p[[50, 280, 151, 5]]])  # cheeks, forehead, nose
    mid = np.median(spots, 0)
    a, b = lab[..., 1], lab[..., 2]
    chroma, hue = np.hypot(a, b), np.degrees(np.arctan2(b, a))
    c0, h0 = np.hypot(*mid[1:]), np.degrees(np.arctan2(mid[2], mid[1]))
    like = (np.abs(hue - h0) < 32) & (chroma > 0.45 * c0) & (chroma < 1.75 * c0 + 4) & (lab[..., 0] > 0.45 * mid[0])
    like &= mask
    k = max(3, int(np.ptp(ys) / 700) | 1)
    like = cv2.morphologyEx(like.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    like = cv2.morphologyEx(like, cv2.MORPH_CLOSE, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(like, connectivity=8)
    big = st[:, cv2.CC_STAT_AREA] > 0.002 * mask.sum()
    big[0] = False
    return big[lb] & mask


def photograph(ws: Path, picture: Path, log=print) -> Path:
    """Lay the picture out as a small workspace of its own, so that every tool of the sculpt can read it."""
    for d in ("views", "maps"):
        (ws / d).mkdir(parents=True, exist_ok=True)
    rgb = np.asarray(Image.open(picture).convert("RGB"))
    s = min(1.0, 2496 / rgb.shape[0])
    if s < 1:
        rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    Image.fromarray(rgb).save(ws / "views/front.png")
    mask, joints = figure(rgb)
    skin = bare_skin(rgb, mask, joints)
    Image.fromarray((mask * 255).astype(np.uint8)).save(ws / "maps/front_mask.png")
    Image.fromarray((skin * 255).astype(np.uint8)).save(ws / "skin.png")
    np.save(ws / "joints.npy", joints / [rgb.shape[1], rgb.shape[0], 1])
    log(f"[match] {picture.name}: figure {mask.mean():.0%} of the picture, {skin.sum() / mask.sum():.0%} of it bare skin")
    if not (ws / "maps/front_normal.png").is_file():
        from .estimate import Sapiens
        from .maps import predict_normal

        t0 = time.monotonic()
        n = predict_normal(Sapiens("normal", "1b"), rgb, mask, mirror=False)
        Image.fromarray(encode_normal_map(np.where(mask[..., None], n, np.float32([0, 0, 1])))).save(ws / "maps/front_normal.png")
        log(f"[match] normals {time.monotonic() - t0:.0f}s")
    return ws


def evidence(ws: Path, turn: float, width_m: float, height: int = 1248) -> View:
    """The photograph as the fit reads it, with everything but bare skin taken away."""
    vw = load_view(ws, "front", {"camera": {"azimuth_deg": turn, "elevation_deg": 0.0, "ortho_scale_m": width_m}}, height)
    skin = cv2.resize(np.asarray(Image.open(ws / "skin.png")), (vw.width, vw.height), interpolation=cv2.INTER_AREA) > 127
    p, n = contour_points(vw.mask)
    inward = np.clip(np.rint(p - 4 * n).astype(int), 0, [vw.width - 1, vw.height - 1])
    ok = skin[inward[:, 1], inward[:, 0]]
    ys = np.flatnonzero(vw.mask.any(1))
    ok &= p[:, 1] < ys[-1] - 2
    vw.contour, vw.contour_normal, vw.tree = p[ok], n[ok], cKDTree(p[ok])
    vw.mask, vw.inside = skin, cv2.distanceTransform(skin.astype(np.uint8), cv2.DIST_L2, 5)
    return vw


def joint_loss(skin: Skin, st: State, cam, vw: View, seen_at: torch.Tensor, sure: torch.Tensor) -> torch.Tensor:
    p = hand_marks.project(hand_marks.posed_joints(skin, st, 0)[[skin.joint[n] for n in BODY.values()]], cam, vw, st.lens)
    e = (p - seen_at).norm(dim=1) * 1000.0 * vw.scale0 / vw.width
    return (sure * (torch.sqrt(1 + (e / 25.0) ** 2) - 1) * 625.0).sum() / sure.sum()


def fit(skin: Skin, st: State, vw: View, ws: Path, *, steps=(220, 260), log=print) -> State:
    """Joints first, from several ways of holding the arms, then outline, normals, face and hands together."""
    rest, joints = skin.rest(st.beta)
    rest = rest + st.offset
    J = np.load(ws / "joints.npy")[list(BODY)]
    at, sure = torch.as_tensor(J[:, :2] * [vw.width, vw.height]).float(), torch.as_tensor(J[:, 2]).float()
    face = landmarks.detect(skin, ws, views=("front",))
    none = torch.zeros(1, len(VIEW_JOINTS), 3)
    arms = [skin.joint[f"{s}_{j}"] for s in ("left", "right") for j in ("shoulder", "arm", "elbow", "hand")]
    stiff = torch.ones(len(skin.names))
    stiff[arms] = 0.02
    stiff[[skin.joint[f"{s}_{j}"] for s in ("left", "right") for j in ("leg", "knee", "foot")]] = 0.1
    stiff[[i for i, n in enumerate(skin.names) if "_hand_" in n]] = 0.4
    base = st.pose.clone()

    def loss_of(cur, cam, f, corr, marks, w_joint):
        v, true, _ = seen(skin, cur, vw, 0, rest, joints)
        out = landmark_loss([v], [cam], [vw], face) + w_joint * joint_loss(skin, cur, cam, vw, at, sure)
        if corr is not None:
            out = out + evidence_loss(v, vertex_normals(true, skin.tris_t), cam, corr, vw, 14.0 * f)
        if marks:
            out = out + hand_loss(skin, cur, [cam], [vw], marks)
        return out, v, true

    def descend(pose, cam, lens, n, lr, w_joint, marks=None, body=False, tag=""):
        P, C, L = (a.clone().requires_grad_(True) for a in (pose, cam, lens))
        opt = torch.optim.Adam([{"params": [P], "lr": 0.02 * lr}, {"params": [C], "lr": 0.006 * lr}, {"params": [L], "lr": 0.01 * lr}])
        rng, corr = np.random.default_rng(0), None
        for i in range(n):
            f = i / max(1, n - 1)
            for g, b in zip(opt.param_groups, (0.02, 0.006, 0.01)):
                g["lr"] = b * lr * (1 - 0.85 * f)
            cur = State(st.beta, P, none, C, st.offset, L)
            c = camera(cur, vw, 0)
            if body and i % 6 == 0:
                with torch.no_grad():
                    v, true, _ = seen(skin, cur, vw, 0, rest, joints)
                    nrm = vertex_normals(true, skin.tris_t).numpy()
                corr = correspond(skin, v.numpy().astype(np.float64), nrm, _freeze(c), vw, (45 + (8 - 45) * min(1, f / 0.6)) * vw.height / 624, 7000, rng, i >= 60 and i % 24 == 0)
            total, _, _ = loss_of(cur, c, min(1, 0.3 + f), corr, marks, w_joint * (1 - 0.95 * f if body else 1))
            total = total + 3.0 * (stiff[:, None] * (P - base) ** 2).sum() + 20.0 * C[0, 1] ** 2 + 400.0 * C[0, 2] ** 2 + 40.0 * (L - 0.25) ** 2
            opt.zero_grad()
            total.backward()
            opt.step()
            L.data.clamp_(0.05, 0.6)
            if body and (i % 60 == 0 or i == n - 1):
                log(f"[match] {tag}{i:4d} loss {float(total):7.2f}, skin normals off {corr['deg']:.1f} deg, camera {1 / float(L):.1f} m away")
        return float(total), P.detach(), C.detach(), L.detach()

    # Shoulders to hips give a first size and place.
    up = at[[0, 1]].mean(0), at[[6, 7]].mean(0)
    p0 = hand_marks.project(hand_marks.posed_joints(skin, State(st.beta, base, none, torch.zeros(1, 6), st.offset, torch.tensor(0.1)), 0), camera(State(st.beta, base, none, torch.zeros(1, 6), st.offset, torch.tensor(0.1)), vw, 0), vw, torch.tensor(0.1))
    q = p0[[skin.joint[n] for n in BODY.values()]]
    size = (up[0] - up[1]).norm() / (q[[0, 1]].mean(0) - q[[6, 7]].mean(0)).norm()
    cam = torch.zeros(1, 6)
    cam[0, 3] = torch.log(size)
    ppm = vw.width / vw.scale0 * size
    mid = torch.stack(up).mean(0) - (torch.tensor([vw.width / 2, vw.height / 2]) + (torch.stack([q[[0, 1]].mean(0), q[[6, 7]].mean(0)]).mean(0) - torch.tensor([vw.width / 2, vw.height / 2])) * size)
    cam[0, 4], cam[0, 5] = mid[0] / ppm, -mid[1] / ppm
    best = None
    for bend in (0.0, 0.7, 1.4, 2.0):
        pose = base.clone()
        for s, sign in (("left", 1), ("right", -1)):
            pose[skin.joint[f"{s}_elbow"]] = pose[skin.joint[f"{s}_elbow"]] + torch.tensor([0.0, -sign * bend, 0.0])
        r = descend(pose, cam, torch.tensor(0.2), 140, 1.6, 1.0)
        log(f"[match] arms bent {np.degrees(bend):3.0f} deg more to start with: {r[0]:.1f}")
        best = r if best is None or r[0] < best[0] else best
    _, pose, cam, lens = best
    cur = State(st.beta, pose, none, cam, st.offset, lens)
    hands = hand_marks.detect(skin, ws, cur, [vw], log=log)
    _, pose, cam, lens = descend(pose, cam, lens, steps[0], 1.0, 1.0, hands or None, True, "a ")
    cur = State(st.beta, pose, none, cam, st.offset, lens)
    hands = hand_marks.detect(skin, ws, cur, [vw], log=log) or hands
    _, pose, cam, lens = descend(pose, cam, lens, steps[1], 0.5, 0.1, hands or None, True, "b ")
    return State(st.beta, pose, none, cam, st.offset, lens)


def judge(skin: Skin, st: State, vw: View) -> dict:
    """How far the sculpt's outline lies from the photograph's wherever bare skin meets the backdrop, part by part, in millimetres."""
    rest, joints = skin.rest(st.beta)
    v, true, cam = seen(skin, st, vw, 0, rest + st.offset, joints)
    c = correspond(skin, v.numpy().astype(np.float64), vertex_normals(true, skin.tris_t).numpy(), _freeze(cam), vw, 40.0, 40000, np.random.default_rng(0))
    r, u, _, ppm, cx, cy = cam
    p = (v[c["tri"]] * c["bc"][..., None]).sum(1)
    e = ((torch.stack([ppm * (p @ r) + cx, -ppm * (p @ u) + cy], 1) - c["q"]) * c["n"]).sum(1).abs().numpy() * 1000 / float(ppm)
    part = np.array(skin.parts)[skin.part[c["tri"][:, 0].numpy()]]
    return {"normals_deg": round(c["deg"], 1), "outline_mm": {str(k): [round(float(np.median(e[part == k])), 1), round(float(np.percentile(e[part == k], 90)), 1)] for k in np.unique(part) if (part == k).sum() > 60}}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ws", type=Path)
    a.add_argument("--tag", required=True)
    a.add_argument("--picture", type=Path, required=True)
    a.add_argument("--as", dest="name", required=True)
    a.add_argument("--turn", type=float, default=0.0, help="degrees the camera stands round to the person's left")
    o = a.parse_args()
    torch.set_num_threads(3)
    out = photograph(o.ws / "match" / o.name, o.picture)
    skin, st = Skin(), State.load(o.ws / o.tag / "surface.npz")
    base = st.pose.index_add(0, torch.as_tensor([skin.joint[n] for n in VIEW_JOINTS]), st.view_pose[0])
    vw = evidence(out, o.turn, float(np.exp(-float(st.cam[0, 3]))) * 1.4)
    got = fit(skin, State(st.beta, base, st.view_pose[:1], st.cam[:1], st.offset, st.lens), vw, out)
    got.save(out / "pose.npz")
    how = judge(skin, got, vw)
    r, u, t, ppm, cx, cy = _freeze(camera(got, vw, 0))
    (out / "camera.json").write_text(json.dumps({"picture": str(o.picture), "right": r.tolist(), "up": u.tolist(), "toward": t.tolist(), "pixels_per_metre": ppm, "centre": [cx, cy],
                                                 "size": [vw.width, vw.height], "lens": float(got.lens), "metres_away": 1 / float(got.lens), "against_the_photograph": how}, indent=1))
    print(f"[match] {o.name}: {json.dumps(how)}")


if __name__ == "__main__":
    main()
