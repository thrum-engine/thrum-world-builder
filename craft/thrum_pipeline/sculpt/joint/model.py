"""Shared body, per-view pose and camera, and the image evidence each view supplies.

Every view sees the same rest-pose surface. A view may only differ from the others by its camera and by a
small, penalised change of joint angles, so an arm that moved between photographs is explained as pose
rather than carved into the shape.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree

from ..lbs_torch import DifferentiableGNMBody, rodrigues_batch
from ..normal_depth import decode_normal_map
from ..sparse_multires import CameraModel, quads_to_triangles_adaptive, rasterize_triangle_id_and_depth

cv2.setNumThreads(min(8, cv2.getNumberOfCPUs()))  # a rented machine with 256 cores spends its time starting threads

VIEW_ORDER = ("front", "front_west", "front_east", "west", "east", "back_west", "back_east", "back", "above", "below")
# Joints that may move a little between photographs.
VIEW_JOINTS = (
    "spine_2", "neck", "head", "left_shoulder", "right_shoulder", "left_arm", "right_arm", "left_elbow",
    "right_elbow", "left_hand", "right_hand", "left_leg", "right_leg", "left_knee", "right_knee", "left_foot", "right_foot",
) + tuple(f"{s}_hand_{f}_{k}" for s in ("left", "right") for f in ("thumb", "index", "middle", "ring", "pinky") for k in (1, 2, 3))


class Skin:
    """GNM skin shell with only what the fit needs, reindexed to skin vertices."""

    def __init__(self) -> None:
        body = DifferentiableGNMBody(device="cpu")
        ad = body.adapter
        self.body, self.adapter = body, ad
        self.index = np.flatnonzero(ad.vertex_groups["skin"] > 0.5)
        remap = np.full(ad.num_vertices, -1, np.int32)
        remap[self.index] = np.arange(len(self.index))
        keep = (ad.vertex_groups["skin"] > 0.5)[ad.quads].all(1)
        self.quads = remap[ad.quads[keep]].astype(np.int32)
        self.tris = quads_to_triangles_adaptive(body.v_tmpl[self.index].numpy(), self.quads).astype(np.int32)
        self.groups = {k: np.asarray(v[self.index]) for k, v in ad.vertex_groups.items()}
        idx = torch.as_tensor(self.index)
        self.names = tuple(ad.control_joint_names)
        self.joint = {n: i for i, n in enumerate(self.names)}
        use = [i for i, n in enumerate(ad.identity_names) if not n.startswith(("teeth", "eyes"))]
        self.identity = use
        self.v0, self.j0 = body.v_tmpl[idx], body.j_tmpl
        self.vb = body.v_basis[use][:, idx].reshape(len(use), -1)
        self.jb = body.j_basis[use].reshape(len(use), -1)
        self.lbs_idx, self.lbs_w = body.lbs_idx[idx], body.lbs_w[idx]
        self.parents, self.order = body.parents, body.fk_order
        g = self.groups
        self.cavity = (g["mouth_sock"] > 0.5) | (g["skin_exterior"] < 0.5) | (g["eye_sockets"] > 0.5)
        # Mouth, eye and nostril linings must not tip the normals of the rims they meet.
        outer = ~self.cavity[self.tris].any(1)
        self.tris_t = torch.as_tensor(np.column_stack([self.tris, outer]).astype(np.int64))
        self.hands = (g["left_hand"] > 0.5) | (g["right_hand"] > 0.5)
        # Which part of the body each point belongs to, so a hand can count for as much as a back.
        bones = ["head" if n in ("neck", "head") or "eye" in n else "torso" if "_" not in n or n.startswith("spine") or n.endswith("_shoulder")
                 else n[: n.index("_hand") + 5] if "_hand" in n else n.replace("_toe_base", "_foot") for n in self.names]
        self.parts = tuple(sorted(set(bones)))
        share = np.zeros((len(self.index), len(self.parts)))
        for k in range(self.lbs_idx.shape[1]):
            np.add.at(share, (np.arange(len(share)), np.array([self.parts.index(b) for b in bones])[self.lbs_idx[:, k].numpy()]), self.lbs_w[:, k].numpy())
        self.part = share.argmax(1)
        # Long limb bones, with the points each one carries and how far along the bone they sit.
        self.limbs = []
        for side in ("left", "right"):
            for bone, end in (("arm", "elbow"), ("elbow", "hand"), ("leg", "knee"), ("knee", "foot")):
                b, c = self.joint[f"{side}_{bone}"], self.joint[f"{side}_{end}"]
                w = (self.lbs_w * (self.lbs_idx == b)).sum(1)
                at = torch.nonzero(w > 1e-4)[:, 0]
                axis = self.j0[c] - self.j0[b]
                along = ((self.v0[at] - self.j0[b]) @ axis / (axis @ axis)).clamp(0, 1)
                self.limbs.append((b, c, at, w[at], along))

    def rest(self, beta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.v0 + (beta @ self.vb).view(-1, 3), self.j0 + (beta @ self.jb).view(-1, 3)

    def transforms(self, joints: torch.Tensor, rotvec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        local = rodrigues_batch(rotvec)
        R: list = [None] * len(self.parents)
        t: list = [None] * len(self.parents)
        for j in self.order:
            p = self.parents[j]
            if p < 0:
                R[j], t[j] = local[j], joints[j]
            else:
                R[j], t[j] = R[p] @ local[j], t[p] + R[p] @ (joints[j] - joints[p])
        R, t = torch.stack(R), torch.stack(t)
        return R, t - torch.einsum("jkl,jl->jk", R, joints)

    def untwisted(self, R: torch.Tensor, joints: torch.Tensor, rotvec: torch.Tensor) -> list[torch.Tensor]:
        """Per limb, the rotation each of its points really gets: the bone's own, less the twist it has not yet reached."""
        out = []
        for b, c, _, _, along in self.limbs:
            axis = joints[c] - joints[b]
            axis = axis / axis.norm().clamp_min(1e-9)
            r = rotvec[b]
            half = torch.sqrt((r * r).sum() + 1e-16) / 2
            turn = 2 * torch.atan2(torch.sin(half) / (2 * half) * (r @ axis), torch.cos(half))
            out.append(R[b] @ rodrigues_batch(axis[None] * (turn * (along - 1))[:, None]))
        return out

    def blend(self, joints: torch.Tensor, rotvec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-vertex 3x3 and translation, so rest-space normals and positions share one transform."""
        R, t = self.transforms(joints, rotvec)
        w = self.lbs_w
        M, T = torch.einsum("nk,nkij->nij", w, R[self.lbs_idx]), torch.einsum("nk,nki->ni", w, t[self.lbs_idx])
        # A limb's turn about its own length grows from nothing at its root to the whole at its end, as a real arm's does.
        # Applied all at once at the shoulder it wrings the armpit into a fold.
        for (b, _, at, wb, _), back in zip(self.limbs, self.untwisted(R, joints, rotvec)):
            root = R[b] @ joints[b] + t[b]
            M = M.index_add(0, at, wb[:, None, None] * (back - R[b]))
            T = T.index_add(0, at, wb[:, None] * (root - back @ joints[b] - t[b]))
        return M, T


def to_world(v: torch.Tensor) -> torch.Tensor:
    """GNM Y-up to the pipeline's Blender Z-up."""
    return torch.stack([v[..., 0], -v[..., 2], v[..., 1]], -1)


def vertex_normals(v: torch.Tensor, tris: torch.Tensor) -> torch.Tensor:
    a, b, c = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
    fn = torch.cross(b - a, c - a, dim=1)
    if tris.shape[1] == 4:  # the fourth column marks outer skin; linings only decide normals no outer face touches
        fn = fn * torch.where(tris[:, 3:] > 0, 1.0, 1e-4).to(fn.dtype)
    n = torch.zeros_like(v)
    for k in range(3):
        n = n.index_add(0, tris[:, k], fn)
    return n / n.norm(dim=1, keepdim=True).clamp_min(1e-12)


@dataclass
class View:
    name: str
    width: int
    height: int
    mask: np.ndarray
    normal: np.ndarray  # camera space, +x right, +y up, +z toward the camera
    contour: np.ndarray  # (K, 2) pixels
    contour_normal: np.ndarray  # outward, pixels
    tree: cKDTree
    inside: np.ndarray  # distance to the outline, pixels
    az0: float
    el0: float
    scale0: float
    raw: np.ndarray | None = None  # the normals as predicted, before `calibrate`
    zooms: tuple = ()  # close-ups of the head, hands and feet, each made from this same photograph
    full: tuple | None = None  # size of the whole photograph, when this is a cut-out of it
    at: tuple = (0, 0)  # where the cut-out starts
    edges: tuple | None = None  # points, outward directions and search tree: the outline plus every edge where one part hides another

    def close(self, part: str):
        return next((z for z in self.zooms if z.part == part), None)

    @property
    def tall(self) -> int:
        return self.full[1] if self.full else self.height

    @property
    def middle(self) -> tuple[float, float]:
        """The centre of the whole photograph, in this picture's pixels."""
        w, h = self.full or (self.width, self.height)
        return w / 2 - self.at[0], h / 2 - self.at[1]

    def cut(self, x0: int, y0: int, x1: int, y1: int) -> "View":
        """A cut-out that keeps the photograph's own camera."""
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(self.width, x1), min(self.height, y1)
        box = np.s_[y0:y1, x0:x1]

        def held(p, n):
            q = p - [x0, y0]
            ok = ((q > -0.5) & (q < [x1 - x0 - 0.5, y1 - y0 - 0.5])).all(1)
            return q[ok], n[ok]

        p, n = held(self.contour, self.contour_normal)
        out = replace(self, width=x1 - x0, height=y1 - y0, mask=self.mask[box], normal=self.normal[box], contour=p, contour_normal=n, tree=cKDTree(p) if len(p) else None, inside=self.inside[box],
                      raw=None, zooms=(), full=self.full or (self.width, self.height), at=(self.at[0] + x0, self.at[1] + y0), edges=None)
        p, n = held(*self.edges[:2]) if self.edges else (p, n)
        if len(p):
            out.edges = p, n, cKDTree(p)
        return out

    def add_depth(self, z: np.ndarray) -> None:
        """Use a predicted depth map for the edges inside the body, such as an arm crossing in front of the chest."""
        p, n = overlap_edges(np.where(self.mask, z, np.nan), self.tall / 1664)
        p, n = np.vstack([self.contour, p]), np.vstack([self.contour_normal, n])
        self.edges = p, n, cKDTree(p)

    def calibrate(self, tilt: np.ndarray) -> None:
        """Undo the estimator's per-image bias: a (2, 3) affine on the x and y components."""
        if self.raw is None:
            self.raw = self.normal
        self.tilt = tilt
        self.normal = _tilted(self.raw, tilt)
        for z in self.zooms:  # their broad shape came from this photograph, and its lean with it
            z.normal = _tilted(z.raw, tilt)


def _tilted(n: np.ndarray, tilt: np.ndarray) -> np.ndarray:
    xy = np.stack([n[..., 0], n[..., 1], np.ones(n.shape[:2], np.float32)], -1) @ tilt.T.astype(np.float32)
    r = np.linalg.norm(xy, axis=2, keepdims=True)
    xy *= np.minimum(1.0, 0.995 / np.maximum(r, 1e-6))
    return np.concatenate([xy, np.sqrt(1 - (xy**2).sum(2, keepdims=True))], 2).astype(np.float32)


def fit_tilt(predicted: np.ndarray, surface: np.ndarray) -> np.ndarray:
    """Robust affine from predicted to surface normal components, held close to the identity."""
    A = np.column_stack([predicted[:, :2], np.ones(len(predicted))])
    I = np.eye(2, 3)
    X, w = I.copy(), np.ones(len(A))
    for _ in range(12):
        prior = len(A) * np.diag([0.02, 0.02, 0.0])
        H = (A * w[:, None]).T @ A + prior
        X = np.linalg.solve(H, (A * w[:, None]).T @ surface[:, :2] + prior @ I.T).T
        e = ((A @ X.T - surface[:, :2]) ** 2).sum(1)
        w = 1 / (1 + e / 0.02) ** 2
    return X


def contour_points(mask: np.ndarray, step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.2)
    gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    pts = []
    for c in cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
        if len(c) > 20:
            pts.append(c[:, 0, :])
    p = np.concatenate(pts)
    n = -np.stack([gx[p[:, 1], p[:, 0]], gy[p[:, 1], p[:, 0]]], 1)
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-4
    # A pixel centre sits half a pixel inside the true edge.
    n = n[ok] / ln[ok, None]
    return p[ok].astype(np.float64) + 0.5 * n, n.astype(np.float64)


def overlap_edges(z: np.ndarray, scale: float, jump: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Edges inside the body where a nearer part hides a farther one, with the direction from near to far.

    `z` grows toward the camera and is NaN off the body. `scale` is the picture's height over 1664 pixels.
    """
    ok = np.isfinite(z)
    box = np.ones((2 * max(1, round(3 * scale)) + 1,) * 2, np.uint8)
    hi = cv2.dilate(np.where(ok, z, -1e3).astype(np.float32), box)
    lo = cv2.erode(np.where(ok, z, 1e3).astype(np.float32), box)
    # A limb also falls away steeply at its own outline, so stay clear of the background.
    deep = cv2.distanceTransform(np.pad(ok, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1] > 8 * scale
    step = ok & (hi - lo > jump) & (hi < 900) & (lo < 900)
    near = step & (z > (hi + lo) / 2)
    far = step & ~near
    soft = cv2.GaussianBlur(near.astype(np.float32) - far.astype(np.float32), (0, 0), 1.5)
    gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    edge = (near & deep & (cv2.dilate(far.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)) > 0)).astype(np.uint8)
    _, label, stats, _ = cv2.connectedComponentsWithStats(edge, connectivity=8)
    ys, xs = np.nonzero((stats[:, cv2.CC_STAT_AREA] > 25 * scale)[label] & (edge > 0))  # a few stray pixels are noise, not an edge
    n = -np.stack([gx[ys, xs], gy[ys, xs]], 1).astype(np.float64)
    ln = np.linalg.norm(n, axis=1)
    keep = ln > 1e-3
    n = n[keep] / ln[keep, None]
    return np.stack([xs, ys], 1)[keep].astype(np.float64) + 0.5 * n, n


def load_view(ws: Path, name: str, spec: dict, height: int) -> View:
    m = np.asarray(Image.open(ws / "maps" / f"{name}_mask.png").convert("L"))
    width = int(round(height * m.shape[1] / m.shape[0]))
    mask = cv2.resize(m, (width, height), interpolation=cv2.INTER_AREA) > 127
    raw = np.asarray(Image.open(ws / "maps" / f"{name}_normal.png").convert("RGB"))
    n = decode_normal_map(raw, blur_sigma=0.0)
    n = cv2.resize(n, (width, height), interpolation=cv2.INTER_AREA)
    n /= np.maximum(1e-6, np.linalg.norm(n, axis=2, keepdims=True))
    p, cn = contour_points(mask)
    c = spec["camera"]
    view = View(
        name, width, height, mask, n.astype(np.float32), p, cn, cKDTree(p),
        cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5), float(c["azimuth_deg"]), float(c["elevation_deg"]), float(c["ortho_scale_m"]),
    )
    if (ws / "maps" / f"{name}_depth.npy").exists():
        view.add_depth(load_depth(ws, name, width, height))
    where = ws / "maps" / "closeup.json"
    if where.is_file():
        view.zooms = tuple(Zoom(ws, key, e, n, height) for key, e in json.loads(where.read_text()).items() if e["view"] == name)
    return view


class Zoom:
    """A close-up's own features on the photograph's broad shape. The two part ways at about a centimetre of skin."""

    def __init__(self, ws: Path, name: str, entry: dict, normal: np.ndarray, height: int) -> None:
        self.part, self.box = entry["part"], entry["box"]
        raw = np.asarray(Image.open(ws / "maps" / "closeup" / f"{name}.png").convert("RGB"))
        near = decode_normal_map(raw, blur_sigma=0.0).astype(np.float32)
        size, side = near.shape[0], self.box[2]
        on = (raw.max(2) > 0).astype(np.float32)
        k = height / 2496
        grid = np.mgrid[0:size, 0:size][::-1].astype(np.float32)
        at = [(self.box[i] + (grid[i] + 0.5) * side / size) * k - 0.5 for i in (0, 1)]
        far = cv2.remap(normal.astype(np.float32), at[0], at[1], cv2.INTER_CUBIC)
        q = size // 8
        small = lambda a: cv2.resize(a, (q, q), interpolation=cv2.INTER_AREA)
        s = 11.0 / side * q
        share = cv2.GaussianBlur(small(on), (0, 0), s)
        low = lambda a: cv2.GaussianBlur(small(a * on[..., None]), (0, 0), s) / np.maximum(1e-3, share)[..., None]
        out = near + cv2.resize(low(far) - low(near), (size, size), interpolation=cv2.INTER_CUBIC)
        self.raw = self.normal = out / np.maximum(1e-6, np.linalg.norm(out, axis=2, keepdims=True))
        # Fade to the photograph toward the outline and the frame, where the two never line up exactly.
        deep = cv2.distanceTransform(np.pad(on[1:-1, 1:-1], 1).astype(np.uint8), cv2.DIST_L2, 5) * side / size
        edge = (3.0, 10.0) if self.part == "head" else (1.5, 3.0)
        self.weight = np.clip((deep - edge[0]) / edge[1], 0, 1).astype(np.float32)
        self.own = np.concatenate([self.normal * on[..., None], on[..., None]], 2)

    def spots(self, uv: np.ndarray, height: int) -> np.ndarray:
        """Where pixels of the photograph lie in the close-up."""
        return ((uv + 0.5) * 2496 / height - self.box[:2]) * self.normal.shape[0] / self.box[2] - 0.5

    def onto(self, lo, w: int, h: int, height: int) -> np.ndarray:
        """The close-up at the photograph's own fineness: normals, then coverage, for one patch of it."""
        k = self.normal.shape[0] / self.box[2] * 2496 / height
        soft = cv2.GaussianBlur(self.own, (0, 0), 0.4 * k)
        gx, gy = np.meshgrid(np.arange(w) + lo[0], np.arange(h) + lo[1])
        at = self.spots(np.stack([gx, gy], -1).reshape(-1, 2).astype(np.float64), height).reshape(h, w, 2).astype(np.float32)
        return cv2.remap(soft, at[..., 0], at[..., 1], cv2.INTER_LINEAR)


def load_depth(ws: Path, name: str, width: int, height: int) -> np.ndarray:
    z = np.load(ws / "maps" / f"{name}_depth.npy")
    ok = np.isfinite(z)
    full = cv2.resize(np.where(ok, z, 0).astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    share = cv2.resize(ok.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    return np.where(share > 0.999, full, np.nan)


def views_in(ws: Path) -> tuple[str, ...]:
    """The whole figures a workspace has, in the usual order. A character sheet has none from above or below, and these two come last, so the others keep their numbers."""
    cams = json.loads((ws / "cameras.json").read_text())
    return tuple(n for n in VIEW_ORDER if n in cams)


def load_views(ws: Path, height: int) -> list[View]:
    cams = json.loads((ws / "cameras.json").read_text())
    return [load_view(ws, n, cams[n], height) for n in views_in(ws)]


def camera_basis(az: torch.Tensor, el: torch.Tensor, roll: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right, up and toward-camera axes, matching CameraModel.from_orbit_dict at zero roll."""
    toward = torch.stack([az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()])
    right = torch.stack([az.cos(), az.sin(), torch.zeros_like(az)])
    up = torch.linalg.cross(toward, right)
    return roll.cos() * right + roll.sin() * up, roll.cos() * up - roll.sin() * right, toward


def raster(v: np.ndarray, tris: np.ndarray, right, up, toward, ppm: float, cx: float, cy: float, w: int, h: int):
    cam = CameraModel(cam_pos=toward * 4.0, right=right, up=up, fwd=-toward, width=w, height=h, camera_mode="ortho", cx=cx, cy=cy, ortho_scale_m=w / ppm)
    # The painter's rasteriser rounds to pixels, so draw at 4x coordinates only where precision matters (contours).
    return cam, rasterize_triangle_id_and_depth(v, tris, cam)


def barycentric(cam: CameraModel, v: np.ndarray, tris: np.ndarray, tid: np.ndarray, px: np.ndarray) -> np.ndarray:
    uv, _ = cam.project(v)
    a, b, c = (uv[tris[tid, k]] for k in range(3))
    d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    s = np.where(np.abs(d) > 1e-9, d, 1.0)
    w1 = ((px[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (px[:, 1] - a[:, 1])) / s
    w2 = ((b[:, 0] - a[:, 0]) * (px[:, 1] - a[:, 1]) - (px[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])) / s
    w = np.clip(np.stack([1 - w1 - w2, w1, w2], 1), 0, 1)
    w[np.abs(d) <= 1e-9] = 1 / 3
    return w / w.sum(1, keepdims=True)
