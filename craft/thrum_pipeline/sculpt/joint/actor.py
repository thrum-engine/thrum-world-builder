"""Turn a finished sculpt into an animated character: textures, eyes and mouth, expressions, movement and soft flesh.

    python -m thrum_pipeline.sculpt.joint.actor workspace/joint/ciara --tag v1

Everything is worked out from the sculpt and the shared body model, so the same code runs for every character.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ...appearance.gnm_appearance import generate_gnm_eye_texture, generate_gnm_oral_textures
from ...cast.motion import human_motion
from ...contract import ROOT
from ...export.skinned import Actor, Clip, Part, Rig, Surface, write_actor
from ...export.reduction import sparse_twists
from ..sparse_multires import catmull_clark_operator, compute_vertex_normals, quads_to_triangles_adaptive
from . import eyes as eye_parts
from .basewear import covers, dress, pattern, style_of, tone
from .creases import finer, softened
from .detail import Fine, pose_fine
from .form import shown
from .fit import State
from .model import Skin, load_views
from .nails import parts as nail_parts, steady
from .texture import atlas, bake, fill, fine_uv, to_linear, to_srgb
from .tissue import embed, lattice, write as write_flesh

# Shared motion code speaks these names; the rest keep the body model's own.
NAMES = {"hips": "Hips", "spine_1": "Spine", "spine_2": "Spine1", "spine_3": "Spine2", "neck": "Neck", "head": "Head", "left_eye": "EyeLeft", "right_eye": "EyeRight"}
for s, S in (("left", "Left"), ("right", "Right")):
    NAMES |= {f"{s}_shoulder": f"{S}Shoulder", f"{s}_arm": f"{S}Arm", f"{s}_elbow": f"{S}ForeArm", f"{s}_hand": f"{S}Hand", f"{s}_leg": f"{S}UpLeg",
              f"{s}_knee": f"{S}Leg", f"{s}_foot": f"{S}Foot", f"{s}_toe_base": f"{S}ToeBase"}
    NAMES |= {f"{s}_hand_{f}_{i}": f"{S}Hand{f.title()}{i}" for f in ("thumb", "index", "middle", "ring", "pinky") for i in (1, 2, 3, 4)}

# Expression name to (sampler class, strength). Several draws are averaged, so one odd sample does not become the smile.
FACES = {"Smile": ("HAPPY", 1.0), "SmileWide": ("SMILE_WIDE", 1.0), "BlinkLeft": ("WINK_LEFT", 1.0), "BlinkRight": ("WINK_RIGHT", 1.0), "Surprise": ("SURPRISE", 1.0),
         "Pucker": ("PUCKER", 1.0), "Funnel": ("FUNNELER", 1.0), "Frown": ("CORNERS_DOWN", 1.0), "Squint": ("SQUINT", 1.0), "Snarl": ("SNARL", 1.0)}


def faces(adapter) -> dict[str, np.ndarray]:
    """Vertex offsets of each named expression on the whole body model."""
    repo = str(ROOT / ".cache" / "gnm")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from gnm.shape.semantic_sampler import _EXPRESSION_DECODER_PATHS, Expression, ExpressionSampler

    net = ExpressionSampler(next(iter(_EXPRESSION_DECODER_PATHS.values())))
    out = {}
    for name, (kind, gain) in FACES.items():
        psi = np.asarray(net.sample_expression(Expression[kind], 32, np.random.default_rng(7)), np.float64).mean(0)
        out[name] = gain * adapter.evaluate_expression_deltas(psi[: adapter.expression_dim])
    return out


TWISTS = 3  # helper bones in every upper arm, forearm, thigh and shin


def rig_for(skin: Skin, st: State, surface: np.ndarray | None = None) -> tuple[Rig, np.ndarray]:
    """The 64 joints the sculpt was fitted with, a jaw, and helper bones that let skin turn gradually along a limb.

    Turning an arm's skin all at once at the shoulder wrings the armpit, so the sculpt was fitted with a turn that grows
    along the limb. Helper bones that take none, a third and two thirds of it give an ordinary skeleton the same skin.
    Returns the rig and the full model's weights.
    """
    full = np.zeros(len(skin.adapter.identity_names))
    full[skin.identity] = st.beta.numpy()
    b = skin.adapter.build_89_joint_rig(full)
    w = np.zeros((skin.adapter.num_vertices, 65))
    ctrl = np.r_[np.arange(64), np.asarray(skin.adapter.deform_control_indices)[64:88]]
    for j in range(88):  # helper joints that only spread twist fold back onto the joint they follow
        w[:, ctrl[j]] += b.weights[:, j]
    w[:, 64] = b.weights[:, 88]
    names = tuple(NAMES.get(n, n) for n in skin.names) + ("Jaw",)
    parent = np.r_[np.asarray(skin.parents), list(names).index("Head")].astype(int)
    pivot = np.vstack([b.joint_positions[:64], b.joint_positions[88]]).astype(np.float64)
    extras = {}
    if surface is not None:
        from .softbody.subject import JOINT_FIT, fit_joints, reweigh, topology

        top = topology()
        rest = surface[:len(skin.index)]
        reference = skin.rest(st.beta)[0].numpy()
        pivot, moved = fit_joints(top, reference, rest, pivot)
        extras = {"thrumJointFit": JOINT_FIT, "shift_mm": moved}
        # Only the limb weights that cross an elbow or a knee need sliding.
        adjusted = reweigh(top, rest, pivot)
        for lead, segment, _, _, _ in skin.limbs:
            if names[segment].endswith(("ForeArm", "Leg")):
                combined = w[skin.index, lead] + w[skin.index, segment]
                total = adjusted[:, lead] + adjusted[:, segment]
                ok = total > 0
                ix = skin.index[ok]
                w[ix, lead] = combined[ok] * (adjusted[ok, lead] / total[ok])
                w[ix, segment] = combined[ok] - w[ix, lead]
    twists = {}
    for bone, end, at, _, along in skin.limbs:
        if surface is not None:
            local = np.flatnonzero(w[skin.index, bone] > 0)
            axis = pivot[end] - pivot[bone]
            s = ((rest[local] - pivot[bone]) @ axis / (axis @ axis)).clip(0, 1) * TWISTS
            at = skin.index[local]
        else:
            at, s = skin.index[at.numpy()], along.numpy().astype(np.float64) * TWISTS
        low = np.minimum(s.astype(int), TWISTS - 1)
        own, more = w[at, bone].copy(), np.zeros((len(w), TWISTS + 1))
        more[at, low] = own * (1 - (s - low))
        more[at, low + 1] = own * (s - low)
        w[at, bone] = more[at, TWISTS]
        axis = pivot[end] - pivot[bone]
        for k in range(TWISTS):
            twists[len(names)] = (axis / np.linalg.norm(axis), k / TWISTS - 1)
            names += (f"{names[bone]}Twist{k + 1}",)
            parent, pivot = np.r_[parent, bone], np.vstack([pivot, pivot[bone] + k / TWISTS * axis])
        w = np.column_stack([w, more[:, :TWISTS]])
    return Rig("Thrum GNM body", names, parent, pivot, twists, extras), w


def rebind(skin: Skin, fine: Fine, st: State, x: np.ndarray, rig: Rig, w: np.ndarray,
           *, exported: np.ndarray | None = None) -> np.ndarray:
    """The resting surface that gives exactly the sculpt back when this skeleton takes the photographed pose.

    What little a skeleton of whole bones cannot do of the sculpt's gradual turns goes into the resting shape.
    `w` holds the cage weights. The first subdivision uses the weights that
    actually reach the renderer, including any twist reduction and nail anchors.
    """
    from scipy.spatial.transform import Rotation

    from .motion_check import Mover

    _, joints = skin.rest(st.beta)
    M, T = (a.numpy().astype(np.float64) for a in skin.blend(joints, st.pose))
    q = np.tile([0, 0, 0, 1.0], (len(rig.names), 1))
    q[:64] = Rotation.from_rotvec(st.pose.numpy().astype(np.float64)).as_quat()
    m = Mover.of(rig.names, rig.parent, rig.pivot)
    R, t = m.pose(rig.follow(q), m.offset)
    fat = lambda a: np.asarray(fine.P @ a.reshape(len(a), -1))
    A, a = fat(M).reshape(-1, 3, 3), fat(T)
    B, b = fat(np.einsum("nj,jkl->nkl", w, R)).reshape(-1, 3, 3), fat(w @ t)
    if exported is not None:
        B[:len(exported)] = (exported @ R.reshape(len(R), 9)).reshape(-1, 3, 3)
        b[:len(exported)] = exported @ t
    return np.linalg.solve(B, (np.einsum("nij,nj->ni", A, x) + a - b)[..., None])[..., 0]


def split_corners(quads: np.ndarray, uv: np.ndarray):
    """One vertex per distinct (vertex, texture coordinate), so the texture seams survive export."""
    key = np.column_stack([quads.reshape(-1), np.rint(uv.reshape(-1, 2) * 65536).astype(np.int64)])
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return quads.reshape(-1)[first], uv.reshape(-1, 2)[first], inv.reshape(-1, 4)


def painted(albedo: np.ndarray, fine: Fine, inside: np.ndarray, sheet: tuple) -> np.ndarray:
    """The skin's picture with underwear painted over it, so that no picture shows what the underwear covers."""
    rc, q, bw = sheet
    out = to_linear(albedo.astype(np.float32))
    out[rc[:, 0], rc[:, 1]] = tone(np.einsum("nk,nk->n", bw, inside[fine.quads[q]]), out[rc[:, 0], rc[:, 1]], 0.0008)
    known = np.zeros(albedo.shape[:2], bool)
    known[rc[:, 0], rc[:, 1]] = True
    return (to_srgb(fill(out.astype(np.float32), known, len(albedo))) * 255 + 0.5).astype(np.uint8)


def relief(fine: Fine, x: np.ndarray, quads1: np.ndarray, uv1: np.ndarray, uv2: np.ndarray, sheet: tuple, size: int, folder: Path) -> np.ndarray:
    """Normal map carrying the finest sculpt level, and the lines of hands and feet, onto the lighter mesh that is animated."""
    n1 = len(np.unique(quads1))
    nf = compute_vertex_normals(x, fine.tris)
    nc = softened(folder, fine, x, nf[:n1])  # the lighter mesh leaves with these, so the map must be measured against them
    rc, q, bw = sheet
    want = finer(folder, fine, x, uv2, sheet, np.einsum("nk,nkc->nc", bw, nf[fine.quads[q]]), size)
    # Children keep their parent's order: four fine quads per coarse quad.
    parent, corner = q // 4, uv2[q]
    puv = np.einsum("nk,nkc->nc", bw, corner)
    a, b, c, d = (uv1[parent, k] for k in range(4))
    s = np.full((len(q), 2), 0.5)
    for _ in range(6):
        u, v = s[:, :1], s[:, 1:]
        f = (1 - u) * (1 - v) * a + u * (1 - v) * b + u * v * c + (1 - u) * v * d - puv
        du, dv = (1 - v) * (b - a) + v * (c - d), (1 - u) * (d - a) + u * (c - b)
        det = du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0]
        det = np.where(abs(det) < 1e-12, 1e-12, det)
        s = np.clip(s - np.stack([(f[:, 0] * dv[:, 1] - f[:, 1] * dv[:, 0]) / det, (du[:, 0] * f[:, 1] - du[:, 1] * f[:, 0]) / det], 1), 0, 1)
    u, v = s[:, 0], s[:, 1]
    w = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1)
    base = np.einsum("nk,nkc->nc", w, nc[quads1[parent]])
    P = x[quads1[parent]]
    e1, e2 = uv1[parent, 1] - uv1[parent, 0], uv1[parent, 3] - uv1[parent, 0]
    p1, p2 = P[:, 1] - P[:, 0], P[:, 3] - P[:, 0]
    det = e1[:, 0] * e2[:, 1] - e2[:, 0] * e1[:, 1]
    T = (p1 * e2[:, 1:] - p2 * e1[:, 1:]) * np.sign(det)[:, None]
    unit = lambda a: a / np.maximum(1e-12, np.linalg.norm(a, axis=1, keepdims=True))
    base, want = unit(base), unit(want)
    T = unit(T - base * (T * base).sum(1, keepdims=True))
    B = np.cross(base, T) * np.sign(det)[:, None]
    t = np.stack([(want * T).sum(1), (want * B).sum(1), np.maximum(0.1, (want * base).sum(1))], 1)
    img = np.full((size, size, 3), (0.0, 0.0, 1.0))
    img[rc[:, 0], rc[:, 1]] = unit(t)
    return np.clip(np.rint((img * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8)


def natural_tone(albedo: np.ndarray, hue: float = 50.0) -> list[float]:
    """Linear RGB factors that would turn this skin's overall hue to one typical of real skin, lightness and strength kept.

    Generated photographs lean pink. The texture stays true to them; the viewer offers this as a switch.
    """
    import cv2

    from .texture import to_linear

    mid = np.median(albedo[::4, ::4].reshape(-1, 3), axis=0)
    lab = cv2.cvtColor((mid[None, None] / 255).astype(np.float32), cv2.COLOR_RGB2LAB)[0, 0]
    c = np.hypot(lab[1], lab[2])
    want = np.array([[[lab[0], c * np.cos(np.radians(hue)), c * np.sin(np.radians(hue))]]], np.float32)
    rgb = cv2.cvtColor(want, cv2.COLOR_LAB2RGB)[0, 0]
    return [round(float(v), 3) for v in to_linear(rgb * 255) / to_linear(mid)]


def flesh(skin: Skin, rig: Rig, x: np.ndarray, w: np.ndarray, n: np.ndarray) -> np.ndarray:
    """How much soft tissue lies between each skin point and its bone, 0 to 1. Measured, not painted.

    A thigh, belly or breast stands far off the bone line and moves; a shin, wrist or skull lies on it and does not.
    """
    seg = [(i, int(p)) for i, p in enumerate(rig.parent) if p >= 0]
    depth = np.full(len(x), np.inf)
    for c, p in seg:
        near = (w[:, p] + w[:, c]) > 0.05
        a, b = rig.pivot[p], rig.pivot[c]
        ab = b - a
        L = ab @ ab
        if not near.any() or L < 1e-8:
            continue
        t = np.clip((x[near] - a) @ ab / L, 0, 1)
        depth[near] = np.minimum(depth[near], np.linalg.norm(x[near] - a - t[:, None] * ab, axis=1))
    depth[~np.isfinite(depth)] = 0
    m = np.clip((depth - 0.055) / 0.10, 0, 1)
    m = m * m * (3 - 2 * m)
    names = list(rig.names)
    stiff = [i for i, k in enumerate(names) if any(s in k for s in ("Head", "Jaw", "Eye", "Hand", "Foot", "Toe"))]
    return m * np.clip(1 - 1.5 * w[:, stiff].sum(1), 0, 1)


def moves(rig: Rig, x: np.ndarray, n: np.ndarray, w: np.ndarray, log=print) -> tuple[list[Clip], dict]:
    """The shared movements, with arms and feet held only as wide as this build needs to clear itself."""
    from .motion_check import Mover, clearance

    order = np.argsort(-w, axis=1)[:, :4]
    top = np.take_along_axis(w, order, 1)
    pick = np.random.default_rng(0).choice(len(x), min(len(x), 12000), replace=False)
    skinned = (x[pick], n[pick], order[pick], (top / top.sum(1, keepdims=True))[pick])
    m = Mover.of(rig.names, rig.parent, rig.pivot)
    leg = rig.at("LeftUpLeg")[1] - rig.at("LeftFoot")[1]

    def clip(name, arms, feet):
        c = human_motion(rig, name, stride=min(1.11, 1.25 * leg), arms_out=arms, feet_out=(feet, feet * 1.5))
        c.rotation = rig.follow(c.rotation)
        return c

    def depth(c):
        t = np.tile(m.offset, (len(c.root), 1, 1))
        t[:, rig.root] = c.root
        return clearance(m, *skinned, c.rotation, t, poses=8)

    arms, feet = 0.12, 0.08
    walk = clip("Walk", arms, feet)
    while (d := depth(walk))["leg_in_leg_mm"] > 4 and feet < 0.17:
        feet += 0.015
        walk = clip("Walk", arms, feet)
    while (d := depth(walk))["arm_in_trunk_mm"] > 3 and arms < 0.75:
        arms += 0.05
        walk = clip("Walk", arms, feet)
    log(f"[actor] arms out {arms:.2f}, feet out {feet:.3f} m, contact {d}")
    return [clip("Idle", arms, feet), walk, clip("Wave", arms, feet)], {"arms_out": round(arms, 3), "feet_out": round(feet, 3)}


def bind(skin: Skin, fine: Fine, st: State, x: np.ndarray, nails: Path, n1: int, *, fit_rig: bool):
    """Use the same resting points for export and the parts that attach to it.

    A fitted skeleton can have different pivots, twist weights and a
    different inverse bind even though the photographed pose is identical.
    """
    rig, wfull = rig_for(skin, st, x if fit_rig else None)
    w1 = fine.P[:n1] @ wfull[skin.index]
    if nails.is_file():
        w1 = steady(nails, fine, wfull[skin.index], w1)
    if fit_rig:
        w1 = sparse_twists(x[:n1], w1, rig.pivot, rig.parent, rig.twists)
    rest = rebind(skin, fine, st, x, rig, wfull[skin.index], exported=w1 if fit_rig else None)
    return rig, wfull, w1, rest


def build(ws: Path, tag: str, *, size: int = 4096, fit_rig: bool = False, log=print) -> Path:
    t0 = time.monotonic()
    out = ws / tag / "actor"
    out.mkdir(parents=True, exist_ok=True)
    skin, st = Skin(), State.load(ws / tag / "surface.npz")
    fine = Fine(skin)
    x = np.load(ws / tag / "detail_rest.npy")  # as the pictures of sheet 1 show the person: those are laid onto it
    if not (out / "albedo.png").is_file():
        rep = bake(skin, fine, st, x, load_views(ws, 1248), ws, out, size=size, log=log)
        (out / "texture.json").write_text(json.dumps(rep, indent=1))
    albedo = np.asarray(Image.open(out / "albedo.png").convert("RGB"))
    shaved = x
    x = np.load(shown(ws / tag)).astype(x.dtype)
    gone = x.astype(np.float64) - shaved  # what form.py moved: this much the shaved heads of sheet 1 lack
    full = np.zeros(len(skin.adapter.identity_names))
    full[skin.identity] = st.beta.numpy()
    pieces = skin.adapter.split_parts(full)
    n0 = len(skin.index)
    op, quads1 = catmull_clark_operator(n0, skin.quads)
    n1 = op.shape[0]
    P1 = fine.P[:n1]
    nails = ws / tag / "nails.npz"
    sculpt = x
    rig, wfull, w1, x = bind(skin, fine, st, sculpt, nails, n1, fit_rig=fit_rig)
    if fit_rig:
        log(f"[actor] measured joint shifts from the identity, mm {rig.extras['shift_mm']}")
    log(f"[actor] skin moved p99 {np.percentile(np.linalg.norm(x - sculpt, axis=1), 99) * 1e3:.1f} mm at rest, to be exact in the photographed pose")
    style = style_of(ws)
    kept = covers(x, style)
    if min(kept.values()) < 10:
        raise RuntimeError(f"The base underwear does not cover this body: {kept}")
    x, inside = dress(x, style), pattern(style)[2]
    log(f"[actor] wears {style}, places it must hide lie {min(kept.values()):.0f} mm or more inside its hems")
    ex = {k: d.copy() for k, d in faces(skin.adapter).items()}
    seated, spreads, lids = eye_parts.seat_pair(skin, x[:n0], pieces), {}, {}
    for e in seated:
        spreads[e.side] = eye_parts.Spread(skin, x[:n0], np.r_[e.upper, e.lower])
        x = x + fine.P @ eye_parts.rest_on(e, x[:n0], spreads[e.side])
    for e in seated:
        S = e.side.title()
        for k, d in ex.items():
            if k != "Blink" + S:
                d[skin.index] += eye_parts.rest_on(e, x[:n0] + d[skin.index], spreads[e.side])
        shut, half = eye_parts.blink(e, x[:n0], ex["Blink" + S][skin.index], spreads[e.side])
        ex["Blink" + S][skin.index] = shut
        ex["BlinkArc" + S] = np.zeros_like(ex["Blink" + S])
        ex["BlinkArc" + S][skin.index] = half
        lids[e.side] = eye_parts.report(e, x[:n0], shut, half, spreads[e.side])
    log(f"[actor] eyes {lids}")
    x1 = x[:n1]
    uv1, uv2 = fine_uv(skin, fine, 1), fine_uv(skin, fine, 2)
    sheet = atlas(fine.quads, uv2, size)
    normal = relief(fine, x, quads1, uv1, uv2, sheet, size, ws / tag)
    Image.fromarray(normal).save(out / "normal.png")
    tint = natural_tone(albedo)
    albedo = painted(albedo, fine, inside, sheet)
    log(f"[actor] maps {time.monotonic() - t0:.0f}s")
    src, uv, quads = split_corners(quads1, uv1)
    tris = quads_to_triangles_adaptive(x1[src], quads).astype(np.int64)
    # Shared normals across texture seams, taken from the finest level.
    n = softened(ws / tag, fine, x, compute_vertex_normals(x, fine.tris)[:n1])[src]
    take_back(out / "shaved.bin", gone[:n1][src], softened(ws / tag, fine, x - gone, compute_vertex_normals(x - gone, fine.tris)[:n1])[src] - n)
    soft = flesh(skin, rig, x1, w1, n)
    morphs = {k: (P1 @ d[skin.index])[src] for k, d in ex.items()}
    outer = ~(P1 @ skin.cavity.astype(np.float64) > 0.5)
    n1s = compute_vertex_normals(x, fine.tris)[:n1]
    lat = lattice(x1[outer], n1s[outer], soft[outer], w1[outer])
    corner, bary = embed(lat, x1)
    tissue = write_flesh(lat, out)
    held = tissue["keep"][corner].all(1) & (bary.sum(1) > 0.5)
    bary, corner = np.where(held[:, None], bary, 0), np.where(held[:, None], tissue["remap"][corner], 0)
    flip = lambda a: np.column_stack([a[:, 0], 1 - a[:, 1]]).clip(0, 1)
    parts = [Part("Body", "Skin", x1[src], tris, flip(uv), w1[src], n / np.linalg.norm(n, axis=1, keepdims=True), morphs, {"_FLESH_NODE": corner[src].astype(np.float32), "_BASEWEAR": inside[:n1][src].astype(np.float32), "_FLESH_WEIGHT": bary[src].astype(np.float32)})]
    # Eyes, teeth and tongue ride along with the skin around them.
    v = skin.adapter.evaluate_neutral(full)[0]
    base = v[skin.index]
    moved = x[: len(skin.index)] - (fine.P[: len(skin.index)] @ base)
    g = skin.groups
    eye_tex, _ = generate_gnm_eye_texture(size=1024)
    oral = generate_gnm_oral_textures(skin.adapter, pieces["UpperTeethGums"], pieces["LowerTeethGums"], pieces["Tongue"])
    surfaces = [Surface("Skin", albedo, 0.5, normal), Surface("Eye", eye_tex, 0.08), Surface("Cornea", np.full((4, 4, 3), 255, np.uint8), 0.03),
                Surface("Teeth", oral["teeth_gums_albedo"], 0.2), Surface("Tongue", oral["tongue_albedo"], 0.35)]
    if nails.is_file():
        part, look = nail_parts(nails, fine, x, wfull[skin.index], uv2, albedo)
        parts.append(part)
        surfaces.append(look)
    lips = (g["upper_lip"] > 0.5) | (g["lower_lip"] > 0.5)
    for name, pm in pieces.items():
        if name == "Body":
            continue
        near = (g["left_orbital_region"] > 0.5) if name.endswith("Left") else (g["right_orbital_region"] > 0.5) if name.endswith("Right") else lips
        shift = np.median(moved[near & ~skin.cavity], axis=0)
        s, u, q = split_corners(pm.quads, pm.quad_uvs)
        e = next((e for e in seated if name in ("Eye" + e.side.title(), "Cornea" + e.side.title())), None)
        pv = pm.vertices[s] + shift if e is None else e.place(pm.vertices[s])
        f = quads_to_triangles_adaptive(pv, q).astype(np.int64)
        gi = pm.vertex_indices[s]
        surf = "Eye" if name.startswith("Eye") else "Cornea" if name.startswith("Cornea") else "Tongue" if name == "Tongue" else "Teeth"
        parts.append(Part(name, surf, pv, f, flip(u), wfull[gi], None, {} if surf in ("Eye", "Cornea") else {k: d[gi] for k, d in ex.items()}))
    # The wet parts of the eye follow the lids through every expression.
    head = np.zeros(len(rig.names))
    head[list(rig.names).index("Head")] = 1.0
    flat = {k: P1 @ d[skin.index] for k, d in ex.items()}
    for e in seated:
        S = e.side.title()
        e.upper, e.lower = (eye_parts.finer(k, quads1) for k in (e.upper, e.lower))
        for name, surf, shape, q in (("Tears", "Tears", eye_parts.ribbon, eye_parts.ribbon_quads()), ("Caruncle", "Caruncle", eye_parts.corner, eye_parts.corner_quads())):
            p = shape(e, x1)
            bend = {k: shape(e, x1 + d) - p for k, d in flat.items() if "Blink" not in k or k == "Blink" + S}
            # Shut, the lids lie flat on the eyeball, so the wet parts sink behind them.
            r = p + bend["Blink" + S] - e.centre
            bend["Blink" + S] -= 0.0012 * r / np.linalg.norm(r, axis=1, keepdims=True)
            arc = "BlinkArc" + S
            bend[arc] = shape(e, x1 + 0.5 * flat["Blink" + S] + flat[arc]) - p - 0.5 * bend["Blink" + S]
            f = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
            fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
            back = (fn * (p[f].mean(1) - e.centre)).sum(1) < 0
            f[back] = f[back][:, ::-1]
            parts.append(Part(name + S, surf, p, f.astype(np.int64), np.zeros((len(p), 2)) + 0.5, np.tile(head, (len(p), 1)), None, {k: bend.get(k, np.zeros_like(p)) for k in ex}))
    surfaces += [Surface("Tears", np.full((4, 4, 3), 255, np.uint8), 0.02), Surface("Caruncle", np.full((4, 4, 3), (196, 122, 112), np.uint8), 0.28)]
    clips, fit = moves(rig, x1, compute_vertex_normals(x, fine.tris)[:n1], w1, log)
    path = out / "character.glb"
    sha = write_actor(Actor(rig, surfaces, parts, clips), path)
    (out / "actor.json").write_text(json.dumps({"sha256": sha, "vertices": int(sum(len(p.v) for p in parts)), "triangles": int(sum(len(p.f) for p in parts)), "expressions": list(ex), "clips": [c.name for c in clips],
                                                "stance": fit, **({"rig": rig.extras} if fit_rig else {}), "eyes": lids, "natural_tone": tint, "wears": style, "flesh": {k: tissue[k] for k in ("nodes", "tetrahedra", "free")}}, indent=1))
    log((out / "actor.json").read_text())
    log(f"[actor] {path.name} ready after {time.monotonic() - t0:.1f} s")
    return path


def take_back(path: Path, moved: np.ndarray, turned: np.ndarray) -> int:
    """The way back to the shaved head, for pages that compare her with pictures of it: which vertices of the body, how far they go, and how their normals change. No file where there is none."""
    path.unlink(missing_ok=True)
    k = np.flatnonzero((np.abs(moved).max(1) > 1e-6) | (np.abs(turned).max(1) > 1e-3)) if np.abs(moved).max() > 1e-6 else np.zeros(0, int)
    if len(k):
        path.write_bytes(np.uint32([len(k)]).tobytes() + k.astype("<u4").tobytes() + (-moved[k]).astype("<f4").tobytes() + turned[k].astype("<f4").tobytes())
    return len(k)


def given_back(path: Path, points: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points and normals of a published body as the shaved head has them: what take_back wrote, put to use. Without such a file they are as they are."""
    if not path.is_file():
        return points, normals
    data = path.read_bytes()
    n = int(np.frombuffer(data, "<u4", 1)[0])
    k = np.frombuffer(data, "<u4", n, 4)
    by, lean = (np.frombuffer(data, "<f4", 3 * n, 4 + 4 * n + 12 * n * i).reshape(-1, 3) for i in range(2))
    points, normals = np.array(points), np.array(normals)
    points[k] += by
    normals[k] += lean
    normals[k] /= np.maximum(np.linalg.norm(normals[k], axis=1, keepdims=True), 1e-9)
    return points, normals


def below_the_neck(path: Path) -> np.ndarray:
    """Where the skin of a published character lies that neither neck, head, hands nor feet move, in metres: what clothes and flesh are made for. Rows of other skin are nan."""
    raw = path.read_bytes()
    size = int.from_bytes(raw[12:16], "little")
    doc, blob = json.loads(raw[20 : 20 + size]), raw[28 + size :]

    def read(i: int) -> np.ndarray:
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        kind, n = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]], {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        at, step = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride", 0) or n * np.dtype(kind).itemsize
        return np.ndarray((a["count"], n), kind, blob, at, (step, np.dtype(kind).itemsize)).astype(np.float64)

    skin = max((m["primitives"][0]["attributes"] for m in doc["meshes"]), key=lambda a: doc["accessors"][a["POSITION"]]["count"])
    names = [doc["nodes"][j].get("name", "") for j in doc["skins"][0]["joints"]]
    above = np.array([any(k in n for k in ("Head", "Neck", "Jaw", "Eye", "Hand", "Foot", "Toe")) for n in names])
    share = sum((read(skin[f"WEIGHTS_{k}"]) * above[read(skin[f"JOINTS_{k}"]).astype(int)]).sum(1) for k in range(4) if f"WEIGHTS_{k}" in skin)
    return np.where(share[:, None] < 0.01, read(skin["POSITION"]), np.nan)


def publish(path: Path, name: str) -> None:
    """Put a character where the pages find it. Clothes and flesh are made for one body and say for which. When only the head has changed since, they still
    fit, and the new one names the older ones whose body it shares."""
    home = ROOT / "web/public/actors"
    slug = name.lower().replace(" ", "-")
    (home / slug).mkdir(parents=True, exist_ok=True)
    about = json.loads((path.parent / "actor.json").read_text())
    if (home / slug / "character.glb").is_file():
        old, was, now = json.loads((home / slug / "actor.json").read_text()), below_the_neck(home / slug / "character.glb"), below_the_neck(path)
        far = np.nanmax(np.linalg.norm(was - now, axis=1)) * 1000 if was.shape == now.shape else np.inf
        about["same_body_as"] = sorted({old["sha256"], *old.get("same_body_as", [])} - {about["sha256"]}) if far < 0.15 else []
        print(f"[actor] below the neck at most {far:.3f} mm from the one it replaces: " + ("clothes and flesh still fit" if far < 0.15 else "clothes and flesh have to be made again"))
    for f in ("character.glb", "flesh.json", "flesh.bin"):
        shutil.copy(path.parent / f, home / slug / f)
    (home / slug / "shaved.bin").unlink(missing_ok=True)
    if (path.parent / "shaved.bin").is_file():
        shutil.copy(path.parent / "shaved.bin", home / slug / "shaved.bin")
    (home / slug / "actor.json").write_text(json.dumps(about, indent=1))
    index = home / "index.json"
    rows = [r for r in (json.loads(index.read_text()) if index.is_file() else []) if r["id"] != slug]
    index.write_text(json.dumps(sorted([*rows, {"id": slug, "name": name}], key=lambda r: r["id"]), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--fit-rig", action="store_true", help="Calibrate bones, joint weights and four-influence skinning against the final sculpt")
    ap.add_argument("--publish", metavar="NAME", help="Copy to the local viewer, http://127.0.0.1:5173/actor.html")
    a = ap.parse_args()
    torch.set_num_threads(5)
    built = build(a.workspace, a.tag, size=a.size, fit_rig=a.fit_rig)
    if a.publish:
        publish(built, a.publish)
