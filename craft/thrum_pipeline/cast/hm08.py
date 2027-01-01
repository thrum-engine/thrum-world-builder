"""CC0 HM08 adult cage, body-space garment attachments and visible-skin masks."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ..body.mpfb_space import (
    BODY_VERTEX_COUNT, TEMPLATES, _load_obj, _quads_to_triangles,
    base_vertices, lay_flat, rig_data,
)
from ..export.skinned import Part, Rig, Surface, normals, unit
from .form import rgb, smooth


@dataclass
class Body:
    rig: Rig
    vertices: np.ndarray
    weights: np.ndarray
    faces: np.ndarray
    hidden: np.ndarray


def adult(frame, years, height, athletic, mix, smile=0.) -> Body:
    """Use only the checked-in subset of the MPFB body space."""
    if frame not in ("male", "female") or not 18 <= years <= 100 or not 1.4 <= height <= 2.2:
        raise ValueError("This worker pattern fits adults of 1.40–2.20 metres")
    if len(mix) != 3 or min(mix) < 0 or not np.isclose(sum(mix), 1.) or not 0 <= athletic <= 1:
        raise ValueError("Expected three normalized shape weights and 0–1 athletic")
    v = base_vertices().copy()
    old = np.clip((years - 25) / 65, 0, 1)
    for age, level in (("young", 1 - old), ("old", old)):
        for group, w in zip(("african", "asian", "caucasian", "universal"), [*mix, athletic]):
            muscle = "-maxmuscle-averageweight" if group == "universal" else ""
            file = TEMPLATES / "targets/macrodetails" / f"{group}-{frame}-{age}{muscle}.target.gz"
            delta = np.loadtxt(file)
            v[delta[:, 0].astype(int)] += delta[:, 1:4] * (.1 * w * level)
    if smile:
        for side in ("Left", "Right"):
            for muscle, amount in (("mouthSmile", smile), ("cheekSquint", .29 * smile)):
                delta = np.loadtxt(TEMPLATES / "targets/faceunits" / (muscle + side + ".target"))
                v[delta[:, 0].astype(int)] += delta[:, 1:4] * (.1 * amount)
    v = lay_flat(v, height)
    names, parents, reg, w, faces = rig_data()
    parent = np.array([names.index(parents[k]) if parents[k] else -1 for k in names])
    rig = Rig("hm08_54", names, parent, (reg @ v)[:len(names)])
    # The body-space API omits helper vertices that drive garment bindings.
    helpers = json.loads((TEMPLATES / "weights.mixamo.json").read_text())["weights"]
    weights = np.zeros((len(v), len(names)))
    for joint, rows in helpers.items():
        rows = np.asarray(rows)
        weights[rows[:, 0].astype(int), names.index(joint.split(":")[-1])] = rows[:, 1]
    weights[:len(w), :w.shape[1]] = w
    weights /= weights.sum(1, keepdims=True)
    return Body(rig, v, weights, faces, np.zeros(len(v), dtype=bool))


def _pattern(path, count, body):
    lines = path.read_text().splitlines()
    start = lines.index("verts 0") + 1
    bound = np.array([l.split() for l in lines[start:start + count]], float)
    v = body.vertices
    scale = np.empty(3)
    for i, axis in enumerate("xyz"):
        record = next(line for line in lines if line.startswith(axis + "_scale "))
        _, a, b, d = record.split()
        scale[i] = abs(v[int(a), i] - v[int(b), i]) / float(d)
    hidden = " ".join(lines[lines.index("delete_verts") + 1:])
    for lo, hi in re.findall(r"(\d+)(?:\s*-\s*(\d+))?", hidden):
        body.hidden[int(lo):int(hi or lo) + 1] = True
    corners = bound[:, :3].astype(int)
    bary = bound[:, 3:6]
    points = np.sum(v[corners] * bary[:, :, None], axis=1) + bound[:, 6:] * scale
    weights = np.sum(body.weights[corners] * np.maximum(bary, 0)[:, :, None], axis=1)
    return points, weights / weights.sum(1, keepdims=True)


def _texture(path: Path, size):
    with Image.open(path) as src:
        return np.asarray(src.convert("RGB").resize((size, size), Image.Resampling.LANCZOS), float)


def _dyed_twill(texture, shell, trousers, facing):
    """Use the seams, denim variation and yarn pattern on the CC0 UV chart."""
    r, g, b = texture.transpose(2, 0, 1)
    is_denim = b > r + 8
    is_stripe = r > g + 6
    dye = np.where(is_denim[:, :, None], rgb(trousers), rgb(shell))
    dye[is_stripe] = rgb(facing)
    intensity = np.where(is_denim, g / 103, (g + b) / 127)
    intensity = np.where(is_stripe, r / 110, intensity)
    yarn = np.random.default_rng(4332).normal(0, .003, r.shape)
    return dye * np.clip(intensity + yarn, .28, 1.42)[..., None]


def _tailor(body, v, w, groups, faces, uv_faces, shirt, tall_boots):
    keep = np.ones(len(faces), dtype=bool)
    for side, sign in (("Left", 1), ("Right", -1)):
        ankle, knee = body.rig.at(side + "Foot"), body.rig.at(side + "Leg")
        trousers = (v[:, 0] * sign > 0) & (groups == 3)
        if tall_boots:
            # Tuck denim into a fitted boot shaft. Do this before generating normals.
            line = knee - ankle
            t = ((v - ankle) @ line / np.dot(line, line))[:, None]
            axis = ankle + t * line
            tucked = v - (v - axis) * .54 * (1 - smooth((t - .56) / .31))
            v[trousers] = tucked[trousers]
            # Remove the hidden lower cuff. Otherwise the foot's rotation
            # can pull a heel seam through the flexible shaft during swing.
            keep &= ~(trousers & (t[:, 0] < .32))[faces].all(1)
        if shirt:
            shoulder = body.rig.at(side + "Arm")
            elbow = body.rig.at(side + "ForeArm")
            arm = elbow - shoulder
            # Trim each cloth panel in its own local upper-arm cross section.
            where = (v - shoulder) @ arm / np.dot(arm, arm)
            # The waist of a wide coat can extend outside the shoulder. The
            # nearest part of the arm must be closer than the hem as well.
            sleeve = (v[:, 0] * sign > shoulder[0] * sign + .043) & (groups == 1)
            sleeve &= v[:, 1] > body.rig.at("Hips")[1] + .006
            trim = (where[faces].mean(1) > .76) & sleeve[faces].all(1)
            keep &= ~trim
            seam = np.intersect1d(faces[trim], faces[~trim])
            scale = np.linalg.norm(arm) / .252
            delta = v[seam] - (shoulder + where[seam, None] * arm)
            v[seam] = shoulder + .75 * arm + .067 * scale * unit(delta)
            w[seam] = body.rig.rigid(side + "Arm", len(seam))
    if shirt:
        torso = (groups != 3) & np.isin(np.arange(len(v)), faces[keep])
        v[torso, 1] += .052 * smooth((body.rig.at("Spine1")[1] - v[torso, 1]) / .27)
    return faces[keep], uv_faces[keep]


def fitted_garment(body: Body, clothing, dyes, *, shirt=False, tall_boots=False):
    """Drape an authored pattern, then diffuse its joint weights over sewn panels."""
    if clothing not in ("male_casualsuit05", "shoes04"):
        raise ValueError("Unsupported clothing pattern")
    shoe = clothing == "shoes04"
    root = TEMPLATES / "clothes" / clothing
    raw, uv, faces, uv_faces, _ = _load_obj(root / (clothing + ".obj"))
    v, w = _pattern(root / (clothing + ".mhclo"), len(raw), body)
    a, b = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    link = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(v), len(v)))
    link = link + link.T
    _, groups = connected_components(link, directed=False)
    normalized = link.multiply(1 / link.sum(axis=1)).tocsr()
    for _ in range(3):
        w = .52 * w + .48 * (normalized @ w)

    if shoe:
        for i, side in enumerate(("Left", "Right")):
            sole = groups == i
            w[sole] = body.rig.rigid(side + "Foot", np.count_nonzero(sole))
            # The input's two soles have slightly different thicknesses.
            v[sole, 1] -= v[sole, 1].min()
        name, size = "Footwear", 256
    else:
        faces, uv_faces = _tailor(body, v, w, groups, faces, uv_faces, shirt, tall_boots)
        name, size = ("Field shirt" if shirt else "Field jacket") + " and trousers", 512
    color = _texture(root / (clothing + "_diffuse.png"), size)
    if not shoe:
        color = _dyed_twill(color, **dyes)
    normal = _texture(root / (clothing + "_normal.png"), size)
    normal = unit(normal / 127.5 - 1) * 127.5 + 127.5
    surface = Surface(name, np.clip(color, 0, 255).astype("uint8"), .59 if shoe else .76,
                      normal.astype("uint8"), two_sided=True)
    pair, ids = np.unique(np.column_stack((faces.ravel(), uv_faces.ravel())), axis=0, return_inverse=True)
    triangles = _quads_to_triangles(ids.reshape(faces.shape))
    n = normals(v, _quads_to_triangles(faces))
    vi, ti = pair.T
    texture_uv = uv[ti] * [1, -1] + [0, 1]
    return surface, Part(name, name, v[vi], triangles, texture_uv, w[vi], n[vi])


def exposed_skin(body, tone, overlay, *, shirt=False):
    """Apply a removable, procedural pigment layer in a stable facial projection."""
    v = body.vertices[:BODY_VERTEX_COUNT]
    used = ~np.all(body.hidden[body.faces], axis=1)
    arm_edge = body.rig.at("LeftHand")[0] - .12
    if shirt:
        arm_edge = body.rig.at("LeftForeArm")[0] - .123
        center = v[body.faces].mean(1)
        used |= ((abs(center[:, 0]) > arm_edge) &
                 (center[:, 1] > body.rig.at("Hips")[1] - .14))
    face = body.faces[used]
    # Remove tiny isolated remnants entirely covered by the pattern.
    center = v[face].mean(1)
    face = face[(center[:, 1] >= body.rig.at("Neck")[1] - .12) |
                (abs(center[:, 0]) > arm_edge)]
    idx, refs = np.unique(face, return_inverse=True)
    n = normals(v, body.faces)[idx]
    eyes = .5 * (body.rig.at("EyeLeft") + body.rig.at("EyeRight"))
    scale = body.rig.at("EyeLeft")[0] / .031
    uv = (v[idx, :2] - eyes[:2]) * [1., -1.] / (.28 * scale) + .5
    uv[v[idx, 2] < eyes[2] - .065] = [.08, .27]
    # A separate patch carries the backs of the hands.
    uv[abs(v[idx, 0]) > .2] = [.91, .75]
    uv = np.clip(uv, .02, .98)
    y, x = np.mgrid[-.14:.14:512j, -.14:.14:512j]
    dye = np.broadcast_to(rgb(tone), (512, 512, 3)).copy()
    rng = np.random.default_rng(2291)

    def stain(center, width, tint, amount):
        u, v = center
        d = ((np.abs(x) - u) / width[0]) ** 2 + ((y - v) / width[1]) ** 2
        dye[:] += ((rgb(tint) - dye) * amount * np.exp(-d)[..., None])

    stain((.031, 0), (.02, .011), "5c352c", .41)
    stain((.039, .026), (.025, .02), "b64937", .21)
    stain((0, .034), (.012, .009), "b3533a", .23)
    stain((0, .064), (.022, .007), "9e4541", .61)
    if overlay == "freckles":
        mask = np.exp(-((y - .023) / .018) ** 2 - ((abs(x) - .025) / .043) ** 2)
        dye *= 1 - .25 * (rng.random(mask.shape) < .034 * mask)[..., None]
    if overlay == "stubble":
        mask = np.clip((y - .047 + abs(x) * .32) * 56, 0, 1) * (y < .11)
        mask *= np.clip(((abs(x) / .032) ** 2 + ((y - .064) / .013) ** 2) - .52, 0, 1)
        dye *= 1 - ((.13 + rng.random(mask.shape) * .25) * mask)[..., None]
    dye += rng.normal(0, 2.2, (512, 512, 1))
    surface = Surface("Pigment", np.clip(dye, 0, 255).astype("uint8"), .53)
    part = Part("Face and hands", surface.name, v[idx], refs.reshape(-1, 3), uv, body.weights[idx], n)
    return surface, part
