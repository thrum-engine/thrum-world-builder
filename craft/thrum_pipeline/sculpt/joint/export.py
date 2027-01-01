"""Seat the eyes and write the sculpt, its starting body and its cameras for the audit and the Inspector."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from scripts.build_mara_gnm_multires_stage0 import (
    _build_eye_lid_margins,
    _enforce_globe_clearance,
    _fit_flush_eyeball_globes,
    _seat_eyeballs_flush,
    export_clay_glb,
)

from .detail import Fine, pose_fine
from .fit import State, pose_body, view_rotvec
from .model import Skin


def export(skin: Skin, fine: Fine, st: State, x: np.ndarray, views, ws: Path, out: Path) -> Path:
    """The sculpt in the pose the photographs share, and once more as it stands in each of them.

    A person never holds quite the same pose twice, so a photograph can only be compared with the sculpt in its own.
    """
    from .run import solved_cameras

    path = _write(skin, fine, st, x, None, out)
    for k, vw in enumerate(views):
        _write(skin, fine, st, x, k, out / "posed" / vw.name)
    (out / "solved_cameras.json").write_text(json.dumps(solved_cameras(views, st), indent=1))
    return path


def _write(skin: Skin, fine: Fine, st: State, x: np.ndarray, k: int | None, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    rest, joints = skin.rest(st.beta)
    pose = st.pose if k is None else view_rotvec(skin, st, k)
    v0 = pose_body(skin, st, rest, joints, pose)[0].numpy().astype(np.float64)
    v = pose_fine(skin, fine, st, x, k)
    full = torch.zeros(len(skin.adapter.identity_names))
    full[skin.identity] = st.beta
    vr, jr = skin.body.evaluate_neutral(full)
    ref = skin.body.pose_lbs(vr, jr, pose).numpy().astype(np.float64)
    ref -= np.array([joints[0, 0], joints[0, 1] - 0.12, joints[0, 2]], dtype=np.float64)
    g = {k: np.asarray(a, dtype=np.float64) for k, a in skin.groups.items()}
    n0, q0 = len(v0), skin.quads
    ext = (fine.P @ skin.cavity.astype(np.float64)) < 0.5
    eyes = _seat_eyeballs_flush(skin.adapter, ref, skin.index, v[:n0], sculpted_skin_bl=v, recess_behind_lid_m=0.00035, skin_quads_l0=q0, skin_groups_l0=g)
    globes = _fit_flush_eyeball_globes(v[:n0], q0, g, eyes, skin.adapter, clearance_m=0.00035, sculpted_skin_l2=v, exterior_mask_l2=ext)
    v, pushed = _enforce_globe_clearance(v, fine.quads, globes, ext, clearance_m=0.00025)
    lids = _build_eye_lid_margins(v[:n0], q0, g, globes)
    path = out / "sculpt.glb"
    export_clay_glb(v, fine.quads, path, adapter=skin.adapter, eye_globes=globes, lid_margins=lids, include_eyes=True)
    if k is None:
        export_clay_glb(v0, q0, out / "base.glb", adapter=skin.adapter, include_eyes=False)
    print(f"[export] {path} verts={len(v)} eyelid vertices moved clear of the eyes={pushed}", flush=True)
    return path
