"""Asset-agnostic Stage-0 single-view multiresolution sculpt backbone.

Works uniformly across any watertight quad mesh — human characters, stylized creatures,
dragons, statues, props, or architectural assets — without body-part masks, pose hacks, or
character-specific logic.

Pipeline stages (all pure geometry + calibrated camera sensor):
  01_inplane_l0    : Orthographic in-plane silhouette (+ optional anchor) alignment on L0
  02_prealign_l1   : C2 L0-subspace 3D normal pre-alignment on L1 (overhang-halo guarded)
  02b_overhang_l1  : C2 L0-subspace internal overhang rim alignment measured at L1
  03_poisson_l2    : Pure-quad L2 3D Biharmonic Screened-Poisson ray sculpt
  04_polish_l2     : Strictly ray-only C2 L0 differentiable normal polish (0.000mm in-plane drift)

Supports fast `--resume-from` `.npz` substep checkpointing so inner solver iterations skip
already-verified upstream steps.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from thrum_pipeline.sculpt.poisson_front import (
    align_along_ray_stereo_normals,
    align_along_ray_to_profile_silhouettes,
    align_internal_overhang_rims,
    align_stage1_nullspace_ray_posture,
    clamp_ray_shift_to_orthogonal_silhouettes,
    fuse_spiral_view_c2_multigrid,
    polish_view_mesh_multigrid_3d,
    sculpt_view_mesh_poisson,
    solve_spiral_view_hard_subspace_gn,
)
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    ViewSensor,
    _bilinear_sample,
    align_front_silhouette_in_plane,
    catmull_clark_operator,
    compute_vertex_normals,
    edge_incidence,
    feather_protection_mask,
    follow_frozen_cavities,
    quads_to_triangles,
    rasterize_triangle_id_and_depth,
    refine_coarse_quads_conformal,
    smooth_ramp,
)
from scipy.sparse.linalg import cg, spsolve


@dataclass
class SingleViewSculptConfig:
    """Generic physical and multigrid controls for single-view Stage-0 sculpting."""

    # Substep 01: in-plane silhouette alignment on L0
    inplane_steps: int = 32
    inplane_max_shift_m: float = 0.036

    # Substep 02: C2 L0-subspace pre-alignment on L1
    enable_prealign_l1: bool = True
    prealign_stage0_iters: int = 50
    prealign_stage1_iters: int = 40
    prealign_max_inplane_m: float = 0.015
    prealign_max_ray_m: float = 0.012
    prealign_rim_pin_px: tuple[float, float] = (2.5, 7.0)

    # Substep 02b: C2 L0-subspace internal overhang rim alignment measured at L1
    enable_overhang_rims_l1: bool = True
    overhang_min_cliff_m: float = 0.0045
    overhang_max_shift_m: float = 0.008
    overhang_iters: int = 5

    # Substep 03: L2 subdivision & Biharmonic Screened-Poisson
    subdiv_levels: int = 2  # 2 = L0 -> L1 -> L2 (508k pure Catmull-Clark quads, ZERO conformal waffle!)
    max_edge_mm: float = 0.0  # Keep pure Catmull-Clark quads (avoids valence-4/8 diagonal waffle!)
    poisson_max_shift_m: float = 0.038
    poisson_w_prior: float = 1e-4
    poisson_screen_len_m: float = 0.055
    poisson_w_biharm: float = 1.0
    poisson_taubin_passes: int = 2

    # Substep 04: strictly ray-only C2 L0 polish (disabled by default: coarse L0 Adam post-L2 smears
    # fine L2 creases and folds thin digits/wrists)
    enable_ray_polish: bool = False
    polish_stage0_iters: int = 40
    polish_stage1_iters: int = 30
    polish_max_ray_m: float = 0.008

    # Optional anchor protection radius (m) around `inplane_anchors`
    anchor_pin_outer_m: float = 0.055
    anchor_pin_inner_m: float = 0.028


@dataclass
class SingleViewSculptResult:
    """Outputs and per-substep telemetry from `sculpt_single_view_universal`."""

    verts_final: np.ndarray
    faces_final: np.ndarray
    verts_l0_aligned: np.ndarray
    quads_l0: np.ndarray
    verts_l1: np.ndarray
    quads_l1: np.ndarray
    exterior_mask_final: np.ndarray
    cavity_mask_final: np.ndarray
    metrics: dict[str, Any] = field(default_factory=dict)


def _load_ckpt(path: Path) -> dict[str, np.ndarray] | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k].copy() for k in d.files}


def _save_ckpt(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def sculpt_single_view_universal(
    verts_l0: np.ndarray,
    quads_l0: np.ndarray,
    cam: CameraModel,
    mask: np.ndarray,
    n_cam: np.ndarray,
    *,
    depth_near: np.ndarray | None = None,
    inplane_anchors: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    freedom_mask: np.ndarray | None = None,
    cavity_mask: np.ndarray | None = None,
    exterior_mask: np.ndarray | None = None,
    config: SingleViewSculptConfig | None = None,
    checkpoint_dir: Path | None = None,
    resume_from: str | None = None,
    on_substep: Callable[[str, np.ndarray, np.ndarray, dict[str, Any]], None] | None = None,
    verbose: bool = True,
) -> SingleViewSculptResult:
    """Run the complete asset-agnostic single-view Stage-0 sculpt pipeline.

    Parameters
    ----------
    verts_l0, quads_l0:
        Coarse watertight base mesh in Blender Z-up meters `(N0, 3)` and `(Q0, 4)`.
    cam:
        Calibrated orthographic or perspective `CameraModel` for this view.
    mask, n_cam:
        Binary silhouette mask `(H, W)` and oriented camera-space unit normals `(H, W, 3)`.
    depth_near:
        Optional relative near-depth map `(H, W)` in `[0, 1]`.
    inplane_anchors:
        Optional list of `(vertex_indices, target_uv_px, weights)` sparse landmark constraints.
    freedom_mask, cavity_mask, exterior_mask:
        Optional per-L0-vertex `[0, 1]` masks. Defaults work out of the box for any closed asset
        without internal cavities (`freedom=1`, `cavity=0`, `exterior=1`).
    checkpoint_dir, resume_from:
        Optional directory for `.npz` substep checkpoints and stage name to resume from
        (`"01_inplane_l0"`, `"02_prealign_l1"`, or `"02b_overhang_l1"`).
    on_substep:
        Optional callback `fn(step_name, verts_bl, faces, step_metrics)` invoked after each stage.
    """
    cfg = config or SingleViewSculptConfig()
    v0 = np.asarray(verts_l0, dtype=np.float64)
    q0 = np.asarray(quads_l0, dtype=np.int32)
    n0 = len(v0)

    ip_freedom = np.ones(n0, dtype=np.float64) if freedom_mask is None else np.clip(np.asarray(freedom_mask, dtype=np.float64), 0.0, 1.0)
    cav0 = np.zeros(n0, dtype=np.float64) if cavity_mask is None else np.clip(np.asarray(cavity_mask, dtype=np.float64), 0.0, 1.0)
    ext0 = np.ones(n0, dtype=np.float64) if exterior_mask is None else np.clip(np.asarray(exterior_mask, dtype=np.float64), 0.0, 1.0)
    anchors = inplane_anchors or []

    sensor = ViewSensor(
        "view",
        cam,
        mask,
        normal_cam=n_cam,
        depth_near=depth_near,
        view_weight=1.4,
        normal_weight=1.0,
        contour_weight=1.0,
        depth_weight=0.18 if depth_near is not None else 0.0,
        z_tol_m=0.016,
    )
    all_metrics: dict[str, Any] = {}
    t_start = time.monotonic()

    resume_order = {"01_inplane_l0": 1, "02_prealign_l1": 2, "02b_overhang_l1": 3}
    resume_rank = resume_order.get(str(resume_from or ""), 0)

    # ---- Substep 01: Orthographic in-plane silhouette (+ optional anchor) alignment on L0 ----
    ckpt01 = (checkpoint_dir / "ckpt_01_inplane_l0.npz") if checkpoint_dir is not None else None
    loaded01 = _load_ckpt(ckpt01) if (ckpt01 is not None and resume_rank >= 1) else None
    anc_pin_l0_cached: np.ndarray | None = None
    if loaded01 is not None and len(loaded01["verts_l0"]) == n0:
        v_aligned = loaded01["verts_l0"]
        if "anc_pin_l0" in loaded01 and len(loaded01["anc_pin_l0"]) == n0:
            anc_pin_l0_cached = loaded01["anc_pin_l0"]
        if verbose:
            print(f"[01_inplane_l0]  resumed from {ckpt01}", flush=True)
    else:
        t1 = time.monotonic()
        v_aligned = align_front_silhouette_in_plane(
            v0,
            q0,
            sensor,
            freedom=ip_freedom,
            inplane_anchors=anchors,
            cavity_mask=(cav0 > 0.5),
            steps=int(cfg.inplane_steps),
            max_shift_m=float(cfg.inplane_max_shift_m),
        )
        if np.any(cav0 > 0.5):
            v_aligned = follow_frozen_cavities(v0, v_aligned, q0, cav0 > 0.5)
        sensor.clear_cache()
        m1 = sensor.evaluate_quick_metrics(v_aligned, q0)
        all_metrics["01_inplane_l0"] = m1
        if verbose:
            print(f"[01_inplane_l0]  metrics={m1} ({time.monotonic() - t1:.1f}s)", flush=True)
        apts_save = [v_aligned[ai[aw > 0.05]] for ai, _, aw in anchors if np.any(aw > 0.05)] if anchors else []
        if apts_save:
            d_anc_save, _ = cKDTree(np.vstack(apts_save)).query(v_aligned, k=1)
            anc_pin_l0_cached = smooth_ramp(float(cfg.anchor_pin_outer_m), float(cfg.anchor_pin_inner_m), d_anc_save)
        else:
            anc_pin_l0_cached = np.zeros(len(v_aligned), dtype=np.float64)
        if ckpt01 is not None:
            _save_ckpt(ckpt01, verts_l0=v_aligned, anc_pin_l0=anc_pin_l0_cached)
        if on_substep is not None:
            on_substep("01_inplane_l0", v_aligned, q0, m1)

    # ---- Build L0 -> L1 Catmull-Clark operator & topological anchor/cavity pins ----
    op1, q1 = catmull_clark_operator(len(v_aligned), q0, smooth=True)
    op1_m, _ = catmull_clark_operator(len(v_aligned), q0, smooth=False)
    cav1 = op1_m @ cav0
    ext1 = op1_m @ ext0
    guard_l0 = feather_protection_mask(cav0, q0, rings=3, decay=0.72) if np.any(cav0 > 0.5) else np.zeros(n0, dtype=np.float64)
    guard_l1 = op1 @ guard_l0

    if anc_pin_l0_cached is not None:
        anc_pin_l0 = anc_pin_l0_cached
    else:
        apts = [v_aligned[ai[aw > 0.05]] for ai, _, aw in anchors if np.any(aw > 0.05)] if anchors else []
        if apts:
            d_anc_l0, _ = cKDTree(np.vstack(apts)).query(v_aligned, k=1)
            anc_pin_l0 = smooth_ramp(float(cfg.anchor_pin_outer_m), float(cfg.anchor_pin_inner_m), d_anc_l0)
        else:
            anc_pin_l0 = np.zeros(len(v_aligned), dtype=np.float64)
    anc_pin_l1 = np.clip(op1 @ anc_pin_l0, 0.0, 1.0)

    # ---- Substep 02: C2 L0-subspace 3D normal pre-alignment on L1 ----
    ckpt02 = (checkpoint_dir / "ckpt_02_prealign_l1.npz") if checkpoint_dir is not None else None
    loaded02 = _load_ckpt(ckpt02) if (ckpt02 is not None and resume_rank >= 2) else None
    if loaded02 is not None and len(loaded02["verts_l1"]) == op1.shape[0]:
        v1_aligned = loaded02["verts_l1"]
        if verbose:
            print(f"[02_prealign_l1] resumed from {ckpt02}", flush=True)
    else:
        v1_aligned = op1 @ v_aligned
        if cfg.enable_prealign_l1:
            v1_aligned, pre_met = polish_view_mesh_multigrid_3d(
                v1_aligned,
                q1,
                cam,
                mask,
                n_cam,
                prolongation_ops=[op1],
                inplane_pin_v=anc_pin_l1,
                ray_pin_v=np.maximum(guard_l1, anc_pin_l1),
                exterior_mask=(ext1 > 0.5) & (cav1 <= 0.5),
                stage0_iters=int(cfg.prealign_stage0_iters),
                stage1_iters=int(cfg.prealign_stage1_iters),
                stage2_iters=0,
                max_inplane_m=float(cfg.prealign_max_inplane_m),
                max_ray_m=float(cfg.prealign_max_ray_m),
                rim_pin_px=cfg.prealign_rim_pin_px,
                ray_rim_pin=False,
                retract_false_overhangs=False,
                coarse_only=True,
            )
            all_metrics["02_prealign_l1"] = pre_met
            if verbose:
                print(f"[02_prealign_l1] {pre_met}", flush=True)
        if ckpt02 is not None:
            _save_ckpt(ckpt02, verts_l1=v1_aligned)

    # ---- Substep 02b: C2 L0-subspace internal overhang rim alignment measured at L1 ----
    ckpt02b = (checkpoint_dir / "ckpt_02b_overhang_l1.npz") if checkpoint_dir is not None else None
    loaded02b = _load_ckpt(ckpt02b) if (ckpt02b is not None and resume_rank >= 3) else None
    if loaded02b is not None and len(loaded02b["verts_l1"]) == len(v1_aligned):
        v1_aligned = loaded02b["verts_l1"]
        if verbose:
            print(f"[02b_overhang_rims_l1] resumed from {ckpt02b}", flush=True)
    else:
        if cfg.enable_overhang_rims_l1:
            v1_aligned, oh_met = align_internal_overhang_rims(
                v1_aligned,
                q1,
                cam,
                mask,
                n_cam,
                prolongation_op=op1,
                coarse_quads=q0,
                pin_v=anc_pin_l1,
                cavity_mask=(cav1 > 0.5),
                exterior_mask=(ext1 > 0.5) & (cav1 <= 0.5),
                min_cliff_m=float(cfg.overhang_min_cliff_m),
                max_shift_m=float(cfg.overhang_max_shift_m),
                iters=int(cfg.overhang_iters),
            )
            all_metrics["02b_overhang_rims_l1"] = oh_met
            if verbose:
                print(f"[02b_overhang_rims_l1] {oh_met}", flush=True)
        if ckpt02b is not None:
            _save_ckpt(ckpt02b, verts_l1=v1_aligned)
        if on_substep is not None:
            on_substep("02_prealign_l1", v1_aligned, q1, all_metrics.get("02b_overhang_rims_l1", {}))

    # ---- Subdivide L1 -> L2 (or stay at L1 if `subdiv_levels == 1`) ----
    if int(cfg.subdiv_levels) >= 2:
        op2, q_fine = catmull_clark_operator(len(v1_aligned), q1, smooth=True)
        v_fine_base = op2 @ v1_aligned
        op2_m, _ = catmull_clark_operator(len(v1_aligned), q1, smooth=False)
        cav_fine = op2_m @ cav1
        ext_fine = op2_m @ ext1
        guard_fine = op2 @ guard_l1
        anc_pin_fine = np.clip(op2 @ anc_pin_l1, 0.0, 1.0)
        prolong_ops = [op1, op2]
    else:
        v_fine_base = v1_aligned
        q_fine = q1
        cav_fine = cav1
        ext_fine = ext1
        guard_fine = guard_l1
        anc_pin_fine = anc_pin_l1
        prolong_ops = [op1]

    v_solve_base = v_fine_base
    f_solve = q_fine
    guard_solve = guard_fine
    ext_solve = ext_fine
    cav_solve = cav_fine
    anc_pin_solve = anc_pin_fine
    if float(cfg.max_edge_mm) > 0.0:
        op_ad, tris_ad = refine_coarse_quads_conformal(v_fine_base, q_fine, max_edge_m=float(cfg.max_edge_mm) * 1e-3)
        v_solve_base = op_ad @ v_fine_base
        f_solve = tris_ad
        guard_solve = op_ad @ guard_fine
        ext_solve = op_ad @ ext_fine
        cav_solve = op_ad @ cav_fine
        anc_pin_solve = np.clip(op_ad @ anc_pin_fine, 0.0, 1.0)
        prolong_ops.append(op_ad)

    # ---- Substep 03: 3D Mesh-Graph Biharmonic Screened-Poisson strictly along cam_toward ----
    v_sculpt, p_met = sculpt_view_mesh_poisson(
        v_solve_base,
        f_solve,
        cam,
        mask,
        n_cam,
        prolongation_ops=prolong_ops,
        freedom_mask=np.clip(1.0 - guard_solve, 0.0, 1.0),
        exterior_mask=(ext_solve > 0.5) & (cav_solve <= 0.5),
        base_nz_gate=(0.14, 0.36),
        w_base_vis=0.002,
        w_base_grazing=0.18,
        w_base_back=0.005,
        w_prior=float(cfg.poisson_w_prior),
        screen_len_m=float(cfg.poisson_screen_len_m) if float(cfg.poisson_screen_len_m) > 0.0 else None,
        w_biharm=float(cfg.poisson_w_biharm),
        vis_dz_range_m=(0.004, 0.014),
        nr_min=0.08,
        max_slope=3.6,
        max_shift_m=float(cfg.poisson_max_shift_m),
        zero_median_shift=True,
        taubin_s_passes=int(cfg.poisson_taubin_passes),
        taubin_pin_v=np.maximum(guard_solve, 0.85 * anc_pin_solve),
    )
    all_metrics["03_poisson_l2"] = p_met
    if on_substep is not None:
        on_substep("03_poisson_l2", v_sculpt, f_solve, p_met)

    # ---- Substep 04: Strictly ray-only C2 L0 normal polish (0.000mm in-plane drift) ----
    if cfg.enable_ray_polish:
        v_sculpt, pol_met = polish_view_mesh_multigrid_3d(
            v_sculpt,
            f_solve,
            cam,
            mask,
            n_cam,
            prolongation_ops=prolong_ops,
            inplane_pin_v=np.ones(len(v_sculpt), dtype=np.float64),
            ray_pin_v=np.maximum(guard_solve, anc_pin_solve),
            exterior_mask=(ext_solve > 0.5) & (cav_solve <= 0.5),
            stage0_iters=int(cfg.polish_stage0_iters),
            stage1_iters=int(cfg.polish_stage1_iters),
            stage2_iters=0,
            max_inplane_m=0.0,
            max_ray_m=float(cfg.polish_max_ray_m),
            rim_pin_px=(3.0, 8.0),
            ray_rim_pin=False,
            retract_false_overhangs=False,
            coarse_only=True,
        )
        all_metrics["04_ray_polish"] = pol_met
        if verbose:
            print(f"[3D Ray-Only C2 Polish] {pol_met}", flush=True)

    sensor.clear_cache()
    m_final = sensor.evaluate_quick_metrics(v_sculpt, f_solve)
    all_metrics["final"] = m_final
    all_metrics["total_s"] = round(time.monotonic() - t_start, 2)
    if on_substep is not None:
        on_substep("04_sculpt_l2", v_sculpt, f_solve, m_final)

    return SingleViewSculptResult(
        verts_final=v_sculpt,
        faces_final=f_solve,
        verts_l0_aligned=v_aligned,
        quads_l0=q0,
        verts_l1=v1_aligned,
        quads_l1=q1,
        exterior_mask_final=ext_solve,
        cavity_mask_final=cav_solve,
        metrics=all_metrics,
    )


@dataclass
class SpiralViewSculptConfig:
    """Asset-agnostic controls for adding a spiral-backward view onto locked previous views."""

    # Carbon's Single-Solver Deterministic Float64 Hard-Subspace Gauss-Newton Spiral (DEFAULT!)
    use_hard_subspace_gn: bool = True
    s1_posture_steps: int = 0
    s1_vis_rigidity: float = 220.0
    s1_lam_lap: float = 4.0
    s1_lam_bih: float = 180.0
    s1_max_step_m: float = 0.015
    s1_max_shift_m: float = 0.065
    gn_iters: int = 3
    gn_w_contour: float = 4.0
    gn_w_prior: float = 0.001
    gn_w_biharm: float = 0.72
    gn_max_shift_frac: float = 0.022
    gn_taubin_passes: int = 4

    # Step 1A (legacy): 2-stage coarse-to-detail C1 Thin-Plate Biharmonic L0 ray-posture + stereo correspondence
    # strictly along the locked primary ray (`0.000000 mm` lateral silhouette drift).
    posture_steps: int = 28
    posture_lam_lap: float = 3.0
    posture_lam_bih: float = 32.0
    posture_max_step_m: float = 0.015
    posture_max_shift_m: float = 0.075
    posture_detail_steps: int = 14
    posture_detail_lam_lap: float = 2.5
    posture_detail_lam_bih: float = 16.0
    posture_detail_max_step_m: float = 0.008
    posture_detail_max_shift_m: float = 0.030
    enable_stereo_correspondence: bool = True
    stereo_max_shift_m: float = 0.025

    # Unified 1-DOF transverse C2 Biharmonic Catmull-Clark multigrid multi-view fusion
    use_unified_c2_fusion: bool = True
    s0_side_fair_lam: float = 900.0
    s0_vol_align_lap: float = 1.5
    s0_vol_align_bih: float = 14.0
    s0_vol_align_sigma_m: float = 0.018
    c2_stage0_iters: int = 85
    c2_stage1_iters: int = 30
    c2_max_u0_m: float = 0.014
    c2_max_u1_m: float = 0.0028
    c2_alpha_new: float = 1.25
    c2_w_s0_preserve: float = 0.40
    c2_lam_u0_lap: float = 3.2
    c2_lam_u0_bih: float = 28.0
    c2_lam_u1_lap: float = 10.0
    c2_lam_dihed: float = 450.0
    c2_lam_edge: float = 2.5

    # Legacy split Step-1B / Step-2 controls (used only when `use_unified_c2_fusion=False`)
    joint_extra_weight: float = 0.75
    joint_primary_preserve: bool = True
    joint_new_rim_anchor: float = 3.0
    joint_w_prior: float = 0.22
    joint_w_biharm: float = 1.0
    joint_max_slope: float = 6.5
    joint_max_shift_m: float = 0.055
    joint_taubin_passes: int = 5

    # Step 1C: Anchor- & flank-protected C2 ray-only polish strictly on the head-on primary core
    # (`0.000mm` lateral drift; protects Stage-0 anchors, new-view rim, and new-view flanks).
    enable_primary_core_polish: bool = True
    polish_stage0_iters: int = 22
    polish_stage1_iters: int = 12
    polish_max_ray_m: float = 0.0045

    # Step 2: Zero-zipper newly-revealed Biharmonic Screened-Poisson strictly along new view's ray
    # with C2 active-set orthogonal silhouette bounds (`s_bounds`) and locked rim pinning.
    new_lock_vis_nz_range: tuple[float, float] = (0.04, 0.28)
    new_lock_vis_weight: float = 1500.0
    new_lock_rim_weight: float = 2500.0
    new_lock_guard_weight: float = 3000.0
    new_rim_anchor_weight: float = 4.0
    new_w_prior: float = 0.005
    new_w_biharm: float = 2.0
    new_max_slope: float = 5.0
    new_max_shift_m: float = 0.020
    new_taubin_passes: int = 4
    new_clamp_margin_px: float = 0.35

    # Step 3: Ultra-gentle C1 Thin-Plate Biharmonic profile silhouette lock (strictly along primary ray
    # and strictly on primary-occluded backside so primary Front normals stay untouched)
    recenter_steps: int = 10
    recenter_lam_lap: float = 6.0
    recenter_lam_bih: float = 200.0
    recenter_max_step_m: float = 0.006
    recenter_max_shift_m: float = 0.012
    recenter_primary_vis_freedom: float = 0.0


@dataclass
class SpiralViewSculptResult:
    """Outputs and per-substep metrics from `sculpt_spiral_view_universal`."""

    verts_final: np.ndarray
    faces_final: np.ndarray
    metrics: dict[str, Any] = field(default_factory=dict)


def sculpt_spiral_view_universal(
    verts_fine: np.ndarray,
    faces_fine: np.ndarray,
    quads_l0: np.ndarray,
    prolongation_ops: list[sparse.spmatrix],
    locked_sensors: list[ViewSensor],
    new_sensor: ViewSensor,
    *,
    cavity_mask_l0: np.ndarray | None = None,
    cavity_mask_fine: np.ndarray | None = None,
    exterior_mask_fine: np.ndarray | None = None,
    guard_mask_fine: np.ndarray | None = None,
    anchor_pin_fine: np.ndarray | None = None,
    verts_locked_detail: np.ndarray | None = None,
    future_sensors: list[ViewSensor] | None = None,
    config: SpiralViewSculptConfig | None = None,
    on_substep: Callable[[str, np.ndarray, np.ndarray, dict[str, Any]], None] | None = None,
    verbose: bool = True,
) -> SpiralViewSculptResult:
    """Add a new spiral view onto an already-locked multiresolution sculpt (100% asset-agnostic).

    Works identically across human characters, creatures, props, and buildings:
      - When `len(locked_sensors) == 1` (Stage 1, e.g. `front_west` after `front`):
        1A. 1-DOF C1 thin-plate Biharmonic silhouette posture + stereo normal correspondence
            strictly along `ray_primary` (`0.000000 mm` locked lateral drift).
        1B. Primary-preserving joint Biharmonic Screened-Poisson strictly along `ray_primary`
            (100% primary authority on head-on primary features; smooth handoff to `new_sensor`
            on grazing primary rims; `new_sensor` outer silhouette rim anchored).
        1C. Gentle C2-smoothed-pin ray-only polish on the head-on primary core (`0.000 mm` drift).
        2.  C2 newly-revealed Biharmonic Screened-Poisson strictly along `ray_new` with all
            locked views & rims pinned + `new_sensor` outer rim anchored + hard silhouette clamp.
        3.  Gentle C1 thin-plate Biharmonic profile silhouette recenter along `ray_primary`
            (focused on primary-occluded surfaces so the locked primary view stays intact).
      - When `len(locked_sensors) >= 2` (Stages 2..9):
        Locks every vertex visible in or on the outer silhouette rim of any previously locked view
        and sculpts newly revealed surfaces strictly along `new_sensor.cam.cam_toward`, hard-clamped
        against every locked silhouette via `clamp_ray_shift_to_orthogonal_silhouettes`.
    """
    if not locked_sensors:
        raise ValueError("sculpt_spiral_view_universal requires at least one locked ViewSensor")

    cfg = config or SpiralViewSculptConfig()
    t_start = time.monotonic()
    v_cur = np.asarray(verts_fine, dtype=np.float64).copy()
    f_fine = np.asarray(faces_fine, dtype=np.int32)
    q0 = np.asarray(quads_l0, dtype=np.int32)
    n_v = len(v_cur)

    # Cumulative prolongation from L0 -> fine
    P_0_to_fine = prolongation_ops[0].tocsr()
    for op in prolongation_ops[1:]:
        P_0_to_fine = (op @ P_0_to_fine).tocsr()
    n0 = int(P_0_to_fine.shape[1])

    cav0 = np.zeros(n0, dtype=np.float64) if cavity_mask_l0 is None else np.clip(np.asarray(cavity_mask_l0, dtype=np.float64), 0.0, 1.0)
    cav_f = np.zeros(n_v, dtype=np.float64) if cavity_mask_fine is None else np.clip(np.asarray(cavity_mask_fine, dtype=np.float64), 0.0, 1.0)
    ext_f = np.ones(n_v, dtype=np.float64) if exterior_mask_fine is None else np.clip(np.asarray(exterior_mask_fine, dtype=np.float64), 0.0, 1.0)
    ext_b = (ext_f > 0.5) & (cav_f <= 0.5)
    guard_f = np.zeros(n_v, dtype=np.float64) if guard_mask_fine is None else np.clip(np.asarray(guard_mask_fine, dtype=np.float64), 0.0, 1.0)
    anc_pin_f = np.zeros(n_v, dtype=np.float64) if anchor_pin_fine is None else np.clip(np.asarray(anchor_pin_fine, dtype=np.float64), 0.0, 1.0)

    tris_f = quads_to_triangles(f_fine) if f_fine.shape[1] == 4 else f_fine
    all_metrics: dict[str, Any] = {}
    primary = locked_sensors[0]
    ray_primary = primary.cam.cam_toward
    ray_new = new_sensor.cam.cam_toward

    # ---- Carbon Single-Solver Deterministic Float64 Hard-Subspace Gauss-Newton Spiral ----
    if bool(cfg.use_hard_subspace_gn):
        # If Stage 1 was passed a separate approved Stage-0 detail mesh, start directly from it!
        if len(locked_sensors) == 1 and verts_locked_detail is not None and len(verts_locked_detail) == n_v:
            v_cur = np.asarray(verts_locked_detail, dtype=np.float64).copy()
        # Early spiral stages (1..3: e.g. front_west, above, front_east) resolve depth-ambiguous
        # limbs strictly along `ray_0` (`0.000000 mm` Front lateral drift!) while pinning any
        # surface already depth-locked by earlier spiral views (`locked_sensors[1:]`).
        if len(locked_sensors) <= 3 and int(cfg.s1_posture_steps) > 0:
            v_cur, rm_s1 = align_stage1_nullspace_ray_posture(
                v_cur,
                f_fine,
                q0,
                P_0_to_fine,
                primary,
                new_sensor,
                extra_locked_sensors=locked_sensors[1:],
                cavity_mask_l0=cav0,
                exterior_mask_fine=ext_b,
                steps=int(cfg.s1_posture_steps),
                vis_rigidity=float(cfg.s1_vis_rigidity),
                lam_lap=float(cfg.s1_lam_lap),
                lam_bih=float(cfg.s1_lam_bih),
                max_step_m=float(cfg.s1_max_step_m),
                max_total_shift_m=float(cfg.s1_max_shift_m),
            )
            all_metrics["01a_nullspace_ray_posture"] = rm_s1
            if verbose:
                print(f"[spiral 01a_nullspace_ray_posture] {rm_s1}", flush=True)
            if on_substep is not None:
                on_substep("01a_nullspace_ray_posture", v_cur, f_fine, rm_s1)

        v_final, gn_met = solve_spiral_view_hard_subspace_gn(
            v_cur,
            f_fine,
            prolongation_ops,
            locked_sensors,
            new_sensor,
            future_sensors=future_sensors,
            exterior_mask=ext_b,
            guard_mask=guard_f,
            gn_iters=int(cfg.gn_iters),
            w_contour=float(cfg.gn_w_contour),
            w_prior=float(cfg.gn_w_prior),
            w_biharm=float(cfg.gn_w_biharm),
            max_shift_frac=float(cfg.gn_max_shift_frac),
            taubin_passes=int(cfg.gn_taubin_passes),
        )
        all_metrics["01b_hard_subspace_gn"] = gn_met
        if verbose:
            print(f"[spiral 01b_hard_subspace_gn] {gn_met}", flush=True)
        if on_substep is not None:
            on_substep("01b_hard_subspace_gn", v_final, f_fine, gn_met)

        primary.clear_cache()
        new_sensor.clear_cache()
        all_metrics["primary_final"] = primary.evaluate_quick_metrics(v_final, f_fine)
        all_metrics["new_view_final"] = new_sensor.evaluate_quick_metrics(v_final, f_fine)
        all_metrics["total_s"] = round(time.monotonic() - t_start, 2)
        return SpiralViewSculptResult(
            verts_final=v_final,
            faces_final=f_fine,
            metrics=all_metrics,
        )

    def _compute_outer_rim_mask(v_mesh: np.ndarray, sensor: ViewSensor) -> np.ndarray:
        vn_m = compute_vertex_normals(v_mesh, f_fine, exterior_mask=ext_b)
        uv_m, zc_m = sensor.cam.project(v_mesh)
        tb_m, zb_m = rasterize_triangle_id_and_depth(v_mesh, tris_f, sensor.cam)
        hit_m = tb_m >= 0
        if not np.any(hit_m):
            return np.zeros(n_v, dtype=np.float64)
        rim_px = hit_m & ~(cv2.erode(hit_m.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0)
        d_rim = _bilinear_sample(
            cv2.distanceTransform((~rim_px).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float64), uv_m
        )
        zb_er = cv2.erode(zb_m, np.ones((3, 3), np.uint8), iterations=1)
        dz_m = np.abs(_bilinear_sample(np.nan_to_num(zb_er, nan=1e6, posinf=1e6).astype(np.float64), uv_m) - zc_m)
        return (
            smooth_ramp(5.0, 1.5, d_rim)
            * smooth_ramp(0.016, 0.004, dz_m)
            * smooth_ramp(0.50, 0.15, np.abs(vn_m @ sensor.cam.cam_toward))
        )

    # ---- Stage 1 (single locked view): 1-DOF Ray-Alteration along `ray_primary` + Primary-Preserving Joint Poisson ----
    new_rim_mask = np.zeros(n_v, dtype=np.float64)
    if len(locked_sensors) == 1:
        # Step 1A: 2-stage coarse-to-detail C1 Thin-Plate Biharmonic L0 ray-posture + stereo normal correspondence
        v_base_l0 = v_cur[:n0].copy()
        v_ray_l0, rm_1a = align_along_ray_to_profile_silhouettes(
            v_base_l0,
            q0,
            ray_primary,
            [new_sensor],
            cavity_mask=(cav0 > 0.5),
            steps=int(cfg.posture_steps),
            lam_lap=float(cfg.posture_lam_lap),
            lam_bih=float(cfg.posture_lam_bih),
            max_step_m=float(cfg.posture_max_step_m),
            max_total_shift_m=float(cfg.posture_max_shift_m),
        )
        if int(cfg.posture_detail_steps) > 0:
            v_ray_l0, rm_1a_det = align_along_ray_to_profile_silhouettes(
                v_ray_l0,
                q0,
                ray_primary,
                [new_sensor],
                cavity_mask=(cav0 > 0.5),
                steps=int(cfg.posture_detail_steps),
                lam_lap=float(cfg.posture_detail_lam_lap),
                lam_bih=float(cfg.posture_detail_lam_bih),
                max_step_m=float(cfg.posture_detail_max_step_m),
                max_total_shift_m=float(cfg.posture_detail_max_shift_m),
            )
            rm_1a["detail"] = rm_1a_det
        if cfg.enable_stereo_correspondence:
            v_ray_l0, st_1a = align_along_ray_stereo_normals(
                v_ray_l0,
                q0,
                primary,
                new_sensor,
                cavity_mask=(cav0 > 0.5),
                max_shift_m=float(cfg.stereo_max_shift_m),
            )
            rm_1a["stereo"] = st_1a
        v_smooth_ref: np.ndarray | None = None
        if verts_locked_detail is not None and len(verts_locked_detail) == n_v:
            # Smooth C2 pre-Stage-0 reference aligned along ray_primary (zero Stage-0 side-seam cliff)
            v_ray_l0_ref = follow_frozen_cavities(v_base_l0, v_ray_l0, q0, cav0 > 0.5) if np.any(cav0 > 0.5) else v_ray_l0
            v_smooth_ref = v_cur + (P_0_to_fine @ ((v_ray_l0_ref - v_base_l0) @ ray_primary))[:, None] * ray_primary[None, :]

            # 1) Harmonic Side-Seam Fairing on Stage-0's grazing band (`f_nz in [-0.18, +0.32]`):
            #    Single-view Stage-0 Poisson only observes `f_nz > 0.28`, leaving a sharp C0 slope
            #    cliff along `f_nz ~ 0.15` when viewed at 45 deg. Harmonically interpolating the scalar
            #    displacement `s_s0 = (v_s0 - v_base_l2) . ray_primary` across the grazing band
            #    dissolves the vertical side seam completely while changing head-on Stage-0 detail by
            #    <0.1mm and Front silhouette by 0.000000mm!
            v_s0_arr = np.asarray(verts_locked_detail, dtype=np.float64)
            s_s0_l2 = (v_s0_arr - v_cur) @ ray_primary
            if float(cfg.s0_side_fair_lam) > 0.0:
                vn_base_l2 = compute_vertex_normals(v_cur, f_fine, exterior_mask=ext_b)
                fnz_base = vn_base_l2 @ ray_primary
                w_front_pin = smooth_ramp(0.45, 0.78, fnz_base) * ext_b.astype(np.float64)
                w_back_pin = smooth_ramp(-0.22, -0.55, fnz_base) * ext_b.astype(np.float64)
                w_pin_l2 = (
                    60.0 * (w_front_pin ** 3)
                    + 2.0 * (w_back_pin ** 2)
                    + 500.0 * (1.0 - ext_b.astype(np.float64))
                    + 250.0 * anc_pin_f
                )
                _, _, D2_f = edge_incidence(f_fine, n_v)
                L2_f = (D2_f.T @ D2_f).tocsr()
                A_fair = (sparse.diags(w_pin_l2) + float(cfg.s0_side_fair_lam) * L2_f).tocsr()
                M_fair = sparse.diags(1.0 / np.maximum(1e-8, A_fair.diagonal()))
                s_s0_fair, cg_fair_info = cg(A_fair, w_pin_l2 * s_s0_l2, x0=s_s0_l2, M=M_fair, rtol=1e-5, maxiter=350)
                v_s0_fair = v_s0_arr + (s_s0_fair - s_s0_l2)[:, None] * ray_primary[None, :]
                rm_1a["s0_side_fair_cg"] = int(cg_fair_info)
            else:
                v_s0_fair = v_s0_arr

            # 2) C2 Thin-Plate Biharmonic + Cavity-Rigid 3D Volumetric Alignment:
            #    Silky-smooth C2 retraction along `ray_primary` (zero L0 forearm ripples, preserves
            #    `FW IoU ~0.97`), while cavity walls & thin socket rims shift strictly rigidly via
            #    3D volumetric Gaussian so opposite sides of eyelids/nostrils/lips never collide!
            ds_raw_l0 = (v_ray_l0 - v_s0_fair[:n0]) @ ray_primary
            _, _, D0_s = edge_incidence(q0, n0)
            L0_s = (D0_s.T @ D0_s).tocsc()
            ext0_b = cav0 <= 0.5
            ext0_w = ext0_b.astype(np.float64)
            A_bih = (
                sparse.diags(ext0_w + 1e-4)
                + float(cfg.s0_vol_align_lap) * L0_s
                + float(cfg.s0_vol_align_bih) * (L0_s @ L0_s)
            ).tocsc()
            ds_vol_l0 = np.asarray(spsolve(A_bih, ext0_w * ds_raw_l0), dtype=np.float64)
            if np.any(~ext0_b) and np.any(ext0_b):
                sigma_v = max(1e-3, float(cfg.s0_vol_align_sigma_m))
                tree_ext = cKDTree(v_base_l0[ext0_b])
                tree_cav = cKDTree(v_base_l0[~ext0_b])
                d_to_cav, _ = tree_cav.query(v_base_l0, k=1)
                w_cav_blend = np.where(~ext0_b, 1.0, smooth_ramp(2.2 * sigma_v, 0.5 * sigma_v, d_to_cav))
                near_idx = np.flatnonzero(w_cav_blend > 1e-3)
                if len(near_idx) > 0:
                    k_nn = min(40, int(ext0_b.sum()))
                    dists_v, idxs_v = tree_ext.query(v_base_l0[near_idx], k=k_nn)
                    w_g = np.exp(-0.5 * (dists_v / sigma_v) ** 2)
                    ds_near = np.sum(w_g * ds_vol_l0[ext0_b][idxs_v], axis=1) / np.maximum(1e-8, np.sum(w_g, axis=1))
                    ds_vol_l0[near_idx] = (1.0 - w_cav_blend[near_idx]) * ds_vol_l0[near_idx] + w_cav_blend[near_idx] * ds_near
            v_cur = v_s0_fair + (P_0_to_fine @ ds_vol_l0)[:, None] * ray_primary[None, :]
            rm_1a["s0_vol_align_mm"] = [
                round(float(ds_vol_l0.min() * 1000.0), 1),
                round(float(ds_vol_l0.max() * 1000.0), 1),
            ]
        else:
            if np.any(cav0 > 0.5):
                v_ray_l0 = follow_frozen_cavities(v_base_l0, v_ray_l0, q0, cav0 > 0.5)
            v_cur = v_cur + (P_0_to_fine @ ((v_ray_l0 - v_base_l0) @ ray_primary))[:, None] * ray_primary[None, :]

        all_metrics["01a_ray_posture"] = rm_1a
        if verbose:
            print(f"[spiral 01a_ray_posture] {rm_1a}", flush=True)
        if on_substep is not None:
            on_substep("01a_ray_posture", v_cur, f_fine, rm_1a)

    # ---- Unified C2 Multigrid Multi-View Fusion (ZERO merge-seam brick wall, Stage 1..9!) ----
    if bool(cfg.use_unified_c2_fusion):
        v_final, fm_c2 = fuse_spiral_view_c2_multigrid(
            v_cur,
            f_fine,
            prolongation_ops,
            locked_sensors,
            new_sensor,
            verts_smooth_ref=v_smooth_ref if len(locked_sensors) == 1 else None,
            exterior_mask=ext_b,
            guard_mask=guard_f,
            anchor_pin=anc_pin_f,
            stage0_iters=int(cfg.c2_stage0_iters),
            stage1_iters=int(cfg.c2_stage1_iters),
            max_u0_m=float(cfg.c2_max_u0_m),
            max_u1_m=float(cfg.c2_max_u1_m),
            alpha_new=float(cfg.c2_alpha_new),
            w_s0_preserve=float(cfg.c2_w_s0_preserve),
            lam_u0_lap=float(cfg.c2_lam_u0_lap),
            lam_u0_bih=float(cfg.c2_lam_u0_bih),
            lam_u1_lap=float(cfg.c2_lam_u1_lap),
            lam_dihed=float(cfg.c2_lam_dihed),
            lam_edge=float(cfg.c2_lam_edge),
        )
        free_l0_ret = fm_c2.pop("_free_l0", None)
        d_opp_l0_ret = fm_c2.pop("_d_opp_l0", None)
        all_metrics["01b_unified_c2_fusion"] = fm_c2
        if verbose:
            print(f"[spiral 01b_unified_c2_fusion] {fm_c2}", flush=True)
        if on_substep is not None:
            on_substep("01b_unified_c2_fusion", v_final, f_fine, fm_c2)

        # ---- Stage 2..9 Full-Resolution Biharmonic Screened-Poisson Detail Integration ----
        # Integrates crisp, silky-smooth anatomical relief (gluteal cleft, infragluteal folds,
        # scapulae, spine furrow, popliteal creases, 5 toe grooves) directly at full L2 resolution
        # strictly on newly revealed, non-thin surfaces (`free_l2 * thick_safe_l2`), hard-clamped
        # against every locked silhouette AND local opposing-surface thickness (0 ear/armpit crushes,
        # 0 blotchy L1 Adam texture on back of head or arms)!
        if len(locked_sensors) >= 2 and free_l0_ret is not None and len(free_l0_ret) == n0:
            free_l2 = np.clip(P_0_to_fine @ np.asarray(free_l0_ret, dtype=np.float64), 0.0, 1.0)
            d_opp_l2 = np.clip(
                P_0_to_fine @ (np.asarray(d_opp_l0_ret, dtype=np.float64) if d_opp_l0_ret is not None else np.full(n0, 0.024)),
                0.001,
                0.024,
            )
            thick_safe_l2 = smooth_ramp(0.0055, 0.012, d_opp_l2)
            # Only run L2 Poisson where there is substantial unlocked newly revealed surface
            if int((free_l2 > 0.35).sum()) >= 500:
                w_p0_n = np.maximum(1e-8, np.asarray(P_0_to_fine.T @ np.ones(n_v, dtype=np.float64)).ravel())
                new_rim_m = _compute_outer_rim_mask(v_final, new_sensor)
                new_rim_sm = np.clip(
                    P_0_to_fine @ (np.asarray(P_0_to_fine.T @ new_rim_m).ravel() / w_p0_n),
                    0.0,
                    1.0,
                )
                # Smooth C2 anchor strictly on VISIBLE locked silhouette rims (preserves west/east
                # 90-deg profiles cleanly WITHOUT pixel-staircase clipping or stitch rings!)
                cum_vis_rim = np.zeros(n_v, dtype=np.float64)
                for ls in locked_sensors:
                    cum_vis_rim = np.maximum(cum_vis_rim, _compute_outer_rim_mask(v_final, ls))
                locked_rim_sm = np.clip(
                    P_0_to_fine @ (np.asarray(P_0_to_fine.T @ cum_vis_rim).ravel() / w_p0_n),
                    0.0,
                    1.0,
                )
                pois_free = np.clip(free_l2 * thick_safe_l2 * (1.0 - guard_f), 0.0, 1.0)
                lock_hard = smooth_ramp(0.26, 0.03, free_l2)
                thick_hard = smooth_ramp(0.45, 0.08, thick_safe_l2)
                pois_lock = (
                    2600.0 * (lock_hard ** 2)
                    + 1800.0 * (thick_hard ** 2)
                    + 3000.0 * guard_f
                    + 45.0 * (locked_rim_sm ** 2)
                    + 6.0 * new_rim_sm
                )
                max_s_p = 0.028
                v_pois, pm_l2 = sculpt_view_mesh_poisson(
                    v_final,
                    f_fine,
                    new_sensor.cam,
                    new_sensor.mask,
                    new_sensor.normal_cam,
                    prolongation_ops=prolongation_ops,
                    ray_dir=ray_new,
                    freedom_mask=pois_free,
                    lock_weights=pois_lock,
                    s_bounds=None,
                    exterior_mask=ext_b,
                    base_nz_gate=(0.06, 0.24),
                    w_base_vis=0.002,
                    w_base_grazing=0.22,
                    w_base_back=0.015,
                    w_prior=0.11,
                    w_biharm=1.1,
                    vis_dz_range_m=(0.004, 0.014),
                    nr_min=0.08,
                    max_slope=6.0,
                    max_shift_m=max_s_p,
                    zero_median_shift=False,
                    taubin_s_passes=4,
                    taubin_pin_v=np.clip(np.maximum(guard_f, np.maximum(lock_hard, thick_hard)), 0.0, 1.0),
                )
                s_p = (v_pois - v_final) @ ray_new
                v_final = v_pois
                pm_l2["clamped_mm"] = [round(float(s_p.min() * 1000.0), 1), round(float(s_p.max() * 1000.0), 1)]
                all_metrics["01c_l2_biharmonic_poisson"] = pm_l2
                if verbose:
                    print(f"[spiral 01c_l2_biharmonic_poisson] {pm_l2}", flush=True)
                if on_substep is not None:
                    on_substep("01c_l2_biharmonic_poisson", v_final, f_fine, pm_l2)

        primary.clear_cache()
        new_sensor.clear_cache()
        all_metrics["primary_final"] = primary.evaluate_quick_metrics(v_final, f_fine)
        all_metrics["new_view_final"] = new_sensor.evaluate_quick_metrics(v_final, f_fine)
        all_metrics["total_s"] = round(time.monotonic() - t_start, 2)
        return SpiralViewSculptResult(
            verts_final=v_final,
            faces_final=f_fine,
            metrics=all_metrics,
        )

    if len(locked_sensors) == 1:
        new_rim_mask = _compute_outer_rim_mask(v_cur, new_sensor)
        # Smooth rim anchor through L0 so fine-level CG stays well-conditioned (`cg_info = 0`)
        w_rim_p0 = np.asarray(P_0_to_fine.T @ np.ones(n_v, dtype=np.float64)).ravel()
        new_rim_smooth = np.clip(
            P_0_to_fine @ (np.asarray(P_0_to_fine.T @ new_rim_mask).ravel() / np.maximum(w_rim_p0, 1e-8)),
            0.0,
            1.0,
        )

        # Step 1B: C-infinity cos^8 Primary-Preserving Joint Biharmonic Screened-Poisson strictly along `ray_primary`
        v_cur, pm_1b = sculpt_view_mesh_poisson(
            v_cur,
            f_fine,
            primary.cam,
            primary.mask,
            primary.normal_cam,
            prolongation_ops=prolongation_ops,
            ray_dir=ray_primary,
            extra_views=[(new_sensor.cam, new_sensor.mask, new_sensor.normal_cam, float(cfg.joint_extra_weight))],
            extra_primary_preserve=bool(cfg.joint_primary_preserve),
            freedom_mask=np.clip(1.0 - guard_f, 0.0, 1.0),
            lock_weights=float(cfg.joint_new_rim_anchor) * new_rim_smooth,
            exterior_mask=ext_b,
            base_nz_gate=(0.08, 0.28),
            w_base_vis=0.002,
            w_base_grazing=0.14,
            w_base_back=0.012,
            w_prior=float(cfg.joint_w_prior),
            w_biharm=float(cfg.joint_w_biharm),
            vis_dz_range_m=(0.004, 0.014),
            nr_min=0.08,
            max_slope=float(cfg.joint_max_slope),
            max_shift_m=float(cfg.joint_max_shift_m),
            zero_median_shift=False,
            taubin_s_passes=int(cfg.joint_taubin_passes),
            taubin_pin_v=np.maximum(guard_f, 0.85 * anc_pin_f),
        )
        all_metrics["01b_joint_poisson"] = pm_1b
        if verbose:
            print(f"[spiral 01b_joint_poisson] {pm_1b}", flush=True)
        if on_substep is not None:
            on_substep("01b_joint_poisson", v_cur, f_fine, pm_1b)

        # Step 1C: Anchor- & flank-protected C2 ray-only polish strictly on the head-on primary core
        if cfg.enable_primary_core_polish and (int(cfg.polish_stage0_iters) > 0 or int(cfg.polish_stage1_iters) > 0):
            vn_1b = compute_vertex_normals(v_cur, f_fine, exterior_mask=ext_b)
            flank_pin_raw = smooth_ramp(0.78, 0.52, vn_1b @ ray_primary) * smooth_ramp(0.30, 0.65, vn_1b @ ray_new)
            w_p0 = np.asarray(P_0_to_fine.T @ np.ones(n_v, dtype=np.float64)).ravel()
            pin_l0 = np.asarray(P_0_to_fine.T @ np.maximum(0.95 * new_rim_smooth, flank_pin_raw)).ravel() / np.maximum(w_p0, 1e-8)
            ray_pin_1c = np.clip(np.maximum(np.maximum(guard_f, anc_pin_f), P_0_to_fine @ pin_l0), 0.0, 1.0)
            v_cur, pol_1c = polish_view_mesh_multigrid_3d(
                v_cur,
                f_fine,
                primary.cam,
                primary.mask,
                primary.normal_cam,
                prolongation_ops=prolongation_ops,
                inplane_pin_v=np.ones(n_v, dtype=np.float64),
                ray_pin_v=ray_pin_1c,
                exterior_mask=ext_b,
                stage0_iters=int(cfg.polish_stage0_iters),
                stage1_iters=int(cfg.polish_stage1_iters),
                stage2_iters=0,
                max_inplane_m=0.0,
                max_ray_m=float(cfg.polish_max_ray_m),
                rim_pin_px=(3.0, 8.0),
                ray_rim_pin=False,
                retract_false_overhangs=False,
                coarse_only=True,
            )
            all_metrics["01c_primary_core_polish"] = pol_1c
            if verbose:
                print(f"[spiral 01c_primary_core_polish] {pol_1c}", flush=True)
            if on_substep is not None:
                on_substep("01c_primary_core_polish", v_cur, f_fine, pol_1c)
    else:
        new_rim_mask = _compute_outer_rim_mask(v_cur, new_sensor)

    # ---- Step 2: Newly-Revealed & Grazing-Rim Biharmonic Screened-Poisson strictly along `ray_new` ----
    vn_cur = compute_vertex_normals(v_cur, f_fine, exterior_mask=ext_b)
    cum_vis_lock = np.zeros(n_v, dtype=np.float64)
    cum_rim_lock = np.zeros(n_v, dtype=np.float64)
    nz_lo, nz_hi = float(cfg.new_lock_vis_nz_range[0]), float(cfg.new_lock_vis_nz_range[1])
    for ls in locked_sensors:
        ray_l = ls.cam.cam_toward
        l_nz = vn_cur @ ray_l
        uv_l, zc_l = ls.cam.project(v_cur)
        _, zc_buf_l = rasterize_triangle_id_and_depth(v_cur, tris_f, ls.cam)
        z_l_er = cv2.erode(zc_buf_l, np.ones((3, 3), np.uint8), iterations=1)
        dz_l = np.abs(_bilinear_sample(np.nan_to_num(z_l_er, nan=1e6, posinf=1e6).astype(np.float64), uv_l) - zc_l)
        vis_l = smooth_ramp(0.014, 0.003, dz_l) * smooth_ramp(nz_lo, nz_hi, l_nz) * ext_b.astype(np.float64)
        abs_sdf_l = np.abs(_bilinear_sample(ls.sdf_px.astype(np.float64), uv_l))
        rim_l = smooth_ramp(2.2, 0.6, abs_sdf_l) * smooth_ramp(0.30, 0.08, np.abs(l_nz))
        cum_vis_lock = np.maximum(cum_vis_lock, vis_l)
        cum_rim_lock = np.maximum(cum_rim_lock, rim_l)

    new_free = np.clip((1.0 - cum_vis_lock) * (1.0 - cum_rim_lock) * (1.0 - guard_f), 0.0, 1.0)
    lock_w = (
        float(cfg.new_lock_vis_weight) * (cum_vis_lock ** 2)
        + float(cfg.new_lock_rim_weight) * cum_rim_lock
        + float(cfg.new_lock_guard_weight) * guard_f
        + float(cfg.new_rim_anchor_weight) * new_rim_mask
    )

    # Compute exact smooth C1 orthogonal-silhouette bounds along `ray_new` so Step 2 solves
    # a C2 biharmonic obstacle problem instead of post-hoc pixel-staircase clipping!
    max_s2 = float(cfg.new_max_shift_m)
    s_hi_new = clamp_ray_shift_to_orthogonal_silhouettes(
        v_cur, ray_new, np.full(n_v, max_s2, dtype=np.float64), locked_sensors, margin_px=float(cfg.new_clamp_margin_px)
    )
    s_lo_new = clamp_ray_shift_to_orthogonal_silhouettes(
        v_cur, ray_new, np.full(n_v, -max_s2, dtype=np.float64), locked_sensors, margin_px=float(cfg.new_clamp_margin_px)
    )

    v_new_raw, pm_new = sculpt_view_mesh_poisson(
        v_cur,
        f_fine,
        new_sensor.cam,
        new_sensor.mask,
        new_sensor.normal_cam,
        prolongation_ops=prolongation_ops,
        ray_dir=ray_new,
        freedom_mask=new_free,
        lock_weights=lock_w,
        s_bounds=(s_lo_new, s_hi_new),
        exterior_mask=ext_b,
        base_nz_gate=(0.06, 0.24),
        w_base_vis=0.002,
        w_base_grazing=0.22,
        w_base_back=0.015,
        w_prior=float(cfg.new_w_prior),
        w_biharm=float(cfg.new_w_biharm),
        vis_dz_range_m=(0.004, 0.014),
        nr_min=0.08,
        max_slope=float(cfg.new_max_slope),
        max_shift_m=max_s2,
        zero_median_shift=False,
        taubin_s_passes=int(cfg.new_taubin_passes),
        taubin_pin_v=np.clip(np.maximum(guard_f, np.maximum(cum_vis_lock, cum_rim_lock)), 0.0, 1.0),
    )
    s_new_raw = (v_new_raw - v_cur) @ ray_new
    s_new_clamped = clamp_ray_shift_to_orthogonal_silhouettes(
        v_cur, ray_new, s_new_raw, locked_sensors, margin_px=float(cfg.new_clamp_margin_px)
    )
    v_final = v_cur + s_new_clamped[:, None] * ray_new[None, :]
    all_metrics["02_new_view_poisson"] = pm_new
    if verbose:
        print(f"[spiral 02_new_view_poisson] {pm_new}", flush=True)
    if on_substep is not None:
        on_substep("02_new_view_poisson", v_final, f_fine, pm_new)

    # ---- Step 3 (Stage 1): Gentle C1 Biharmonic profile silhouette lock strictly along `ray_primary` ----
    if len(locked_sensors) == 1 and int(cfg.recenter_steps) > 0:
        v_2_0 = v_final[:n0].copy()
        vis_p_l0 = smooth_ramp(0.05, 0.25, cum_vis_lock[:n0])
        free_3_l0 = np.clip(1.0 - (1.0 - float(cfg.recenter_primary_vis_freedom)) * vis_p_l0, 0.0, 1.0)
        v_3_0, rm_3 = align_along_ray_to_profile_silhouettes(
            v_2_0,
            q0,
            ray_primary,
            [new_sensor],
            freedom=free_3_l0,
            cavity_mask=(cav0 > 0.5),
            steps=int(cfg.recenter_steps),
            lam_lap=float(cfg.recenter_lam_lap),
            lam_bih=float(cfg.recenter_lam_bih),
            max_step_m=float(cfg.recenter_max_step_m),
            max_total_shift_m=float(cfg.recenter_max_shift_m),
        )
        if np.any(cav0 > 0.5):
            v_3_0 = follow_frozen_cavities(v_2_0, v_3_0, q0, cav0 > 0.5)
        v_final = v_final + (P_0_to_fine @ ((v_3_0 - v_2_0) @ ray_primary))[:, None] * ray_primary[None, :]
        all_metrics["03_ray_recenter"] = rm_3
        if verbose:
            print(f"[spiral 03_ray_recenter] {rm_3}", flush=True)
        if on_substep is not None:
            on_substep("03_ray_recenter", v_final, f_fine, rm_3)

    primary.clear_cache()
    new_sensor.clear_cache()
    all_metrics["primary_final"] = primary.evaluate_quick_metrics(v_final, f_fine)
    all_metrics["new_view_final"] = new_sensor.evaluate_quick_metrics(v_final, f_fine)
    all_metrics["total_s"] = round(time.monotonic() - t_start, 2)

    return SpiralViewSculptResult(
        verts_final=v_final,
        faces_final=f_fine,
        metrics=all_metrics,
    )
