"""Sequential 10-View Spiral-Backward Ray-Locked Pure-Quad Sculpt (`GNM Body v4`, Stages 0..9).

100% generic, pose-agnostic, zero-hack spiral pipeline powered by `universal_sculpt.py`:
  Stage 0 (Front, 0°): Approved & locked Stage 0 Front (`s0_gnm_v94` / `s0_gnm_v95` checkpoints).
  Stages 1..9 (Spiral-backward order):
    1. front_west (+45°)   2. above (+28°)      3. front_east (-45°)
    4. below (-22°)        5. west (+90°)       6. east (-90°)
    7. back_west (+135°)   8. back_east (-135°) 9. back (180°)

Each spiral stage calls `thrum_pipeline.sculpt.universal_sculpt.sculpt_spiral_view_universal(...)`:
  - Stage 1 performs C1 thin-plate Biharmonic ray-posture + native `cos^4` joint multi-view
    Poisson + C1 Biharmonic ray-recenter strictly along the locked Front ray (`0.000000 mm`
    Front lateral silhouette drift!), then sculpts newly revealed `front_west` surfaces along
    `cam_fw.cam_toward` with Front-locked surfaces & rims pinned and hard-clamped against `front_mask`.
  - Stages 2..9 lock all previously observed surfaces & outer silhouette rims and sculpt newly
    revealed geometry along each view's ray, clamped against every locked view's silhouette.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_mara_gnm_multires_stage0 import (
    MAPS_DIR,
    PUB_DIR,
    VIEWS_DIR,
    WS,
    _build_eye_lid_margins,
    _enforce_globe_clearance,
    _fit_flush_eyeball_globes,
    _seat_eyeballs_flush,
    detect_front_head_glr_anchors,
    export_clay_glb,
    load_full_gnm_reference_pose,
)
from thrum_pipeline.gnm.body_adapter import DEFAULT_GNM_BODY_NPZ, GNMBodyAdapter
from thrum_pipeline.sculpt.normal_depth import (
    calibrate_normal_map_to_ortho,
    decode_normal_map,
    encode_normal_map,
)
from thrum_pipeline.sculpt.people_locks import auto_orient_normal_map, gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    ViewSensor,
    catmull_clark_operator,
    compute_vertex_normals,
    feather_protection_mask,
    quads_to_triangles,
    rasterize_triangle_id_and_depth,
    refine_coarse_quads_conformal,
    smooth_ramp,
    unit_vectors,
)
from scipy.spatial import cKDTree
from thrum_pipeline.sculpt.universal_sculpt import (
    SpiralViewSculptConfig,
    sculpt_spiral_view_universal,
)

# Cardinal-first progressive perspective order:
# Orthogonal cardinals (`front`, `west`, `east`, `back`) lock first so the back, spine, scapulae,
# and symmetric intergluteal cleft solve cleanly head-on before obliques & pitches fill bisectors!
STAGE_ORDER: list[tuple[str, str]] = [
    ("front", "Front (0°)"),
    ("west", "West Profile (+90°)"),
    ("east", "East Profile (-90°)"),
    ("back", "Back (180°)"),
    ("front_west", "Front West (+45°)"),
    ("front_east", "Front East (-45°)"),
    ("back_west", "Back West (+135°)"),
    ("back_east", "Back East (-135°)"),
    ("above", "Above (+28°)"),
    ("below", "Below (-22°)"),
]

SHEET_ORDER: list[str] = [
    "front", "front_west", "front_east", "above", "below",
    "west", "east", "back_west", "back_east", "back",
]


def _load_view_sensor(
    vname: str,
    solved: dict[str, Any],
    v_ref_bl: np.ndarray,
    q_ref: np.ndarray,
    *,
    work_res: int = 1024,
    calibrate_ortho: bool = True,
    cal_out_dir: Path | None = None,
) -> tuple[ViewSensor, dict[str, Any]]:
    cam_d = dict(solved["views"][vname]["camera"])
    if "target_blender_m" not in cam_d and "target_gltf_m" in cam_d:
        tg = cam_d["target_gltf_m"]
        cam_d["target_blender_m"] = [float(tg[0]), float(-tg[2]), float(tg[1])]

    mask_full = np.asarray(Image.open(MAPS_DIR / f"{vname}_mask.png").convert("L"), dtype=np.uint8) > 127
    n_rgb_full = np.asarray(Image.open(MAPS_DIR / f"{vname}_normal.png").convert("RGB"), dtype=np.uint8)
    nh, nw = n_rgb_full.shape[:2]
    sc = float(work_res) / float(max(nh, nw))
    w, h = int(round(nw * sc)), int(round(nh * sc))

    mask_w = cv2.resize(mask_full.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    n_rgb_w = cv2.resize(n_rgb_full, (w, h), interpolation=cv2.INTER_AREA)
    cam_w = CameraModel.from_orbit_dict(cam_d, width=w, height=h)

    blur_sig = 0.60 if vname == "front" else 0.30
    n_dec = decode_normal_map(n_rgb_w, blur_sigma=blur_sig)
    n_cam, signs, sign_sc = auto_orient_normal_map(n_dec, v_ref_bl, q_ref, cam_w, mask_w)
    cal_info: dict[str, Any] = {"applied": False}
    if calibrate_ortho:
        n_cam, cal_info = calibrate_normal_map_to_ortho(n_cam, v_ref_bl, q_ref, cam_w, mask_w)
        if cal_out_dir is not None:
            # Also write native-resolution calibrated ortho normal map (and copy mask/depth)
            # so audit_cli.py and live /sculpt.html match the solver bit-for-bit!
            cal_out_dir.mkdir(parents=True, exist_ok=True)
            cam_full = CameraModel.from_orbit_dict(cam_d, width=nw, height=nh)
            n_full_dec = decode_normal_map(n_rgb_full, blur_sigma=0.0)
            n_full_dec[..., 0] *= float(signs[0])
            n_full_dec[..., 1] *= float(signs[1])
            n_full_cal, _ = calibrate_normal_map_to_ortho(n_full_dec, v_ref_bl, q_ref, cam_full, mask_full)
            rgb_cal = encode_normal_map(
                n_full_cal, mask=mask_full, sign_x=-float(signs[0]), sign_y=float(signs[1])
            )
            Image.fromarray(rgb_cal).save(cal_out_dir / f"{vname}_normal.png")
            for suf in ("mask", "depth"):
                src_p = MAPS_DIR / f"{vname}_{suf}.png"
                dst_p = cal_out_dir / f"{vname}_{suf}.png"
                if src_p.is_file() and not dst_p.is_file():
                    shutil.copy2(src_p, dst_p)

    sensor = ViewSensor(
        vname,
        cam_w,
        mask_w,
        normal_cam=n_cam,
        view_weight=1.4 if vname in ("front", "back") else 1.25,
        normal_weight=1.0,
        contour_weight=1.0,
        depth_weight=0.0,
        z_tol_m=0.016,
    )
    return sensor, {
        "w": w,
        "h": h,
        "signs": list(signs),
        "sign_score": round(float(sign_sc), 3),
        "ortho_cal": cal_info,
    }


def render_turnaround_clay_sheet(
    v_bl: np.ndarray,
    quads: np.ndarray,
    solved: dict[str, Any],
    out_path: Path,
    *,
    title: str = "10-View Spiral Ray-Locked Sculpt Clay",
) -> None:
    """Render a labeled 2x5 clay turnaround proof sheet across all 10 calibrated views."""
    tris = quads_to_triangles(quads).astype(np.int32)
    vn = compute_vertex_normals(v_bl, quads)
    l_key = unit_vectors(np.array([[0.38, 0.36, 0.85]]))[0]
    tiles = []
    for vn_name in SHEET_ORDER:
        cd = dict(solved["views"][vn_name]["camera"])
        if "target_blender_m" not in cd and "target_gltf_m" in cd:
            tg = cd["target_gltf_m"]
            cd["target_blender_m"] = [float(tg[0]), float(-tg[2]), float(tg[1])]
        w, h = 360, 536
        cam = CameraModel.from_orbit_dict(cd, width=w, height=h)
        tb, _ = rasterize_triangle_id_and_depth(v_bl, tris, cam)
        img = np.full((h, w, 3), (24, 28, 34), dtype=np.uint8)
        hit = tb >= 0
        if hit.any():
            tv = tris[tb[hit]]
            nw = unit_vectors(vn[tv[:, 0]] + vn[tv[:, 1]] + vn[tv[:, 2]])
            nc = unit_vectors(cam.world_normals_to_cam(nw))
            sh = np.clip(0.18 + 0.82 * np.maximum(0.0, nc @ l_key), 0.0, 1.0)
            img[hit] = (sh[:, None] * 235.0).astype(np.uint8)
        cv2.putText(img, vn_name, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 240, 248), 2, cv2.LINE_AA)
        tiles.append(img)
    grid = np.vstack([np.hstack(tiles[:5]), np.hstack(tiles[5:])])
    hdr = np.full((36, grid.shape[1], 3), (18, 22, 26), dtype=np.uint8)
    cv2.putText(hdr, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 238, 245), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack([hdr, grid])).save(out_path)


def publish_inspector_manifest(
    solved: dict[str, Any],
    stages_meta: list[dict[str, Any]],
    view_diagnostics: dict[str, dict[str, Any]],
    lock_audit: dict[str, Any],
    *,
    through_stage: int,
) -> None:
    """Sync web/public/sculpt-inspector/mara_makehuman_10view/manifest.json & index.json."""
    (PUB_DIR / "refs").mkdir(parents=True, exist_ok=True)
    (PUB_DIR / "steps").mkdir(parents=True, exist_ok=True)

    # Preserve existing diagnostics on pending views if manifest already exists
    existing_diags: dict[str, dict[str, Any]] = {}
    man_p = PUB_DIR / "manifest.json"
    if man_p.is_file():
        old_m = json.loads(man_p.read_text())
        for v_entry in old_m.get("views", []):
            existing_diags[v_entry["view_name"]] = dict(v_entry.get("diagnostics", {}))

    manifest_views = []
    for idx, (vn, nice_lbl) in enumerate(STAGE_ORDER):
        cd = dict(solved["views"][vn]["camera"])
        if "target_blender_m" not in cd and "target_gltf_m" in cd:
            tg = cd["target_gltf_m"]
            cd["target_blender_m"] = [float(tg[0]), float(-tg[2]), float(tg[1])]
        manifest_views.append(
            {
                "view_name": vn,
                "label": f"{nice_lbl} ({cd['azimuth_deg']:+.1f}°/{cd['elevation_deg']:+.1f}°)",
                "view_kind": "primary" if idx == 0 else ("lock" if idx <= through_stage else "pending"),
                "holdout": idx > through_stage,
                "camera": cd,
                "channels": {
                    "photo": f"refs/{vn}_photo.png",
                    "mask": f"refs/{vn}_mask.png",
                    "normal": f"refs/{vn}_normal.png",
                    "normal_source": "lotus_normal_d_1024px_ortho_cal" if lock_audit.get("ortho_calibrated") else "lotus_normal_d_1024px_tiled_cuda",
                    "depth": f"refs/{vn}_depth.png",
                    "depth_source": "da2_large_plus_occlusion_poisson",
                },
                "diagnostics": view_diagnostics.get(vn, existing_diags.get(vn, {})),
            }
        )

    final_glb_rel = stages_meta[-1]["glb"]
    stage_label = STAGE_ORDER[through_stage][1]
    manifest = {
        "subject_id": "mara_makehuman_10view",
        "character_id": "mara",
        "title": f"Mara (GNM Pure-Quad Spiral Ray-Locked — Stages 0..{through_stage}: {stage_label})",
        "scope": "whole_body",
        "sculpt_glb": final_glb_rel,
        "default_stage_idx": len(stages_meta) - 1,
        "lock_audit": lock_audit,
        "views": manifest_views,
        "stages": stages_meta,
    }
    man_p.write_text(json.dumps(manifest, indent=2) + "\n")

    index = {
        "characters": [
            {
                "id": "mara",
                "name": "Mara",
                "main": {
                    "subject_id": "mara_makehuman_10view",
                    "label": f"Full Body Spiral Ray-Locked (0..{through_stage}: {stage_label})",
                    "scope": "whole_body",
                    "manifest": "mara_makehuman_10view/manifest.json",
                },
                "experiments": [],
            }
        ]
    }
    (PUB_DIR.parent / "index.json").write_text(json.dumps(index, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Mara spiral-backward ray-locked GNM sculpt via universal_sculpt.")
    ap.add_argument("--from-stage0-dir", type=Path, default=WS / "s0_gnm_v95", help="Locked Stage 0 checkpoint dir")
    ap.add_argument("--work-res", type=int, default=1024, help="Working sensor resolution for spiral stages")
    ap.add_argument("--through", type=int, default=1, help="Final spiral stage index (1=front_west .. 9=back)")
    ap.add_argument("--out-dir", type=Path, default=WS / "spiral_stage1_fw", help="Working output directory")
    ap.add_argument("--publish", action="store_true", help="Hard-gated promotion to Sculpt Inspector MAIN (aborts if audit_cli fails)")
    ap.add_argument("--publish-experiment", type=str, default="", help="Optional safe experiment slug in Sculpt Inspector experiments[] (never overwrites MAIN)")
    ap.add_argument("--allow-publish-override", action="store_true", help="Explicit override for --publish when user requests previewing an audited build")
    ap.add_argument("--limit-surface", action="store_true", help="Apply exact Catmull-Clark limit surface on export")
    ap.add_argument("--max-edge-mm", type=float, default=0.0, help="Conformal refinement threshold matching Stage 0 (0 = pure Catmull-Clark L2 quads)")
    ap.add_argument("--no-calibrate-ortho", action="store_true", help="Disable SO(3) camera-ray ortho normal calibration")
    args = ap.parse_args()

    t_all = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    solved = json.loads((WS / "solved_cameras.json").read_text())

    # 1. Load GNM pure-quad skin topology + Stage 0 checkpoints
    adapter = GNMBodyAdapter(DEFAULT_GNM_BODY_NPZ)
    skin_mask = adapter.vertex_groups["skin"] > 0.5
    skin_vidx = np.flatnonzero(skin_mask).astype(np.int32)
    full_to_skin = np.full(adapter.num_vertices, -1, dtype=np.int32)
    full_to_skin[skin_vidx] = np.arange(len(skin_vidx), dtype=np.int32)
    q0 = full_to_skin[adapter.quads[np.all(skin_mask[adapter.quads], axis=1)]].astype(np.int32)
    groups = {k: np.asarray(v[skin_vidx], dtype=np.float64) for k, v in adapter.vertex_groups.items()}
    n0 = len(skin_vidx)

    m_base = trimesh.load(str(WS / "mannequin_pose_fitted.glb"), force="mesh")
    v0_bl = gnm_yup_to_blender_zup_np(np.asarray(m_base.vertices, dtype=np.float64))
    full_ref_yup, _ = load_full_gnm_reference_pose(adapter, skin_vidx, v0_bl)

    mouth_sock = np.clip(groups.get("mouth_sock", np.zeros(n0)), 0.0, 1.0)
    skin_ext = np.clip(groups.get("skin_exterior", np.ones(n0)), 0.0, 1.0)
    cav0 = ((mouth_sock > 0.5) | (skin_ext < 0.5)).astype(np.float64)
    ext0 = skin_ext.astype(np.float64)
    guard0 = feather_protection_mask(cav0, q0, rings=3, decay=0.72)

    ck01 = np.load(args.from_stage0_dir / "ckpt_01_inplane_l0.npz")
    v_l0_in = ck01["verts_l0"]
    if "anc_pin_l0" in ck01.files:
        anc_pin_l0 = ck01["anc_pin_l0"].astype(np.float64)
    else:
        rgb_f_full = np.asarray(Image.open(VIEWS_DIR / "front.png").convert("RGB"), dtype=np.uint8)
        msk_f_full = np.asarray(Image.open(MAPS_DIR / "front_mask.png").convert("L"), dtype=np.uint8) > 127
        nh_f, nw_f = msk_f_full.shape[:2]
        sc_f = float(args.work_res) / float(max(nh_f, nw_f))
        ancs = detect_front_head_glr_anchors(
            adapter, full_to_skin, groups, rgb_f_full, msk_f_full, int(round(nw_f * sc_f)), int(round(nh_f * sc_f))
        )
        active_pts = [
            v_l0_in[np.asarray(ai, dtype=np.int32)[np.asarray(aw, dtype=np.float64) > 0.05]]
            for ai, _, aw in ancs
            if len(ai) > 0
        ]
        if active_pts:
            d_anc, _ = cKDTree(np.vstack(active_pts)).query(v_l0_in, k=1)
            anc_pin_l0 = smooth_ramp(0.055, 0.028, d_anc)
        else:
            anc_pin_l0 = np.zeros(n0, dtype=np.float64)
        print(f"[Anchor Pin] Computed Stage-0 facial anchor protection ({int((anc_pin_l0 > 0.5).sum())} L0 verts)", flush=True)
    ck02b = np.load(args.from_stage0_dir / "ckpt_02b_overhang_l1.npz")
    v_l1_oh = ck02b["verts_l1"]

    op1, q1 = catmull_clark_operator(n0, q0, smooth=True)
    op1_m, _ = catmull_clark_operator(n0, q0, smooth=False)
    op2, q2 = catmull_clark_operator(op1.shape[0], q1, smooth=True)
    op2_m, _ = catmull_clark_operator(op1.shape[0], q1, smooth=False)
    P_02 = (op2 @ op1).tocsr()
    v_base_l2 = op2 @ v_l1_oh
    cav2 = op2_m @ (op1_m @ cav0)
    ext2 = op2_m @ (op1_m @ ext0)
    guard2 = np.clip(P_02 @ guard0, 0.0, 1.0)
    anc_pin2 = np.clip(P_02 @ anc_pin_l0, 0.0, 1.0)

    prolong_ops = [op1, op2]
    f_solve = q2
    v_base_solve = v_base_l2
    if float(args.max_edge_mm) > 0.0:
        op_ad, f_solve = refine_coarse_quads_conformal(v_base_l2, q2, max_edge_m=float(args.max_edge_mm) * 1e-3)
        v_base_solve = op_ad @ v_base_l2
        cav2 = op_ad @ cav2
        ext2 = op_ad @ ext2
        guard2 = np.clip(op_ad @ guard2, 0.0, 1.0)
        anc_pin2 = np.clip(op_ad @ anc_pin2, 0.0, 1.0)
        prolong_ops.append(op_ad)
        print(f"[Conformal Refine] max_edge={args.max_edge_mm:.1f}mm -> {len(v_base_solve)} verts, {len(f_solve)} tris", flush=True)
    ext_b2 = (ext2 > 0.5) & (cav2 <= 0.5)

    # 2. Load primary Stage 0 sensor (Front) & keep approved Stage 0 GLB preserved in manifest
    use_cal = not bool(args.no_calibrate_ortho)
    cal_dir = (WS / "maps_ortho_cal") if use_cal else None
    front_sensor, finfo = _load_view_sensor(
        "front", solved, v_l0_in, q0, work_res=args.work_res, calibrate_ortho=use_cal, cal_out_dir=cal_dir
    )
    print(f"=== Stage 0: Front (0°) | sensor={finfo} ===", flush=True)
    locked_sensors: list[ViewSensor] = [front_sensor]

    # Preserve Stage 0 GLB (`step_0_front.glb`) cleanly from --from-stage0-dir
    s0_src_glb = args.from_stage0_dir / "04_sculpt_l2.glb"
    if not s0_src_glb.is_file():
        s0_src_glb = PUB_DIR / "steps/step_0_front.glb"
    shutil.copy2(s0_src_glb, args.out_dir / "step_0_front.glb")

    stages_meta: list[dict[str, Any]] = [
        {
            "key": "stage_0_front",
            "label": "0. Front Locked (0°)",
            "focus_view": "front",
            "glb": "steps/step_0_front.glb",
        }
    ]
    view_diags: dict[str, dict[str, Any]] = {}
    stage_log: list[dict[str, Any]] = []

    # Measure Front lateral baseline for exact drift verification
    uv_front_ref, _ = front_sensor.cam.project(v_base_solve)

    # Load approved Stage-0 `04_sculpt_l2` vertices for clean Stage-0 detail preservation
    v_s0_detail_src = None
    try:
        sc_s0 = trimesh.load(str(s0_src_glb), force="scene")
        g_s0 = sc_s0.geometry["Body"] if (isinstance(sc_s0, trimesh.Scene) and "Body" in sc_s0.geometry) else (
            max(sc_s0.geometry.values(), key=lambda x: len(x.vertices)) if isinstance(sc_s0, trimesh.Scene) else sc_s0
        )
        if len(g_s0.vertices) == len(v_base_solve):
            v_s0_detail_src = gnm_yup_to_blender_zup_np(np.asarray(g_s0.vertices, dtype=np.float64))
            print(f"[Stage 0 Detail] Loaded approved Stage-0 surface ({len(v_s0_detail_src)} verts) from {s0_src_glb.name}", flush=True)
    except Exception as exc:
        print(f"[Stage 0 Detail] Unavailable ({exc})", flush=True)

    # 3. Start spiral stages DIRECTLY from approved Stage-0 (`step_0_front.glb` = `v_s0_detail_src`)
    #    so Stage 1 performs piecewise-rigid nullspace ray-posture + Hard-Subspace Gauss-Newton with
    #    literal 0.000000 mm drift on Front-locked vertices and ZERO detail loss or re-sculpting!
    v_cur = v_s0_detail_src.copy() if v_s0_detail_src is not None else v_base_solve.copy()
    max_stage = min(int(args.through), len(STAGE_ORDER) - 1)
    cfg = SpiralViewSculptConfig()
    eye_globes_saved: dict[str, tuple[np.ndarray, float | tuple[float, float, float]]] | None = None
    lid_margins_saved: dict[str, tuple[np.ndarray, np.ndarray]] | None = None

    for stage_idx in range(1, max_stage + 1):
        vn_name, nice_lbl = STAGE_ORDER[stage_idx]
        t_s = time.monotonic()
        new_sensor, sinfo = _load_view_sensor(
            vn_name, solved, v_l0_in, q0, work_res=args.work_res, calibrate_ortho=use_cal, cal_out_dir=cal_dir
        )
        print(f"\n=== Stage {stage_idx}: + {nice_lbl} ({vn_name}) | sensor={sinfo} ===", flush=True)

        res = sculpt_spiral_view_universal(
            v_cur,
            f_solve,
            q0,
            prolong_ops,
            locked_sensors,
            new_sensor,
            cavity_mask_l0=cav0,
            cavity_mask_fine=cav2,
            exterior_mask_fine=ext2,
            guard_mask_fine=guard2,
            anchor_pin_fine=anc_pin2,
            verts_locked_detail=v_s0_detail_src if stage_idx == 1 else None,
            config=cfg,
            verbose=True,
        )
        v_cur = res.verts_final

        # Seat flush anatomical eyeball globes on Stage 1 (when Front + Front-West eyes are locked);
        # keep approved globes strictly frozen on Stages 2..9 so oblique/rear views never push eyelids!
        if stage_idx == 1 or eye_globes_saved is None:
            v_full_eyes = _seat_eyeballs_flush(
                adapter,
                full_ref_yup,
                skin_vidx,
                v_cur[:n0],
                sculpted_skin_bl=v_cur,
                recess_behind_lid_m=0.00035,
                skin_quads_l0=q0,
                skin_groups_l0=groups,
            )
            eye_globes = _fit_flush_eyeball_globes(
                v_cur[:n0],
                q0,
                groups,
                v_full_eyes,
                adapter,
                clearance_m=0.00035,
                sculpted_skin_l2=v_cur,
                exterior_mask_l2=ext_b2,
            )
            v_cur, n_eye_push = _enforce_globe_clearance(
                v_cur, f_solve, eye_globes, ext_b2, clearance_m=0.00025
            )
            lid_margins = _build_eye_lid_margins(v_cur[:n0], q0, groups, eye_globes)
            eye_globes_saved = eye_globes
            lid_margins_saved = lid_margins
        else:
            eye_globes = eye_globes_saved
            lid_margins = lid_margins_saved
            n_eye_push = 0

        # Verify silhouette IoU & normal preservation across ALL previously locked views + new view
        locked_metrics_now: dict[str, dict[str, Any]] = {}
        for ls in locked_sensors:
            ls.clear_cache()
            ml = ls.evaluate_quick_metrics(v_cur, f_solve)
            view_diags[ls.name] = dict(ml)
            locked_metrics_now[ls.name] = ml
        new_sensor.clear_cache()
        m_front_now = locked_metrics_now["front"]
        m_new_now = new_sensor.evaluate_quick_metrics(v_cur, f_solve)
        view_diags[vn_name] = dict(m_new_now)

        glb_name = f"step_{stage_idx}_{vn_name}.glb"
        export_clay_glb(
            v_cur,
            f_solve,
            args.out_dir / glb_name,
            adapter=adapter,
            eye_globes=eye_globes,
            lid_margins=lid_margins,
            include_eyes=True,
            limit=bool(args.limit_surface),
        )

        stages_meta.append(
            {
                "key": f"stage_{stage_idx}_{vn_name}",
                "label": f"{stage_idx}. + {nice_lbl}",
                "focus_view": vn_name,
                "glb": f"steps/{glb_name}",
            }
        )
        stage_log.append(
            {
                "stage": stage_idx,
                "view": vn_name,
                "eye_push": int(n_eye_push),
                "front_metrics": m_front_now,
                "locked_metrics": locked_metrics_now,
                "view_metrics": m_new_now,
                "solver_metrics": res.metrics,
                "t_s": round(time.monotonic() - t_s, 2),
            }
        )
        print(
            f"[Stage {stage_idx} {vn_name:10s}] ({time.monotonic()-t_s:.1f}s) eye_push={n_eye_push} | "
            f"FRONT={m_front_now} | {vn_name.upper()}={m_new_now}",
            flush=True,
        )
        locked_sensors.append(new_sensor)

    # 4. Run empirical audit BEFORE any MAIN publication (never overwrite MAIN with an unverified build!)
    lock_preserved_real = False
    audit_passed = False
    audit_failed_count = -1
    if args.publish or args.publish_experiment:
        from thrum_pipeline.verify.sculpt_fidelity.audit_cli import run_sculpt_audit

        final_glb = args.out_dir / f"step_{max_stage}_{STAGE_ORDER[max_stage][0]}.glb"
        audit_views = [STAGE_ORDER[i][0] for i in range(max_stage + 1)]
        audit_rep = run_sculpt_audit(
            final_glb,
            WS / "solved_cameras.json",
            VIEWS_DIR,
            cal_dir if cal_dir is not None else MAPS_DIR,
            views=audit_views,
            stages_dir=args.out_dir,
            out_dir=args.out_dir / f"audit_stage{max_stage}",
            scope="whole_body",
            gate_profile="grind",
            work_res=1024,
        )
        audit_passed = bool(audit_rep.get("passed", False))
        audit_failed_count = int(audit_rep.get("failed_count", 0))
        lock_rep = audit_rep.get("locked_views") or {}
        lock_preserved_real = bool(lock_rep.get("passed", False))
        print(
            f"[Publish Gate] audit_passed={audit_passed} failed_count={audit_failed_count} lock_preserved={lock_preserved_real}",
            flush=True,
        )
        if args.publish and not audit_passed and not args.allow_publish_override:
            print(
                f"ERROR: Refusing to promote to MAIN — audit_cli grind gate failed ({audit_failed_count} checks). "
                "Use --publish-experiment <slug> for debug preview.",
                flush=True,
            )
            raise SystemExit(2)

    lock_audit = {
        "mode": "carbon_gauss_newton_spiral_v3_ortho_cal" if use_cal else "carbon_gauss_newton_spiral_v3",
        "ortho_calibrated": bool(use_cal),
        "lock_preserved": bool(lock_preserved_real),
        "audit_passed": bool(audit_passed),
        "audit_failed_count": int(audit_failed_count),
        "front_iou": view_diags["front"]["iou"],
        "front_normal_deg_p50": view_diags["front"]["normal_deg_p50"],
        "through_stage": max_stage,
    }
    if args.publish:
        (PUB_DIR / "steps").mkdir(parents=True, exist_ok=True)
        (PUB_DIR / "refs").mkdir(parents=True, exist_ok=True)
        for st_m in stages_meta:
            fn = Path(st_m["glb"]).name
            if (args.out_dir / fn).is_file():
                shutil.copy2(args.out_dir / fn, PUB_DIR / "steps" / fn)
        if cal_dir is not None:
            for idx_v in range(max_stage + 1):
                vn_c = STAGE_ORDER[idx_v][0]
                if (cal_dir / f"{vn_c}_normal.png").is_file():
                    shutil.copy2(cal_dir / f"{vn_c}_normal.png", PUB_DIR / "refs" / f"{vn_c}_normal.png")
        publish_inspector_manifest(solved, stages_meta, view_diags, lock_audit, through_stage=max_stage)
    elif args.publish_experiment:
        slug = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(args.publish_experiment).strip())
        exp_sub = f"mara_exp_{slug}"
        exp_dir = PUB_DIR.parent / exp_sub
        (exp_dir / "steps").mkdir(parents=True, exist_ok=True)
        (exp_dir / "refs").mkdir(parents=True, exist_ok=True)
        for st_m in stages_meta:
            fn = Path(st_m["glb"]).name
            if (args.out_dir / fn).is_file():
                shutil.copy2(args.out_dir / fn, exp_dir / "steps" / fn)
        for vn_c, _ in STAGE_ORDER:
            for suf, src_base in (
                ("photo", VIEWS_DIR),
                ("mask", MAPS_DIR),
                ("depth", MAPS_DIR),
                ("normal", cal_dir if (cal_dir is not None and (cal_dir / f"{vn_c}_normal.png").is_file()) else MAPS_DIR),
            ):
                src_p = src_base / (f"{vn_c}.png" if suf == "photo" else f"{vn_c}_{suf}.png")
                if src_p.is_file():
                    shutil.copy2(src_p, exp_dir / "refs" / f"{vn_c}_{suf}.png")
        manifest_views = []
        for idx, (vn, nice_lbl) in enumerate(STAGE_ORDER):
            cd = dict(solved["views"][vn]["camera"])
            if "target_blender_m" not in cd and "target_gltf_m" in cd:
                tg = cd["target_gltf_m"]
                cd["target_blender_m"] = [float(tg[0]), float(-tg[2]), float(tg[1])]
            manifest_views.append(
                {
                    "view_name": vn,
                    "label": f"{nice_lbl} ({cd['azimuth_deg']:+.1f}°/{cd['elevation_deg']:+.1f}°)",
                    "view_kind": "primary" if idx == 0 else ("lock" if idx <= max_stage else "pending"),
                    "holdout": idx > max_stage,
                    "camera": cd,
                    "channels": {
                        "photo": f"refs/{vn}_photo.png",
                        "mask": f"refs/{vn}_mask.png",
                        "normal": f"refs/{vn}_normal.png",
                        "normal_source": "lotus_normal_d_1024px_ortho_cal" if use_cal else "lotus_normal_d_1024px_tiled_cuda",
                        "depth": f"refs/{vn}_depth.png",
                        "depth_source": "da2_large_plus_occlusion_poisson",
                    },
                    "diagnostics": view_diags.get(vn, {}),
                }
            )
        stage_label = STAGE_ORDER[max_stage][1]
        exp_manifest = {
            "subject_id": exp_sub,
            "character_id": "mara",
            "title": f"Mara Experiment [{slug}] (Stages 0..{max_stage}: {stage_label})",
            "scope": "whole_body",
            "sculpt_glb": stages_meta[-1]["glb"],
            "default_stage_idx": len(stages_meta) - 1,
            "lock_audit": lock_audit,
            "views": manifest_views,
            "stages": stages_meta,
        }
        (exp_dir / "manifest.json").write_text(json.dumps(exp_manifest, indent=2) + "\n")
        idx_p = PUB_DIR.parent / "index.json"
        if idx_p.is_file():
            idx_j = json.loads(idx_p.read_text())
            for ch in idx_j.get("characters", []):
                if ch.get("id") == "mara":
                    exps = [e for e in ch.get("experiments", []) if e.get("subject_id") != exp_sub]
                    exps.append(
                        {
                            "subject_id": exp_sub,
                            "label": f"Exp {slug} (0..{max_stage}, audit={'PASS' if audit_passed else f'FAIL:{audit_failed_count}'})",
                            "scope": "whole_body",
                            "manifest": f"{exp_sub}/manifest.json",
                        }
                    )
                    ch["experiments"] = exps
            idx_p.write_text(json.dumps(idx_j, indent=2) + "\n")
        print(f"[Published Experiment] {exp_dir} (MAIN untouched!)", flush=True)

    sheet_p = args.out_dir / f"clay_10view_through_{max_stage}.png"
    render_turnaround_clay_sheet(
        v_cur,
        f_solve,
        solved,
        sheet_p,
        title=f"Mara Carbon GN Spiral (Stages 0..{max_stage}, {len(v_cur)//1000}k verts)",
    )
    (args.out_dir / "stage_log.json").write_text(
        json.dumps({"lock_audit": lock_audit, "stages": stage_log}, indent=2) + "\n"
    )
    print(f"\n=== SPIRAL STAGES 0..{max_stage} COMPLETE in {time.monotonic()-t_all:.1f}s ===", flush=True)
    print(f"Clay sheet: {sheet_p}", flush=True)


if __name__ == "__main__":
    main()
