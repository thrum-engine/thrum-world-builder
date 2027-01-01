"""Unit tests for the unified empirical sculpt audit & forensics CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from thrum_pipeline.sculpt.people_locks import gnm_yup_to_blender_zup_np
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    compute_vertex_normals,
    rasterize_triangle_id_and_depth,
    unit_vectors,
)
from thrum_pipeline.verify.sculpt_fidelity.audit_cli import (
    audit_mesh_health_and_nyquist,
    main as audit_cli_main,
    run_sculpt_audit,
)


def _make_sphere_fixture(tmpdir: Path, *, subdivisions: int = 4, ridge_amp_m: float = 0.0) -> tuple[Path, Path, Path, Path]:
    """Create a clean sphere GLB (optionally with an injected horizontal scar ridge) + exact front reference maps."""
    sphere = trimesh.creation.icosphere(subdivisions=subdivisions, radius=0.12)
    verts = np.asarray(sphere.vertices, dtype=np.float64).copy()
    faces = np.asarray(sphere.faces, dtype=np.int32)

    # Render clean reference maps from the un-scarred sphere
    v_bl_ref = gnm_yup_to_blender_zup_np(verts)
    vn_ref = compute_vertex_normals(v_bl_ref, faces)
    cam_d = {
        "camera_mode": "ortho",
        "azimuth_deg": 0.0,
        "elevation_deg": 0.0,
        "distance_m": 2.0,
        "ortho_scale_m": 0.32,
        "target_blender_m": [0.0, 0.0, 0.0],
        "width": 320,
        "height": 320,
    }
    cam = CameraModel.from_orbit_dict(cam_d, width=320, height=320)
    tb, z = rasterize_triangle_id_and_depth(v_bl_ref, faces, cam)
    hit = tb >= 0
    sn = np.zeros((320, 320, 3), dtype=np.float32)
    ys, xs = np.nonzero(hit)
    from thrum_pipeline.verify.sculpt_fidelity.audit_cli import _barycentric_phong_normals_cam
    sn[ys, xs] = _barycentric_phong_normals_cam(v_bl_ref, faces, vn_ref, cam, tb[ys, xs], ys, xs)

    views_dir = tmpdir / "views"
    maps_dir = tmpdir / "maps"
    views_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)

    # Fake photo (shaded grey sphere on white studio background)
    l_dir = unit_vectors(np.array([[0.3, 0.4, 0.85]]))[0]
    lit = np.clip(np.sum(sn * l_dir[None, None, :], axis=-1) * 0.75 + 0.2, 0.05, 1.0)
    rgb = np.where(hit[..., None], (lit[..., None] * np.array([210, 205, 200])).astype(np.uint8), 255).astype(np.uint8)
    Image.fromarray(rgb).save(views_dir / "front.png")
    Image.fromarray((hit.astype(np.uint8) * 255)).save(maps_dir / "front_mask.png")
    n_rgb = np.clip((sn + 1.0) * 127.5, 0, 255).astype(np.uint8)
    n_rgb[~hit] = 0
    Image.fromarray(n_rgb).save(maps_dir / "front_normal.png")

    cams_path = tmpdir / "solved_cameras.json"
    cams_path.write_text(json.dumps({"views": {"front": {"camera": cam_d}}}, indent=2))

    # Apply optional sharp scar ridge across lower front of sphere (mimics throat/chin scar)
    if ridge_amp_m != 0.0:
        # glTF Y-up: front is +Z, chin/lower face is Y in [-0.075, -0.025]
        front_band = (verts[:, 2] > 0.03) & (np.abs(verts[:, 1] + 0.045) < 0.012)
        wave = np.sin((verts[front_band, 1] + 0.045) / 0.003 * np.pi)
        verts[front_band, 2] += ridge_amp_m * wave

    mesh_out = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh_path = tmpdir / f"sphere_r{int(round(ridge_amp_m * 1e5))}.glb"
    mesh_out.export(mesh_path)
    return mesh_path, cams_path, views_dir, maps_dir


class TestSculptAuditCLI(unittest.TestCase):
    def test_nyquist_fails_coarse_mesh(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # subdivisions=2 on r=0.12m gives ~30mm edges -> must fail max_head_edge_mm=1.35
            coarse_glb, _, _, _ = _make_sphere_fixture(p, subdivisions=2)
            res = audit_mesh_health_and_nyquist(coarse_glb, scope="head", check_contacts=False)
            self.assertFalse(res["passed"])
            self.assertTrue(any("head_face_edge_med" in c for c in res["failed_checks"]))

    def test_clean_passes_and_scar_ridge_fails_and_traces(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            clean_glb, cams, views_dir, maps_dir = _make_sphere_fixture(p, subdivisions=4, ridge_amp_m=0.0)
            scar_glb, _, _, _ = _make_sphere_fixture(p, subdivisions=4, ridge_amp_m=0.008)

            # Relax Nyquist slightly for fast icosphere(subdiv=4) (~9mm edges) so we isolate surface/turn gates
            thr = {"max_head_edge_mm": 12.0}
            rep_clean = run_sculpt_audit(
                clean_glb,
                cams,
                views_dir,
                maps_dir,
                views=["front"],
                out_dir=p / "out_clean",
                scope="head",
                work_res=320,
                check_contacts=False,
                thresholds=thr,
            )
            self.assertTrue(rep_clean["passed"], f"Expected clean sphere to pass, got {rep_clean['failed_checks']}")
            self.assertTrue((p / "out_clean" / "audit_regions_zoom.png").is_file())

            # Now audit scarred sphere + trace across [clean_glb -> scar_glb]
            rep_scar = run_sculpt_audit(
                scar_glb,
                cams,
                views_dir,
                maps_dir,
                views=["front"],
                locked_mesh=clean_glb,
                locked_views=["front"],
                trace_steps=[clean_glb, scar_glb],
                out_dir=p / "out_scar",
                scope="head",
                work_res=320,
                check_contacts=False,
                thresholds=thr,
            )
            self.assertFalse(rep_scar["passed"])
            # Must catch BOTH abrupt turn / striping / regional error AND locked-view drift
            self.assertFalse(rep_scar["locked_views"]["passed"])
            chin_r = rep_scar["regional_turns"]["front"]["regions"]["lips_chin_throat"]
            self.assertFalse(chin_r["passed"])
            self.assertGreater(chin_r["abrupt_flat_gt20_pct"], 2.5)
            # Sub-step tracer must blame the exact scarred step!
            trace_patches = rep_scar["substep_trace"]["patches"]
            self.assertTrue(any(tp["largest_regression_step"] == scar_glb.stem for tp in trace_patches))
            self.assertTrue((p / "out_scar" / "audit_substep_trace.png").is_file())

    def test_corduroy_striping_fails_hf_excess(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            clean_glb, cams, views_dir, maps_dir = _make_sphere_fixture(p, subdivisions=5, ridge_amp_m=0.0)
            mesh = trimesh.load(clean_glb, force="mesh")
            verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
            faces = np.asarray(mesh.faces, dtype=np.int32)
            # Inject fine marching-cubes-like vertical corduroy striping across the front face
            front = verts[:, 2] > 0.02
            verts[front, 2] += 0.0008 * np.sin(verts[front, 0] * (2.0 * np.pi / 0.009))
            stripe_glb = p / "sphere_striped.glb"
            trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(stripe_glb)

            rep = run_sculpt_audit(
                stripe_glb,
                cams,
                views_dir,
                maps_dir,
                views=["front"],
                out_dir=p / "out_striped",
                scope="head",
                work_res=320,
                check_contacts=False,
                thresholds={"max_head_edge_mm": 12.0},
            )
            self.assertFalse(rep["passed"])
            face_r = rep["regional_turns"]["front"]["regions"]["full_face"]
            self.assertFalse(face_r["passed"])
            self.assertGreater(face_r["hf_excess_deg"], 1.6)
            self.assertGreater(face_r["hf_ripple_pct"], 4.0)

    def test_cli_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            scar_glb, cams, views_dir, maps_dir = _make_sphere_fixture(p, subdivisions=4, ridge_amp_m=0.008)
            # Gate failure returns exit code 2
            rc_fail = audit_cli_main(
                [
                    "--mesh", str(scar_glb),
                    "--cameras", str(cams),
                    "--views-dir", str(views_dir),
                    "--maps-dir", str(maps_dir),
                    "--views", "front",
                    "--scope", "head",
                    "--work-res", "320",
                    "--skip-contacts",
                ]
            )
            self.assertEqual(rc_fail, 2)
            # --no-gate returns exit code 0
            rc_diag = audit_cli_main(
                [
                    "--mesh", str(scar_glb),
                    "--cameras", str(cams),
                    "--views-dir", str(views_dir),
                    "--maps-dir", str(maps_dir),
                    "--views", "front",
                    "--scope", "head",
                    "--work-res", "320",
                    "--skip-contacts",
                    "--no-gate",
                ]
            )
            self.assertEqual(rc_diag, 0)
            # Missing mesh returns exit code 1
            rc_err = audit_cli_main(
                [
                    "--mesh", str(p / "does_not_exist.glb"),
                    "--cameras", str(cams),
                    "--views-dir", str(views_dir),
                    "--maps-dir", str(maps_dir),
                ]
            )
            self.assertEqual(rc_err, 1)

    def test_false_diagonal_groove_and_foldover_detected(self) -> None:
        """Upgraded audit_cli catches both a smooth diagonal groove/ridge line and folded-over triangles."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            clean_glb, cams, views_dir, maps_dir = _make_sphere_fixture(p, subdivisions=5, ridge_amp_m=0.0)
            mesh = trimesh.load(clean_glb, force="mesh")
            verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
            faces = np.asarray(mesh.faces, dtype=np.int32)
            # 1) Inject a smooth ~9mm-wide diagonal groove (caught by false_crease_ridge!)
            front = verts[:, 2] > 0.02
            d_diag = (verts[front, 0] - verts[front, 1]) / np.sqrt(2.0)
            verts[front, 2] -= 0.0042 * np.exp(-0.5 * (d_diag / 0.0055) ** 2)
            groove_glb = p / "sphere_groove.glb"
            trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(groove_glb)

            rep_g = run_sculpt_audit(
                groove_glb,
                cams,
                views_dir,
                maps_dir,
                views=["front"],
                out_dir=p / "out_groove",
                scope="head",
                work_res=320,
                check_contacts=False,
                thresholds={"max_head_edge_mm": 12.0, "max_false_crease_span_mm": 35.0},
            )
            dmg_g = rep_g["damage_360"]["per_view_damage"]["front"]
            self.assertGreater(dmg_g["false_crease_max_span_mm"], 50.0)
            self.assertTrue(
                any(h["kind"] == "false_crease_ridge" for h in rep_g["damage_360"]["top_hotspots"]),
                f"Expected false_crease_ridge hotspot, got {rep_g['damage_360']['top_hotspots']}",
            )

            # 2) Inject an explicit folded-over volcano lip (>105 deg dihedral fold at front depth)
            verts_f = np.asarray(mesh.vertices, dtype=np.float64).copy()
            r_xy = np.hypot(verts_f[:, 0], verts_f[:, 1])
            ring = (verts_f[:, 2] > 0.04) & (r_xy >= 0.014) & (r_xy < 0.028)
            verts_f[ring, 0] *= 0.55
            verts_f[ring, 1] *= 0.55
            verts_f[ring, 2] += 0.007
            fold_glb = p / "sphere_fold.glb"
            trimesh.Trimesh(vertices=verts_f, faces=faces, process=False).export(fold_glb)

            rep_f = run_sculpt_audit(
                fold_glb,
                cams,
                views_dir,
                maps_dir,
                views=["front"],
                out_dir=p / "out_fold",
                scope="head",
                work_res=320,
                check_contacts=False,
                thresholds={"max_head_edge_mm": 12.0},
            )
            dmg_f = rep_f["damage_360"]["per_view_damage"]["front"]
            self.assertGreaterEqual(dmg_f["foldover_max_cluster_tris"], 8)
            self.assertTrue(
                any(h["kind"] == "mesh_foldover" for h in rep_f["damage_360"]["top_hotspots"]),
                f"Expected mesh_foldover hotspot, got {rep_f['damage_360']['top_hotspots']}",
            )

    def test_generic_scope_grind_profile_and_16x_blob_oracle(self) -> None:
        """--scope generic + --gate-profile grind passes clean assets and catches localized clay/normal blobs."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            clean_glb, cams, views_dir, maps_dir = _make_sphere_fixture(p, subdivisions=5, ridge_amp_m=0.0)
            rep_clean = run_sculpt_audit(
                clean_glb,
                cams,
                views_dir,
                maps_dir,
                views=["front"],
                out_dir=p / "out_clean",
                scope="generic",
                gate_profile="grind",
                work_res=320,
                check_contacts=False,
                thresholds={"max_generic_edge_mm": 12.0},
            )
            self.assertTrue(rep_clean["passed"], f"Clean generic sphere should pass grind gate: {rep_clean['failed_checks']}")
            self.assertIn("surface", rep_clean["mesh_health"]["regions"])

            # Inject a localized 12mm-wide clay bump/crater and verify 16x blob oracle catches it & traces substeps
            mesh = trimesh.load(clean_glb, force="mesh")
            verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
            faces = np.asarray(mesh.faces, dtype=np.int32)
            r_bump = np.hypot(verts[:, 0] - 0.02, verts[:, 1] - 0.01)
            front = verts[:, 2] > 0.02
            verts[front, 2] += 0.010 * np.exp(-0.5 * (r_bump[front] / 0.008) ** 2)
            dent_glb = p / "sphere_dent.glb"
            trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(dent_glb)

            rep_dent = run_sculpt_audit(
                dent_glb,
                cams,
                views_dir,
                maps_dir,
                views=["front"],
                trace_steps=[clean_glb, dent_glb],
                out_dir=p / "out_dent",
                scope="generic",
                gate_profile="grind",
                work_res=320,
                check_contacts=False,
                thresholds={"max_generic_edge_mm": 12.0},
            )
            self.assertFalse(rep_dent["passed"])
            blobs = rep_dent["top_blobs_16x"]["front"]
            self.assertGreater(blobs["max_err25_blob_width_mm"], 4.2)
            self.assertTrue(Path(blobs["sheet_path"]).is_file())
            self.assertIsNotNone(rep_dent["substep_trace"])
            self.assertTrue(any(pt["label"] == "blob_1" for pt in rep_dent["substep_trace"]["patches"]))

    def test_surface_artifacts_16x_catches_seam_and_detail_loss_and_locked_plate(self) -> None:
        """Hardened surface_artifacts_16x catches seams & flattened detail (even with sensor bias) and renders locked regression plate."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            clean_glb, cams, views_dir, maps_dir = _make_sphere_fixture(p, subdivisions=5, ridge_amp_m=0.0)

            # 1) Inject a vertical merge-seam ridge down the sphere (`x ~ 0`) -> must trigger surface_artifacts seam gate
            mesh = trimesh.load(clean_glb, force="mesh")
            v_seam = np.asarray(mesh.vertices, dtype=np.float64).copy()
            faces = np.asarray(mesh.faces, dtype=np.int32)
            front = v_seam[:, 2] > 0.02
            v_seam[front, 2] += 0.0045 * np.exp(-0.5 * (v_seam[front, 0] / 0.0045) ** 2)
            seam_glb = p / "sphere_seam.glb"
            trimesh.Trimesh(vertices=v_seam, faces=faces, process=False).export(seam_glb)

            rep_seam = run_sculpt_audit(
                seam_glb,
                cams,
                views_dir,
                maps_dir,
                views=["front"],
                locked_mesh=clean_glb,
                locked_views=["front"],
                out_dir=p / "out_seam",
                scope="generic",
                gate_profile="grind",
                work_res=320,
                check_contacts=False,
                thresholds={"max_generic_edge_mm": 12.0},
            )
            self.assertFalse(rep_seam["passed"])
            sa_seam = rep_seam["surface_artifacts_16x"]["front"]
            self.assertGreater(sa_seam["max_seam_span_mm"], 32.0)
            self.assertGreater(sa_seam["max_artifact_area_mm2"], 45.0)
            self.assertTrue(Path(sa_seam["sheet_path"]).is_file())
            self.assertTrue(Path(rep_seam["locked_views"]["regression_sheet_path"]).is_file())

            # 2) Flattened detail: use the grooved/ridged sphere as the REFERENCE map, and the smooth sphere as the mesh
            #    -> must trigger `max_detail_loss_area_mm2`!
            from thrum_pipeline.verify.sculpt_fidelity.audit_cli import _barycentric_phong_normals_cam

            v_det = np.asarray(mesh.vertices, dtype=np.float64).copy()
            f_band = (v_det[:, 2] > 0.02) & (np.abs(v_det[:, 1]) < 0.04) & (np.abs(v_det[:, 0]) < 0.04)
            v_det[f_band, 2] += 0.003 * np.sin(v_det[f_band, 0] * (2.0 * np.pi / 0.014))
            v_det_bl = gnm_yup_to_blender_zup_np(v_det)
            vn_det = compute_vertex_normals(v_det_bl, faces)
            cam_d = json.loads(cams.read_text())["views"]["front"]["camera"]
            cam = CameraModel.from_orbit_dict(cam_d, width=320, height=320)
            tb, _ = rasterize_triangle_id_and_depth(v_det_bl, faces, cam)
            hit = tb >= 0
            sn_det = np.zeros((320, 320, 3), dtype=np.float32)
            ys, xs = np.nonzero(hit)
            sn_det[ys, xs] = _barycentric_phong_normals_cam(v_det_bl, faces, vn_det, cam, tb[ys, xs], ys, xs)
            maps_det = p / "maps_det"
            maps_det.mkdir(parents=True, exist_ok=True)
            Image.fromarray((hit.astype(np.uint8) * 255)).save(maps_det / "front_mask.png")
            n_det_rgb = np.clip((sn_det + 1.0) * 127.5, 0, 255).astype(np.uint8)
            n_det_rgb[~hit] = 0
            Image.fromarray(n_det_rgb).save(maps_det / "front_normal.png")

            rep_loss = run_sculpt_audit(
                clean_glb,
                cams,
                views_dir,
                maps_det,
                views=["front"],
                out_dir=p / "out_loss",
                scope="generic",
                gate_profile="grind",
                work_res=320,
                check_contacts=False,
                thresholds={"max_generic_edge_mm": 12.0},
            )
            self.assertFalse(rep_loss["passed"])
            sa_loss = rep_loss["surface_artifacts_16x"]["front"]
            self.assertGreater(sa_loss["max_detail_loss_area_mm2"], 55.0)

    def test_submesh_sockets_20x_catches_gap_and_passes_flush(self) -> None:
        """20x full-scene socket detector passes flush seated sub-mesh and catches deep recessed cavity gap."""
        from thrum_pipeline.verify.sculpt_fidelity.audit_cli import audit_submesh_sockets_20x

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # Create a primary shell with a recessed socket cavity + a secondary eyeball sphere inside it
            shell = trimesh.creation.icosphere(subdivisions=4, radius=0.06)
            v_sh = np.asarray(shell.vertices, dtype=np.float64).copy()
            f_sh = np.asarray(shell.faces, dtype=np.int32)
            # Carve a circular opening on the +Z front face (`r_xy < 0.015`, pushed deep back by 18mm)
            r_xy = np.hypot(v_sh[:, 0], v_sh[:, 1])
            hole = (v_sh[:, 2] > 0.03) & (r_xy < 0.014)
            v_sh[hole, 2] -= 0.018

            cam_d = {
                "camera_mode": "ortho",
                "azimuth_deg": 0.0,
                "elevation_deg": 0.0,
                "distance_m": 2.0,
                "ortho_scale_m": 0.16,
                "target_blender_m": [0.0, 0.0, 0.0],
                "width": 320,
                "height": 320,
            }
            vdata = {
                "view_name": "front",
                "cam": CameraModel.from_orbit_dict(cam_d, width=320, height=320),
            }

            # Case 1: Flush seated large globe covering the whole opening (`r = 0.018` at z = 0.045) -> 0 gap
            eye_flush = trimesh.creation.icosphere(subdivisions=3, radius=0.018)
            eye_flush.apply_translation([0.0, 0.0, 0.044])
            sc_ok = trimesh.Scene()
            sc_ok.add_geometry(trimesh.Trimesh(vertices=v_sh, faces=f_sh, process=False), geom_name="Body")
            sc_ok.add_geometry(eye_flush, geom_name="EyeLeft")
            p_ok = p / "flush.glb"
            sc_ok.export(p_ok)
            res_ok = audit_submesh_sockets_20x(p_ok, vdata, zoom_px=200, out_sheet_path=p / "flush_20x.png")
            self.assertEqual(res_ok["max_gap_px"], 0)
            self.assertTrue((p / "flush_20x.png").is_file())

            # Case 2: Undersized globe (`r = 0.008` at z = 0.050) leaving a deep dark ring gap -> caught!
            eye_small = trimesh.creation.icosphere(subdivisions=3, radius=0.008)
            eye_small.apply_translation([0.0, 0.0, 0.050])
            sc_bad = trimesh.Scene()
            sc_bad.add_geometry(trimesh.Trimesh(vertices=v_sh, faces=f_sh, process=False), geom_name="Body")
            sc_bad.add_geometry(eye_small, geom_name="EyeLeft")
            p_bad = p / "gap.glb"
            sc_bad.export(p_bad)
            res_bad = audit_submesh_sockets_20x(p_bad, vdata, zoom_px=200, out_sheet_path=p / "gap_20x.png")
            self.assertGreater(res_bad["max_gap_px"], 10)
            self.assertGreater(res_bad["max_gap_mm"], 3.5)

    def test_self_contacts_16x_and_overview_normals_sheet(self) -> None:
        """audit_self_contacts_16x catches thin-shell opposing crushes and run_sculpt_audit emits overview normals."""
        from thrum_pipeline.verify.sculpt_fidelity.audit_cli import audit_self_contacts_16x

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            clean_glb, cams, views_dir, maps_dir = _make_sphere_fixture(p, subdivisions=4, ridge_amp_m=0.0)
            rep = run_sculpt_audit(
                clean_glb,
                cams,
                views_dir,
                maps_dir,
                views=["front"],
                out_dir=p / "out_clean",
                scope="generic",
                gate_profile="grind",
                work_res=240,
                check_contacts=True,
                thresholds={"max_generic_edge_mm": 20.0},
            )
            self.assertTrue(Path(rep["artifacts"]["overview_normals_sheet"]).is_file())
            self.assertTrue(Path(rep["artifacts"]["bisector_raking_sheet"]).is_file())
            self.assertEqual(rep["failed_count"], 0)
            self.assertEqual(len(rep["self_contacts_16x"]["clusters"]), 0)

            # Create two opposing flat plates 0.5mm apart -> must produce a self-contact crush cluster & 16x sheet
            grid_x, grid_y = np.meshgrid(np.linspace(-0.02, 0.02, 12), np.linspace(-0.02, 0.02, 12))
            pts1 = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, 0.00025)])
            pts2 = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, -0.00025)])
            f1, f2 = [], []
            for r in range(11):
                for c in range(11):
                    i0 = r * 12 + c
                    f1.extend([[i0, i0 + 1, i0 + 13], [i0, i0 + 13, i0 + 12]])
                    j0 = grid_x.size + i0
                    f2.extend([[j0, j0 + 13, j0 + 1], [j0, j0 + 12, j0 + 13]])
            v_crush = np.vstack([pts1, pts2])
            f_crush = np.asarray(f1 + f2, dtype=np.int32)
            vn_crush = compute_vertex_normals(v_crush, f_crush)
            sc_rep = audit_self_contacts_16x(v_crush, f_crush, vn_crush, zoom_px=120, out_sheet_path=p / "crush.png")
            self.assertGreater(sc_rep["total_opp_pairs"], 50)
            self.assertGreaterEqual(len(sc_rep["clusters"]), 1)
            self.assertTrue(Path(sc_rep["sheet_path"]).is_file())

    def test_completeness_3d_detects_crater_crown_plateau_foot_stretch_and_glute_slashes(self) -> None:
        """Completeness detectors catch punctured craters, flat-sliced crowns, stretched feet, and extra glute slashes."""
        from thrum_pipeline.verify.sculpt_fidelity.completeness_checks import (
            _check_3d_craters,
            _check_feet_and_crown,
            _check_glute_continuity,
            _build_edges,
        )

        # 1) Clean sphere vs sphere with a punctured 14mm pit -> _check_3d_craters flags pit!
        sph = trimesh.creation.icosphere(subdivisions=4, radius=0.14)
        v_clean = np.asarray(sph.vertices, dtype=np.float64)
        f_sph = np.asarray(sph.faces, dtype=np.int32)
        vn_clean = compute_vertex_normals(v_clean, f_sph)
        ea, eb, inv_d = _build_edges(f_sph, len(v_clean))
        c_ok = _check_3d_craters(v_clean, f_sph, vn_clean, ea, eb, inv_d)
        self.assertEqual(c_ok["crater_count"], 0)

        v_pit = v_clean.copy()
        d_pit = np.hypot(v_pit[:, 0], v_pit[:, 1])
        pit_sel = (v_pit[:, 2] > 0.05) & (d_pit < 0.025)
        v_pit[pit_sel, 2] -= 0.020 * np.exp(-0.5 * (d_pit[pit_sel] / 0.012) ** 2)
        vn_pit = compute_vertex_normals(v_pit, f_sph)
        c_bad = _check_3d_craters(v_pit, f_sph, vn_pit, ea, eb, inv_d)
        self.assertGreaterEqual(c_bad["crater_count"], 1)
        self.assertGreater(c_bad["max_crater_depth_mm"], 9.5)

        # 2) Flat-sliced crown plateau + stretched foot
        v_flat = v_clean.copy()
        v_flat[:, 2] = np.minimum(v_flat[:, 2], 0.125)
        vn_flat = compute_vertex_normals(v_flat, f_sph)
        fc_bad = _check_feet_and_crown(v_flat, vn_flat, v_clean)
        self.assertGreater(fc_bad["crown_flat_width_mm"], 38.0)

        # 3) Gluteal slice: 1 central cleft passes (0 extra), 3 slashes fails (>=1 extra)!
        n_x, n_z = 60, 20
        xs = np.linspace(-0.20, 0.20, n_x)
        zs = np.linspace(0.75, 0.98, n_z)
        xx, zz = np.meshgrid(xs, zs)
        # Double-dome glutes with 1 smooth central cleft at x=0
        y_one = 0.06 + 0.03 * np.exp(-((np.abs(xx) - 0.075) / 0.055) ** 2) - 0.012 * np.exp(-(xx / 0.015) ** 2)
        # Anchor min/max body height so zf in [0.465, 0.530] lands inside [0.75, 0.98]
        anchors = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.72]], dtype=np.float64)
        v_g1 = np.vstack([np.column_stack([xx.ravel(), y_one.ravel(), zz.ravel()]), anchors])
        r_g1 = _check_glute_continuity(v_g1)
        self.assertEqual(r_g1["glute_extra_slashes"], 0)

        # Add two extra diagonal slashes flanking the center
        y_three = (
            y_one
            - 0.014 * np.exp(-((xx - 0.07) / 0.010) ** 2)
            - 0.014 * np.exp(-((xx + 0.07) / 0.010) ** 2)
        )
        v_g3 = np.vstack([np.column_stack([xx.ravel(), y_three.ravel(), zz.ravel()]), anchors])
        r_g3 = _check_glute_continuity(v_g3)
        self.assertGreaterEqual(r_g3["glute_extra_slashes"], 1)

        # 4) Pelvis shifted +20mm in X with clean 12mm central cleft stays symmetric & passes cleft depth!
        v_shift = v_g1.copy()
        v_shift[:, 0] += 0.020
        r_sh = _check_glute_continuity(v_shift)
        self.assertEqual(r_sh["glute_extra_slashes"], 0)
        self.assertLess(r_sh["glute_asym_mm"], 2.0)
        self.assertIsNotNone(r_sh["glute_cleft_depth_mm"])
        self.assertGreater(r_sh["glute_cleft_depth_mm"], 10.0)

        # 5) Flattened missing central cleft (< 3mm) is caught by glute_cleft_depth_mm!
        y_flat = np.full_like(xx, 0.085) - 0.0015 * np.exp(-(xx / 0.020) ** 2)
        v_g0 = np.vstack([np.column_stack([xx.ravel(), y_flat.ravel(), zz.ravel()]), anchors])
        r_g0 = _check_glute_continuity(v_g0)
        self.assertIsNotNone(r_g0["glute_cleft_depth_mm"])
        self.assertLess(r_g0["glute_cleft_depth_mm"], 6.0)

        # 6) Dorsal foot roughness: smooth flat foot passes, wavy crumpled dorsal foot fails!
        fn_x, fn_y = 41, 81
        fx = np.linspace(-0.04, 0.04, fn_x)
        fy = np.linspace(-0.18, -0.02, fn_y)
        fxx, fyy = np.meshgrid(fx, fy)
        f_verts = np.column_stack([fxx.ravel(), fyy.ravel(), np.full(fxx.size, 0.045)])
        f_faces = []
        for r in range(fn_y - 1):
            for c in range(fn_x - 1):
                i0 = r * fn_x + c
                f_faces.extend([[i0, i0 + 1, i0 + fn_x + 1], [i0, i0 + fn_x + 1, i0 + fn_x]])
        f_faces_arr = np.asarray(f_faces, dtype=np.int32)
        f_anchors = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.70]], dtype=np.float64)
        vf_smooth = np.vstack([f_verts, f_anchors])
        fc_ok = _check_feet_and_crown(vf_smooth, compute_vertex_normals(vf_smooth, f_faces_arr), None, faces=f_faces_arr)
        self.assertLess(fc_ok["dorsal_foot_roughness_deg"], 5.0)

        f_lump = f_verts.copy()
        f_lump[:, 2] += 0.006 * np.sin(f_lump[:, 0] * (2.0 * np.pi / 0.018)) * np.cos(f_lump[:, 1] * (2.0 * np.pi / 0.022))
        vf_lump = np.vstack([f_lump, f_anchors])
        fc_lump = _check_feet_and_crown(vf_lump, compute_vertex_normals(vf_lump, f_faces_arr), None, faces=f_faces_arr)
        self.assertGreater(fc_lump["dorsal_foot_roughness_deg"], 5.0)


if __name__ == "__main__":
    unittest.main()
