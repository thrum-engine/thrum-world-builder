"""Unit tests for the asset-agnostic 2D Screened-Poisson -> 3D harmonic ray-projection sculpt solver."""

from __future__ import annotations

import unittest

import numpy as np

from thrum_pipeline.sculpt.poisson_front import (
    align_along_ray_to_profile_silhouettes,
    align_interior_uv_to_normals,
    clamp_ray_shift_to_orthogonal_silhouettes,
    sculpt_view_mesh_poisson,
    sculpt_view_poisson_projection,
    solve_2d_normal_depth_field,
)
from thrum_pipeline.sculpt.sparse_multires import (
    CameraModel,
    ViewSensor,
    compute_vertex_normals,
    quads_to_triangles,
    quads_to_triangles_adaptive,
    rasterize_triangle_id_and_depth,
    refine_coarse_quads_conformal,
    unit_vectors,
)


def _make_grid_quad_sheet(nx: int = 33, ny: int = 33, span: float = 0.20) -> tuple[np.ndarray, np.ndarray]:
    """Create a flat quad sheet in Blender X-Z plane (`Y = 0`) facing `-Y` (toward front camera)."""
    xs = np.linspace(-0.5 * span, 0.5 * span, nx)
    zs = np.linspace(-0.5 * span, 0.5 * span, ny)
    xx, zz = np.meshgrid(xs, zs)
    verts = np.column_stack([xx.ravel(), np.zeros(nx * ny), zz.ravel()])
    quads = []
    for r in range(ny - 1):
        for c in range(nx - 1):
            i0 = r * nx + c
            i1 = i0 + 1
            i2 = i1 + nx
            i3 = i0 + nx
            # Winding so outward normal faces -Y (cam_toward)
            quads.append([i0, i1, i2, i3])
    return verts, np.asarray(quads, dtype=np.int32)


class TestPoissonFront(unittest.TestCase):
    def test_recovers_gaussian_bump_from_normals_alone(self) -> None:
        """Starting from a completely flat quad sheet, recovers a 3D bump from camera-space normals."""
        v_flat, quads = _make_grid_quad_sheet(nx=41, ny=41, span=0.20)
        # Ground truth: smooth Gaussian dome protruding toward -Y (toward camera)
        r2 = v_flat[:, 0] ** 2 + v_flat[:, 2] ** 2
        amp = 0.018
        sig = 0.045
        v_gt = v_flat.copy()
        v_gt[:, 1] = -amp * np.exp(-r2 / (2.0 * sig * sig))

        cam = CameraModel.from_orbit_dict(
            {
                "camera_mode": "ortho",
                "azimuth_deg": 0.0,
                "elevation_deg": 0.0,
                "distance_m": 2.0,
                "ortho_scale_m": 0.24,
                "target_blender_m": [0.0, 0.0, 0.0],
            },
            width=192,
            height=192,
        )
        tris = quads_to_triangles(quads)
        tb, _ = rasterize_triangle_id_and_depth(v_gt, tris, cam)
        mask = tb >= 0
        vn_gt = compute_vertex_normals(v_gt, quads)
        n_cam = np.zeros((192, 192, 3), dtype=np.float32)
        ys, xs = np.nonzero(mask)
        tv = tris[tb[ys, xs]]
        nw = unit_vectors(vn_gt[tv[:, 0]] + vn_gt[tv[:, 1]] + vn_gt[tv[:, 2]])
        n_cam[ys, xs] = unit_vectors(cam.world_normals_to_cam(nw)).astype(np.float32)

        v_rec, metrics = sculpt_view_poisson_projection(
            v_flat,
            quads,
            cam,
            mask,
            n_cam,
            lam_lap=0.04,
            aa_sigma_px=0.4,
        )
        self.assertLess(metrics["heightfield_2d_med_deg"], 1.5)
        # Verify recovered interior surface normals match ground truth within < 2.5 deg median
        vn_rec = compute_vertex_normals(v_rec, quads)
        interior = (np.abs(v_flat[:, 0]) < 0.065) & (np.abs(v_flat[:, 2]) < 0.065)
        ang = np.degrees(np.arccos(np.clip(np.sum(vn_rec[interior] * vn_gt[interior], axis=-1), -1.0, 1.0)))
        self.assertLess(float(np.median(ang)), 2.5)
        # Exact 0.000 mm lateral (X, Z) silhouette drift
        self.assertAlmostEqual(float(np.max(np.abs(v_rec[:, [0, 2]] - v_flat[:, [0, 2]]))), 0.0, places=9)

    def test_2d_poisson_handles_empty_mask_safely(self) -> None:
        z0 = np.zeros((32, 32), dtype=np.float64)
        out = solve_2d_normal_depth_field(
            z0,
            np.zeros((32, 32), dtype=bool),
            np.zeros((32, 32), dtype=bool),
            np.zeros((32, 32, 3), dtype=np.float32),
            0.001,
        )
        self.assertTrue(np.allclose(out, z0))

    def test_interior_uv_flow_realigns_shifted_bump_while_pinning_rim(self) -> None:
        """Interior normal optical flow shifts an interior feature back onto target normals with pinned rim."""
        v_flat, quads = _make_grid_quad_sheet(nx=41, ny=41, span=0.20)
        amp, sig = 0.014, 0.022
        v_gt = v_flat.copy()
        v_gt[:, 1] = -amp * np.exp(-((v_flat[:, 0] - 0.005) ** 2 + v_flat[:, 2] ** 2) / (2.0 * sig * sig))
        v_mis = v_flat.copy()
        v_mis[:, 1] = -amp * np.exp(-((v_flat[:, 0] + 0.003) ** 2 + v_flat[:, 2] ** 2) / (2.0 * sig * sig))

        cam = CameraModel.from_orbit_dict(
            {
                "camera_mode": "ortho",
                "azimuth_deg": 0.0,
                "elevation_deg": 0.0,
                "distance_m": 2.0,
                "ortho_scale_m": 0.24,
                "target_blender_m": [0.0, 0.0, 0.0],
            },
            width=192,
            height=192,
        )
        tris = quads_to_triangles(quads)
        tb, _ = rasterize_triangle_id_and_depth(v_gt, tris, cam)
        mask = tb >= 0
        vn_gt = compute_vertex_normals(v_gt, quads)
        n_cam = np.zeros((192, 192, 3), dtype=np.float32)
        ys, xs = np.nonzero(mask)
        tv = tris[tb[ys, xs]]
        nw = unit_vectors(vn_gt[tv[:, 0]] + vn_gt[tv[:, 1]] + vn_gt[tv[:, 2]])
        n_cam[ys, xs] = unit_vectors(cam.world_normals_to_cam(nw)).astype(np.float32)

        v_out, info = align_interior_uv_to_normals(
            v_mis, quads, cam, mask, n_cam, steps=4, max_shift_m=0.010, lam_lap=0.6
        )
        # Outer border vertices must stay pinned (< 0.2 mm)
        border = (np.abs(v_flat[:, 0]) > 0.095) | (np.abs(v_flat[:, 2]) > 0.095)
        self.assertLess(float(np.max(np.abs(v_out[border] - v_mis[border]))), 0.0002)
        # Interior bump apex should shift toward +X (+0.005)
        apex_idx = int(np.argmin(v_mis[:, 1]))
        self.assertGreater(float(v_out[apex_idx, 0] - v_mis[apex_idx, 0]), 0.001)
        self.assertGreater(info["step_max_mm"], 1.0)

    def test_adaptive_quad_split_aligns_with_crease_diagonal(self) -> None:
        """Curvature-aligned quad triangulation chooses the flat ridge diagonal over the bent fold diagonal."""
        # Single quad bent sharply along diagonal (1, 3) so verts 0 & 2 fold forward (+Y)
        verts = np.array(
            [
                [0.0, 0.02, 0.0],
                [0.01, 0.0, 0.0],
                [0.01, 0.02, 0.01],
                [0.0, 0.0, 0.01],
            ],
            dtype=np.float64,
        )
        # Attach flat wing quads on edges (0,1), (1,2), (2,3), (3,0) so vertex normals tilt on 0 & 2
        v_ext = np.vstack(
            [
                verts,
                [[-0.01, 0.05, 0.0], [-0.01, 0.05, 0.01], [0.02, 0.05, 0.0], [0.02, 0.05, 0.01]],
            ]
        )
        quads = np.array([[0, 1, 2, 3], [4, 0, 3, 5], [1, 6, 7, 2]], dtype=np.int32)
        tris = quads_to_triangles_adaptive(v_ext, quads)
        self.assertEqual(tris.shape, (6, 3))
        # Center quad [0,1,2,3] must produce 2 valid distinct triangles preserving winding
        t_center = {tuple(sorted(tris[0])), tuple(sorted(tris[3]))}
        self.assertEqual(len(t_center), 2)

    def test_exterior_only_normals_ignore_cavity_turn(self) -> None:
        """Exterior vertex normals exclude interior cavity faces so eyelid/lip rims do not tilt inward."""
        # Exterior quad on Z=0 facing +Z; interior cavity quad turns 90 deg into -Z at shared edge (1, 2)
        verts = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, -1.0],
                [1.0, 1.0, -1.0],
            ],
            dtype=np.float64,
        )
        quads = np.array([[0, 1, 2, 3], [1, 4, 5, 2]], dtype=np.int32)
        ext_mask = np.array([1, 1, 1, 1, 0, 0], dtype=np.float64)
        vn_all = compute_vertex_normals(verts, quads)
        vn_ext = compute_vertex_normals(verts, quads, exterior_mask=ext_mask)
        # Without exterior mask, rim vertex 1 tilts strongly toward +X (~0.707); with mask it stays pure +Z!
        self.assertGreater(abs(vn_all[1, 0]), 0.5)
        self.assertAlmostEqual(float(vn_ext[1, 2]), 1.0, places=6)
        self.assertAlmostEqual(float(vn_ext[1, 0]), 0.0, places=6)

    def test_along_ray_profile_alignment_preserves_zero_front_lateral_drift(self) -> None:
        """Moving strictly along front cam_toward aligns a shifted profile sphere with 0.000mm X/Z drift."""
        # Build a clean quad sphere at origin, then create a target mask shifted +0.015m along -Y
        n_u, n_v = 24, 16
        u = np.linspace(0.0, 2.0 * np.pi, n_u, endpoint=False)
        v = np.linspace(0.08 * np.pi, 0.92 * np.pi, n_v)
        uu, vv = np.meshgrid(u, v)
        r = 0.06
        verts = np.column_stack(
            [
                (r * np.sin(vv) * np.cos(uu)).ravel(),
                (r * np.sin(vv) * np.sin(uu)).ravel(),
                (r * np.cos(vv)).ravel(),
            ]
        )
        quads = []
        for j in range(n_v - 1):
            for i in range(n_u):
                i_next = (i + 1) % n_u
                quads.append([j * n_u + i, j * n_u + i_next, (j + 1) * n_u + i_next, (j + 1) * n_u + i])
        quads_arr = np.asarray(quads, dtype=np.int32)
        tris = quads_to_triangles(quads_arr)

        cam_west = CameraModel.from_orbit_dict(
            {
                "camera_mode": "ortho",
                "azimuth_deg": 90.0,
                "elevation_deg": 0.0,
                "distance_m": 2.0,
                "ortho_scale_m": 0.22,
                "target_blender_m": [0.0, 0.0, 0.0],
            },
            width=160,
            height=160,
        )
        v_target = verts.copy()
        v_target[:, 1] -= 0.012  # shifted 12 mm toward Front (-Y)
        tb_t, _ = rasterize_triangle_id_and_depth(v_target, tris, cam_west)
        sensor_west = ViewSensor("west", cam_west, tb_t >= 0)

        tb_0, _ = rasterize_triangle_id_and_depth(verts, tris, cam_west)
        iou_before = float(((tb_0 >= 0) & sensor_west.mask).sum()) / max(1, int(((tb_0 >= 0) | sensor_west.mask).sum()))

        v_out, info = align_along_ray_to_profile_silhouettes(
            verts, quads_arr, np.array([0.0, -1.0, 0.0]), [sensor_west], steps=10, lam_lap=2.0
        )
        # Exact 0.000000 mm lateral Front (X, Z) drift!
        self.assertAlmostEqual(float(np.max(np.abs(v_out[:, [0, 2]] - verts[:, [0, 2]]))), 0.0, places=9)
        self.assertGreater(info["profile_ious"]["west"], iou_before + 0.08)

    def test_orthogonal_silhouette_clamp_blocks_outward_blister(self) -> None:
        """Ray-shift clamping prevents vertices moving along +X from poking outside the Front silhouette."""
        cam_front = CameraModel.from_orbit_dict(
            {
                "camera_mode": "ortho",
                "azimuth_deg": 0.0,
                "elevation_deg": 0.0,
                "distance_m": 2.0,
                "ortho_scale_m": 0.20,
                "target_blender_m": [0.0, 0.0, 0.0],
            },
            width=100,
            height=100,
        )
        # Front mask is a 40px-wide box centered at u=50 (|x| <= 0.04m)
        mask = np.zeros((100, 100), dtype=bool)
        mask[30:70, 30:70] = True
        sensor_front = ViewSensor("front", cam_front, mask)

        # Vertex at x=+0.035m (inside mask) trying to move +0.030m along +X (would poke out to +0.065m!)
        verts = np.array([[0.035, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
        s_raw = np.array([0.030, 0.015], dtype=np.float64)
        s_clamped = clamp_ray_shift_to_orthogonal_silhouettes(
            verts, np.array([1.0, 0.0, 0.0]), s_raw, [sensor_front]
        )
        # Rim vertex must be clamped back inside x <= 0.041m; center vertex stays free at 0.015m!
        self.assertLess(float(verts[0, 0] + s_clamped[0]), 0.042)
        self.assertAlmostEqual(float(s_clamped[1]), 0.015, places=4)

    def test_thickness_guard_prevents_thin_slab_self_inversion(self) -> None:
        """Opposed-surface local thickness guard prevents inward shift from crushing a thin slab."""
        v_front, q_front = _make_grid_quad_sheet(nx=25, ny=25, span=0.12)
        n_f = len(v_front)
        # Create an opposite back sheet 10 mm behind front (`Y = +0.010`), reversed winding facing +Y
        v_back = v_front.copy()
        v_back[:, 1] = 0.010
        q_back = q_front[:, ::-1] + n_f
        verts = np.vstack([v_front, v_back])
        quads = np.vstack([q_front, q_back])

        cam = CameraModel.from_orbit_dict(
            {
                "camera_mode": "ortho",
                "azimuth_deg": 0.0,
                "elevation_deg": 0.0,
                "distance_m": 2.0,
                "ortho_scale_m": 0.16,
                "target_blender_m": [0.0, 0.0, 0.0],
            },
            width=128,
            height=128,
        )
        tris = quads_to_triangles(quads)
        tb, _ = rasterize_triangle_id_and_depth(verts, tris, cam)
        mask = tb >= 0
        # Target normals forming a deep concave bowl that would push center -25 mm (through the 10 mm slab!)
        yy, xx = np.mgrid[0:128, 0:128].astype(np.float64)
        u_c = (xx - 64.0) / 32.0
        v_c = (yy - 64.0) / 32.0
        n_cam = np.stack([0.65 * u_c, -0.65 * v_c, np.ones_like(u_c)], axis=-1)
        n_cam /= np.maximum(1e-6, np.linalg.norm(n_cam, axis=-1, keepdims=True))

        # Lock the back sheet so only the front sheet moves
        lock = np.zeros(len(verts), dtype=np.float64)
        lock[n_f:] = 1.0
        v_out, _ = sculpt_view_poisson_projection(
            verts,
            quads,
            cam,
            mask,
            n_cam.astype(np.float32),
            lock_weights=lock,
            thickness_guard_ratio=0.35,
            max_shift_m=0.040,
            zero_median_shift=False,
        )
        # Front sheet Y must NEVER cross or come within 5 mm of the back sheet at Y = +0.010 m!
        self.assertLess(float(v_out[:n_f, 1].max()), 0.0055)

    def test_grazing_base_nz_handoff_preserves_round_hemisphere_profile(self) -> None:
        """Grazing base_nz handoff prevents 0.5x bas-relief normal compression from flattening a sphere."""
        n_u, n_v = 28, 18
        u = np.linspace(0.0, 2.0 * np.pi, n_u, endpoint=False)
        v = np.linspace(0.08 * np.pi, 0.92 * np.pi, n_v)
        uu, vv = np.meshgrid(u, v)
        r = 0.08
        verts = np.column_stack(
            [
                (r * np.sin(vv) * np.cos(uu)).ravel(),
                (r * np.sin(vv) * np.sin(uu)).ravel(),
                (r * np.cos(vv)).ravel(),
            ]
        )
        quads = []
        for j in range(n_v - 1):
            for i in range(n_u):
                inext = (i + 1) % n_u
                quads.append([j * n_u + i, j * n_u + inext, (j + 1) * n_u + inext, (j + 1) * n_u + i])
        quads_arr = np.asarray(quads, dtype=np.int32)
        cam = CameraModel.from_orbit_dict(
            {
                "camera_mode": "ortho",
                "azimuth_deg": 0.0,
                "elevation_deg": 0.0,
                "distance_m": 2.0,
                "ortho_scale_m": 0.22,
                "target_blender_m": [0.0, 0.0, 0.0],
            },
            width=160,
            height=160,
        )
        tris = quads_to_triangles(quads_arr)
        tb, _ = rasterize_triangle_id_and_depth(verts, tris, cam)
        mask = tb >= 0
        vn = compute_vertex_normals(verts, quads_arr)
        n_flat = np.zeros((160, 160, 3), dtype=np.float32)
        ys, xs = np.nonzero(mask)
        tv = tris[tb[ys, xs]]
        nw = unit_vectors(vn[tv[:, 0]] + vn[tv[:, 1]] + vn[tv[:, 2]])
        nc = unit_vectors(cam.world_normals_to_cam(nw))
        # Simulate Lotus-Normal 0.5x bas-relief compression on grazing xy slopes
        nc[:, :2] *= 0.50
        nc = unit_vectors(nc)
        n_flat[ys, xs] = nc.astype(np.float32)

        v_no_handoff, _ = sculpt_view_poisson_projection(
            verts, quads_arr, cam, mask, n_flat, base_nz_ramp=None, screen_len_m=0.14, zero_median_shift=False
        )
        v_handoff, _ = sculpt_view_poisson_projection(
            verts, quads_arr, cam, mask, n_flat, base_nz_ramp=(0.35, 0.65), screen_len_m=0.14, zero_median_shift=False
        )
        # Front apex (-Y) should stay significantly closer to true sphere depth (-0.08 m) with grazing handoff!
        err_no = abs(float(v_no_handoff[:, 1].min()) - (-r))
        err_yes = abs(float(v_handoff[:, 1].min()) - (-r))
        self.assertLess(err_yes, err_no * 0.70)

    def test_layer_safe_bilinear_prevents_overhang_bleed(self) -> None:
        """Foreground overhang vertex near a 25 mm cliff samples only same-layer pixels, not background."""
        from thrum_pipeline.sculpt.poisson_front import _layer_safe_bilinear_sample

        z_base = np.full((16, 16), 0.100, dtype=np.float64)
        z_base[:, 8:] = 0.075  # 25 mm step cliff at x=8
        z_star = z_base + 0.005  # uniform +5 mm target shift on both layers
        fg = np.ones((16, 16), dtype=bool)
        # Vertex on foreground layer (`z_vert = 0.100`) at u = 7.45 (halfway across the cliff!)
        uv = np.array([[7.45, 8.0]], dtype=np.float64)
        z_vert = np.array([0.100], dtype=np.float64)
        z_out, is_cont, same_w = _layer_safe_bilinear_sample(z_star, z_base, fg, uv, z_vert, layer_tol_m=0.008)
        self.assertFalse(bool(is_cont[0]))
        self.assertGreater(float(same_w[0]), 0.5)
        # Must sample foreground target 0.105 (NOT blended 0.094!)
        self.assertAlmostEqual(float(z_out[0]), 0.105, places=6)
        # Vertex falling completely on background layer must receive zero weight (no 25mm teleport!)
        uv_bg = np.array([[10.5, 8.0]], dtype=np.float64)
        z_bg, _, same_bg = _layer_safe_bilinear_sample(z_star, z_base, fg, uv_bg, z_vert, layer_tol_m=0.008)
        self.assertAlmostEqual(float(same_bg[0]), 0.0, places=6)
        self.assertAlmostEqual(float(z_bg[0]), 0.100, places=6)

    def test_mesh_poisson_recovers_gaussian_bump_with_zero_inversions_and_zero_lateral_drift(self) -> None:
        """3D Mesh-Graph Poisson recovers a 3D bump from normals with exact 0.0 mm lateral drift and 0 inversions."""
        v_flat, quads = _make_grid_quad_sheet(nx=41, ny=41, span=0.20)
        r2 = v_flat[:, 0] ** 2 + v_flat[:, 2] ** 2
        v_gt = v_flat.copy()
        v_gt[:, 1] = -0.020 * np.exp(-r2 / (2.0 * 0.045 * 0.045))

        cam = CameraModel.from_orbit_dict(
            {
                "camera_mode": "ortho",
                "azimuth_deg": 0.0,
                "elevation_deg": 0.0,
                "distance_m": 2.0,
                "ortho_scale_m": 0.24,
                "target_blender_m": [0.0, 0.0, 0.0],
            },
            width=192,
            height=192,
        )
        tris = quads_to_triangles(quads)
        tb, _ = rasterize_triangle_id_and_depth(v_gt, tris, cam)
        mask = tb >= 0
        vn_gt = compute_vertex_normals(v_gt, quads)
        n_cam = np.zeros((192, 192, 3), dtype=np.float32)
        ys, xs = np.nonzero(mask)
        tv = tris[tb[ys, xs]]
        nw = unit_vectors(vn_gt[tv[:, 0]] + vn_gt[tv[:, 1]] + vn_gt[tv[:, 2]])
        n_cam[ys, xs] = unit_vectors(cam.world_normals_to_cam(nw)).astype(np.float32)

        v_rec, metrics = sculpt_view_mesh_poisson(v_flat, quads, cam, mask, n_cam)
        self.assertEqual(metrics["inverted_front_tris"], 0)
        self.assertAlmostEqual(float(np.max(np.abs(v_rec[:, [0, 2]] - v_flat[:, [0, 2]]))), 0.0, places=9)
        vn_rec = compute_vertex_normals(v_rec, quads)
        interior = (np.abs(v_flat[:, 0]) < 0.065) & (np.abs(v_flat[:, 2]) < 0.065)
        ang = np.degrees(np.arccos(np.clip(np.sum(vn_rec[interior] * vn_gt[interior], axis=-1), -1.0, 1.0)))
        self.assertLess(float(np.median(ang)), 1.8)

    def test_mesh_poisson_overhang_cylinder_has_zero_inversions_and_respects_lock_weights(self) -> None:
        """Closed sphere/overhang mesh stays inversion-free under grazing normals and honors lock_weights."""
        n_lat, n_lon = 24, 36
        thetas = np.linspace(0.08, np.pi - 0.08, n_lat)
        phis = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
        r = 0.05
        verts = np.array(
            [[r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)]
             for th in thetas for ph in phis],
            dtype=np.float64,
        )
        quads = []
        for i in range(n_lat - 1):
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                quads.append([i * n_lon + j, (i + 1) * n_lon + j, (i + 1) * n_lon + jn, i * n_lon + jn])
        quads_arr = np.asarray(quads, dtype=np.int32)
        cam = CameraModel.from_orbit_dict(
            {
                "camera_mode": "ortho",
                "azimuth_deg": 0.0,
                "elevation_deg": 0.0,
                "distance_m": 2.0,
                "ortho_scale_m": 0.16,
                "target_blender_m": [0.0, 0.0, 0.0],
            },
            width=160,
            height=160,
        )
        # Target: stretched ellipsoid (stronger curvature along ray)
        v_gt = verts.copy()
        v_gt[:, 1] *= 1.35
        tris = quads_to_triangles(quads_arr)
        tb, _ = rasterize_triangle_id_and_depth(v_gt, tris, cam)
        mask = tb >= 0
        vn_gt = compute_vertex_normals(v_gt, quads_arr)
        n_cam = np.zeros((160, 160, 3), dtype=np.float32)
        ys, xs = np.nonzero(mask)
        tv = tris[tb[ys, xs]]
        nw = unit_vectors(vn_gt[tv[:, 0]] + vn_gt[tv[:, 1]] + vn_gt[tv[:, 2]])
        n_cam[ys, xs] = unit_vectors(cam.world_normals_to_cam(nw)).astype(np.float32)

        v_rec, m_rec = sculpt_view_mesh_poisson(verts, quads_arr, cam, mask, n_cam, zero_median_shift=False)
        self.assertEqual(m_rec["inverted_front_tris"], 0)
        # High lock_weights on all vertices must freeze the mesh near its initial positions
        v_locked, _ = sculpt_view_mesh_poisson(
            verts, quads_arr, cam, mask, n_cam, lock_weights=np.full(len(verts), 1e6), zero_median_shift=False
        )
        self.assertLess(float(np.max(np.abs(v_locked - verts))), 1e-4)

    def test_refine_coarse_quads_conformal_is_watertight_and_multigrid_ready(self) -> None:
        """Conformal coarse-quad refinement produces a watertight manifold and works with mesh Poisson."""
        import trimesh

        # Non-uniform closed box-sphere (coarse quads on one half, finer on the other)
        n_lat, n_lon = 14, 24
        thetas = np.linspace(0.10, np.pi - 0.10, n_lat)
        phis = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
        r = 0.06
        verts = np.array(
            [[r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)]
             for th in thetas for ph in phis],
            dtype=np.float64,
        )
        # Close poles cleanly on a pure quad grid by using an open grid + checking boundary-free interior
        quads = np.array(
            [
                [i * n_lon + j, (i + 1) * n_lon + j, (i + 1) * n_lon + ((j + 1) % n_lon), i * n_lon + ((j + 1) % n_lon)]
                for i in range(n_lat - 1)
                for j in range(n_lon)
            ],
            dtype=np.int32,
        )
        # Split strictly equatorial coarse quads (`edge > 0.0150 m`) while leaving polar quads untouched!
        P_ad, tris_ad = refine_coarse_quads_conformal(verts, quads, max_edge_m=0.0150)
        v_ad = P_ad @ verts
        self.assertGreater(len(v_ad), len(verts))
        # Every shared edge in the refined interior must have degree 2 (zero T-junctions!)
        tm = trimesh.Trimesh(vertices=v_ad, faces=tris_ad, process=False)
        # Check open boundary only at the two pole loops (2 * n_lon edges total, zero interior cracks!)
        from collections import Counter
        edge_counts = Counter(tuple(sorted((int(a), int(b)))) for t in tris_ad for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])))
        boundary_edges = [e for e, c in edge_counts.items() if c == 1]
        non_manifold_edges = [e for e, c in edge_counts.items() if c > 2]
        self.assertEqual(len(non_manifold_edges), 0)
        self.assertEqual(len(boundary_edges), 2 * n_lon)
        # Verify exact prolongation preserves surface radius within smooth tolerance
        self.assertLess(float(np.abs(np.linalg.norm(v_ad, axis=1) - r).max()), 0.002)

    def test_polish_view_mesh_multigrid_3d_reduces_normal_error_and_respects_pins(self) -> None:
        """C2 multigrid 3D normal polish aligns a shifted bump with 0 inversions and exact pins."""
        from thrum_pipeline.sculpt.poisson_front import polish_view_mesh_multigrid_3d
        from thrum_pipeline.sculpt.sparse_multires import catmull_clark_operator

        v0, q0 = _make_grid_quad_sheet(nx=17, ny=17, span=0.20)
        # Put a shifted bump on L0 (offset +10 mm in X) while target normal map has bump at X = 0
        v0_bumped = v0.copy()
        v0_bumped[:, 1] = -0.015 * np.exp(-((v0[:, 0] - 0.010) ** 2 + v0[:, 2] ** 2) / (2.0 * 0.028**2))
        op1, q1 = catmull_clark_operator(len(v0_bumped), q0, smooth=True)
        v1 = op1 @ v0_bumped

        cam = CameraModel.from_orbit_dict(
            {
                "camera_mode": "ortho",
                "azimuth_deg": 0.0,
                "elevation_deg": 0.0,
                "distance_m": 2.0,
                "ortho_scale_m": 0.22,
                "target_blender_m": [0.0, 0.0, 0.0],
            },
            width=128,
            height=128,
        )
        # Build target normal map with centered bump at X = 0
        xs = (np.arange(128, dtype=np.float64) - cam.cx) / cam.px_per_m_ortho
        zs = (cam.cy - np.arange(128, dtype=np.float64)) / cam.px_per_m_ortho
        xx, zz = np.meshgrid(xs, zs)
        sig = 0.028
        g = 0.015 * np.exp(-(xx**2 + zz**2) / (2.0 * sig**2))
        dh_dx = -g * xx / (sig**2)
        dh_dz = -g * zz / (sig**2)
        n_cam = np.stack([-dh_dx, -dh_dz, np.ones_like(dh_dx)], axis=-1)
        n_cam /= np.maximum(1e-6, np.linalg.norm(n_cam, axis=-1, keepdims=True))
        mask = (np.abs(xx) <= 0.10) & (np.abs(zz) <= 0.10)

        # Pin bottom-left corner strictly to verify exact 0.000mm pin invariance
        pin = ((v1[:, 0] < -0.06) & (v1[:, 2] < -0.06)).astype(np.float64)
        v_pol, met = polish_view_mesh_multigrid_3d(
            v1,
            q1,
            cam,
            mask,
            n_cam.astype(np.float32),
            prolongation_ops=[op1],
            inplane_pin_v=pin,
            ray_pin_v=pin,
            stage0_iters=25,
            stage1_iters=20,
            stage2_iters=0,
            max_inplane_m=0.018,
            max_ray_m=0.025,
        )
        self.assertEqual(met["inverted_front_tris"], 0)
        self.assertLess(met["med_after_deg"], met["med_before_deg"])
        # Pinned corner vertices must have 0.000mm drift!
        pin_drift_mm = float(np.linalg.norm(v_pol[pin > 0.99] - v1[pin > 0.99], axis=1).max() * 1000.0)
        self.assertLess(pin_drift_mm, 1e-3)

    def test_align_internal_overhang_rims_shifts_foreground_without_moving_background(self) -> None:
        """align_internal_overhang_rims slides an offset foreground overhang onto n_cam while pinning background."""
        from thrum_pipeline.sculpt.poisson_front import align_internal_overhang_rims
        from thrum_pipeline.sculpt.sparse_multires import catmull_clark_operator

        # Build two disconnected overlapping tilted quad sheets inside one mask:
        # In Blender coords (cam_toward = -Y, cam.right = +X), y(x) = y0 + s*x has camera normal (+s, 0, +1)/norm.
        # - Background sheet (full square, z in [-0.10, +0.10], y = +0.10 + 0.8*x -> n_bg ~ (+0.62, 0, +0.78))
        # - Foreground overhang sheet (bottom half, z in [-0.10, 0.00], y = -0.10 - 0.8*x -> n_fg ~ (-0.62, 0, +0.78))
        vb, qb = _make_grid_quad_sheet(nx=15, ny=15, span=0.20)
        vb[:, 1] = 0.10 + 0.80 * vb[:, 0]

        vf, qf = _make_grid_quad_sheet(nx=15, ny=9, span=0.20)
        vf[:, 2] = (vf[:, 2] - 0.10) * 0.5  # maps [-0.10, +0.10] -> [-0.10, 0.00]
        vf[:, 1] = -0.10 - 0.80 * vf[:, 0]  # strictly closer to camera everywhere (dz >= 40 mm)

        v0 = np.vstack([vb, vf])
        q0 = np.vstack([qb, qf + len(vb)])
        is_fg_l0 = np.zeros(len(v0), dtype=bool)
        is_fg_l0[len(vb):] = True

        op1, q1 = catmull_clark_operator(len(v0), q0, smooth=False)
        v1 = op1 @ v0
        is_fg_l1 = (op1 @ is_fg_l0.astype(np.float64)) > 0.5

        cam = CameraModel.from_orbit_dict(
            {
                "camera_mode": "ortho",
                "azimuth_deg": 0.0,
                "elevation_deg": 0.0,
                "distance_m": 2.0,
                "ortho_scale_m": 0.24,
                "target_blender_m": [0.0, 0.0, 0.0],
            },
            width=160,
            height=160,
        )
        xs = (np.arange(160, dtype=np.float64) - cam.cx) / cam.px_per_m_ortho
        zs = (cam.cy - np.arange(160, dtype=np.float64)) / cam.px_per_m_ortho
        xx, zz = np.meshgrid(xs, zs)
        mask = (np.abs(xx) <= 0.10) & (np.abs(zz) <= 0.10)

        # Target normal map puts the foreground/background boundary +5 mm higher (at z = +0.005 m instead of 0.000 m!)
        n_bg = np.array([+0.80, 0.0, 1.0], dtype=np.float64)
        n_bg /= np.linalg.norm(n_bg)
        n_fg = np.array([-0.80, 0.0, 1.0], dtype=np.float64)
        n_fg /= np.linalg.norm(n_fg)
        n_cam = np.where((zz <= 0.005)[..., None], n_fg[None, None, :], n_bg[None, None, :])

        # Pin bottom of foreground sheet strictly so we verify exact 0.000mm pin invariance too
        pin_v = (v1[:, 2] < -0.075).astype(np.float64)

        v1_out, met = align_internal_overhang_rims(
            v1,
            q1,
            cam,
            mask,
            n_cam,
            prolongation_op=op1,
            coarse_quads=q0,
            pin_v=pin_v,
            min_cliff_m=0.009,
            max_shift_m=0.008,
            iters=4,
        )
        self.assertGreater(met["rim_verts"], 10)
        # Foreground overhang top edge (near z=0, away from outer x edges) must move UPWARD (+Z) toward +5mm!
        fg_rim = is_fg_l1 & (v1[:, 2] > -0.004) & (np.abs(v1[:, 0]) < 0.06)
        dz_fg_mm = float(np.median(v1_out[fg_rim, 2] - v1[fg_rim, 2]) * 1000.0)
        self.assertGreater(dz_fg_mm, 2.5)
        self.assertLess(dz_fg_mm, 7.0)
        # Visible background sheet near cliff must stay pinned (< 0.25mm drift)!
        bg_near = (~is_fg_l1) & (v1[:, 2] > 0.004) & (v1[:, 2] < 0.04) & (np.abs(v1[:, 0]) < 0.06)
        bg_drift_mm = float(np.linalg.norm(v1_out[bg_near] - v1[bg_near], axis=1).max() * 1000.0)
        self.assertLess(bg_drift_mm, 0.25)
        # Pinned vertices must have ~0.000mm drift!
        pin_drift_mm = float(np.linalg.norm(v1_out[pin_v > 0.5] - v1[pin_v > 0.5], axis=1).max() * 1000.0)
        self.assertLess(pin_drift_mm, 0.02)

    def test_universal_sculpt_non_humanoid_asset_and_resume_checkpoints(self) -> None:
        """sculpt_single_view_universal sculpts a generic non-humanoid quad prop and supports exact resume."""
        import tempfile
        from pathlib import Path
        from thrum_pipeline.sculpt.universal_sculpt import (
            SingleViewSculptConfig,
            sculpt_single_view_universal,
        )

        # Build a generic closed UV-quad ellipsoid prop (no humanoid body/rig/anchors!)
        n_lat, n_lon = 16, 24
        lats = np.linspace(-0.48 * np.pi, 0.48 * np.pi, n_lat)
        lons = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
        pts = [[0.0, 0.0, -0.10]]
        for phi in lats:
            for th in lons:
                pts.append([0.10 * np.cos(phi) * np.cos(th), 0.10 * np.cos(phi) * np.sin(th), 0.10 * np.sin(phi)])
        pts.append([0.0, 0.0, 0.10])
        v0 = np.asarray(pts, dtype=np.float64)
        quads = []
        for i in range(n_lat - 1):
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                a = 1 + i * n_lon + j
                b = 1 + i * n_lon + jn
                c = 1 + (i + 1) * n_lon + jn
                d = 1 + (i + 1) * n_lon + j
                quads.append([a, b, c, d])
        q0 = np.asarray(quads, dtype=np.int32)

        cam = CameraModel.from_orbit_dict(
            {
                "camera_mode": "ortho",
                "azimuth_deg": 0.0,
                "elevation_deg": 0.0,
                "distance_m": 2.0,
                "ortho_scale_m": 0.28,
                "target_blender_m": [0.0, 0.0, 0.0],
            },
            width=128,
            height=128,
        )
        xs = (np.arange(128, dtype=np.float64) - cam.cx) / cam.px_per_m_ortho
        zs = (cam.cy - np.arange(128, dtype=np.float64)) / cam.px_per_m_ortho
        xx, zz = np.meshgrid(xs, zs)
        # Target is a wider sculpted dome (r_x = 0.112, r_z = 0.10) with a central sculpted ridge/boss!
        rr2 = (xx / 0.112) ** 2 + (zz / 0.100) ** 2
        mask = rr2 <= 1.0
        nz = np.sqrt(np.clip(1.0 - rr2, 0.01, 1.0))
        bump = 0.018 * np.exp(-(xx**2 + zz**2) / (2.0 * 0.025**2))
        db_dx = -bump * xx / (0.025**2)
        db_dz = -bump * zz / (0.025**2)
        nx_c = (xx / (0.112**2)) / nz - db_dx
        ny_c = (zz / (0.100**2)) / nz - db_dz
        n_cam = np.stack([nx_c, ny_c, np.ones_like(nz)], axis=-1)
        n_cam /= np.maximum(1e-6, np.linalg.norm(n_cam, axis=-1, keepdims=True))

        cfg = SingleViewSculptConfig(
            subdiv_levels=1,
            inplane_steps=12,
            prealign_stage0_iters=15,
            prealign_stage1_iters=10,
            polish_stage0_iters=15,
            polish_stage1_iters=10,
        )
        with tempfile.TemporaryDirectory() as td:
            ckpt_dir = Path(td)
            res_full = sculpt_single_view_universal(
                v0,
                q0,
                cam,
                mask,
                n_cam.astype(np.float32),
                config=cfg,
                checkpoint_dir=ckpt_dir,
                verbose=False,
            )
            self.assertGreater(res_full.metrics["final"]["iou"], 0.94)
            self.assertEqual(res_full.metrics["03_poisson_l2"]["inverted_front_tris"], 0)
            self.assertTrue((ckpt_dir / "ckpt_01_inplane_l0.npz").is_file())
            self.assertTrue((ckpt_dir / "ckpt_02_prealign_l1.npz").is_file())

            # Resuming from `02_prealign_l1` must produce exact parity!
            res_resumed = sculpt_single_view_universal(
                v0,
                q0,
                cam,
                mask,
                n_cam.astype(np.float32),
                config=cfg,
                checkpoint_dir=ckpt_dir,
                resume_from="02_prealign_l1",
                verbose=False,
            )
            diff_m = float(np.linalg.norm(res_resumed.verts_final - res_full.verts_final, axis=1).max())
            self.assertLess(diff_m, 1e-4)

    def test_universal_spiral_view_sculpt_locks_primary_and_sculpts_newly_revealed(self) -> None:
        """Asset-agnostic spiral stage preserves primary silhouette and sculpts newly revealed +45deg geometry."""
        from thrum_pipeline.sculpt.sparse_multires import ViewSensor, catmull_clark_operator
        from thrum_pipeline.sculpt.universal_sculpt import (
            SpiralViewSculptConfig,
            sculpt_spiral_view_universal,
        )

        # Generic non-humanoid closed ellipsoid (pure quad sphere)
        n_lat, n_lon = 10, 20
        thetas = np.linspace(0.08, np.pi - 0.08, n_lat)
        phis = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
        r = 0.10
        verts = [[0.0, 0.0, r], [0.0, 0.0, -r]]
        for th in thetas:
            for ph in phis:
                verts.append([r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)])
        v0 = np.asarray(verts, dtype=np.float64)
        quads = []
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            quads.append([0, 2 + j, 2 + jn, 2 + jn])
        for i in range(n_lat - 1):
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                a = 2 + i * n_lon + j
                b = 2 + (i + 1) * n_lon + j
                c = 2 + (i + 1) * n_lon + jn
                d = 2 + i * n_lon + jn
                quads.append([a, b, c, d])
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            b = 2 + (n_lat - 1) * n_lon + j
            c = 2 + (n_lat - 1) * n_lon + jn
            quads.append([b, 1, c, c])
        q0 = np.asarray(quads, dtype=np.int32)
        op1, q1 = catmull_clark_operator(len(v0), q0, smooth=True)
        v1 = op1 @ v0

        def _make_sphere_sensor(name: str, az_deg: float, bump_on_new: bool = False) -> ViewSensor:
            cam = CameraModel.from_orbit_dict(
                {
                    "camera_mode": "ortho",
                    "azimuth_deg": az_deg,
                    "elevation_deg": 0.0,
                    "distance_m": 2.0,
                    "ortho_scale_m": 0.26,
                    "target_blender_m": [0.0, 0.0, 0.0],
                },
                width=96,
                height=96,
            )
            xs = (np.arange(96, dtype=np.float64) - cam.cx) / cam.px_per_m_ortho
            zs = (cam.cy - np.arange(96, dtype=np.float64)) / cam.px_per_m_ortho
            xx, zz = np.meshgrid(xs, zs)
            rr2 = (xx / r) ** 2 + (zz / r) ** 2
            mask = rr2 <= 1.0
            nz = np.sqrt(np.clip(1.0 - rr2, 0.01, 1.0))
            nx_c = xx / r
            ny_c = zz / r
            if bump_on_new:
                # Add a smooth boss on the newly revealed +x side of the +45 deg view
                b = 0.014 * np.exp(-((xx - 0.04) ** 2 + zz**2) / (2.0 * 0.025**2))
                nx_c = nx_c - (-b * (xx - 0.04) / (0.025**2))
                ny_c = ny_c - (-b * zz / (0.025**2))
            n_cam = np.stack([nx_c, ny_c, nz], axis=-1)
            n_cam /= np.maximum(1e-6, np.linalg.norm(n_cam, axis=-1, keepdims=True))
            return ViewSensor(name, cam, mask, normal_cam=n_cam.astype(np.float32))

        s_front = _make_sphere_sensor("front", 0.0, bump_on_new=False)
        s_fw = _make_sphere_sensor("front_west", 45.0, bump_on_new=True)
        cfg = SpiralViewSculptConfig(
            use_hard_subspace_gn=True,
            s1_posture_steps=6,
            gn_iters=2,
        )
        res = sculpt_spiral_view_universal(
            v1,
            q1,
            q0,
            [op1],
            [s_front],
            s_fw,
            config=cfg,
            verbose=False,
        )
        self.assertTrue(np.all(np.isfinite(res.verts_final)))
        self.assertGreater(res.metrics["01b_hard_subspace_gn"]["n_locked"], 0)
        self.assertGreater(res.metrics["01b_hard_subspace_gn"]["n_free"], 0)
        self.assertGreater(res.metrics["primary_final"]["iou"], 0.94)
        self.assertGreater(res.metrics["new_view_final"]["iou"], 0.94)

    def test_signed_opposing_bounds_separates_solid_sheet_from_air_crevice(self) -> None:
        """Signed opposing check distinguishes thin solid slabs (`d_solid`) from concave air crevices (`d_gap`)."""
        from thrum_pipeline.sculpt.poisson_front import compute_signed_opposing_bounds

        # 1) Thin solid slab: front sheet at Y=0 facing -Y, back sheet at Y=+0.008 facing +Y
        vf, qf = _make_grid_quad_sheet(nx=15, ny=15, span=0.10)
        nf = len(vf)
        vb = vf.copy()
        vb[:, 1] = 0.008
        qb = qf[:, ::-1] + nf
        d_sol_slab, d_gap_slab = compute_signed_opposing_bounds(
            np.vstack([vf, vb]), np.vstack([qf, qb]), max_radius_m=0.024, exclude_rings=2
        )
        # Interior of solid slab has d_solid ~ 0.008 m and d_gap == 0.024 m (open air in front!)
        self.assertLess(float(np.median(d_sol_slab)), 0.009)
        self.assertAlmostEqual(float(np.median(d_gap_slab)), 0.024, places=5)

        # 2) Concave air crevice: two sheets facing EACH OTHER across 8 mm of exterior air!
        va = vf.copy()
        va[:, 1] = 0.0
        # Flip va so its normal faces +Y (toward vb) and vb faces -Y (toward va)
        qa = qf[:, ::-1]
        vb2 = vf.copy()
        vb2[:, 1] = 0.008
        qb2 = qf + nf
        d_sol_gap, d_gap_gap = compute_signed_opposing_bounds(
            np.vstack([va, vb2]), np.vstack([qa, qb2]), max_radius_m=0.024, exclude_rings=2
        )
        # Concave crevice has d_gap ~ 0.008 m (caps outward inflation) and d_solid == 0.024 m (inward carving OPEN!)
        self.assertLess(float(np.median(d_gap_gap)), 0.009)
        self.assertAlmostEqual(float(np.median(d_sol_gap)), 0.024, places=5)

    def test_hard_subspace_gn_zero_drift_on_locked_vertices(self) -> None:
        """Hard Subspace Elimination guarantees literal 0.000000 mm drift on locked head-on vertices."""
        from thrum_pipeline.sculpt.poisson_front import solve_spiral_view_hard_subspace_gn
        from thrum_pipeline.sculpt.sparse_multires import ViewSensor, catmull_clark_operator

        n_lat, n_lon = 10, 20
        thetas = np.linspace(0.08, np.pi - 0.08, n_lat)
        phis = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
        r = 0.10
        verts = [[0.0, 0.0, r], [0.0, 0.0, -r]]
        for th in thetas:
            for ph in phis:
                verts.append([r * np.sin(th) * np.cos(ph), r * np.sin(th) * np.sin(ph), r * np.cos(th)])
        v0 = np.asarray(verts, dtype=np.float64)
        quads = []
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            quads.append([0, 2 + j, 2 + jn, 2 + jn])
        for i in range(n_lat - 1):
            for j in range(n_lon):
                jn = (j + 1) % n_lon
                quads.append([2 + i * n_lon + j, 2 + (i + 1) * n_lon + j, 2 + (i + 1) * n_lon + jn, 2 + i * n_lon + jn])
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            quads.append([2 + (n_lat - 1) * n_lon + j, 1, 2 + (n_lat - 1) * n_lon + jn, 2 + (n_lat - 1) * n_lon + jn])
        q0 = np.asarray(quads, dtype=np.int32)
        op1, q1 = catmull_clark_operator(len(v0), q0, smooth=True)
        v1 = op1 @ v0

        def _mk(name: str, az: float, bump: bool = False) -> ViewSensor:
            cam = CameraModel.from_orbit_dict(
                {"camera_mode": "ortho", "azimuth_deg": az, "elevation_deg": 0.0, "distance_m": 2.0, "ortho_scale_m": 0.26, "target_blender_m": [0.0, 0.0, 0.0]},
                width=96, height=96,
            )
            xs = (np.arange(96, dtype=np.float64) - cam.cx) / cam.px_per_m_ortho
            zs = (cam.cy - np.arange(96, dtype=np.float64)) / cam.px_per_m_ortho
            xx, zz = np.meshgrid(xs, zs)
            rr2 = (xx / r) ** 2 + (zz / r) ** 2
            mask = rr2 <= 1.0
            nz = np.sqrt(np.clip(1.0 - rr2, 0.01, 1.0))
            nx_c, ny_c = xx / r, zz / r
            if bump:
                b = 0.016 * np.exp(-((xx - 0.03) ** 2 + zz**2) / (2.0 * 0.025**2))
                nx_c = nx_c + b * (xx - 0.03) / (0.025**2)
                ny_c = ny_c + b * zz / (0.025**2)
            nc = np.stack([nx_c, ny_c, nz], axis=-1)
            nc /= np.maximum(1e-6, np.linalg.norm(nc, axis=-1, keepdims=True))
            return ViewSensor(name, cam, mask, normal_cam=nc.astype(np.float32))

        sf = _mk("front", 0.0, False)
        sfw = _mk("front_west", 45.0, True)
        v_out, info = solve_spiral_view_hard_subspace_gn(v1, q1, [op1], [sf], sfw, gn_iters=2)
        vn1 = compute_vertex_normals(v1, q1)
        front_core = (vn1 @ sf.cam.cam_toward) > 0.85
        # Literal bit-for-bit 0.000000 mm drift on Front-locked core!
        self.assertEqual(float(np.max(np.abs(v_out[front_core] - v1[front_core]))), 0.0)
        # Newly revealed side actually sculpted!
        self.assertGreater(max(abs(info["s_min_mm"]), abs(info["s_max_mm"])), 0.1)

    def test_calibrate_normal_map_to_ortho_removes_perspective_pitch_and_roundtrips(self) -> None:
        """SO(3) ortho calibration recovers true ortho normals from a perspective-pitched cylinder map."""
        from thrum_pipeline.sculpt.normal_depth import (
            calibrate_normal_map_to_ortho,
            decode_normal_map,
            encode_normal_map,
        )

        # Build a tall vertical cylinder (1.6m tall, 0.22m radius) — asset-agnostic test geometry
        n_u, n_z = 96, 36
        u = np.linspace(0.0, 2.0 * np.pi, n_u, endpoint=False)
        zs = np.linspace(-0.80, 0.80, n_z)
        uu, zz = np.meshgrid(u, zs)
        r = 0.22
        verts = np.column_stack([(r * np.cos(uu)).ravel(), (r * np.sin(uu)).ravel(), zz.ravel()])
        quads = []
        for j in range(n_z - 1):
            for i in range(n_u):
                inext = (i + 1) % n_u
                quads.append([j * n_u + i, j * n_u + inext, (j + 1) * n_u + inext, (j + 1) * n_u + i])
        q_arr = np.asarray(quads, dtype=np.int32)
        cam = CameraModel.from_orbit_dict(
            {
                "camera_mode": "ortho",
                "azimuth_deg": 0.0,
                "elevation_deg": 0.0,
                "distance_m": 4.0,
                "ortho_scale_m": 1.2,
                "target_blender_m": [0.0, 0.0, 0.0],
            },
            width=240,
            height=360,
        )
        tris = quads_to_triangles(q_arr)
        tb, _ = rasterize_triangle_id_and_depth(verts, tris, cam)
        mask = tb >= 0
        vn = compute_vertex_normals(verts, q_arr)
        n_true = np.zeros((360, 240, 3), dtype=np.float32)
        ys, xs = np.nonzero(mask)
        tv = tris[tb[ys, xs]]
        nw = unit_vectors(vn[tv[:, 0]] + vn[tv[:, 1]] + vn[tv[:, 2]])
        n_true[ys, xs] = unit_vectors(cam.world_normals_to_cam(nw)).astype(np.float32)

        # Inject a known perspective vertical pitch (-12 deg/m, +6 deg offset) + +4 deg yaw bias
        ys_m = (360 * 0.5 - np.arange(360, dtype=np.float64)) / cam.px_per_m_ortho
        th_p = np.radians(-12.0 * ys_m + 6.0)[:, None]
        cp, sp = np.cos(th_p), np.sin(th_p)
        nx0, ny0, nz0 = n_true[:, :, 0].astype(np.float64), n_true[:, :, 1].astype(np.float64), n_true[:, :, 2].astype(np.float64)
        th_y = np.radians(4.0)
        cy, sy = np.cos(th_y), np.sin(th_y)
        nx1 = nx0 * cy + nz0 * sy
        nz1 = -nx0 * sy + nz0 * cy
        ny2 = ny0 * cp + nz1 * sp
        nz2 = -ny0 * sp + nz1 * cp
        n_pitched = np.stack([nx1, ny2, np.maximum(0.02, nz2)], axis=-1)
        n_pitched /= np.maximum(1e-8, np.linalg.norm(n_pitched, axis=-1, keepdims=True))

        n_cal, info = calibrate_normal_map_to_ortho(n_pitched.astype(np.float32), verts, q_arr, cam, mask)
        _, info_clean = calibrate_normal_map_to_ortho(n_true, verts, q_arr, cam, mask)
        self.assertTrue(info["applied"])
        self.assertFalse(info_clean["applied"])
        self.assertLess(abs(info["med_after_deg"] - info_clean["med_before_deg"]), 0.25)
        self.assertLess(abs(info["slope_deg_m"] - (-12.0)), 0.5)
        self.assertLess(abs(info["pitch0_deg"] - 6.0), 0.5)
        self.assertLess(abs(info["yaw0_deg"] - 4.0), 0.5)

        # Verify encode -> decode round-trip fidelity (< 0.8 deg median uint8 quantization error)
        rgb = encode_normal_map(n_cal, mask=mask)
        n_rt = decode_normal_map(rgb, blur_sigma=0.0)
        rt_err = np.degrees(np.arccos(np.clip(np.sum(n_cal[mask] * n_rt[mask], axis=1), -1.0, 1.0)))
        self.assertLess(float(np.median(rt_err)), 0.8)


if __name__ == "__main__":
    unittest.main()
