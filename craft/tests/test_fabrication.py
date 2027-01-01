"""Small offline fixtures for static hard-surface props, terrain and kit export."""

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from thrum_pipeline.asset.fabrication import Assembly, Finish, relief, scatter
from thrum_pipeline.asset.fabrication.geology import joints
from thrum_pipeline.asset.fabrication.kit import kit_part
from thrum_pipeline.asset.fabrication.sweep import basis, ribbon
from thrum_pipeline.asset.fabrication.tangents import frames
from thrum_pipeline.asset.fabrication.turbine import Metals, manifold, nozzle

STEEL = Finish("satin", (178, 154, 158), 0.46, 0.82)


def quad():
    shape = Assembly("panel")
    shape.plate(STEEL, (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))
    return shape


class Fabrication(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_each_primitive_uses_the_smallest_safe_word_and_aligns_the_next_view(self):
        shape = Assembly("word sizes")
        for maximum in (2, 65534, 65535):
            size = maximum + 1
            points = np.zeros((size, 3))
            points[1, 2] = points[maximum, 0] = 1
            shape.mesh(
                Finish(str(maximum)),
                points,
                np.tile((0, 1, 0), (size, 1)),
                np.zeros((size, 2)),
                [[0, 1, maximum]],
            )
        path = self.root / "indices.glb"
        shape.save(path)
        data = path.read_bytes()
        length = struct.unpack_from("<I", data, 12)[0]
        doc = json.loads(data[20 : 20 + length])
        binary = data[28 + length :]
        for view in doc["bufferViews"]:
            self.assertEqual(view["byteOffset"] % 4, 0)
        for p, index in zip(
            doc["meshes"][0]["primitives"], (2, 65534, 65535), strict=True
        ):
            values = doc["accessors"][p["indices"]]
            self.assertEqual(values["componentType"], 5125 if index == 65535 else 5123)
            view = doc["bufferViews"][values["bufferView"]]
            start = view["byteOffset"]
            packed = binary[start : start + view["byteLength"]]
            self.assertEqual(
                struct.unpack("<3I" if index == 65535 else "<3H", packed), (0, 1, index)
            )

    def test_delivery_is_reproducible_and_packs_duplicated_maps_once(self):
        part = Assembly("test")
        height = scatter(32, 42, (5, 17))
        for i in range(2):
            mat = Finish(
                f"metal {i}",
                (199, 180, 185),
                normal=relief(height),
                diffuse=np.full((4, 4, 3), 200),
            )
            part.box(mat, (i * 2, 0, 0), (1, 1, 1))
        file = self.root / "pair.glb"
        receipt = part.save(file)
        self.assertEqual(receipt, part.save(file))
        data = file.read_bytes()
        self.assertEqual(receipt["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(receipt["triangles"], 24)
        tag, version, length, n, kind = struct.unpack_from("<4sIII4s", data)
        self.assertEqual((tag, version, length, kind), (b"glTF", 2, len(data), b"JSON"))
        doc = json.loads(data[20 : 20 + n])
        self.assertEqual(len(doc["textures"]), 2)
        binary_size, tag = struct.unpack_from("<I4s", data, 20 + n)
        self.assertEqual((tag, binary_size), (b"BIN\0", len(data) - 28 - n))
        for view in doc["bufferViews"]:
            self.assertEqual(view["byteOffset"] % 4, 0)
            self.assertLessEqual(view["byteOffset"] + view["byteLength"], binary_size)
        for primitive in doc["meshes"][0]["primitives"]:
            self.assertIn("TANGENT", primitive["attributes"])

    def test_mirrored_nonuniform_placement_keeps_front_faces_and_normals(self):
        placed = Assembly("L/R")
        mirror = np.diag([-2.0, 0.5, 4.0]) @ basis((0.5, 0.4, 1.0))
        placed.join(quad(), (9, 3, 7), mirror)
        _, (p, n, _, f) = next(placed.batches())
        a, b, c = p[f].transpose(1, 0, 2)
        facing = np.einsum("ij,ij->i", np.cross(b - a, c - a), n[f[:, 0]])
        np.testing.assert_allclose(facing, 1.0, atol=2e-6)
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1.0, atol=1.0e-6)

    def test_tangent_handedness_and_collapsed_uvs(self):
        _, (p, n, uv, f) = next(quad().batches())
        for sign in (-1, 1):
            t = frames(p, n, uv * [sign, 1], f)
            np.testing.assert_allclose(
                t, np.tile([sign, 0, 0, sign], (4, 1)), atol=1.0e-6
            )
        t = frames(p, n, uv * 0, f)
        np.testing.assert_allclose(np.linalg.norm(t[:, :3], axis=1), 1.0)
        np.testing.assert_allclose((n * t[:, :3]).sum(axis=1), 0.0)

    def test_keep_clear_removes_orphaned_bounds_only_for_selected_finishes(self):
        shape = quad()
        leaf = Finish("leaves", mask=0.3)
        shape.box(leaf, (0, 12, 0), (3, 3, 3))
        shape.box(leaf, (6, 0, 0), (1, 1, 1))
        clipped = shape.without(
            lambda p: p[:, 0] < 3.0, where=lambda m: m.mask is not None
        )
        batches = dict(clipped.batches())
        self.assertEqual(len(batches[STEEL][3]), 2)
        self.assertEqual(len(batches[leaf][3]), 12)
        self.assertLess(batches[leaf][0][:, 1].max(), 1.0)
        with self.assertRaises(ValueError):
            shape.without(lambda p: False)

    def test_uvs_advance_in_metres_independent_of_station_density(self):
        road = Assembly("ribbon")
        path = np.array([[0, 0, 0], [0, 0, -1], [0, 0, -5]])
        ribbon(road, STEEL, [10, 11, 15], path, path + [4, 0, 0], (2, 2))
        _, (_, n, uv, f) = next(road.batches())
        np.testing.assert_allclose(n[:, 1], 1.0)
        np.testing.assert_allclose(uv[-1], [2, 2.5])
        self.assertEqual(f.shape, (4, 3))
        with self.assertRaises(ValueError):
            ribbon(road, STEEL, [1, 2, 2], path, path + 1)
        with self.assertRaises(ValueError):
            basis((0, 1, 0))

    def test_reject_broken_values_before_batching_or_writing(self):
        part = quad()
        _, (p, n, uv, f) = next(part.batches())
        with self.assertRaises(ValueError):
            part.mesh(STEEL, p, n, uv, f + 2)
        with self.assertRaises(ValueError):
            part.bar(STEEL, [0, 0, 0], [0, 0, 0], 0.4)
        with self.assertRaises(ValueError):
            part.join(quad(), basis=np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            part.revolve(STEEL, [0, 0, 0], [(0, 1), (0, 1)])
        with self.assertRaises(ValueError):
            Assembly("empty").save(self.root / "empty.glb")
        for kw in [
            {"mask": 1.1},
            {"metal": float("nan")},
            {"roughness": -0.01},
            {"glow": (1, 1)},
        ]:
            with self.assertRaises(ValueError):
                Finish("invalid", **kw)

    def test_recipe_variants_are_repeatable(self):
        metals = Metals(*([STEEL] * 5))
        low = nozzle(metals, 8, 0)
        high = nozzle(metals, 18, 2)
        high.join(manifold(metals, 5, 2))
        self.assertGreater(
            high.save(self.root / "hi.glb")["triangles"],
            low.save(self.root / "lo.glb")["triangles"],
        )

        def grow(seed):
            stone = Assembly("outcrop")
            joints(stone, STEEL, (0, 0, 0), (3, 5), 10, seed)
            return stone.save(self.root / "outcrop.glb")["sha256"]

        self.assertEqual(grow(22), grow(22))
        self.assertNotEqual(grow(22), grow(23))

    def test_kit_reads_packed_data_and_respects_requested_lod_and_coverage(self):
        folder = self.root / "fern"
        folder.mkdir()
        vertices = np.array(
            [
                [0, 0, 0, 0, 0, 1, 0, 0],
                [1, 0, 0, 0, 0, 1, 1, 0],
                [0, 1, 0, 0, 0, 1, 0, 1],
            ],
            "<f4",
        )
        (folder / "leaves.bin").write_bytes(vertices.tobytes() + bytes([0, 1, 2]))
        fixture = {
            "meshes": [
                {
                    "name": "fern 2",
                    "extras": {"variant": 0, "lod": 2},
                    "primitives": [
                        {
                            "material": 0,
                            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                            "indices": 3,
                        }
                    ],
                }
            ],
            "materials": [
                {"name": "leaf", "pbrMetallicRoughness": {}, "alphaMode": "MASK"}
            ],
            "nodes": [{"mesh": 0}],
            "buffers": [{"uri": "leaves.bin", "byteLength": 99}],
            "bufferViews": [
                {"buffer": 0, "byteStride": 32, "byteLength": 96},
                {"buffer": 0, "byteOffset": 96, "byteLength": 3},
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "byteOffset": o,
                    "count": 3,
                    "componentType": 5126,
                    "type": t,
                }
                for o, t in [(0, "VEC3"), (12, "VEC3"), (24, "VEC2")]
            ]
            + [{"bufferView": 1, "count": 3, "componentType": 5121, "type": "SCALAR"}],
        }
        doc = folder / "fern.gltf"
        doc.write_text(json.dumps(fixture))
        mat, (p, n, uv, f) = next(kit_part(folder, lod=2, coverage=0.4).batches())
        self.assertEqual(mat.mask, 0.4)
        np.testing.assert_allclose(np.column_stack([p, n, uv]), vertices)
        np.testing.assert_array_equal(f, [[0, 1, 2]])
        with self.assertRaises(ValueError):
            kit_part(folder, lod=1)
        fixture["buffers"][0]["uri"] = "../outside"
        doc.write_text(json.dumps(fixture))
        with self.assertRaises(ValueError):
            kit_part(folder, lod=2)

    def test_collection_assets_embed_an_offline_thumbnail_and_merge_tags(self):
        import bpy
        from PIL import Image
        from thrum_pipeline.asset.fabrication.blender import mark_collection_asset

        path = self.root / "preview.png"
        Image.new("RGB", (192, 128), (117, 153, 183)).save(path)
        coll = bpy.data.collections.new("Workshop fixture")
        self.addCleanup(bpy.data.collections.remove, coll)
        with self.assertRaises(ValueError):
            mark_collection_asset(coll, path)
        obj = bpy.data.objects.new("Workshop fixture root", None)
        self.addCleanup(bpy.data.objects.remove, obj)
        coll.objects.link(obj)
        obj.location = (1, 2, 3)
        with self.assertRaises(FileNotFoundError):
            mark_collection_asset(coll, self.root / "missing.png")
        self.assertIsNone(coll.asset_data)
        mark_collection_asset(
            coll, path, tags=["Prop", "Prop"], description="Prototype"
        )
        meta = mark_collection_asset(coll, path, tags=["Prop", "Rig"], author="Studio")
        self.assertEqual(list(obj.location), [1, 2, 3])
        self.assertEqual([tag.name for tag in meta.tags], ["Prop", "Rig"])
        self.assertEqual(meta.description, "Prototype")
        self.assertEqual(meta.author, "Studio")
        self.assertTrue(coll.preview.is_image_custom)
        self.assertGreater(min(coll.preview.image_size), 0)


class SubjectFraming(unittest.TestCase):
    def setUp(self):
        import bpy

        self.scene = bpy.data.scenes.new("Subject framing test")
        self.addCleanup(bpy.data.scenes.remove, self.scene)
        data = bpy.data.cameras.new("Lens")
        self.addCleanup(bpy.data.cameras.remove, data)
        self.cam = bpy.data.objects.new("Camera", data)
        self.addCleanup(bpy.data.objects.remove, self.cam)
        self.xyz = np.array(
            [[1.0, -0.8, -7.0], [-1.85, 0.6, -4.0], [1.5, 2.7, -9.0], [0.8, -1.7, -8.0]]
        )

    def test_blender_projects_a_centred_subject_across_aspects_and_fits(self):
        from bpy_extras.object_utils import world_to_camera_view
        from mathutils import Vector

        from thrum_pipeline.asset.fabrication.blender import frame_subject

        sc, cam = self.scene, self.cam
        for mode in ("PERSP", "ORTHO"):
            cam.data.type = mode
            for fit in ("AUTO", "HORIZONTAL", "VERTICAL"):
                cam.data.sensor_fit = fit
                for x, y, pa in [(1024, 683, 1.0), (930, 1490, 1.1), (721, 721, 1.0)]:
                    with self.subTest(mode=mode, fit=fit, dim=(x, y)):
                        sc.render.resolution_x = x
                        sc.render.resolution_y = y
                        sc.render.pixel_aspect_x = pa
                        for _ in range(2):
                            frame_subject(sc, cam, self.xyz, fill=(0.88, 0.77))
                            p = np.array(
                                [
                                    world_to_camera_view(sc, cam, Vector(row))[:2]
                                    for row in self.xyz
                                ]
                            )
                            np.testing.assert_allclose(
                                p.min(axis=0) + p.max(axis=0), np.ones(2), atol=2e-6
                            )
                            self.assertAlmostEqual(
                                max(np.ptp(p, axis=0) / [0.88, 0.77]), 1.0, places=5
                            )

    def test_out_of_range_subject_leaves_lens_intact(self):
        from thrum_pipeline.asset.fabrication.blender import frame_subject

        cam = self.cam
        cam.data.lens = 88.0
        cam.data.shift_x = 0.1
        for cloud in (
            np.zeros((0, 3)),
            np.zeros((2, 3)),
            -self.xyz,
            self.xyz * np.nan,
            self.xyz[:1],
        ):
            with self.assertRaises(ValueError):
                frame_subject(self.scene, cam, cloud)
        with self.assertRaises(ValueError):
            frame_subject(self.scene, cam, self.xyz, fill=(0.7, 1.1))
        self.assertAlmostEqual(cam.data.lens, 88.0)
        self.assertAlmostEqual(cam.data.shift_x, 0.1)

    def test_cloud_follows_evaluated_geometry_and_excludes_hidden_parts(self):
        import bpy

        from thrum_pipeline.asset.fabrication.blender import evaluated_points

        mesh = bpy.data.meshes.new("Shell")
        self.addCleanup(bpy.data.meshes.remove, mesh)
        mesh.from_pydata([(1, 0, 0), (1, 1, 0), (1, 0, 1)], [], [(0, 1, 2)])
        obj = bpy.data.objects.new("Hinged panel", mesh)
        self.addCleanup(bpy.data.objects.remove, obj, do_unlink=True)
        bpy.context.scene.collection.objects.link(obj)
        obj.modifiers.new("Symmetry", "MIRROR")
        obj.location.x = 3.0
        graph = bpy.context.evaluated_depsgraph_get()
        points = evaluated_points([obj], graph)
        self.assertEqual(points.shape, (6, 3))
        self.assertAlmostEqual(points[:, 0].min(), 2.0)
        self.assertAlmostEqual(points[:, 0].max(), 4.0)
        obj.hide_render = True
        with self.assertRaises(ValueError):
            evaluated_points([obj], graph)


if __name__ == "__main__":
    unittest.main()
