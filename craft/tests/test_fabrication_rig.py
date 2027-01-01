"""Rigid props, transparent panes, instancing, pivots and geometry checks."""

import json
from pathlib import Path
import tempfile
from concurrent.futures import ThreadPoolExecutor
import struct
import unittest
import numpy as np
from thrum_pipeline.asset.fabrication import Assembly, Finish
from thrum_pipeline.asset.fabrication.blender import z_up, _store
from thrum_pipeline.asset.fabrication.rig import Rig
from thrum_pipeline.asset.fabrication.gauge import align_mesh, Gauge, silhouette_scores
from thrum_pipeline.asset.fabrication.swatches import batch_swatches


def painted(name):
    q = Assembly(name)
    q.box(Finish("bronze", (114, 78, 56)), (0, 0, 0), (2, 2, 2))
    return q


class MovingPieces(unittest.TestCase):
    def test_texture_cache_replaces_damaged_files_without_mutating_live_readers(self):
        with tempfile.TemporaryDirectory() as folder:
            fn = Path(folder) / "image.png"
            fn.write_bytes(b"partial")
            data = bytes(range(256)) * 1001

            def load(i):
                _store(fn, data)
                self.assertEqual(fn.read_bytes(), data)

            with fn.open("rb") as live:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    list(pool.map(load, range(16)))
                self.assertEqual(live.read(), b"partial")
            self.assertEqual([fn], list(Path(folder).iterdir()))
            before = fn.stat().st_mtime_ns
            _store(fn, data)
            self.assertEqual(fn.stat().st_mtime_ns, before)

    def test_mobile_lights_and_emission(self):
        r = Rig("signal")
        lens = r.node("lens", painted("lamp"))
        beam = r.node("beam", parent=lens, translation=(0.0, 1.0, 0.0))
        with self.assertRaises(ValueError):
            r.channel("flash", beam, "intensity", [0.0], [1.0])
        for options in [
            dict(distance=0),
            dict(color=[1.0, -1.0, 1.0]),
            dict(intensity=np.inf),
            dict(cone=[0.2, 0.1]),
        ]:
            with self.assertRaises(ValueError):
                r.light(beam, **options)
        r.light(beam, cone=(0.25, 0.58), intensity=0.0, distance=7.0)
        with self.assertRaises(ValueError):
            r.light(beam)
        with self.assertRaises(ValueError):
            r.channel("flash", beam, "intensity", [0.0], [-1.0])
        with self.assertRaises(ValueError):
            r.channel("flash", beam, "emission", [0.0], [[1.0, 0.0, 0.0]])
        r.channel("flash", beam, "intensity", [0.0, 0.5], [0.0, 12.0])
        r.channel(
            "flash", lens, "emission", [0.0, 0.5], [[0.0, 0.0, 0.0], [1.0, 0.5, 0.25]]
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "signal.glb"
            self.assertEqual(r.save(path), r.save(path))
            raw = path.read_bytes()
            doc = json.loads(raw[20 : 20 + struct.unpack_from("<I", raw, 12)[0]])
        lamp = "KHR_lights_punctual"
        self.assertEqual(doc["nodes"][beam]["extensions"][lamp]["light"], 0)
        self.assertEqual(
            doc["extensions"][lamp]["lights"][0]["spot"]["outerConeAngle"], 0.58
        )
        anim = doc["animations"][0]
        self.assertEqual(
            [doc["accessors"][p["output"]]["type"] for p in anim["samplers"]],
            ["SCALAR", "VEC3"],
        )
        for c, expected in zip(
            anim["channels"],
            [
                "/extensions/KHR_lights_punctual/lights/0/intensity",
                "/materials/0/emissiveFactor",
            ],
        ):
            t = c["target"]
            self.assertEqual(t["path"], "pointer")
            self.assertNotIn("node", t)
            self.assertEqual(
                t["extensions"]["KHR_animation_pointer"]["pointer"], expected
            )
        r.node("another lamp", r.meshes[0])
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            r.save(Path(d) / "ambiguous.glb")

    def test_share_one_mesh_and_timebase(self):
        r = Rig("door")
        part = painted("leaf")
        pivot = r.node("hinge", translation=(1, 0, 0))
        left = r.node("left", part, parent=pivot)
        right = r.node("right", part, translation=(2, 0, 0))
        t = [0.0, 0.5, 1.0]
        track = [[0, 0, 0, 2], [0, -1, 0, -1], [0, 2, 0, 0]]
        for k in (left, right):
            r.channel("swing", k, "rotation", t, track)
        r.channel(
            "latch",
            pivot,
            "translation",
            t,
            [[0, 0, 0], [1, 0, 0], [0, 0, 0]],
            interpolation="STEP",
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "door.glb"
            a = r.save(path)
            self.assertEqual(a, r.save(path))
            self.assertEqual(a["triangles"], 24)
            raw = path.read_bytes()
            n = struct.unpack_from("<I", raw, 12)[0]
            doc = json.loads(raw[20 : 20 + n])
            self.assertEqual(len(doc["meshes"]), 1)
            self.assertEqual(doc["nodes"][pivot]["children"], [left])
            swing, latch = doc["animations"]
            self.assertEqual(len(swing["samplers"]), 1)
            self.assertEqual(len(swing["channels"]), 2)
            move = swing["samplers"][0]
            self.assertEqual(move["input"], latch["samplers"][0]["input"])
            a = doc["accessors"][move["output"]]
            v = doc["bufferViews"][a["bufferView"]]
            self.assertNotIn("target", v)
            q = np.frombuffer(raw, "<f4", 12, 28 + n + v["byteOffset"]).reshape(-1, 4)
            np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1)
            self.assertTrue(np.all(np.sum(q[1:] * q[:-1], axis=1) > 0))

    def test_reject_ambiguous_hierarchy_and_invalid_animation(self):
        rig = Rig("crank")
        with self.assertRaises(ValueError):
            rig.node("bad", parent=3)
        with self.assertRaises(ValueError):
            rig.node("crank")
        with self.assertRaises(ValueError):
            rig.node("bad", rotation=[0] * 4)
        k = rig.node("knob", painted("knob"))
        for t in ([], [0, 0], [-1, 0], [0, np.nan], [0, 1e-49], [0, np.inf]):
            with self.assertRaises(ValueError):
                rig.channel("push", k, "scale", t, [[1] * 3] * len(t))
        with self.assertRaises(ValueError):
            rig.channel("push", k, "scale", [0.0], [[1] * 4])
        rig.channel("push", k, "scale", [0.0], [[1] * 3])
        with self.assertRaises(ValueError):
            rig.channel("push", k, "scale", [1.0], [[1] * 3])

    def test_cutouts_and_glass_stay_out_of_opaque_palette(self):
        m = painted("lantern")
        glass = Finish("pane", opacity=0.27, two_sided=True)
        for i, surface in enumerate(
            [glass, Finish("paper", mask=0.4), Finish("red", (200, 0, 0))]
        ):
            m.box(surface, (i, 3, 0), (1, 1, 1))
        merged = batch_swatches(m)
        self.assertIn(glass, merged.parts)
        self.assertEqual(len(merged.parts), 3)
        value = glass.gltf(None)
        self.assertEqual(value["alphaMode"], "BLEND")
        self.assertAlmostEqual(
            value["pbrMetallicRoughness"]["baseColorFactor"][3], 0.27
        )
        with self.assertRaises(ValueError):
            Finish("pane", mask=0.2, opacity=0.4)
        with self.assertRaises(ValueError):
            Finish("pane", opacity=1.1)

    def test_first_hits_and_errors_in_shared_space(self):
        m = painted("block")
        _, (p, n, uv, f) = next(iter(m.batches()))
        v = align_mesh(p + 12, front=(1, 0, 0), length=4)
        g = Gauge(v, f)
        np.testing.assert_allclose(g.lo, [-2, 0, -2])
        np.testing.assert_allclose(z_up(g.hi), [2, -2, 4])
        vals = g.face(2, [1, 5], [1, 1], positive=False)
        self.assertTrue(np.isnan(vals[1]))
        self.assertAlmostEqual(vals[0], -2, places=4)
        np.testing.assert_allclose(
            g.symmetrical_width([[1], [2]], [1, 0]), np.full((2, 2), 2.0), atol=1.0e-6
        )
        self.assertEqual(silhouette_scores(vals, [-2.2, -4])["iou"], 0.5)
        self.assertAlmostEqual(
            silhouette_scores(vals, [-2.2, -4])["median"], 0.2, places=4
        )
        with self.assertRaises(ValueError):
            align_mesh(p, front=(0, 1, 0))
        with self.assertRaises(ValueError):
            g.face(3, 0, 1)
