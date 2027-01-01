"""Reproduce the swatch fit, hinge clearance and private/approved stock boundary."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from thrum_pipeline.buildings.city.cell import triangles
from thrum_pipeline.buildings.city.waterside.finish import SOURCES
from thrum_pipeline.buildings.city.waterside.grain import Grain, board
from thrum_pipeline.buildings.city.waterside.stock_study import study
from thrum_pipeline.contract import ROOT
from thrum_pipeline.receipts import sha256_file
from thrum_pipeline.verify.glb_audit import parse_glb_chunks


class TimberTests(unittest.TestCase):
    def setUp(self):
        context = tempfile.TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.work = Path(context.name)
        self.swatch = self.work / "sample.png"
        y, x = np.indices((192, 256))
        # A directional swatch with a broad lighting gradient along the run.
        self.stripes = np.uint8(122 + 19 * np.sin(y * .79) + 32 * (x / 256))
        Image.fromarray(self.stripes).save(self.swatch)

    def test_inferred_grain_follows_the_sample_and_rejects_empty_or_unscaled_stock(self):
        flat = Grain.read(self.swatch, 1)
        self.assertGreater(abs(flat.axis[0]), .99)
        self.assertGreater(flat.coherence, .97)
        self.assertAlmostEqual(flat.pixels_per_m, 256)
        self.assertLess(float(np.std(flat.field.mean(axis=0))), .035)
        Image.fromarray(self.stripes.T).save(self.swatch)
        turned = Grain.read(self.swatch, .75)
        self.assertGreater(abs(turned.axis[1]), .99)
        self.assertEqual(turned.pixels_per_m, flat.pixels_per_m)
        for width in (0, float("nan"), 25):
            with self.assertRaises(ValueError):
                Grain.read(self.swatch, width)
        Image.new("RGB", (192, 128), "#b0a090").save(self.swatch)
        with self.assertRaisesRegex(ValueError, "wood fibres"):
            Grain.read(self.swatch, 1)

    def test_wear_respects_contact_and_shelter(self):
        grain = Grain.read(self.swatch, 1)
        def finish(age, shelter, grip=()):
            return board(grain, 41, (1.2, .14), (56, 480), (36, 83, 101), age=age,
                         shelter=shelter, painted=True, contact=grip)
        clean, _, _ = finish(0, 0)
        aged, _, rough = finish(17, 0)
        sheltered, _, _ = finish(17, .95)
        touched, _, worn = finish(17, 0, [(.6, .07, .065)])
        def distance(c):
            return np.mean(abs(c.astype("f") - clean))
        self.assertGreater(distance(aged), distance(sheltered))
        np.testing.assert_array_equal(touched[:, :95], aged[:, :95])
        # Inspect the 50 mm region around the hand, clear of board edges.
        center = np.s_[18:38, 230:250]
        self.assertGreater(touched[center][:, :, 0].mean(), aged[center][:, :, 0].mean() * 1.5)
        self.assertLess(worn[center].mean(), rough[center].mean())

    def test_private_export_is_reproducible_without_a_publication_receipt(self):
        first = self.work / "first"
        settings = dict(span_m=.85, length_m=.85, face_m=.15, paint="054638", seed=594)
        report = study(self.swatch, first, **settings)
        replay = study(self.swatch, self.work / "second", **settings)
        self.assertEqual(report, replay)
        self.assertEqual(report["scope"], "private")
        self.assertNotEqual(report["maps"]["fresh-base.png"], report["maps"]["aged-base.png"])
        self.assertFalse((first / "kit.json").exists())
        self.assertEqual(report["source"]["sha256"], sha256_file(self.swatch))
        with Image.open(first / "aged-normal.png") as im:
            normal = np.asarray(im, dtype="f") / 127.5 - 1
            np.testing.assert_allclose(np.linalg.norm(normal, axis=2), 1., atol=.008)
        with self.assertRaises(FileExistsError):
            study(self.swatch, first, **settings)

    def test_reopened_members_keep_the_same_entrance_and_only_one_ruler(self):
        for history in (True, False):
            with self.subTest(history=history):
                self.check_members(history)

    def check_members(self, history):
        source = ROOT / "examples/assets/ferryhouse.json"
        job = self.work / ("painted" if history else "simple")
        if not history:
            config = json.loads(source.read_text())
            config.pop("water_history")
            source = self.work / "simple.json"
            source.write_text(json.dumps(config))
        result = subprocess.run(
            [sys.executable, "thrum.py", "asset", "waterside", source, job, "--draft"],
            cwd=ROOT, env={**os.environ, "THRUM_OFFLINE": "1"}, capture_output=True, text=True, timeout=160)
        self.assertEqual(result.returncode, 0, result.stderr[-2500:] + result.stdout[-800:])
        spec = json.loads((job / "master/building.json").read_text())["timber"]
        self.assertEqual(spec["sample"]["sha256"], sha256_file(SOURCES / "drift.png"))
        self.assertGreater(spec["atlases"]["CutStock"]["cuts"], 400)
        self.assertTrue(all(max(item["size_px"]) <= 2048 for item in spec["atlases"].values()))
        kit = job / "kit"
        access = json.loads((job / "access.json").read_text())
        scene = json.loads((kit / "scene.json").read_text())
        self.assertTrue(access["passed"])
        self.assertEqual(access["poses"], 91)
        self.assertEqual(access["sweep_contacts"], [])
        door, = scene["doors"]
        self.assertEqual(door["hinge"], [-.7, 0, 2.8])
        self.assertEqual(door["collider_m"], [1.4, 2.25, .085])
        self.assertEqual(scene["models"][door["model"]]["primitives"], 1)
        site = scene["site"]
        self.assertEqual(site["entrance"], door["at"])
        self.assertEqual(len(site["tide"]["piles_xz_m"]), 9)
        limits = site["unmarked_limits"]
        self.assertLess(limits["bed_max_m"], -1.35)
        self.assertAlmostEqual(limits["bed_min_m"], -3.8)
        self.assertEqual(limits["max_water_m"], -.34)
        gx, _, gz = site["tide"]["gauge"]
        members = [door["model"], site["unmarked"], "ferryhouse-raised.glb"]
        if history:
            measured = scene["models"]["ferryhouse-raised.glb"]
            self.assertLess(measured["triangles"], 24271)
            self.assertLess(measured["bytes"], 4549520)
            dry = site["water_history"]["control"]
            self.assertNotEqual(dry, site["unmarked"])
            members.append(dry)
        for name in members:
            doc, blob = parse_glb_chunks(kit / name)
            kind = "CutDoor" if name == door["model"] else "CutStock"
            mat, = [e for e in doc["materials"] if e["name"] == kind]
            self.assertIn("normalTexture", mat)
            self.assertIn("metallicRoughnessTexture", mat["pbrMetallicRoughness"])
            # The repeatable subpixel grid survives glTF V inversion and
            # merging into the final runtime material batches.
            texels, = [a["TEXCOORD_0"] for _, m, a, _ in triangles(doc, blob)
                       if doc["materials"][m]["name"] == kind]
            np.testing.assert_array_equal(texels * 32768, np.rint(texels * 32768))
            if kind == "CutDoor":
                continue
            self.assertTrue(access["models"][name]["passed"])
            hits = 0
            chalk = [0, 0]
            self.assertEqual(len(site["unmarked_board"]), 2)
            for _, slot, attrs, faces in triangles(doc, blob):
                x, y, z = attrs["POSITION"][faces].mean(axis=1).T
                hits += int(((abs(x - gx) < .113) & (abs(z - gz) < .009) & (y < -.56)).sum())
                if doc["materials"][slot]["name"] == "Paper":
                    for j, row in enumerate(site["unmarked_board"]):
                        _, height, face = row["at"]
                        chalk[j] += int(((abs(z - face) < .0002) & (abs(y - height) < .12)).sum())
            if name == site["unmarked"]:
                self.assertEqual(hits, 0)
                self.assertEqual(chalk, [0, 0])
            else:
                self.assertGreater(hits, 20)
                self.assertGreater(min(chalk), 50)
