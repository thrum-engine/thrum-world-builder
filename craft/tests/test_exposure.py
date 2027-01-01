"""Static waterline finishing, surveyed controls and published-model round trips."""
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from thrum_pipeline.buildings.city.exposure import History
from thrum_pipeline.buildings.city.exposure.__main__ import build
from thrum_pipeline.buildings.city.exposure.field import paint
from thrum_pipeline.buildings.city.exposure.panel import Strip
from thrum_pipeline.contract import ROOT
from thrum_pipeline.receipts import sha256_file
from thrum_pipeline.verify.glb_audit import parse_glb_chunks


EXAMPLES = ROOT / "examples/exposure"


class ExposureTests(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads((EXAMPLES / "landing.json").read_text())
        self.column = History(**self.plan["column"], **self.plan["history"])
        self.strip = Strip.read(self.plan["surfaces"][0])

    def test_growth_requires_regular_marine_contact_and_stays_above_the_bed(self):
        h = self.column
        shells = self.strip.colonies(h, 123)
        self.assertTrue(shells)
        for u, y, radius in shells:
            self.assertGreater(y - radius, h.bed_m)
            self.assertLess(y + radius, h.high_m)
            self.assertGreater(min(abs(u - c) for c in self.strip.corners), radius)
        for state in (replace(h, kind="river"), replace(h, connected=False), replace(h, age_years=0),
                      replace(h, threshold_m=h.high_m + .02), replace(h, bed_m=h.high_m - .002)):
            self.assertEqual(self.strip.colonies(state, 123), [])
        self.assertLess(replace(h, shelter=.9).spray_line, h.spray_line)
        for patch in (dict(low_m=1), dict(mean_m=float("inf")), dict(connected=1), dict(shelter=1.2)):
            with self.assertRaises(ValueError):
                replace(h, **patch)

    def test_sheltered_bank_and_clean_control_ignore_an_unreachable_datum(self):
        def finish(h, material):
            return paint(h, {"material":material}, (1, -2, 0, (0, 1)), (180, 90), 198)
        h = self.column
        dry = replace(h, connected=False)
        clean = replace(h, age_years=0)
        for mat in ("timber", "iron", "masonry"):
            for state in (dry, clean):
                maps = finish(state, mat)
                moved = finish(replace(state, high_m=-.94, surge_m=-.12), mat)
                for a, b in zip(maps, moved, strict=True):
                    np.testing.assert_array_equal(a, b)
            self.assertFalse(np.array_equal(finish(dry, mat)[0], finish(h, mat)[0]))

    def test_density_follows_physical_breaks_and_never_uses_an_invalid_surface(self):
        h = self.column
        cuts, arc = self.strip.sampling(h, -1.93)
        density = np.diff(arc) / np.diff(cuts)
        self.assertGreater(density[1], 12 * density[0])
        self.assertGreater(density[1], 2 * density[2])
        for change in (dict(tile=0), dict(size_m=[.4, .4, .4]), dict(y_m=[-.5, -1])):
            with self.assertRaises(ValueError):
                Strip.read({**self.strip.spec, **change})

    @unittest.skipUnless(os.environ.get("THRUM_TEST_KITS"), "provide the published kit library")
    def test_build_replays_measured_release_without_mutating_the_library(self):
        root = Path(os.environ["THRUM_TEST_KITS"]).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            for name, folder, model in (("landing", "temperate/ferryhouse", "ferryhouse-raised.glb"),
                                        ("mooring", "urban/wharf", "mooring-port.glb")):
                kit = root / "assets" / folder
                before = sha256_file(kit / model)
                job = Path(tmp, name)
                report = build(EXAMPLES / (name + ".json"), job, root, measure_only=True)
                self.assertEqual(report["weathered"]["glb_sha256"], before)
                self.assertEqual(before, sha256_file(kit / model))
                self.assertEqual(report["validation"], [dict(errors=0, warnings=0)] * 2)
                self.assertEqual(report["weathered"]["atlas"], [512, 512])
                self.assertEqual(sum(f["shells"] for f in report["dry"]["surfaces"]), 0)
                if name == "landing":
                    self.assertTrue(any(f["shells"] for f in report["weathered"]["surfaces"]))
                    self.assertEqual(report["weathered"]["strips"], 4)
                    self.assertLess(report["weathered"]["triangles"], 24271)
                    self.assertLess(report["weathered"]["bytes"], 4405520 + 144000)
                    self.assertEqual(sha256_file(kit / "ferryhouse-piles-dry.glb"), report["dry"]["glb_sha256"])
                    doc, _ = parse_glb_chunks(kit / "ferryhouse.level.glb")
                    self.assertIn("ferryhouse.Piers.TidePiles", {n["name"] for n in doc["nodes"]})
                    self.assertIn("KHR_lights_punctual", doc["extensions"])
                else:
                    self.assertEqual(report["weathered"]["extra_triangles"], 0)
                    self.assertEqual(report["weathered"]["primitives"], 1)
                    self.assertLess(report["weathered"]["extra_bytes"], 70000)
                    members = json.loads((kit / "scene.json").read_text())["members"]
                    for key in ("mooring-port", "mooring-estuary"):
                        for item in ("bounds_m", "pivot", "sockets", "draws", "triangles"):
                            self.assertEqual(members["mooring"][item], members[key][item])
                    self.assertNotEqual(before, sha256_file(kit / "mooring-estuary.glb"))
