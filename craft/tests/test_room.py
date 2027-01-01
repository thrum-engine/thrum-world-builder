"""Use the published room on request and run the authoring contracts everywhere."""

from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

from thrum_pipeline.buildings.city.room import local
from thrum_pipeline.buildings.city.shelter import FITTINGS, Plan
from thrum_pipeline.contract import ROOT
from thrum_pipeline.verify.glb_audit import parse_glb_chunks


BRIEF = ROOT / "examples/rooms/keeper.json"
DESIGN = ROOT.parent / "landscapes/examples/frontages/keepers-office.json"


class RoomTests(unittest.TestCase):
    def test_pressures_channels_lamp_limits_and_basis(self):
        source = json.loads((ROOT / "examples/assets/shelter.json").read_text())
        plan = Plan(**source)
        self.assertEqual(local([1, 2, 3]), (1, -3, 2))
        with self.assertRaises(ValueError):
            local([float("nan"), 1, 2])
        for change in (dict(pressure_hpa=900), dict(radio_channel=True), dict(lamp_cd=801),
                       dict(enamel="xyz"), dict(id="../unit")):
            with self.assertRaises(ValueError):
                Plan(**{**source, **change})
        brief = json.loads(BRIEF.read_text())
        props = json.loads(DESIGN.read_text())["worlds"][brief["world"]]["props"]
        self.assertEqual(set(brief["fixtures"]), {p["id"] for p in props})
        self.assertEqual(set(FITTINGS), {p["member"] for p in props})
        self.assertEqual({plan.id}, {p["kit"] for p in props})
        self.assertEqual({brief["building"]["id"]}, {p["at"]["anchor"] for p in props})

    @unittest.skipUnless(os.environ.get("THRUM_TEST_KITS"), "provide the published kit library")
    def test_fit_round_trip_keeps_the_authored_plan_and_rejects_an_unsupported_window(self):
        assets = Path(os.environ["THRUM_TEST_KITS"]).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            def fit(name, design, expected, brief=BRIEF):
                job = Path(tmp, name)
                path = Path(tmp, name + ".json")
                original = json.dumps(design)
                path.write_text(original)
                run = subprocess.run(
                    [sys.executable, "thrum.py", "asset", "room", brief, job, "--measure-only", "--fit-mounts",
                     "--production", path, "--assets", assets],
                    cwd=ROOT, env={**os.environ, "THRUM_OFFLINE": "1"}, capture_output=True, timeout=90, text=True)
                self.assertEqual(run.returncode, expected, (run.stdout + run.stderr)[-1350:])
                self.assertEqual(path.read_text(), original)
                return job, json.loads((job / "room.json").read_text())

            design = json.loads(DESIGN.read_text())
            for p in design["worlds"]["lowwater"]["props"]:
                delta = .08
                at = p["at"]["offset"]
                if p["member"] == "vest-rail":
                    at[0] -= delta
                elif FITTINGS[p["member"]][1] == "wall":
                    at[2] += delta
                else:
                    at[1] += -delta if p["member"] == "bedroll" else delta
                p["at"]["offset"] = [round(v, 2) for v in at]
            first, report = fit("rough", design, 0)
            self.assertTrue(report["passed"])
            self.assertEqual(len(report["fitting"]["changes"]), len(FITTINGS))
            self.assertEqual(report["mounts_m"]["boot-mat"], [.0016] * 4)
            revised = json.loads((first / "production.json").read_text())
            second, repeated = fit("repeat", revised, 0)
            self.assertEqual(json.loads((second / "production.json").read_text()), revised)
            self.assertEqual(repeated["fitting"]["proposal"], report["fitting"]["proposal"])
            gauge = next(p for p in revised["worlds"]["lowwater"]["props"] if p["member"] == "barometer")
            gauge["at"]["offset"] = [-1.76, 1.52, -2.63]
            rejected, bad = fit("window", revised, 2)
            self.assertFalse((rejected / "production.json").exists())
            self.assertEqual(bad["fitting"]["errors"][0][0], "pressure")

            # Reuse the same fittings facing the other way on the port's upper floor.
            draft = json.loads(BRIEF.with_name("chart-draft.json").read_text())
            _, loft = fit("loft", draft, 0, BRIEF.with_name("chart.json"))
            self.assertTrue(loft["passed"])
            self.assertEqual(set(loft["pins"]), {"quayside", "shelter"})
            self.assertEqual(loft["fixtures"], 4)
            self.assertEqual({row["travel_m"] for row in loft["fitting"]["changes"]}, {.0438, .0718})

    @unittest.skipUnless(os.environ.get("THRUM_TEST_KITS"), "provide the published kit library")
    def test_mounted_props_survive_door_sweep_and_a_misplaced_part_fails(self):
        assets = Path(os.environ["THRUM_TEST_KITS"]).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            def fit(name, design, expected):
                job = Path(tmp, name)
                path = Path(tmp, name + ".json")
                path.write_text(json.dumps(design))
                run = subprocess.run(
                    [sys.executable, "thrum.py", "asset", "room", BRIEF, job, "--measure-only",
                     "--production", path, "--assets", assets],
                    cwd=ROOT, env={**os.environ, "THRUM_OFFLINE": "1"}, capture_output=True, timeout=90, text=True)
                self.assertEqual(run.returncode, expected, (run.stdout + run.stderr)[-1350:])
                return json.loads((job / "room.json").read_text())

            design = json.loads(DESIGN.read_text())
            valid = fit("clean", design, 0)
            self.assertTrue(valid["passed"])
            self.assertGreaterEqual(valid["centred_lane_m"], 1.2)
            self.assertGreaterEqual(valid["headroom_m"], 2)
            self.assertEqual(valid["sweep_poses"], 91)
            self.assertEqual(valid["fixtures"], len(FITTINGS))
            self.assertGreaterEqual(valid["walk_positions"], 50)
            props = design["worlds"]["lowwater"]["props"]
            misplaced = next(p for p in props if p["member"] == "refuge")
            misplaced["at"]["offset"] = [0, 1.07, 2.4]
            blocked = fit("blocked", design, 2)
            self.assertFalse(blocked["passed"])
            for issue in ("door swing", "support gap"):
                self.assertTrue(any(row[1] == issue for row in blocked["issues"]))

    @unittest.skipUnless(os.environ.get("THRUM_TEST_KITS"), "provide the published kit library")
    def test_compact_material_keeps_emission_and_varying_physical_channels_in_one_draw(self):
        root = Path(os.environ["THRUM_TEST_KITS"]).resolve()
        model = root / "assets/wetland/shelter/board-light.glb"
        doc, blob = parse_glb_chunks(model)
        self.assertEqual(len(doc["meshes"][0]["primitives"]), 1)
        mat, = doc["materials"]
        pbr = mat["pbrMetallicRoughness"]
        finish = pbr["metallicRoughnessTexture"]["index"]
        self.assertNotEqual(finish, mat["emissiveTexture"]["index"])
        image = doc["images"][doc["textures"][finish]["source"]]
        view = doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        with Image.open(BytesIO(blob[start:start + view["byteLength"]])) as tex:
            populated = {(g, b) for _, (r, g, b) in tex.getcolors() if r == 255}
        self.assertGreater(max(m for _, m in populated), 150)
        self.assertIn(0, {m for _, m in populated})
        self.assertGreater(len({rough for rough, _ in populated}), 2)
