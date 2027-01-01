"""Design transfer and an offline reload of a complete arcade job."""
import json
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from thrum_pipeline.buildings.city.waterside import Plan
from thrum_pipeline.buildings.city.waterside.tide import seating
from thrum_pipeline.buildings.city.frontage import Plan as Frontage
from thrum_pipeline.buildings.city.rigging import Gear, Plan as Rig, Vessel
from thrum_pipeline.buildings.city.wharf import PARTS, Plan as Wharf
from thrum_pipeline.buildings.city.waterside.compile import reuse
from thrum_pipeline.contract import ROOT
from thrum_pipeline.verify.glb_audit import parse_glb_chunks


def example(name):
    return json.loads((ROOT / "examples" / "assets" / (name + ".json")).read_text())


class WatersideTests(unittest.TestCase):
    def test_tide_levels_and_pile_seating_are_local_to_the_floor(self):
        source = example("ferryhouse")
        deck = Plan(**source)
        t = seating(deck)
        self.assertEqual(len(t["piles_xz_m"]), 9)
        self.assertEqual(t["toe_m"], -deck.pier_depth)
        self.assertAlmostEqual(t["toe_m"] + t["embed_m"], t["bed_min_m"])
        self.assertAlmostEqual(t["gauge"][1], t["mean_m"])
        self.assertAlmostEqual(t["surge_m"], -t["freeboard_m"])
        deeper = Plan(**{**source, "depth": 9.1, "pier_depth": 4.9})
        self.assertGreater(len(seating(deeper)["piles_xz_m"]), len(t["piles_xz_m"]))
        self.assertLess(seating(deeper)["bed_min_m"], t["bed_min_m"])
        for patch in [dict(surge_m=-.29), dict(low_m=-deck.pier_depth), dict(mean_m=t["high_m"]),
                      dict(embed_m=0), dict(high_m=float("nan")), dict(levels="fixed")]:
            with self.assertRaises(ValueError):
                Plan(**{**source, "tide": {**source["tide"], **patch}})
        with self.assertRaises(ValueError):
            Plan(**example("quayside"), tide=source["tide"])

    def test_fitted_tide_profile_checks_each_bearing_even_when_water_is_below_the_bank(self):
        source = example("ferryhouse")
        points = seating(Plan(**source))["piles_xz_m"]
        source["pier_depth"] = 1.81
        levels = dict(low_m=-2.43, mean_m=-1.93, high_m=-1.31, surge_m=-.38)
        observations = [dict(xz_m=point, **levels, bed_m=-1.41, threshold_m=-1.41, connected=True)
                        for point in points]
        profile = dict(kind="coast", bed_m=[-1.41, -1.41], clearance_m=.72, gauge_bed_m=-1.41,
                       bearings=observations)
        source["tide"] = dict(**levels, profile=profile, embed_m=.4)
        seat = seating(Plan(**source))
        self.assertAlmostEqual(seat["bed_min_m"], -1.41)
        self.assertAlmostEqual(seat["bed_max_m"], -.72)
        for field, value in [("bed_m", [-1.52, -1.41]), ("clearance_m", 1.47),
                             ("bearings", observations[1:]), ("kind", "invalid")]:
            with self.assertRaises(ValueError):
                Plan(**{**source, "tide": {**source["tide"], "profile": {**profile, field: value}}})
        for field, value in [("xz_m", points[1]), ("connected", 1), ("high_m", -.33), ("bed_m", -1.42)]:
            broken = deepcopy(source)
            broken["tide"]["profile"]["bearings"][0][field] = value
            with self.assertRaises(ValueError):
                Plan(**broken)

    def test_clock_and_shop_profiles_keep_the_same_parcel(self):
        tower = Frontage(**example("belltower"))
        row = Frontage(**example("merchant-row"))
        self.assertEqual(row.footprint, tower.footprint)
        self.assertEqual(row.variant("customs").footprint, row.footprint)
        self.assertEqual(row.footprint, Plan(**example("quayside")).footprint)
        for patch in [dict(time="24:22"), dict(seed=True), dict(variants={"alternate": {"width": 4}}),
                      dict(variants={"alternate": {"profile": "tower"}}), dict(profile="block")]:
            with self.assertRaises(ValueError):
                Frontage(**{**example("merchant-row"), **patch})

    def test_buildings_share_a_site_and_preserve_dimensions_across_street_variants(self):
        shop = Plan(**example("quayside"))
        hut = Plan(**example("ferryhouse"))
        self.assertEqual(shop.footprint, hut.footprint)
        self.assertAlmostEqual(shop.stair["risers"] * shop.stair["rise"], shop.stair["floor"])
        self.assertGreaterEqual(shop.stair["going"], .23)
        for key in shop.variants:
            alternate = shop.variant(key)
            self.assertEqual(alternate.footprint, shop.footprint)
            self.assertNotEqual(alternate.paint, shop.paint)
        for patch in [dict(width=4), dict(id="../outside"), dict(variants={"rail": {"depth": 7}}),
                      dict(style="other"), dict(pier_depth=1), dict(tile="unknown")]:
            with self.assertRaises(ValueError):
                Plan(**{**example("quayside"), **patch})

    def test_wharf_pivots_and_typed_inputs(self):
        spec = example("wharf")
        plan = Wharf(**spec)
        self.assertEqual(plan.id, "wharf")
        self.assertEqual(plan.variant("tea").sign, "QUAY TEA")
        self.assertEqual({k for k, (_, p, _) in PARTS.items() if p == "hook"}, {"fender", "lantern"})
        for patch in [dict(paint="unknown"), dict(seed=False), dict(sign="   "), dict(goods="invalid"),
                      dict(variants={"meter": {"width": 1.0}}), dict(variants={"..": {}})]:
            with self.assertRaises(ValueError):
                Wharf(**{**spec, **patch})

    def test_interchangeable_counter_frontages_share_all_anchors_and_clearances(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp).resolve() / "job"
            cmd = [sys.executable, "thrum.py", "asset", "wharf", "examples/assets/wharf.json", str(job), "--draft"]
            run = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "THRUM_OFFLINE": "1"}, capture_output=True,
                                 timeout=180, text=True)
            self.assertEqual(run.returncode, 0, (run.stdout + run.stderr)[-1700:])
            members = json.loads((job / "kit" / "scene.json").read_text())["members"]
            stalls = [row for row in members.values() if row["zone"] == "market"]
            self.assertEqual({row["goods"] for row in stalls}, {"fish", "tea", "sailcloth"})
            self.assertEqual(len({row["sign"] for row in stalls}), 3)
            for stall in stalls:
                self.assertEqual(stall["draws"], 1)
                self.assertLessEqual(stall["triangles"], 7200)
                for key in ["sockets", "footprint_m", "bounds_m", "pivot", "clearance_radius_m"]:
                    self.assertEqual(stall[key], members["stall"][key])

    def test_sail_profiles_and_clearance_transfer_without_relying_on_key_order(self):
        source = example("harbour-rig")
        design = Rig(**source)
        replay = Rig(**json.loads(json.dumps(source, sort_keys=True)))
        self.assertEqual(list(design.ships), list(replay.ships))
        for ship in design.ships.values():
            self.assertAlmostEqual(ship.y(.5), 0)
            self.assertAlmostEqual(ship.y(1) - ship.y(0), ship.length_m)
            self.assertGreater(ship.beam(.5), 4 * ship.beam(1))
            self.assertGreater(ship.deck(0), ship.deck(.5))
            self.assertGreater(ship.deck(1), ship.deck(.5))
        gear = Gear(**design.gear)
        self.assertGreater(gear.anchor - gear.drop - .394, 2.6)
        with self.assertRaises(ValueError):
            Gear(**{**design.gear, "pole_height_m": 4.6, "span_m": 10})
        for patch in [dict(draft_m=.05), dict(mast_height_m=50), dict(beam_m=9), dict(rig="unknown")]:
            with self.assertRaises(ValueError):
                Vessel(**{**source["fleet"]["schooner"], **patch})

    def test_actual_berth_envelope_gear_sockets_and_static_model_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp).resolve() / "job"
            cmd = [sys.executable, "thrum.py", "asset", "rigging", "examples/assets/harbour-rig.json",
                   str(job), "--draft"]
            run = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "THRUM_OFFLINE": "1"}, capture_output=True,
                                 timeout=180, text=True)
            self.assertEqual(run.returncode, 0, (run.stdout + run.stderr)[-1700:])
            members = json.loads((job / "kit" / "scene.json").read_text())["members"]
            self.assertEqual(set(members), {"schooner", "cutter", "net", "signal", "trade", "festoon"})
            for name in ("schooner", "cutter"):
                ship = members[name]
                self.assertEqual(ship["pivot"], "waterline")
                self.assertEqual(ship["forward"], "-Z")
                self.assertEqual(ship["draws"], 1)
                low, high = ship["bounds_m"]
                self.assertAlmostEqual(low[1], -ship["draft_m"], delta=.002)
                self.assertGreater(ship["berth_m"]["bow"], -low[2])
                self.assertGreater(ship["berth_m"]["aft"], high[2])
                self.assertLess(ship["sockets"]["port-board"][0], 0)
                self.assertGreater(ship["sockets"]["starboard-board"][0], 0)
            left = members["signal"]["sockets"]["line"]
            lights = members["festoon"]
            self.assertEqual(lights["sockets"]["end"], [lights["span_m"], 0, 0])
            self.assertGreater(left[1] + lights["bounds_m"][0][1], 2.6)
            self.assertEqual(members["trade"]["pivot"], "wall")

    def test_reloaded_doorway_stair_route_and_single_draw_for_all_street_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp).resolve() / "job"
            cmd = [sys.executable, "thrum.py", "asset", "waterside", "examples/assets/quayside.json", str(job), "--draft"]
            run = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "THRUM_OFFLINE": "1"}, capture_output=True,
                                 timeout=180, text=True)
            self.assertEqual(run.returncode, 0, (run.stdout + run.stderr)[-1700:])
            access = json.loads((job / "access.json").read_text())
            self.assertTrue(access["passed"] and access["master"]["passed"])
            self.assertEqual(access["sweep_contacts"], [])
            self.assertEqual(access["poses"], 91)
            detail = access["models"]["quayside.glb"]
            self.assertTrue(detail["closed_blocks"])
            self.assertEqual(detail["rise_count"], 17)
            self.assertGreater(detail["open_rays"], 2000)
            self.assertGreaterEqual(detail["headroom_m"], 2)
            scene = json.loads((job / "kit" / "scene.json").read_text())
            door, = scene["doors"]
            self.assertEqual(door["hinge"], [-.7, 0, 2.8])
            self.assertTrue((job / "kit" / door["model"]).is_file())
            self.assertEqual(len(scene["street"]), 3)
            for name in scene["street"]:
                data, _ = parse_glb_chunks(job / "kit" / name)
                self.assertEqual(sum(len(m["primitives"]) for m in data["meshes"]), 1)
            self.assertFalse((job / "kit" / "kit.json").exists(), "Draft was offered for release")
            signature = json.loads((job / "job.json").read_text())["signature"]
            self.assertTrue(reuse(job, signature)["draft"])
            with self.assertRaisesRegex(ValueError, "changed"):
                reuse(job, "wrong")
            (job / "kit" / "door.glb").write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "changed"):
                reuse(job, signature)
