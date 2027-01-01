"""Offline. Only the public Ashwick elevation and independent drawn controls are inputs."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw

from thrum_pipeline.asset.concepts.api import Task
from thrum_pipeline.asset.concepts import frontage, package, worker
from thrum_pipeline.asset.concepts.recipe import load
from thrum_pipeline.contract import ROOT
from thrum_pipeline.receipts import sha256_file
from thrum_pipeline.verify.glb_audit import parse_glb_chunks


def study(path):
    """A two-level off-centre door control independent of the production builder."""
    image = Image.new("RGB", (708, 546), "#cadeec")
    draw = ImageDraw.Draw(image)
    draw.rectangle((54, 66, 654, 516), "#ceac85")
    draw.rectangle((52, 62, 656, 77), "#776253")
    draw.rectangle((52, 287, 656, 296), "#ba7746")
    for x in (142, 282, 425, 570):
        for top, bottom in ((116, 238), (351, 452)):
            draw.rectangle((x - 42, top, x + 42, bottom), "#36434a")
            draw.rectangle((x - 46, bottom, x + 46, bottom + 6), "#f9d1a8")
    draw.rectangle((240, 351, 324, 516), "#284b4b")
    image.save(path)
    return image


class FrontageStudy(unittest.TestCase):
    def setUp(self):
        folder = ROOT / "workspace/concepts-street"
        folder.mkdir(exist_ok=True, parents=True)
        tmp = TemporaryDirectory(dir=folder)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.control = self.folder / "study.png"
        study(self.control)

    def test_only_one_required_view_and_a_door_hint(self):
        task = Task("workshop", self.control, span_m=9, options={"door_columns": [2]},
                    views={"unneeded": self.folder / "does-not-exist.png"})
        fit = frontage.fit(task, self.folder)
        o, p = fit["observations"], fit["construction"]
        self.assertEqual((o["storeys"], len(o["bays_px"])), (2, 4))
        self.assertAlmostEqual(o["metres_per_px"][0], .015, places=4)
        self.assertEqual([a["bay"] for a in p["openings"] if a["kind"] == "door"], [2])
        self.assertEqual(p["roof"], "parapet")
        self.assertNotIn("returns", o)
        self.assertEqual(set(p["returns"]), {"Yard", "West", "East"})
        self.assertTrue(any("unused" in note for note in fit["assumptions"]))
        self.assertEqual(o["source_sha256"], sha256_file(self.control))
        for name in ("front.png", "silhouette.png", "openings.png"):
            self.assertTrue((self.folder / name).is_file())
        json.dumps(fit, allow_nan=False)

    def test_rectified_crop_and_known_depth(self):
        original = cv2.imread(str(self.control))
        src = np.float32([[0, 0], [707, 0], [707, 545], [0, 545]])
        dst = np.float32([[51, 35], [762, 74], [749, 617], [37, 584]])
        skew = cv2.warpPerspective(original, cv2.getPerspectiveTransform(src, dst), (800, 650))
        view = self.folder / "oblique.png"
        cv2.imwrite(str(view), skew)
        task = Task("square", view, span_m=9, options=dict(quad=(dst / [799, 649]).tolist(),
                                                           depth_m=7.1, door_columns=[2]))
        fit = frontage.fit(task, self.folder)
        self.assertEqual(fit["construction"]["depth"], 7.1)
        self.assertEqual(len(fit["construction"]["openings"]), 8)
        self.assertFalse(any("estimate" in note for note in fit["assumptions"]))

    def test_strap_hinges_clear_the_stops(self):
        task = Task("workshop", self.control, span_m=9, options={"door_columns": [2], "leaf": "planked"})
        fit = frontage.fit(task, self.folder)
        out = self.folder / "build"
        out.mkdir()
        worker.run("build", out, family="frontage", task=replace(task, fit_dir=self.folder), fit=fit)
        proof = json.loads((out / "proof.json").read_bytes())
        self.assertEqual(len(proof["access"]["entrances"]), 1)
        self.assertTrue(proof["access"]["passed"])
        self.assertEqual(proof["access"]["entrances"][0]["contact_degrees"], [])

    def test_ambiguous_or_impossible_briefs_fail_before_construction(self):
        task = Task("control", self.control, span_m=9)
        for opts, reason in [
                ({"crop": [.5, .5, .51, .51]}, "too small"),
                ({"quad": [[0, 0], [1, 1], [1, 0], [0, 1]]}, "convex"),
                ({"crop": [0, 0, 1, 1], "quad": [[0, 0]] * 4}, "either"),
                ({"door_columns": [6]}, "Door columns"),
                ({"depth_m": 2.5}, "depth")]:
            with self.subTest(opts=opts), self.assertRaisesRegex(ValueError, reason):
                frontage.fit(replace(task, options=opts), self.folder)
        Image.new("RGB", (500, 300), "white").save(self.control)
        with self.assertRaisesRegex(ValueError, "elevation"):
            frontage.fit(task, self.folder)

    def test_actual_elevation_delivery(self):
        recipe = ROOT / "examples/concepts/frontage-ashwick.json"
        request, plugin = load(recipe)
        path = (recipe.parent / request.source).resolve()
        self.assertEqual(sha256_file(path), request.sha256)
        task = Task(request.id, path, span_m=request.span_m, options=request.options)
        fit = plugin.fit(task, self.folder)
        o = fit["observations"]
        self.assertEqual((len(o["bays_px"]), o["storeys"], len(o["stacks_px"])), (13, 4, 10))
        self.assertEqual(len(o["partitions_px"]), 4)
        self.assertEqual(sum(r["fan"] for r in o["openings"]), 5)
        self.assertFalse(o["guessed_door"])
        self.assertGreater(sum(a["planter"] for a in fit["construction"]["openings"]), 2)
        out = self.folder / "build"
        out.mkdir()
        result = worker.run("build", out, family="frontage",
                            task=replace(task, fit_dir=self.folder), fit=fit)
        entry = result["entry"]
        kit = out / "kit"
        scene = json.loads((kit / "scene.json").read_bytes())
        report = json.loads((out / "proof.json").read_bytes())
        self.assertEqual(result["kind"], "building")
        self.assertTrue((out / "master.blend").is_file())
        self.assertEqual(scene["members"], result["members"])
        self.assertTrue(scene["access"][entry]["passed"])
        self.assertEqual(scene["access"][entry], report["access"])
        self.assertEqual(len(scene["doors"]), 5)
        self.assertGreater(scene["site"]["frontage_m"], .5)
        self.assertEqual(len(scene["point_lights"]), 15)
        for i in range(5):
            room = [q for q in report["lamps"] if q["room"] == i]
            self.assertEqual(len(room), 3)
            self.assertTrue(all(0 < q["nearest_surface_m"] < .1 for q in room))
            self.assertEqual(sum(q["lumens"] > 4000 for q in room), 2)
        for row in report["access"]["entrances"]:
            self.assertEqual(row["closed_hits"], 54)
            self.assertEqual(row["open_hits"], 0)
            self.assertTrue(row["supported"])
            self.assertEqual(row["contact_degrees"], [])
        survey = report["fenestration"]
        self.assertEqual(survey["sampled_windows"], 47)
        self.assertEqual(survey["missed"], [])
        self.assertLess(survey["max_centre_delta_m"], .06)
        self.assertEqual(survey["glazing_depths_m"], [.144])
        checked = package.audit(kit, dict(id=task.id, kind="building", entry=entry,
                                          files=package.files(kit), semantics=scene))
        self.assertFalse(package.costs(request, checked))
        costs = [checked["metrics"][m]["triangles"] for m in [entry, *scene["members"]["frontage"]["lods"]]]
        self.assertGreater(costs[0], costs[1] * 2)
        self.assertLess(costs[-1], 500)
        for name, cost in checked["metrics"].items():
            self.assertTrue(all(cost["channels"][key] for key in ("albedo", "normal", "finish")))
            self.assertEqual(cost["draws"], 1)
            doc, _ = parse_glb_chunks(kit / name)
            if name == entry:
                self.assertIn("emissiveTexture", doc["materials"][0])
            self.assertTrue(all("bufferView" in image for image in doc["images"]))
            self.assertEqual(doc["accessors"][0]["componentType"], 5123)


if __name__ == "__main__":
    unittest.main()
