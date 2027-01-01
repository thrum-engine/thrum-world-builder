"""Offline cross-specimen tests of the reference-to-plant builder."""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from thrum_pipeline.asset.concepts import flora
from thrum_pipeline.asset.concepts.api import Task
from thrum_pipeline.asset.concepts.flora.motion import probe
from thrum_pipeline.asset.concepts.flora.produce import assemble
from thrum_pipeline.asset.concepts.recipe import FACTORY, load
from thrum_pipeline.asset.concepts.workflow import make

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT/"examples/concepts"
SOURCES = FACTORY/"environments/grove/sources"


def read(path):
    return json.loads(path.read_bytes())


def check_attachment(test, file):
    # Check the final embedded alpha map. A physically welded stalk can
    # still appear detached when the low-resolution texture erases it.
    raw = file.read_bytes()
    n = int.from_bytes(raw[12:16], "little")
    glb = json.loads(raw[20:20+n])
    body = glb["meshes"][0]
    anatomy = body["extras"]

    def buffer(i):
        view = glb["bufferViews"][i]
        offset = 28+n+view["byteOffset"]
        return raw[offset:offset+view["byteLength"]]

    prim = next(p for p in body["primitives"] if glb["materials"][p["material"]]["name"] == "blade")
    mat = glb["materials"][prim["material"]]
    test.assertEqual(mat["alphaMode"], "MASK")
    test.assertTrue(mat["doubleSided"])
    test.assertIn("normalTexture", mat)
    pbr = mat["pbrMetallicRoughness"]
    test.assertIn("metallicRoughnessTexture", pbr)
    tex = glb["textures"][pbr["baseColorTexture"]["index"]]
    with Image.open(BytesIO(buffer(glb["images"][tex["source"]]["bufferView"]))) as image:
        alpha = np.asarray(image.getchannel("A"))
    uv_ref = glb["accessors"][prim["attributes"]["TEXCOORD_0"]]
    uv = np.frombuffer(buffer(uv_ref["bufferView"]), "<f4").reshape(anatomy["leaves"], -1, 2)
    x, y = np.floor(uv[:, anatomy["pivot_vertex"]]*alpha.shape[::-1]).astype(int).T
    test.assertGreater(float(alpha[y, x].min()/255), mat["alphaCutoff"])
    for p in body["primitives"]:
        field = glb["accessors"][p["attributes"]["_WIND"]]
        test.assertTrue(field["normalized"])
        test.assertEqual((field["componentType"], field["type"]), (5121, "VEC4"))


class PlantStudy(unittest.TestCase):
    def setUp(self):
        scratch = ROOT/"workspace/concepts-plants"
        scratch.mkdir(exist_ok=True, parents=True)
        tmp = tempfile.TemporaryDirectory(prefix="test-", dir=scratch)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_registered_source_and_measured_cuticle_transfer_across_three_shapes(self):
        rights = read(SOURCES/"rights.json")
        self.assertEqual(rights["license"], "MIT")
        ratios, areas = {}, {}
        for name in ("salal", "willow", "maple"):
            with self.subTest(name=name):
                req, plugin = load(DEMO/f"flora-{name}.json")
                path = (DEMO/req.source).resolve()
                self.assertEqual(req.sha256, hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertEqual(req.sha256, rights["sources"][name]["sha256"])
                dst = self.tmp/name
                dst.mkdir()
                fit = plugin.fit(Task(req.id, path, span_m=req.span_m, options=req.options), dst)
                evidence = fit["observations"]
                surface, blade = evidence["surface"], evidence["blade"]
                ratios[name] = blade["length_m"]/blade["width_m"]
                areas[name] = blade["coverage"]
                self.assertEqual(len(blade["midrib_u"]), 33)
                self.assertGreater(blade["petiole_m"], 0)
                self.assertGreater(blade["petiole_diameter_m"], .001)
                red, green, _ = blade["petiole_linear_rgb"]
                if name == "maple":
                    self.assertGreater(red, 4*green)
                if name == "willow":
                    self.assertLess(red, 2*green)
                self.assertGreater(surface["normal_p95_deg"], 3)
                self.assertLess(surface["light_log_std_after"], surface["light_log_std_before"])
                with Image.open(dst/"blade.png") as atlas, Image.open(dst/"source.png") as source:
                    w = source.width
                    self.assertEqual(atlas.size, (w*2, w*2))
                    mask = np.array(atlas)[..., 3]
                    np.testing.assert_array_equal(mask[:w, :w], np.array(source)[..., 3])
                    self.assertLess(mask[w:, w:].sum(), mask[:w, :w].sum())
                json.dumps(fit, allow_nan=False)
        self.assertLess(.5, ratios["maple"])
        self.assertLess(ratios["maple"], 1.)
        self.assertGreater(ratios["willow"], ratios["salal"]*1.6)
        self.assertLess(areas["maple"], areas["salal"])

    def test_plain_backdrop_orientation_crop_and_specimen(self):
        path = self.tmp/"side.png"
        with Image.open(SOURCES/"salal.png") as source:
            tile = source.resize((272, 272)).transpose(Image.Transpose.ROTATE_270)
            canvas = Image.new("RGB", (544, 272), "white")
            canvas.paste(tile, mask=tile.getchannel("A"))
            canvas.paste(tile, (272, 0), tile.getchannel("A"))
            canvas.save(path)
        with self.assertRaisesRegex(ValueError, "Multiple subjects"):
            flora.fit(Task("many", path), self.tmp)
        with self.assertRaisesRegex(ValueError, "crop"):
            flora.fit(Task("outside", path, options={"crop": [600, 0, 272, 272]}), self.tmp)
        opts = {"tip": "auto", "crop": [0, 0, 272, 272], "texture": 256}
        task = Task("isolated", path, options=opts, views={"specimen": path}, span_m=.084)
        record = flora.fit(task, self.tmp)
        obs = record["observations"]
        self.assertEqual((obs["matte"], obs["tip"]), ("border", "right"))
        self.assertEqual(len(obs["crown"]["bottom_up"]), 16)
        self.assertAlmostEqual(obs["blade"]["length_m"]/.084, 1.4, delta=.06)
        self.assertTrue(record["constrain_width"])

    def test_exported_ground_pivots_wind_weights_lods_and_repeatable_growth(self):
        src = SOURCES/"willow.png"
        options = dict(height_m=1.85, form="tree", variants=2, seed=118, texture=512)
        fit = flora.fit(Task("bank", src, span_m=.066, options=options), self.tmp)
        kit = self.tmp/"kit"
        generated = assemble(fit, self.tmp, kit)
        self.assertEqual(generated["members"], read(kit/"scene.json")["members"])
        self.assertNotEqual((kit/"a.glb").read_bytes(), (kit/"b.glb").read_bytes())
        for key, member in generated["members"].items():
            self.assertEqual(member["pivot"], "ground")
            self.assertAlmostEqual(member["height_m"], 1.85, delta=.001)
            stats = generated["evidence"]["studies"][key]["tiers"]
            self.assertEqual(len(stats), 3)
            self.assertGreater(stats[0]["triangles"], stats[1]["triangles"])
            self.assertGreater(stats[1]["triangles"], stats[2]["triangles"])
            for tier in stats:
                self.assertEqual(tier["joins"]["unverified"], 0)
                self.assertAlmostEqual(tier["bounds"][0][1], 0, delta=1e-5)
                file = kit/tier["file"]
                check_attachment(self, file)
                result = probe(file, member, steps=6)
                self.assertEqual(result["blade_bases"], tier["leaves"])
                self.assertGreater(result["max_leaf_displacement_m"], .01)
                self.assertEqual(result["max_base_to_stalk_axis_m"], 0)
                self.assertGreater(result["fixed_root_vertices"], 0)
        again = self.tmp/"again"
        self.assertEqual(generated, assemble(fit, self.tmp, again))
        for file in kit.iterdir():
            self.assertEqual(file.read_bytes(), (again/file.name).read_bytes())

    def test_rosette_uses_a_basal_crown_without_bark(self):
        options = dict(form="rosette", variants=1, seed=13, texture=512, droop=.18, density=.72)
        fit = flora.fit(Task("basal", SOURCES/"salal.png", span_m=.107, options=options), self.tmp)
        recipe = assemble(fit, self.tmp, self.tmp/"kit")
        self.assertIsNone(recipe["evidence"]["bark"])
        member = recipe["members"]["a"]
        self.assertGreater(member["height_m"], .1)
        self.assertEqual(member["growth"], "rosette")
        study = recipe["evidence"]["studies"]["a"]
        self.assertGreater(study["ground"]["turned"], 0)
        for tier in study["tiers"]:
            self.assertAlmostEqual(tier["bounds"][0][1], 0, delta=1e-6)
        for file in [member["model"], *member["lods"]]:
            self.assertEqual(probe(self.tmp/"kit"/file, member)["max_base_to_stalk_axis_m"], 0)

    def test_private_cli_build_and_verify_without_providers(self):
        recipe = read(DEMO/"flora-salal.json")
        recipe["source"] = str(SOURCES/"salal.png")
        recipe["options"].update(variants=1, texture=256)
        brief = self.tmp/"flora.json"
        brief.write_text(json.dumps(recipe))
        built = make(brief, self.tmp/"cache", stage="build")
        self.assertTrue(built["passed"])
        self.assertEqual(built["models"], 3)
        self.assertTrue(all(built["metrics"]["channels"].values()))
        kit = Path(built["kit"])
        self.assertTrue((kit.parent/"master.blend").is_file())
        self.assertEqual(read(kit/"manifest.json")["scope"], "private")
        checked = make(brief, self.tmp/"cache", stage="verify")
        self.assertEqual(checked["sha256"], built["sha256"])
        self.assertTrue(checked["passed"])
