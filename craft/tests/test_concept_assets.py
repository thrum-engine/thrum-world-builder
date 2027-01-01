"""Private image to runtime through the same file, cache, pack and mount as the CLI."""
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image, ImageDraw

from thrum_pipeline.asset.concepts.api import Task
from thrum_pipeline.asset.concepts.cache import archive
from thrum_pipeline.asset.concepts.recipe import builder, families, load
from thrum_pipeline.asset.concepts.release import Approval, prepare as release
from thrum_pipeline.asset.concepts.review import measure
from thrum_pipeline.asset.concepts.sources import read_source
from thrum_pipeline.asset.concepts.turned.caps import observed
from thrum_pipeline.asset.concepts.turned.measure import solve
from thrum_pipeline.asset.concepts.turned.mesh import rings, turn
from thrum_pipeline.asset.concepts.workflow import make
from thrum_pipeline.receipts import sha256_file
from thrum_pipeline.reference_studio.brief import NewBrief
from thrum_pipeline.reference_studio.store import ReferenceStore


def pot(color="#983916", *, hole=False, ratio=1):
    image = Image.new("RGBA", (420, 400))
    profile = [(62, 33), (62, 71), (48, 71), (48, 124),
               (126, 181), (137, 206), (137, 262), (90, 361)]
    edge = [(210+round(r*ratio), y) for r, y in profile]
    draw = ImageDraw.Draw(image)
    draw.polygon([*edge, *((420-x, y) for x,y in reversed(edge))], fill=color)
    draw.rectangle((82,214,338,227), fill="#e1ae6d")
    if hole:
        draw.ellipse((140,180,244,279), fill=(0,0,0,0))
    return image


def png(image):
    file = BytesIO()
    image.save(file, "PNG")
    return file.getvalue()


class ConceptCase(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = root = Path(temporary.name)
        self.game = root / "game"
        self.game.mkdir()
        (self.game / "grove.json").write_text("{}")
        self.photo = root / "pot.png"
        pot().save(self.photo)
        self.spec = root / "jar.json"
        self.job = root / "work"
        self.base = dict(schema=1, id="jar", family="turned", span_m=.41, source="pot.png",
                         options=dict(material="glaze", texture=256, hollow=True))
        self.spec.write_text(json.dumps(self.base))

    def test_strict_declarations_and_local_sources(self):
        self.assertIn("options", families("turned")["families"]["turned"])
        self.assertNotIn("options", families()["families"]["turned"])
        with self.assertRaises(ValueError):
            builder("../user_plugin")
        self.assertEqual(make(self.spec, self.job, stage="plan")["calls"], 0)
        self.assertFalse(self.job.exists())
        with self.assertRaisesRegex(ValueError, "inside"):
            make(self.spec, self.job, stage="plan", root=self.game)
        for override in [dict(options={"style": "guess"}), dict(options={"texture": 8192}),
                         dict(span_m=-1), dict(extra=2), dict(sha256="0"*64)]:
            self.spec.write_text(json.dumps(self.base | override))
            with self.assertRaises(ValueError):
                make(self.spec, self.job, stage="plan")

    def test_reference_lock_contains_more_than_the_fit_may_see(self):
        store = ReferenceStore(self.root/"drafts", self.game)
        d = store.create(NewBrief(id="jar", archetype="prop", title="Slipware", intent="A blue and red vessel"))
        for slot, picture in [("isolated", pot()), ("back", pot("#2562a2")), ("hero", pot("#72ab16"))]:
            d = store.upload("jar",d["revision"],slot,png(picture),"Sketch")
        store.lock("jar",d["revision"])
        pack = store.export("jar",d["revision"])
        spec = self.game/"jar.json"
        spec.write_text(json.dumps(self.base | dict(source="world/refs/jar", use=["back"],
                                                     sha256=pack["manifest_sha256"])))
        req, plugin = load(spec)
        source = read_source(spec,req,plugin,self.game)
        self.assertTrue(source.record["locked"])
        task = source.task(req,self.job)
        self.assertEqual(list(task.views), ["back"])
        self.assertEqual(len(list(self.job.glob("*.png"))), 2)
        self.assertAlmostEqual(solve(task,self.job)["observations"]["back_delta_p90"],0)
        (self.game/"world/refs/jar/back.png").write_bytes(png(pot()))
        with self.assertRaisesRegex(ValueError, "Changed reference"):
            read_source(spec,req,plugin,self.game)

    def test_manufactured_meshes_are_closed_oriented_and_do_not_smear_caps(self):
        import trimesh
        for hollow in (True,False):
            task = Task("vase", self.photo, span_m=.41, options={"hollow":hollow})
            fit = solve(task,self.root)
            feet = []
            for tier,n in enumerate((80,40,20)):
                route,metrics = rings(fit,tier)
                data,faces = turn(route,n)
                feet.append(metrics["seating_radius_m"])
                mesh = trimesh.Trimesh(data["POSITION"],faces,process=False)
                mesh.merge_vertices(merge_tex=True, merge_norm=True)
                self.assertTrue(mesh.is_volume)
                self.assertAlmostEqual(float(mesh.bounds[0,1]),0)
                self.assertAlmostEqual(float(mesh.bounds[1,1]),fit["height_m"],places=5)
                tangent = data["TANGENT"][:,:3]
                np.testing.assert_allclose((tangent*data["NORMAL"]).sum(axis=1),0,atol=.00001)
                uv = data["TEXCOORD_0"][faces]
                self.assertTrue(((uv>0)&(uv<1)).all())
                self.assertTrue(np.all((uv[:,:,0]>.75).sum(axis=1)%3==0))
                # Every triangle on a cap must have non-zero planar UV area.
                caps = uv[uv[:,0,0]>.75]
                self.assertGreater(len(caps),n)
                u,v = caps[:,1]-caps[:,0],caps[:,2]-caps[:,0]
                self.assertGreater(np.min(abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])),0)
            self.assertEqual(len(set(feet)),1)

    def test_bad_premises_fail_before_baking(self):
        task = Task("vase", self.photo, span_m=.41)
        with self.assertRaisesRegex(ValueError,"metric scale"):
            solve(replace(task,span_m=None),self.root)
        with self.assertRaisesRegex(ValueError,"closes"):
            solve(replace(task,options=dict(hollow=True,wall_m=.11)),self.root)
        other = self.root/"back.png"
        pot(ratio=1.35).save(other)
        with self.assertRaisesRegex(ValueError,"opposed"):
            solve(replace(task,views=dict(back=other)),self.root)
        pot(hole=True).save(other)
        with self.assertRaisesRegex(ValueError,"voids"):
            solve(replace(task,primary=other),self.root)
        with self.assertRaisesRegex(ValueError,"circular"):
            observed(self.photo,128)

    def test_build_cache_cost_gate_and_verified_private_mount(self):
        # A real subprocess uses the same Blender wheel and Khronos validator as the CLI.
        first = make(self.spec,self.job,stage="build",mount=self.game)
        self.assertTrue(first["passed"])
        self.assertEqual(first["models"],3)
        dest = self.game/first["mounted"]["folder"]
        self.assertEqual(sha256_file(dest/"manifest.json"),first["sha256"])
        self.assertEqual(json.loads((dest/"manifest.json").read_bytes())["license"],"reference-only")
        self.assertFalse(any(p.suffix in (".png",".blend") for p in dest.iterdir()))
        self.spec.write_text(json.dumps(self.base | dict(budget={"triangles":2})))
        second = make(self.spec,self.job,stage="verify",mount=self.game)
        self.assertFalse(second["passed"])
        self.assertNotIn("mounted",second)
        self.assertTrue(all(v["reused"] for v in second["cache"].values()))
        self.assertEqual(second["sha256"],first["sha256"])
        self.spec.write_text(json.dumps(self.base))
        (dest/first["entry"]).write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError,"changed"):
            make(self.spec,self.job,stage="build",mount=self.game)
        self.assertEqual((dest/first["entry"]).read_bytes(),b"edited")

    def test_release_does_not_promote_a_user_upload_or_a_stale_approval(self):
        settings = {"size": 128, "samples": 1}
        draft = release(self.spec, self.job, **settings)
        self.assertFalse(draft["approved"])
        review = draft["reviewed"]
        self.assertEqual(set(review["files"]), {"jar-near.glb", "jar-street.glb", "jar-distant.glb",
                                                 "scene.json", "preview.png"})
        record = dict(schema=1, decision="approved", license="MIT", label="Jar", version="1.0.0",
                      biome="props", source="Test control made from a local upload",
                      rebuild="Reproduce with test_concept_assets.py", stock={}, reviewed=review)
        approval, dest = self.root/"approval.json", self.root/"release"
        for message, changed in (
            ("stock or original", record),
            ("different source", {**record, "reviewed": {**review, "source_sha256": "0"*64}}),
            ("different source", {**record, "reviewed": {**review, "files": {}}}),
            ("Unreviewed source", {**record, "stock": {"bark": "0"*64}}),
        ):
            approval.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, message):
                release(self.spec, self.job, approval=approval, dest=dest, **settings)
            self.assertFalse(dest.exists())
        with self.assertRaisesRegex(ValueError, "both"):
            release(self.spec, self.job, dest=dest, **settings)

    def test_offline_examples_account_for_every_source(self):
        records = Path(__file__).resolve().parents[1] / "examples/concepts/releases"
        for path in records.glob("*.json"):
            if path.name == "originals.json":
                continue
            with self.subTest(path=path.name):
                entry = Approval.model_validate_json(path.read_bytes())
                entry.check_inputs()
                self.assertEqual(path.stem, entry.reviewed.id)
                self.assertIn("preview.png", entry.reviewed.files)

    def test_archive_fails_closed_and_keeps_user_edits(self):
        def build(folder):
            (folder/"out").write_text("one")
            return {"score":1}
        first = archive(self.job,{"limit":3},build)
        self.assertTrue(archive(self.job,{"limit":3}).cached)
        (first.path/"out").write_text("two")
        with self.assertRaisesRegex(ValueError,"Changed files"):
            archive(self.job,{"limit":3},build)
        with self.assertRaisesRegex(ValueError,"No matching"):
            archive(self.job,{"limit":4})
        self.assertEqual((first.path/"out").read_text(),"two")

    def test_silhouette_does_not_fit_away_wrong_aspect_or_chase_a_faint_fringe(self):
        a = pot().getchannel("A")
        b = a.copy()
        b.putpixel((1,1),2)
        self.assertEqual(measure(a,b,256,self.root)["front_iou"],1)
        self.assertLess(measure(a,a.resize((300,400)),256,self.root)["front_iou"],.85)
