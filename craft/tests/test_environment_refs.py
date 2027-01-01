"""Run under THRUM_OFFLINE=1. Use only a temporary studio and a temporary game."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["THRUM_OFFLINE"] = "1"

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, PngImagePlugin

from thrum_pipeline.playground.server import create_app
from thrum_pipeline.playground.storage import PlaygroundStore
from thrum_pipeline.reference_studio.brief import PRESETS
from thrum_pipeline.reference_studio.__main__ import main
from thrum_pipeline.reference_studio.routes import link_library, mount_references


def picture(blank=False):
    image = Image.new("RGB", (192, 128), (38, 40, 43))
    if not blank:
        ImageDraw.Draw(image).polygon([(0, 98), (96, 20), (191, 100)], "#c59a72")
    output = io.BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Comment", "private camera metadata")
    image.save(output, format="PNG", pnginfo=metadata)
    return output.getvalue()


class ReferencePacks(unittest.TestCase):
    api = "/api/references"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.workspace = self.root / "author"
        self.game = self.root / "game"
        self.game.mkdir()
        app = create_app(store=PlaygroundStore(self.root / "characters"))
        self.store = mount_references(app, self.workspace, self.game)
        link_library(app)
        self.client = TestClient(app, headers={"X-Thrum-Reference": "1"})
        self.addCleanup(self.client.close)
        self.plan = dict(id="harbour", title="Harbour market", archetype="district", intent="Follow the stepped path")
        self.path = self.api + "/harbour"

    def create(self):
        response = self.client.post(self.api, json=self.plan)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["revision"], 0)

    def upload(self, slot="hero", revision=0, raw=None):
        return self.client.post(self.path + "/views/" + slot,
                                files={"file": ("untrusted-name.jpg", raw if raw is not None else picture())},
                                data={"revision": revision, "origin": "Sketch"})

    def test_existing_character_library_and_scoped_studio(self):
        result = self.client.get("/characters")
        self.assertIn('id="libraryNewCharBtn"', result.text)
        self.assertIn('href="/references"', result.text)
        self.assertEqual(self.client.get("/api/projects").json(), {"projects": []})
        for item in ["", "/studio.js", "/compare.js", "/studio.css"]:
            page = self.client.get("/references" + item)
            self.assertEqual(page.status_code, 200)
            self.assertEqual(page.headers["cache-control"], "no-store")
        self.assertEqual(self.client.get(self.api).json()["presets"], PRESETS)
        for key, preset in PRESETS.items():
            slots = [slot for slot, _, _ in preset["slots"]]
            self.assertEqual(len(slots), len(set(slots)))
            self.assertIn("hero", slots)
            result = self.client.post(self.api, json={**self.plan, "id": key, "archetype": key})
            self.assertEqual(result.status_code, 200)
        self.assertEqual(self.client.get("/api/projects").json(), {"projects": []})

    def test_default_offline_entry_mounts_on_loopback_5210_without_watching_files(self):
        argv = ["reference_studio", "--workspace", str(self.workspace), "--game", str(self.game)]
        with patch.object(sys, "argv", argv), patch("uvicorn.run") as bind:
            main()
            bind.assert_called_once()
            self.assertEqual(bind.call_args.kwargs, {"host": "127.0.0.1", "port": 5210})
            app, = bind.call_args.args
            self.assertEqual(app.state.reference_store.workspace, self.workspace.resolve())
            with TestClient(app) as session:
                self.assertIn('href="/references"', session.get("/characters").text)
                self.assertEqual(session.get("/api/projects").json(), {"projects": []})
                self.assertEqual(session.get(self.api).json()["game"], self.game.name)
                self.assertEqual(session.get("/references").status_code, 200)

    def test_lock_retains_labels_and_scale_and_exports_exactly_the_approved_bytes(self):
        self.create()
        raw = picture()
        self.assertEqual(self.upload().status_code, 200)
        data = self.upload("frontage", 1).json()
        self.assertEqual([v["slot"] for v in data["views"]], ["hero", "frontage"])
        label = dict(label="Arrival", origin="Sketch", role="scale", notes="Keep the sill", span_m=6.4)
        constraints = dict(size_m=[6.4, 8, 5.6], clearance_m=1.35, placement="On the quay", avoid="Blocking the quay")
        edit = dict(revision=2, title="Quay market", intent="Warm shophouses", labels={"hero": label},
                    constraints=constraints)
        self.assertEqual(self.client.put(self.path, json=edit).status_code, 200)
        self.assertEqual(self.client.post(self.path + "/export", json={"revision": 3}).status_code, 409)
        receipt = self.client.post(self.path + "/lock", json={"revision": 3}).json()
        self.assertEqual(receipt["path"], "refs/harbour/manifest.json")
        source = self.workspace / receipt["path"]
        self.assertEqual(receipt["manifest_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
        manifest = json.loads(source.read_text())
        self.assertTrue(manifest["locked"])
        self.assertEqual(manifest["constraints"], constraints)
        self.assertEqual(manifest["views"][0]["span_m"], 6.4)
        self.assertEqual(manifest["views"][0]["source_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertIn("Short edge below 512 px", manifest["views"][0]["audit"]["warnings"])
        self.assertNotIn("revision", manifest)
        self.assertNotIn(str(self.root), source.read_text())
        self.assertNotIn(b"private camera metadata", (source.parent / "hero.png").read_bytes())
        self.assertEqual(self.client.get(self.path + "/views/hero").content, (source.parent / "hero.png").read_bytes())
        for _ in range(2):
            exported = self.client.post(self.path + "/export", json={"revision": 3}).json()
            target = self.game / exported["path"]
            self.assertEqual(source.read_bytes(), target.read_bytes())
            for name, digest in manifest["files"].items():
                self.assertEqual(hashlib.sha256((target.parent / name).read_bytes()).hexdigest(), digest)
        self.assertEqual(self.upload(revision=3).status_code, 409)
        self.assertEqual(self.client.delete(self.path + "/views/hero", params={"revision": 3}).status_code, 422)
        self.assertEqual(self.client.post(self.path + "/fork", json=dict(revision=3, id="market", title="New version")).status_code, 200)
        self.assertEqual(self.client.request("DELETE", self.api + "/market/views/hero", json={"revision": 0}).status_code, 200)
        self.assertEqual(len(self.client.get(self.path).json()["views"]), 2)
        (target.parent / "hero.png").write_bytes(b"edited")
        self.assertEqual(self.client.post(self.path + "/export", json={"revision": 3}).status_code, 409)
        self.assertEqual((target.parent / "hero.png").read_bytes(), b"edited")

    def test_unknown_slots_stale_tabs_empty_images_and_damage_are_blocked(self):
        self.create()
        self.assertEqual(self.client.post(self.path + "/lock", json={"revision": 0}).status_code, 400)
        for raw in [picture(blank=True), b"malformed"]:
            self.assertEqual(self.upload(raw=raw).status_code, 400)
        self.assertEqual(self.upload("missing").status_code, 400)
        good = self.upload().json()
        self.assertEqual(self.upload(revision=0).status_code, 409)
        original = self.workspace / "reference-drafts" / "harbour" / (good["views"][0]["sha256"] + ".png")
        original.write_bytes(b"modified")
        self.assertEqual(self.client.post(self.path + "/lock", json={"revision": 1}).status_code, 409)
        self.assertFalse((self.workspace / "refs" / "harbour").exists())

    def test_origins_ids_and_destination_paths_are_constrained(self):
        self.assertEqual(self.client.get(self.api, headers={"Origin": "https://unrelated.invalid"}).status_code, 403)
        self.assertEqual(self.client.get(self.api, headers={"Host": "unrelated.invalid"}).status_code, 403)
        for value in ["../other", "street/block", "other.json", "/private"]:
            self.assertEqual(self.client.post(self.api, json={**self.plan, "id": value}).status_code, 422)
        self.assertEqual(self.client.post(self.api, json={**self.plan, "out": "another-folder"}).status_code, 422)
        self.create()
        self.assertEqual(self.upload().status_code, 200)
        self.assertEqual(self.client.post(self.path + "/lock", json={"revision": 1}).status_code, 200)
        out = self.root / "unrelated"
        out.mkdir()
        (self.game / "world").symlink_to(out, target_is_directory=True)
        self.assertEqual(self.client.post(self.path + "/export", json={"revision": 1}).status_code, 400)
        self.assertEqual(list(out.iterdir()), [])
