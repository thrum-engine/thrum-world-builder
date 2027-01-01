"""Offline unit & API tests for the Thrum Character Creation Playground."""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

os.environ["THRUM_OFFLINE"] = "1"

from thrum_pipeline.playground.models import VIEWS_10
from thrum_pipeline.playground.prompt_engine import ReferenceBinding, compile_prompt
from thrum_pipeline.playground.providers import MiniMaxH3RunPodProvider
from thrum_pipeline.playground.server import create_app
from thrum_pipeline.playground.storage import PlaygroundStore


def _make_png_bytes(size=(128, 128), color=(140, 95, 75)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class PlaygroundTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = PlaygroundStore(Path(self.tmp.name) / "playground")
        self.app = create_app(store=self.store)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _wait_job(self, job_id: str, timeout: float = 15.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            r = self.client.get(f"/api/jobs/{job_id}")
            self.assertEqual(r.status_code, 200)
            job = r.json()["job"]
            if job["status"] in ("done", "error"):
                return job
            time.sleep(0.05)
        self.fail(f"Job {job_id} timed out")

    def test_holdout_protection(self) -> None:
        for holdout in ("sanaa", "lev"):
            r = self.client.post("/api/projects", json={"title": holdout.title(), "char_id": holdout})
            self.assertEqual(r.status_code, 400)
            self.assertIn("holdout", r.json()["detail"].lower())

    def test_prompt_compiler_h3_vs_nano_banana(self) -> None:
        proj = self.store.create("Nadia", preset_id="mara_inspired")
        bindings = [
            ReferenceBinding(role="anchor_front", label="Front Anchor", path="/tmp/front.png"),
            ReferenceBinding(role="anchor_west", label="West Anchor", path="/tmp/west.png"),
            ReferenceBinding(role="face", label="Portrait Ref", path="/tmp/face.png"),
            ReferenceBinding(role="pose_guide", label="Front-L Guide", path="/tmp/mono_front_west.png"),
        ]
        h3 = compile_prompt(
            proj,
            stage="turnaround",
            view_id="front_west",
            provider_id="minimax_h3",
            coverage_mode="unobstructed_anatomy",
            reference_bindings=bindings,
            supports_native_negative=False,
        )
        self.assertEqual(h3.provider_style, "minimax_h3")
        self.assertIn("<Picture 1>", h3.positive)
        self.assertIn("<Subject 1>", h3.positive)
        self.assertIn("<Subject 2>", h3.positive)
        self.assertIn("halfway between the two anchor angles (front and west)", h3.positive)
        self.assertIn("bald hairless scalp", h3.positive)
        self.assertIn("Both eyes are open", h3.positive)
        # Photorealism guardrails: no CFG=1.0 woven negatives, no "photorealistic" / "pores" poison words
        self.assertNotIn("Strictly avoid:", h3.positive)
        self.assertNotIn("photorealistic", h3.positive.lower())
        self.assertNotIn("skin pores", h3.positive.lower())
        self.assertIn("85 mm lens at f/8", h3.positive)

        nb = compile_prompt(
            proj,
            stage="turnaround",
            view_id="front_west",
            provider_id="nano_banana",
            coverage_mode="unobstructed_anatomy",
            reference_bindings=bindings,
            supports_native_negative=False,
        )
        self.assertEqual(nb.provider_style, "nano_banana")
        self.assertIn("Image 1", nb.positive)
        # Restricted hosted models auto-substitute cobalt-blue pigment stand-in when bare anatomy is requested
        self.assertIn("cobalt-blue feathered", nb.positive)
        self.assertTrue(any("cobalt pigment stand-in" in w for w in nb.warnings))
        self.assertIn("Strictly avoid:", nb.positive)

        custom = compile_prompt(
            proj,
            stage="explore",
            framing="portrait",
            provider_id="custom_http",
            supports_native_negative=True,
        )
        self.assertTrue(bool(custom.negative))
        self.assertNotIn("Strictly avoid:", custom.positive)

    def test_minimax_h3_graph_builder_and_lanczos_supersampling(self) -> None:
        prov = MiniMaxH3RunPodProvider()
        caps = prov.capabilities()
        self.assertEqual(caps.max_references, 6)
        # Draft meets H3's 16.6 MP realism floor with 0.5x Lanczos supersampling; Confirm 28.4 MP; Master 47.6 MP
        self.assertEqual(caps.quality_presets["draft"]["full_body"], [1664, 2496])
        self.assertEqual(caps.quality_presets["draft"]["downscale_factor"], 1.0)
        self.assertEqual(caps.quality_presets["confirm"]["full_body"], [3328, 4992])
        self.assertEqual(caps.quality_presets["confirm"]["downscale_factor"], 0.5)
        self.assertEqual(caps.quality_presets["master"]["full_body"], [5632, 8448])
        self.assertEqual(caps.quality_presets["master"]["downscale_factor"], 0.5)

        graph = prov._build_api_graph(
            prompt_text="Test prompt",
            uploaded_names=["front.png", "west.png", "face.png", "mono_front_west.png"],
            width=3328,
            height=4992,
            seed=4242,
            steps=8,
            sampler_kind="lcm",
            s_noise=1.1,
            s_noise_end=0.9,
            scheduler="bong_tangent",
        )
        cond = graph["20"]
        self.assertEqual(cond["class_type"], "MiniMaxH3ImageConditioning")
        for idx in range(1, 5):
            self.assertIn(f"images.image_{idx}", cond["inputs"])
        self.assertEqual(graph["21"]["inputs"]["noise_seed"], 4242)
        self.assertEqual(graph["23"]["class_type"], "SamplerLCM")
        self.assertEqual(graph["23"]["inputs"]["s_noise_end"], 0.9)
        self.assertEqual(graph["24"]["inputs"]["scheduler"], "bong_tangent")
        self.assertEqual(graph["24"]["inputs"]["steps"], 8)

        # Verify deterministic 0.5x Lanczos downscale helper
        raw_png = _make_png_bytes(size=(512, 768))
        out_png, ow, oh, nw, nh = prov._maybe_lanczos_downscale(raw_png, 0.5)
        self.assertEqual((nw, nh), (512, 768))
        self.assertEqual((ow, oh), (256, 384))
        with Image.open(io.BytesIO(out_png)) as im:
            self.assertEqual(im.size, (256, 384))

        # Native mode (factor=1.0) returns original dimensions untouched
        _, ow2, oh2, nw2, nh2 = prov._maybe_lanczos_downscale(raw_png, 1.0)
        self.assertEqual((ow2, oh2), (512, 768))
        self.assertEqual((nw2, nh2), (512, 768))

    def test_h3_reference_ordering_puts_identity_before_pose_guide(self) -> None:
        from thrum_pipeline.playground.server import resolve_reference_bindings

        proj = self.store.create("Mara Order", preset_id="mara_inspired")
        # Upload a face reference and save a fake hero front generation
        self.store.add_reference(proj.id, _make_png_bytes(), "face.png", role="face", label="Mara Portrait")
        rel, digest, w, h = self.store.save_generation_image(
            proj.id, "gen-hero1", "confirm", "front", _make_png_bytes(), receipt={"id": "gen-hero1"}
        )
        proj = self.store.load(proj.id)
        from thrum_pipeline.playground.models import GenerationRecord

        proj.generations.append(
            GenerationRecord(
                id="gen-hero1",
                character_id=proj.id,
                stage="confirm",
                framing="full_body",
                view="front",
                provider="minimax_h3",
                model="minimax-h3-image-int8",
                seed=12345,
                seed_locked=True,
                width=w,
                height=h,
                quality_tier="confirm",
                prompt="",
                negative_prompt="",
                compiled_prompt="",
                pose_preset="makehuman_forward_w",
                coverage_mode="unobstructed_anatomy",
                look_id=None,
                reference_ids=[],
                guide_used=None,
                image_relpath=rel,
                sha256=digest,
            )
        )
        proj.hero_front_id = "gen-hero1"
        self.store.save(proj)

        h3_bindings, _, _ = resolve_reference_bindings(
            self.store,
            proj,
            stage="turnaround",
            view_id="west",
            provider_id="minimax_h3",
            pose_preset="makehuman_forward_w",
            guide_style="mono",
            use_pose_guide=True,
        )
        roles = [b.role for b in h3_bindings]
        self.assertEqual(roles[0], "anchor_front")
        self.assertIn("face", roles)
        if "pose_guide" in roles:
            self.assertEqual(roles[-1], "pose_guide")

        # Pitched views (above/below) omit direct-eye-contact face close-up when full-body anchor exists,
        # and use image-space downcast-eye wording on above + invisible glass floor soles/under-chin on below.
        for pitched_view in ("above", "below"):
            pb, _, _ = resolve_reference_bindings(
                self.store,
                proj,
                stage="turnaround",
                view_id=pitched_view,
                provider_id="minimax_h3",
                pose_preset="makehuman_forward_w",
                guide_style="mono",
                use_pose_guide=True,
            )
            proles = [b.role for b in pb]
            self.assertEqual(proles[0], "anchor_front")
            self.assertNotIn("face", proles)

        above_p = compile_prompt(
            proj,
            stage="turnaround",
            view_id="above",
            provider_id="minimax_h3",
            coverage_mode="unobstructed_anatomy",
            custom_positive="29-year-old woman, calm amber-brown eyes with lifelike wet corneas",
            reference_bindings=[
                ReferenceBinding(role="anchor_front", label="Front", path="/tmp/front.png"),
                ReferenceBinding(role="pose_guide", label="Above Guide", path="/tmp/mono_above.png"),
            ],
            supports_native_negative=False,
        )
        self.assertIn("cast downward toward the lower edge", above_p.positive)
        self.assertNotIn("amber-brown eyes", above_p.positive.lower())
        self.assertNotIn("wet corneas", above_p.positive.lower())
        self.assertNotIn("visible irises", above_p.positive.lower())
        self.assertNotIn("gazing straight ahead", above_p.positive.lower())
        self.assertNotIn("camera level at waist height", above_p.positive.lower())

        bw_p = compile_prompt(
            proj,
            stage="turnaround",
            view_id="back_west",
            provider_id="minimax_h3",
            coverage_mode="unobstructed_anatomy",
            custom_positive="29-year-old woman, calm amber-brown eyes with lifelike wet corneas, full sculpted lips",
            reference_bindings=[
                ReferenceBinding(role="anchor_back", label="Back", path="/tmp/back.png"),
                ReferenceBinding(role="anchor_west", label="West", path="/tmp/west.png"),
                ReferenceBinding(role="pose_guide", label="Back-L Guide", path="/tmp/mono_back_west.png"),
            ],
            supports_native_negative=False,
        )
        self.assertIn("face is turned completely away out of view", bw_p.positive)
        self.assertNotIn("facing straight forward", bw_p.positive.lower())
        self.assertNotIn("amber-brown eyes", bw_p.positive.lower())
        self.assertNotIn("sculpted lips", bw_p.positive.lower())
        self.assertNotIn("bust", bw_p.positive.lower())

        below_p = compile_prompt(
            proj,
            stage="turnaround",
            view_id="below",
            provider_id="minimax_h3",
            coverage_mode="unobstructed_anatomy",
            reference_bindings=[
                ReferenceBinding(role="anchor_front", label="Front", path="/tmp/front.png"),
                ReferenceBinding(role="pose_guide", label="Below Guide", path="/tmp/mono_below.png"),
            ],
            supports_native_negative=False,
        )
        self.assertIn("invisible horizontal plane", below_p.positive)
        self.assertIn("flat bare soles", below_p.positive)
        self.assertIn("underside of her chin", below_p.positive)
        self.assertIn("symmetrical wrap-around diffuse", below_p.positive)
        self.assertNotIn("softboxes", below_p.positive.lower())
        self.assertNotIn("glass floor plate", below_p.positive.lower())
        self.assertNotIn("visible irises", below_p.positive.lower())

    def test_end_to_end_character_journey(self) -> None:
        # 1. Bootstrap
        boot = self.client.get("/api/bootstrap")
        self.assertEqual(boot.status_code, 200)
        bdata = boot.json()
        self.assertEqual(len(bdata["views_10"]), 10)
        self.assertGreaterEqual(len(bdata["providers"]), 5)

        # 2. Create character project
        cr = self.client.post("/api/projects", json={"title": "Kira Test", "preset_id": "ren_inspired"})
        self.assertEqual(cr.status_code, 200)
        cid = cr.json()["id"]

        # Switch to offline Studio Simulator
        up = self.client.put(f"/api/projects/{cid}", json={"active_provider": "mock_studio", "seed": 7777, "seed_locked": True})
        self.assertEqual(up.status_code, 200)

        # 3. Upload a face reference image
        ref_r = self.client.post(
            f"/api/projects/{cid}/references",
            files={"file": ("face_ref.png", _make_png_bytes(), "image/png")},
            data={"role": "face", "label": "Casting Face"},
        )
        self.assertEqual(ref_r.status_code, 200)
        self.assertEqual(ref_r.json()["role"], "face")

        # 4. Stage 1: Explore 4x fast draft grid
        g1 = self.client.post(
            f"/api/projects/{cid}/generate",
            json={"stage": "explore", "framing": "portrait", "count": 4, "quality_tier": "draft"},
        )
        self.assertEqual(g1.status_code, 200)
        job1 = self._wait_job(g1.json()["job"]["id"])
        self.assertEqual(job1["status"], "done")
        self.assertEqual(len(job1["generated_ids"]), 4)
        winner_id = job1["generated_ids"][1]

        # 5. Stage 2: High-Res Confirm & Lock Hero Front
        g2 = self.client.post(
            f"/api/projects/{cid}/generate",
            json={
                "stage": "confirm",
                "framing": "full_body",
                "count": 1,
                "quality_tier": "confirm",
                "parent_id": winner_id,
                "seed": 7778,
                "seed_locked": True,
            },
        )
        job2 = self._wait_job(g2.json()["job"]["id"])
        self.assertEqual(len(job2["generated_ids"]), 1)
        hero_id = job2["generated_ids"][0]
        pin = self.client.patch(f"/api/projects/{cid}/generations/{hero_id}", json={"pin_hero_front": True, "starred": True})
        self.assertEqual(pin.status_code, 200)
        self.assertEqual(pin.json()["hero_front_id"], hero_id)

        # 6. Stage 3: Create & Render Wardrobe/Hair Look
        lk = self.client.post(
            f"/api/projects/{cid}/looks",
            json={
                "name": "Copper Bob & Linen",
                "hair_style": "short choppy bob",
                "hair_color": "copper auburn",
                "outfit": "sand linen field jacket and dark trousers",
            },
        )
        self.assertEqual(lk.status_code, 200)
        look_id = lk.json()["id"]
        g3 = self.client.post(
            f"/api/projects/{cid}/generate",
            json={"stage": "wardrobe", "framing": "full_body", "count": 1, "quality_tier": "draft", "look_id": look_id},
        )
        job3 = self._wait_job(g3.json()["job"]["id"])
        self.assertEqual(job3["status"], "done")

        # 7. Stage 4: Full 10-Point Hairless Rotation (auto Wave 1 -> Wave 2)
        g4 = self.client.post(
            f"/api/projects/{cid}/generate",
            json={
                "stage": "turnaround",
                "framing": "full_body",
                "views": [v.id for v in VIEWS_10],
                "quality_tier": "draft",
                "coverage_mode": "feathered_blue_pigment",
            },
        )
        job4 = self._wait_job(g4.json()["job"]["id"], timeout=30.0)
        self.assertEqual(job4["status"], "done")
        self.assertEqual(len(job4["generated_ids"]), 10)

        proj_after = self.client.get(f"/api/projects/{cid}").json()
        self.assertEqual(len(proj_after["turnaround_slots"]), 10)

        # 8. Predict Normal & Depth Maps for front & west
        gm = self.client.post(f"/api/projects/{cid}/maps", json={"views": ["front", "west"], "provider_id": "mock_studio"})
        jobm = self._wait_job(gm.json()["job"]["id"])
        self.assertEqual(jobm["status"], "done")

        # 9. Stage 5: Export 3D Sculpt Package (redirected into temp dir for test hygiene)
        import thrum_pipeline.playground.storage as st_mod

        orig_out = st_mod.SCULPT_READY_ROOT
        st_mod.SCULPT_READY_ROOT = Path(self.tmp.name) / "sculpt-ready"
        try:
            exp = self.client.post(f"/api/projects/{cid}/export-sculpt")
            self.assertEqual(exp.status_code, 200)
            manifest = exp.json()
            self.assertEqual(manifest["views_completed"], 10)
            out_dir = st_mod.SCULPT_READY_ROOT / cid
            self.assertTrue((out_dir / "cameras.json").is_file())
            self.assertTrue((out_dir / "recipe.json").is_file())
            self.assertTrue((out_dir / "views" / "front.png").is_file())
            self.assertTrue((out_dir / "maps" / "front_normal.png").is_file())
            self.assertTrue((out_dir / "maps" / "front_depth.png").is_file())
        finally:
            st_mod.SCULPT_READY_ROOT = orig_out

    def test_runpod_endpoints_offline_and_pod_summary(self) -> None:
        from datetime import datetime, timezone
        from thrum_pipeline.playground.runpod_client import _summarize_pod

        # Verify offline overview & GPU catalog return structured data without network calls
        ov = self.client.get("/api/runpod/overview")
        self.assertEqual(ov.status_code, 200)
        ovd = ov.json()
        self.assertIn("spend_rate", ovd)
        self.assertIn("tunnel", ovd)
        self.assertIn("bootstrap", ovd)

        cat = self.client.get("/api/runpod/catalog")
        self.assertEqual(cat.status_code, 200)
        gpus = cat.json()["gpus"]
        self.assertTrue(any(g["id"] == "NVIDIA A40" for g in gpus))

        # Verify pod session cost & remaining lease computation
        now = datetime(2026, 12, 27, 16, 0, 0, tzinfo=timezone.utc)
        summary = _summarize_pod(
            {
                "id": "pod123",
                "name": "thrum-h3-test",
                "status": "RUNNING",
                "actions": ["stop", "terminate"],
                "gpu": {"id": "NVIDIA A40", "count": 1, "memory": 48},
                "cost": 0.59,
                "disk": 180,
                "dataCenterId": "CA-MTL-1",
                "startedAt": "2026-12-27T15:30:00Z",
                "stopAt": "2026-12-27T16:30:00Z",
                "ssh": {"direct": {"host": "1.2.3.4", "port": 22022}},
            },
            now,
        )
        self.assertEqual(summary["elapsed_min"], 30.0)
        self.assertEqual(summary["remaining_min"], 30.0)
        self.assertTrue(summary["ssh_ready"])
        self.assertGreater(summary["est_session_usd"], 0.29)

        # Verify GPU approval tiers and explicit-approval guard
        from thrum_pipeline.playground.runpod_client import classify_gpu_approval, create_h3_pod

        self.assertEqual(classify_gpu_approval("NVIDIA A40")["policy"], "auto")
        self.assertEqual(classify_gpu_approval("NVIDIA A100 80GB PCIe")["policy"], "auto_burst")
        self.assertEqual(classify_gpu_approval("NVIDIA H100 80GB HBM3")["policy"], "explicit")
        self.assertEqual(classify_gpu_approval("NVIDIA B200")["policy"], "explicit")
        with self.assertRaises(ValueError):
            create_h3_pod(gpu_id="NVIDIA H100 80GB HBM3", confirm_explicit_gpu=False)

    def test_blank_slate_prompt_first_flows_into_10pt_turnaround(self) -> None:
        cr = self.client.post("/api/projects", json={"title": "Nadia Blank"})
        self.assertEqual(cr.status_code, 200)
        proj_dict = cr.json()
        cid = proj_dict["id"]
        # Blank slate has zero pre-baked looks and empty prompt/traits
        self.assertEqual(proj_dict["looks"], [])
        self.assertEqual(proj_dict["positive_template"], "")
        self.assertEqual(proj_dict["dna"]["ancestry_complexion"], "")

        # User writes a freeform concept prompt without touching any Variables form
        my_prompt = "34-year-old Scottish sailor, weathered copper freckles, sharp green eyes, dark knit wool sweater"
        self.client.put(f"/api/projects/{cid}", json={"positive_template": my_prompt})

        # Explore compile leads with user's exact prompt
        c1 = self.client.post(
            f"/api/projects/{cid}/compile-prompt",
            json={"stage": "explore", "framing": "portrait", "provider_id": "nano_banana"},
        ).json()
        self.assertTrue(c1["positive"].startswith(my_prompt))

        # 10-Point Hairless Turnaround automatically wires the landed prompt + sculpt coverage
        c4 = self.client.post(
            f"/api/projects/{cid}/compile-prompt",
            json={
                "stage": "turnaround",
                "framing": "full_body",
                "view_id": "front_west",
                "provider_id": "minimax_h3",
                "coverage_mode": "unobstructed_anatomy",
            },
        ).json()
        self.assertIn(my_prompt, c4["positive"])
        self.assertIn("bald hairless scalp", c4["positive"])
        self.assertIn("front three-quarter (+45 degree)", c4["positive"])


    def test_reference_audit_gate_blocks_without_override(self) -> None:
        import numpy as np
        from thrum_pipeline.playground.models import GenerationRecord
        from thrum_pipeline.playground.reference_audit import audit_view_image
        from thrum_pipeline.playground.turnaround_check import (
            _measure_body_widths_from_mask_and_anchors,
            check_mirror_pairs_from_masks,
        )

        # Synthetic image with strong left-to-right backdrop & body lighting gradient (must FAIL lighting gate)
        h, w = 1536, 1024
        grad = np.linspace(110, 245, w, dtype=np.float32)[None, :]
        arr = np.repeat(grad[:, :, None], 3, axis=2)
        arr = np.repeat(arr, h, axis=0)
        # Centered dark-skin figure rectangle with strong L/R lighting skew (~1.5 stops)
        skin_grad = np.linspace(45, 210, 304, dtype=np.float32)[None, :]
        arr[120:1410, 360:664, 0] = np.clip(skin_grad * 0.85, 20, 220)
        arr[120:1410, 360:664, 1] = np.clip(skin_grad * 0.55, 14, 170)
        arr[120:1410, 360:664, 2] = np.clip(skin_grad * 0.42, 10, 140)
        buf = io.BytesIO()
        Image.fromarray(arr.astype(np.uint8), mode="RGB").save(buf, format="PNG")
        skew_png = buf.getvalue()

        cr = self.client.post("/api/projects", json={"title": "Audit Gate Test"})
        cid = cr.json()["id"]
        rel, digest, iw, ih = self.store.save_generation_image(
            cid, "gen-skew", "turnaround", "front", skew_png, receipt={"id": "gen-skew"}
        )
        proj = self.store.load(cid)
        proj.generations.append(
            GenerationRecord(
                id="gen-skew",
                character_id=cid,
                stage="turnaround",
                framing="full_body",
                view="front",
                provider="minimax_h3",
                model="minimax-h3-image-int8",
                seed=1111,
                seed_locked=True,
                width=iw,
                height=ih,
                quality_tier="confirm",
                prompt="",
                negative_prompt="",
                compiled_prompt="",
                pose_preset="makehuman_forward_w",
                coverage_mode="unobstructed_anatomy",
                look_id=None,
                reference_ids=[],
                guide_used=None,
                image_relpath=rel,
                sha256=digest,
            )
        )
        proj.turnaround_slots["front"] = "gen-skew"
        self.store.save(proj)

        # Single-view audit catches uneven backdrop & skin L/R lighting (and has no mannequin IoU check)
        vr = audit_view_image(self.store.resolve_asset_path(cid, rel), "front", provider="minimax_h3")
        self.assertFalse(vr["passed"])
        self.assertNotIn("silhouette_iou", vr["checks"])
        self.assertEqual(vr["checks"]["backdrop_lr_balance"]["status"], "fail")
        self.assertEqual(vr["checks"]["skin_lr_symmetry"]["status"], "fail")

        # Audit API endpoint reports gate blocked
        ar = self.client.get(f"/api/projects/{cid}/audit")
        self.assertEqual(ar.status_code, 200)
        self.assertFalse(ar.json()["gate_passed"])

        # Export API blocks with HTTP 422 even if legacy override_gate=True is passed in payload
        ex_block = self.client.post(f"/api/projects/{cid}/export-sculpt", json={})
        self.assertEqual(ex_block.status_code, 422)
        ex_no_override = self.client.post(
            f"/api/projects/{cid}/export-sculpt",
            json={"override_gate": True, "generate_sheet": False},
        )
        self.assertEqual(ex_no_override.status_code, 422)

        # Direct storage export strictly refuses failing audit reports and missing reports
        with self.assertRaises(ValueError):
            self.store.export_sculpt_package(cid, audit_report=None)
        with self.assertRaises(ValueError):
            self.store.export_sculpt_package(cid, audit_report=ar.json())

        # Unit test: check_mirror_pairs_from_masks (mirrored identical silhouettes PASS; shifted limb FAIL)
        def _asym_mask(shift_arm: int = 0) -> np.ndarray:
            m = np.zeros((1700, 900), dtype=bool)
            m[0:1700, 360:540] = True
            m[300:750, 220 + shift_arm : 360 + shift_arm] = True  # protruding left arm
            return m

        base_m = _asym_mask(0)
        mir_m = base_m[:, ::-1].copy()
        ok_masks = {
            "front": base_m,
            "back": mir_m,
            "west": base_m,
            "east": mir_m,
            "front_west": base_m,
            "back_east": mir_m,
            "front_east": base_m,
            "back_west": mir_m,
        }
        self.assertTrue(check_mirror_pairs_from_masks(ok_masks)["passed"])

        bad_masks = dict(ok_masks)
        bad_masks["back"] = _asym_mask(25)[:, ::-1].copy()
        self.assertFalse(check_mirror_pairs_from_masks(bad_masks)["passed"])

        # Unit test: body width check (within 3% PASS; >3% FAIL)
        def _body_mask(neck_half: int, waist_half: int, hip_half: int) -> np.ndarray:
            m = np.zeros((1700, 900), dtype=bool)
            cx = 450
            m[0:1700, cx - 20 : cx + 20] = True
            m[180:330, cx - neck_half : cx + neck_half] = True
            m[330:550, cx - 150 : cx + 150] = True
            m[550:740, cx - waist_half : cx + waist_half] = True
            m[740:960, cx - hip_half : cx + hip_half] = True
            return m

        mb = _body_mask(55, 130, 180)
        mp_ok = _body_mask(56, 132, 183)
        mp_bad = _body_mask(66, 153, 180)  # +20% neck, +18% waist
        self.assertTrue(
            _measure_body_widths_from_mask_and_anchors(
                mb, mp_ok, sh_x=450, sh_y=350, hip_x=450, hip_y=820, mouth_y=160
            )["passed"]
        )
        res_bad = _measure_body_widths_from_mask_and_anchors(
            mb, mp_bad, sh_x=450, sh_y=350, hip_x=450, hip_y=820, mouth_y=160
        )
        self.assertFalse(res_bad["passed"])
        self.assertFalse(res_bad["neck"]["passed"])
        self.assertFalse(res_bad["waist"]["passed"])

        # Unit test: check_backdrop PASSES on clean near-white and FAILS on lavender vignette or below-foot shadow
        from thrum_pipeline.playground.turnaround_check import check_backdrop

        clean_rgb = np.full((600, 400, 3), [254, 255, 254], dtype=np.uint8)
        fg_mask = np.zeros((600, 400), dtype=bool)
        fg_mask[60:520, 140:260] = True
        clean_rgb[fg_mask] = [180, 140, 120]
        self.assertTrue(check_backdrop(clean_rgb, fg_mask)["passed"])

        lav_rgb = np.full((600, 400, 3), [239, 237, 244], dtype=np.uint8)
        lav_rgb[fg_mask] = [180, 140, 120]
        lav_res = check_backdrop(lav_rgb, fg_mask)
        self.assertFalse(lav_res["passed"])
        self.assertLess(lav_res["min_channel"], 248.0)

        shad_rgb = clean_rgb.copy()
        shad_rgb[521:561, 120:280] = [215, 215, 215]  # 40 px floor shadow below feet
        shad_res = check_backdrop(shad_rgb, fg_mask)
        self.assertFalse(shad_res["passed"])
        self.assertGreater(shad_res["below_feet_px"], 12)

        # Unit test: elbow height gate (PASS, L_spread fail, R_spread fail, front_vs_side fail)
        from thrum_pipeline.playground.turnaround_check import HARD_THRESHOLDS, evaluate_limb_heights

        el_max = HARD_THRESHOLDS["elbow_spread_mm"]
        el_fs = HARD_THRESHOLDS["elbow_front_side_mm"]
        el_ok = evaluate_limb_heights(
            {"front": 556.0, "front_west": 548.0, "west": 550.0, "back_west": 552.0, "back": 558.0},
            {"front": 558.0, "front_east": 546.0, "east": 551.0, "back_east": 549.0, "back": 556.0},
            el_max,
            el_fs,
        )
        self.assertTrue(el_ok["passed"])

        el_l_bad = evaluate_limb_heights(
            {"front": 558.6, "front_west": 531.1, "west": 535.6, "back_west": 555.2, "back": 566.0},
            {"front": 558.0, "front_east": 546.0, "east": 551.0, "back_east": 549.0, "back": 556.0},
            el_max,
            el_fs,
        )
        self.assertFalse(el_l_bad["passed"])
        self.assertAlmostEqual(el_l_bad["left_spread_mm"], 34.9, places=1)

        el_r_bad = evaluate_limb_heights(
            {"front": 556.0, "front_west": 548.0, "west": 550.0, "back_west": 552.0, "back": 558.0},
            {"front": 572.1, "front_east": 541.4, "east": 552.5, "back_east": 544.0, "back": 563.5},
            el_max,
            el_fs,
        )
        self.assertFalse(el_r_bad["passed"])
        self.assertAlmostEqual(el_r_bad["right_spread_mm"], 30.7, places=1)

        el_fvs_bad = evaluate_limb_heights(
            {"front": 566.0, "front_west": 550.0, "west": 544.7, "back_west": 548.0, "back": 562.0},
            {"front": 566.0, "front_east": 550.0, "east": 544.7, "back_east": 548.0, "back": 562.0},
            el_max,
            el_fs,
        )
        self.assertFalse(el_fvs_bad["passed"])
        self.assertAlmostEqual(el_fvs_bad["front_vs_side_mm"], 21.3, places=1)

    def test_character_grouping_and_versioning(self) -> None:
        # Create a character with an explicit initial version label
        cr = self.client.post(
            "/api/projects",
            json={
                "title": "Nadia",
                "character_name": "Nadia",
                "version_label": "Photoreal",
                "preset_id": "blank_slate",
            },
        )
        self.assertEqual(cr.status_code, 200)
        p1 = cr.json()
        self.assertEqual(p1["character_group"], "nadia")
        self.assertEqual(p1["character_name"], "Nadia")
        self.assertEqual(p1["version_label"], "Photoreal")

        # Update prompt on v1
        self.client.put(f"/api/projects/{p1['id']}", json={"positive_template": "Studio portrait of Nadia"})

        # Branch v1 -> Sculpt Pass (inherits prompt)
        br = self.client.post(
            f"/api/projects/{p1['id']}/versions",
            json={"mode": "branch", "version_label": "Sculpt Pass"},
        )
        self.assertEqual(br.status_code, 200)
        p2 = br.json()
        self.assertEqual(p2["character_group"], "nadia")
        self.assertEqual(p2["character_name"], "Nadia")
        self.assertEqual(p2["version_label"], "Sculpt Pass")
        self.assertEqual(p2["parent_version_id"], p1["id"])
        self.assertEqual(p2["positive_template"], "Studio portrait of Nadia")

        # Create a blank version under the same character
        bl = self.client.post(
            f"/api/projects/{p1['id']}/versions",
            json={"mode": "blank", "version_label": "Winter Look"},
        )
        self.assertEqual(bl.status_code, 200)
        p3 = bl.json()
        self.assertEqual(p3["character_group"], "nadia")
        self.assertEqual(p3["version_label"], "Winter Look")
        self.assertEqual(p3["positive_template"], "")

        # /api/characters groups all 3 versions under one Nadia character
        chars = self.client.get("/api/characters").json()["characters"]
        nadia = next((c for c in chars if c["group_id"] == "nadia"), None)
        self.assertIsNotNone(nadia)
        self.assertEqual(nadia["name"], "Nadia")
        self.assertEqual(nadia["version_count"], 3)
        labels = {v["version_label"] for v in nadia["versions"]}
        self.assertEqual(labels, {"Photoreal", "Sculpt Pass", "Winter Look"})

    def test_error_classification_and_diagnostics_endpoints(self) -> None:
        import requests as _req
        from thrum_pipeline.playground.providers import classify_h3_exception, extract_h3_execution_error

        # Execution error parser extracts node + exception type + message
        status_obj = {
            "status_str": "error",
            "messages": [
                ["execution_start", {"prompt_id": "abc"}],
                [
                    "execution_error",
                    {
                        "node_type": "SamplerCustomAdvanced",
                        "exception_type": "OutOfMemoryError",
                        "exception_message": "CUDA out of memory. Tried to allocate 2.00 GiB",
                    },
                ],
            ],
        }
        node, exc_t, msg = extract_h3_execution_error(status_obj)
        self.assertEqual(node, "SamplerCustomAdvanced")
        self.assertEqual(exc_t, "OutOfMemoryError")
        self.assertIn("CUDA out of memory", msg)

        # ConnectionError classifies cleanly as connection_lost -> open_gpu
        cerr = classify_h3_exception(_req.exceptions.ConnectionError("Connection refused"), endpoint="http://127.0.0.1:18188")
        self.assertEqual(cerr.code, "connection_lost")
        self.assertEqual(cerr.action, "open_gpu")

        # OOM classifies cleanly as vram_oom -> free_vram
        oerr = classify_h3_exception(RuntimeError("CUDA out of memory"), endpoint="http://127.0.0.1:18188")
        self.assertEqual(oerr.code, "vram_oom")
        self.assertEqual(oerr.action, "free_vram")

        # /api/diagnostics and /api/runpod/free-vram work cleanly offline
        diag = self.client.get("/api/diagnostics")
        self.assertEqual(diag.status_code, 200)
        self.assertIn("events", diag.json())
        self.assertIn("gpu_telemetry", diag.json())

        ov = self.client.get("/api/runpod/overview")
        self.assertEqual(ov.status_code, 200)
        self.assertIn("gpu_telemetry", ov.json())
        self.assertIn("auto_shutoff", ov.json())

        # Idle auto-shutoff settings persist and keep-alive resets timer cleanly
        put_aso = self.client.put(
            "/api/runpod/auto-shutoff",
            json={"idle_timeout_min": 10, "idle_action": "stop", "hard_cutoff_min": 180},
        )
        self.assertEqual(put_aso.status_code, 200)
        self.assertEqual(put_aso.json()["idle_timeout_min"], 10)
        self.assertEqual(put_aso.json()["idle_action"], "stop")
        self.assertEqual(put_aso.json()["hard_cutoff_min"], 180)
        ka = self.client.post("/api/runpod/keep-alive")
        self.assertEqual(ka.status_code, 200)
        self.assertEqual(ka.json()["idle_seconds"], 0)

    def test_studio_grey_wear_and_dual_grey_nude_generation(self) -> None:
        from thrum_pipeline.playground.prompt_engine import compile_prompt

        # Female blank-slate character defaults to grey studio two-piece on full body
        f_proj = self.store.create("Test Female", preset_id="blank_slate", dna_override={"frame": "female"})
        f_proj.style_preset = "photoreal"  # the look for the character sheets has its own underwear, see test_sheet_casting.py
        cp_f = compile_prompt(f_proj, stage="explore", framing="full_body", provider_id="minimax_h3")
        self.assertIn("neutral-grey fitted studio two-piece", cp_f.positive)

        # Opting out removes the grey studio garment
        cp_opt_out = compile_prompt(f_proj, stage="explore", framing="full_body", provider_id="minimax_h3", include_studio_wear=False)
        self.assertNotIn("studio two-piece", cp_opt_out.positive)

        # Portrait framing never adds full-body grey studio wear
        cp_port = compile_prompt(f_proj, stage="explore", framing="portrait", provider_id="minimax_h3")
        self.assertNotIn("studio two-piece", cp_port.positive)

        # Male character gets grey studio one-piece
        m_proj = self.store.create("Test Male", preset_id="blank_slate", dna_override={"frame": "male"})
        m_proj.style_preset = "photoreal"
        cp_m = compile_prompt(m_proj, stage="explore", framing="full_body", provider_id="minimax_h3")
        self.assertIn("neutral-grey fitted studio one-piece", cp_m.positive)

        # Dual batch generates Bare FIRST (canonical), THEN Studio Grey derived FROM each Bare render!
        self.client.put(f"/api/projects/{f_proj.id}", json={"active_provider": "mock_studio"})
        gen_r = self.client.post(
            f"/api/projects/{f_proj.id}/generate",
            json={
                "stage": "explore",
                "framing": "full_body",
                "count": 2,
                "dual_grey_and_nude": True,
            },
        )
        self.assertEqual(gen_r.status_code, 200)
        job = self._wait_job(gen_r.json()["job"]["id"])
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["total"], 4)
        loaded = self.client.get(f"/api/projects/{f_proj.id}").json()
        gens = loaded["generations"]
        # Interleaved order: Bare #1, Grey #1, Bare #2, Grey #2 — each Grey is anchored to its Bare twin via parent_id & drawn_with!
        self.assertEqual(
            [g["coverage_mode"] for g in gens],
            ["unobstructed_anatomy", "minimal_neutral_cover", "unobstructed_anatomy", "minimal_neutral_cover"],
        )
        # Pair 0 and Pair 1 share identical seeds & pair_ids, and each Grey references its Bare twin
        self.assertEqual(gens[0]["seed"], gens[1]["seed"])
        self.assertEqual(gens[0]["pair_id"], gens[1]["pair_id"])
        self.assertEqual(gens[1]["parent_id"], gens[0]["id"])
        self.assertEqual(gens[1]["drawn_with"][0]["generation_id"], gens[0]["id"])
        self.assertIsNotNone(gens[0]["pair_id"])
        self.assertEqual(gens[2]["seed"], gens[3]["seed"])
        self.assertEqual(gens[2]["pair_id"], gens[3]["pair_id"])
        self.assertEqual(gens[3]["parent_id"], gens[2]["id"])
        self.assertEqual(gens[3]["drawn_with"][0]["generation_id"], gens[2]["id"])

        # Locking a Grey-only candidate (no bare layer yet) is blocked until a bare render exists
        single_r = self.client.post(
            f"/api/projects/{f_proj.id}/generate",
            json={"stage": "explore", "framing": "full_body", "count": 1, "include_studio_wear": True},
        )
        j_single = self._wait_job(single_r.json()["job"]["id"])
        src_gid = j_single["generated_ids"][0]
        loaded_grey = self.client.get(f"/api/projects/{f_proj.id}").json()
        grey_cand = next(c for c in loaded_grey["candidates"] if c["root_generation_id"] == src_gid)
        lk_fail = self.client.post(f"/api/projects/{f_proj.id}/candidates/{grey_cand['id']}/lock", json={})
        self.assertEqual(lk_fail.status_code, 409)
        self.assertIn("Bare", lk_fail.json()["detail"])

        # On-demand opposite-pair endpoint creates a matched bare layer referencing its twin
        pair_r = self.client.post(f"/api/projects/{f_proj.id}/generations/{src_gid}/pair")
        self.assertEqual(pair_r.status_code, 200)
        self.assertEqual(pair_r.json()["target_coverage"], "unobstructed_anatomy")
        j_pair = self._wait_job(pair_r.json()["job"]["id"])
        self.assertEqual(j_pair["status"], "done")
        loaded2 = self.client.get(f"/api/projects/{f_proj.id}").json()
        src_rec = next(g for g in loaded2["generations"] if g["id"] == src_gid)
        paired_rec = next(g for g in loaded2["generations"] if g["id"] == j_pair["generated_ids"][0])
        self.assertEqual(src_rec["seed"], paired_rec["seed"])
        self.assertEqual(src_rec["pair_id"], paired_rec["pair_id"])
        self.assertEqual(paired_rec["parent_id"], src_gid)
        self.assertEqual(paired_rec["coverage_mode"], "unobstructed_anatomy")


    def test_every_picture_names_the_references_it_was_drawn_with(self) -> None:
        """Promoting a roll sends its picture along without anybody attaching it; the project has to say so."""
        from thrum_pipeline.playground.storage import pictures_sent

        proj = self.store.create("Test Refs", preset_id="blank_slate", dna_override={"frame": "female"})
        self.client.put(f"/api/projects/{proj.id}", json={"active_provider": "mock_studio"})
        url = f"/api/projects/{proj.id}"
        job = self.client.post(f"{url}/generate", json={"stage": "explore", "framing": "full_body", "count": 1}).json()["job"]
        first = self._wait_job(job["id"])["generated_ids"][0]
        loaded = self.client.get(url).json()
        self.assertEqual(next(g for g in loaded["generations"] if g["id"] == first)["drawn_with"], [])

        cand = loaded["candidates"][0]["id"]
        job = self.client.post(f"{url}/candidates/{cand}/promote", json={"quality_tier": "confirm", "view": "front", "layer": "studio_grey"}).json()["job"]
        second = self._wait_job(job["id"])["generated_ids"][0]
        rec = next(g for g in self.client.get(url).json()["generations"] if g["id"] == second)
        self.assertEqual(rec["reference_ids"], [])
        self.assertEqual((rec["drawn_with"][0]["label"], rec["drawn_with"][0]["generation_id"], rec["drawn_with"][0]["added_by"]), ("Selected Roll", first, "studio"))
        self.assertNotIn(str(self.store.root), json.dumps(rec["drawn_with"]))

        # A project written before `drawn_with` existed gets it from the receipts; without a receipt it stays unknown.
        path = self.store.root / proj.id / "project.json"
        old = json.loads(path.read_text())
        for g in old["generations"]:
            del g["drawn_with"]
        path.write_text(json.dumps(old))
        again = {g.id: g for g in PlaygroundStore(self.store.root).load(proj.id).generations}
        self.assertEqual(again[first].drawn_with, [])
        self.assertEqual(again[second].drawn_with, rec["drawn_with"])
        (self.store.root / proj.id / again[second].image_relpath).with_suffix(".json").unlink()
        self.assertIsNone(PlaygroundStore(self.store.root).load(proj.id).generations[-1].drawn_with)

        self.assertIsNone(pictures_sent({}))
        self.assertEqual(
            pictures_sent({"references": ["/x/refs/hero.png", "/x/generations/turnaround/front_gen_129a4f91a443.png"]}),
            [
                {"role": "", "label": "hero", "generation_id": "", "added_by": "user"},
                {"role": "", "label": "front_gen_129a4f91a443", "generation_id": "gen_129a4f91a443", "added_by": "studio"},
            ],
        )

    def test_render_queue_reorder_remove_and_cancel(self) -> None:
        import threading
        from thrum_pipeline.playground.providers import PROVIDERS

        cr = self.client.post("/api/projects", json={"title": "Queue Test"})
        cid = cr.json()["id"]
        self.client.put(f"/api/projects/{cid}", json={"active_provider": "mock_studio"})

        # Gate mock_studio behind a barrier so we can inspect, reorder, remove, and cancel deterministically
        orig_gen = PROVIDERS["mock_studio"].generate
        started_first = threading.Event()
        release_first = threading.Event()
        seen_views: list[str] = []

        def gated_generate(job_in, cfg):
            seen_views.append(job_in.view_id)
            if len(seen_views) == 1:
                started_first.set()
                release_first.wait(timeout=5.0)
            return orig_gen(job_in, cfg)

        PROVIDERS["mock_studio"].generate = gated_generate
        try:
            # 1. Start a 4-view Wave 1 job (front runs first; back, west, east are queued inside the job)
            r1 = self.client.post(
                f"/api/projects/{cid}/generate",
                json={"stage": "turnaround", "framing": "full_body", "views": ["front", "back", "west", "east"], "quality_tier": "draft"},
            )
            self.assertEqual(r1.status_code, 200)
            j1_id = r1.json()["job"]["id"]
            self.assertTrue(started_first.wait(timeout=5.0))

            # Enqueue two more jobs behind j1 so we can also test job-level reordering & cancellation
            r2 = self.client.post(f"/api/projects/{cid}/generate", json={"stage": "explore", "framing": "portrait", "count": 1, "quality_tier": "draft"})
            r3 = self.client.post(f"/api/projects/{cid}/generate", json={"stage": "explore", "framing": "portrait", "count": 1, "quality_tier": "draft"})
            j2_id, j3_id = r2.json()["job"]["id"], r3.json()["job"]["id"]

            # Reorder queued batches: move j3 ahead of j2
            ro_jobs = self.client.post("/api/jobs/reorder", json={"job_ids": [j3_id, j2_id]})
            self.assertEqual(ro_jobs.status_code, 200)
            self.assertEqual(ro_jobs.json()["pending_queue"][:2], [j3_id, j2_id])

            # Cancel j2 while queued
            c2 = self.client.delete(f"/api/jobs/{j2_id}")
            self.assertEqual(c2.status_code, 200)
            self.assertEqual(c2.json()["job"]["status"], "cancelled")

            # Inside running j1: remove 'west' and move 'east' ahead of 'back'
            j1_snap = self.client.get(f"/api/jobs/{j1_id}").json()["job"]
            queued_items = [it for it in j1_snap["items"] if it["status"] == "queued"]
            by_view = {it["view"]: it["id"] for it in queued_items}
            self.assertIn("west", by_view)
            self.assertIn("east", by_view)
            self.assertIn("back", by_view)

            rm = self.client.delete(f"/api/jobs/{j1_id}/items/{by_view['west']}")
            self.assertEqual(rm.status_code, 200)
            self.assertNotIn("west", [it["view"] for it in rm.json()["job"]["items"]])

            ro_items = self.client.post(f"/api/jobs/{j1_id}/reorder", json={"item_ids": [by_view["east"], by_view["back"]]})
            self.assertEqual(ro_items.status_code, 200)
            queued_after = [it["view"] for it in ro_items.json()["job"]["items"] if it["status"] == "queued"]
            self.assertEqual(queued_after, ["east", "back"])

            # Release barrier and verify execution order followed our reorder & removal!
            release_first.set()
            j1_done = self._wait_job(j1_id)
            j3_done = self._wait_job(j3_id)
            self.assertEqual(j1_done["status"], "done")
            self.assertEqual(j3_done["status"], "done")
            # j1 ran front -> east -> back (skipping removed west), followed by j3 (front); cancelled j2 never ran
            self.assertEqual(seen_views, ["front", "east", "back", "front"])

            # Clear finished/cancelled jobs
            clr = self.client.post("/api/jobs/clear")
            self.assertEqual(clr.status_code, 200)
            self.assertGreaterEqual(clr.json()["cleared"], 3)
        finally:
            release_first.set()
            PROVIDERS["mock_studio"].generate = orig_gen

    def test_candidate_workbench_peel_angle_promote_lock_and_face_crop(self) -> None:
        cr = self.client.post("/api/projects", json={"title": "Elowen Workbench"})
        self.assertEqual(cr.status_code, 200)
        cid = cr.json()["id"]

        # 1. Roll a Casting candidate (full_body studio grey) -> auto-creates CandidateRecord + Face Crop!
        g1 = self.client.post(
            f"/api/projects/{cid}/generate",
            json={
                "stage": "explore",
                "framing": "full_body",
                "views": ["front"],
                "count": 1,
                "quality_tier": "draft",
                "provider_id": "mock_studio",
                "include_studio_wear": True,
                "custom_positive": "26-year-old Welsh woman, dark wavy hair, light freckles",
            },
        )
        self.assertEqual(g1.status_code, 200)
        j1 = self._wait_job(g1.json()["job"]["id"])
        self.assertEqual(j1["status"], "done", j1.get("errors"))

        proj = self.client.get(f"/api/projects/{cid}").json()
        self.assertEqual(len(proj["candidates"]), 1)
        cand = proj["candidates"][0]
        cand_id = cand["id"]
        self.assertIn("studio_grey", cand["slots"]["front"])
        self.assertTrue(cand["face_crop_relpath"])

        # 2. Shortlist + set Back & Profile Traits
        p1 = self.client.patch(
            f"/api/projects/{cid}/candidates/{cand_id}",
            json={"status": "shortlisted", "back_profile_note": "graceful curved lower back, fuller sculpted glutes"},
        )
        self.assertEqual(p1.status_code, 200)
        self.assertEqual(p1.json()["candidate"]["status"], "shortlisted")

        # 3. Peel Bare Anatomy & Bald Sculpt Ref in-place
        peel_bare = self.client.post(
            f"/api/projects/{cid}/candidates/{cand_id}/peel",
            json={"target_layer": "bare", "view": "front", "quality_tier": "draft"},
        )
        self.assertEqual(peel_bare.status_code, 200)
        self.assertEqual(self._wait_job(peel_bare.json()["job"]["id"])["status"], "done")

        peel_bald = self.client.post(
            f"/api/projects/{cid}/candidates/{cand_id}/peel",
            json={"target_layer": "bald_sculpt", "view": "front", "quality_tier": "draft"},
        )
        self.assertEqual(peel_bald.status_code, 200)
        self.assertEqual(self._wait_job(peel_bald.json()["job"]["id"])["status"], "done")

        # 4. Preview Left 90° angle on candidate (must NOT clobber turnaround_slots!)
        ang = self.client.post(
            f"/api/projects/{cid}/candidates/{cand_id}/angle",
            json={"view": "west", "layer": "bare", "quality_tier": "draft"},
        )
        self.assertEqual(ang.status_code, 200)
        self.assertEqual(self._wait_job(ang.json()["job"]["id"])["status"], "done")

        # 5. Promote front bare to Confirm fidelity -> enters pending review before lock
        draft_bare_id = self.client.get(f"/api/projects/{cid}").json()["candidates"][0]["slots"]["front"]["bare"]
        prom = self.client.post(
            f"/api/projects/{cid}/candidates/{cand_id}/promote",
            json={"quality_tier": "confirm", "view": "front", "layer": "bare"},
        )
        self.assertEqual(prom.status_code, 200)
        self.assertEqual(self._wait_job(prom.json()["job"]["id"])["status"], "done")

        proj2 = self.client.get(f"/api/projects/{cid}").json()
        cand2 = proj2["candidates"][0]
        self.assertIn("bare", cand2["slots"]["front"])
        self.assertIn("bald_sculpt", cand2["slots"]["front"])
        self.assertIn("west", cand2["slots"])
        self.assertEqual(proj2["turnaround_slots"], {})
        self.assertIn("front:bare", cand2["pending_promotions"])
        self.assertEqual(cand2["pending_promotions"]["front:bare"]["prev_id"], draft_bare_id)
        confirm_bare_id = cand2["slots"]["front"]["bare"]
        self.assertNotEqual(confirm_bare_id, draft_bare_id)

        # Locking before reviewing the stepped-up high-res is blocked
        lk_blocked = self.client.post(f"/api/projects/{cid}/candidates/{cand_id}/lock", json={"layer": "bare"})
        self.assertEqual(lk_blocked.status_code, 409)
        self.assertIn("Review", lk_blocked.json()["detail"])

        # Rejecting reverts the slot back to the draft bare image
        rej = self.client.post(
            f"/api/projects/{cid}/candidates/{cand_id}/review-promotion",
            json={"view": "front", "layer": "bare", "decision": "reject"},
        )
        self.assertEqual(rej.status_code, 200)
        cand_reverted = rej.json()["project"]["candidates"][0]
        self.assertEqual(cand_reverted["slots"]["front"]["bare"], draft_bare_id)
        self.assertNotIn("front:bare", cand_reverted["pending_promotions"])

        # Promote again and explicitly accept the high-res version
        prom2 = self.client.post(
            f"/api/projects/{cid}/candidates/{cand_id}/promote",
            json={"quality_tier": "confirm", "view": "front", "layer": "bare"},
        )
        self.assertEqual(prom2.status_code, 200)
        self.assertEqual(self._wait_job(prom2.json()["job"]["id"])["status"], "done")
        acc = self.client.post(
            f"/api/projects/{cid}/candidates/{cand_id}/review-promotion",
            json={"view": "front", "layer": "bare", "decision": "accept"},
        )
        self.assertEqual(acc.status_code, 200)
        cand_acc = acc.json()["project"]["candidates"][0]
        self.assertNotIn("front:bare", cand_acc["pending_promotions"])
        self.assertNotEqual(cand_acc["slots"]["front"]["bare"], draft_bare_id)

        # 6. Lock Identity for Agent Handoff (now allowed after high-res review)
        lk = self.client.post(f"/api/projects/{cid}/candidates/{cand_id}/lock", json={"layer": "bare"})
        self.assertEqual(lk.status_code, 200)
        lk_proj = lk.json()["project"]
        self.assertEqual(lk_proj["locked_candidate_id"], cand_id)
        self.assertEqual(lk_proj["hero_front_id"], cand_acc["slots"]["front"]["bare"])
        self.assertTrue(lk_proj["sculpt_face_crop_relpath"])

    def test_angle_and_layer_trait_scoping_and_pure_setup_highres_promote(self) -> None:
        cr = self.client.post("/api/projects", json={"title": "Ciara Scoped"})
        self.assertEqual(cr.status_code, 200)
        cid = cr.json()["id"]

        put_dna = self.client.put(
            f"/api/projects/{cid}",
            json={
                "active_provider": "minimax_h3",
                "dna": {
                    "age": "28",
                    "gender_presentation": "woman",
                    "height_cm": 170,
                    "ancestry_complexion": "fair freckled Irish skin",
                    "build": "athletic swimmer build",
                    "face_structure": "oval jawline with high cheekbones",
                    "eyes": "emerald green almond eyes",
                    "nose_lips": "aquiline nose and full lower lip",
                    "back_profile": "defined shoulder blades and sculpted glutes",
                    "hair_color": "copper auburn",
                    "hair_style": "shoulder-length curls",
                    "outfit": "navy wool coat",
                },
            },
        )
        self.assertEqual(put_dna.status_code, 200)

        # Front 0° studio_grey: includes frontal face/eyes/nose/hair, excludes back_profile & outfit
        cp_front = self.client.post(
            f"/api/projects/{cid}/compile-prompt",
            json={"stage": "confirm", "view_id": "front", "layer": "studio_grey", "include_studio_wear": True},
        ).json()
        inc_front = {t["key"] for t in cp_front["scoped_traits"]["included"]}
        exc_front = {t["key"] for t in cp_front["scoped_traits"]["excluded"]}
        self.assertIn("eyes", inc_front)
        self.assertIn("nose_lips", inc_front)
        self.assertIn("hair", inc_front)
        self.assertIn("back_profile", exc_front)
        self.assertIn("outfit", exc_front)
        self.assertNotIn("sculpted glutes", cp_front["positive"])

        # Back 180° bald_sculpt: excludes frontal eyes/nose/face and hair/outfit; includes back_profile & rear camera angle
        cp_back_bald = self.client.post(
            f"/api/projects/{cid}/compile-prompt",
            json={"stage": "confirm", "view_id": "back", "layer": "bald_sculpt", "coverage_mode": "unobstructed_anatomy"},
        ).json()
        inc_back = {t["key"] for t in cp_back_bald["scoped_traits"]["included"]}
        exc_back = {t["key"] for t in cp_back_bald["scoped_traits"]["excluded"]}
        self.assertIn("back_profile", inc_back)
        self.assertTrue({"face_structure", "eyes", "nose_lips", "hair", "outfit"}.issubset(exc_back))
        self.assertNotIn("emerald green almond eyes", cp_back_bald["positive"])
        self.assertNotIn("aquiline nose", cp_back_bald["positive"])
        self.assertNotIn("copper auburn", cp_back_bald["positive"])
        self.assertIn("defined shoulder blades and sculpted glutes", cp_back_bald["positive"])
        self.assertIn("180 degrees away", cp_back_bald["positive"])

        # Pure-setup high-res promote (default use_parent_ref=False) must NOT inject low-res draft image as reference
        g1 = self.client.post(
            f"/api/projects/{cid}/generate",
            json={
                "stage": "explore",
                "framing": "full_body",
                "views": ["front"],
                "count": 1,
                "quality_tier": "draft",
                "provider_id": "mock_studio",
                "include_studio_wear": True,
            },
        )
        self.assertEqual(self._wait_job(g1.json()["job"]["id"])["status"], "done")
        cand = self.client.get(f"/api/projects/{cid}").json()["candidates"][0]

        prom_pure = self.client.post(
            f"/api/projects/{cid}/candidates/{cand['id']}/promote",
            json={"quality_tier": "confirm", "view": "front", "layer": "studio_grey", "use_parent_ref": False},
        )
        self.assertEqual(prom_pure.status_code, 200)
        j_pure = self._wait_job(prom_pure.json()["job"]["id"])
        self.assertEqual(j_pure["status"], "done")
        proj_after = self.client.get(f"/api/projects/{cid}").json()
        promoted_gen = next(g for g in proj_after["generations"] if g["id"] == j_pure["generated_ids"][0])
        self.assertEqual(promoted_gen["drawn_with"], [])

    def test_grey_versions_in_the_background_do_not_fail_over_and_over(self) -> None:
        from unittest.mock import patch
        from thrum_pipeline.playground.providers import PROVIDERS, ProviderError

        proj = self.store.create("Backfill Loss", preset_id="blank_slate")
        job = self.client.post(f"/api/projects/{proj.id}/generate", json={
            "stage": "explore", "framing": "full_body", "views": ["front"], "count": 2, "quality_tier": "draft", "provider_id": "mock_studio",
            "coverage_mode": "unobstructed_anatomy", "include_studio_wear": False, "dual_grey_and_nude": False}).json()["job"]
        self._wait_job(job["id"])
        tried: list[str] = []

        def studio_runs(problem: Exception) -> int:
            """A studio that is open for a second, with a card that fails like this: how often it asked it."""
            tried.clear()
            with patch.object(PROVIDERS["mock_studio"], "generate", side_effect=lambda job_in, cfg: (tried.append("asked"), (_ for _ in ()).throw(problem))):
                create_app(store=self.store, auto_grey_backfill=True, grey_poll_seconds=0.02)
                time.sleep(1.2)
            return len(tried)

        noted = Path(self.store.root) / "_grey_failed.json"
        self.assertEqual(studio_runs(ProviderError("Lost connection", code="connection_lost")), 1, "the next one would fail just the same, so it waits")
        self.assertFalse(noted.is_file(), "nothing is wrong with the picture")
        self.assertEqual(studio_runs(RuntimeError("no five photographs")), 2, "each once")
        self.assertEqual(len(json.loads(noted.read_text())), 2)
        self.assertEqual(studio_runs(RuntimeError("no five photographs")), 0, "a studio that starts again does not pay for them again")

    def test_idle_grey_backfill_and_bare_priority(self) -> None:
        import threading
        from unittest.mock import patch
        from thrum_pipeline.playground.providers import PROVIDERS

        # 1. Create a character with 2 bare rolls and no grey partners yet (using default offline app)
        proj = self.store.create("Backfill Hero", preset_id="blank_slate")
        r_bare = self.client.post(
            f"/api/projects/{proj.id}/generate",
            json={
                "stage": "explore",
                "framing": "full_body",
                "views": ["front"],
                "count": 2,
                "quality_tier": "draft",
                "provider_id": "mock_studio",
                "coverage_mode": "unobstructed_anatomy",
                "include_studio_wear": False,
                "dual_grey_and_nude": False,
            },
        )
        self.assertEqual(r_bare.status_code, 200)
        j_bare = self._wait_job(r_bare.json()["job"]["id"])
        self.assertEqual(j_bare["status"], "done")
        self.assertEqual(len(j_bare["generated_ids"]), 2)

        # 2. Boot a studio instance with auto_grey_backfill=True and gate the first grey render
        mock_prov = PROVIDERS["mock_studio"]
        orig_generate = mock_prov.generate
        first_grey_started = threading.Event()
        release_first_grey = threading.Event()
        call_order: list[str] = []

        def gated_generate(job_in, cfg):
            call_order.append(job_in.coverage_mode)
            if len(call_order) == 1:
                first_grey_started.set()
                release_first_grey.wait(timeout=10.0)
            return orig_generate(job_in, cfg)

        with patch.object(mock_prov, "generate", side_effect=gated_generate):
            app2 = create_app(store=self.store, auto_grey_backfill=True, grey_poll_seconds=0.05)
            client2 = TestClient(app2)

            # Immediately starts 1 grey backfill job on idle/mount
            self.assertTrue(first_grey_started.wait(timeout=5.0), "Expected idle grey backfill to start automatically")
            jobs_before = client2.get("/api/jobs").json()
            running = [j for j in jobs_before["jobs"] if j["status"] == "running"]
            self.assertEqual(len(running), 1)
            self.assertTrue(running[0].get("background"))
            bg_job_id = running[0]["id"]
            queued_before = [j for j in jobs_before["jobs"] if j["status"] == "queued"]
            self.assertEqual(queued_before, [])

            # 3. Submit a new bare roll while grey #1 is mid-render: must NOT cancel grey #1, and must queue at position #1 (2nd overall)
            r_new_bare = client2.post(
                f"/api/projects/{proj.id}/generate",
                json={
                    "stage": "explore",
                    "framing": "full_body",
                    "views": ["front"],
                    "count": 1,
                    "quality_tier": "draft",
                    "provider_id": "mock_studio",
                    "coverage_mode": "unobstructed_anatomy",
                    "include_studio_wear": False,
                    "dual_grey_and_nude": False,
                },
            )
            self.assertEqual(r_new_bare.status_code, 200)
            new_bare_job = r_new_bare.json()["job"]
            self.assertEqual(new_bare_job["queue_position"], 1)

            # Running grey job is still running (not cancelled)
            bg_snap = client2.get(f"/api/jobs/{bg_job_id}").json()["job"]
            self.assertEqual(bg_snap["status"], "running")

            # 4. Release the gate and wait until all 3 bare rolls have matching grey partners
            release_first_grey.set()
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                p_data = client2.get(f"/api/projects/{proj.id}").json()
                bare_gens = [g for g in p_data["generations"] if g["coverage_mode"] == "unobstructed_anatomy"]
                grey_gens = [g for g in p_data["generations"] if g["coverage_mode"] == "minimal_neutral_cover"]
                if len(bare_gens) == 3 and len(grey_gens) == 3:
                    break
                time.sleep(0.05)

            p_final = client2.get(f"/api/projects/{proj.id}").json()
            bare_gens = [g for g in p_final["generations"] if g["coverage_mode"] == "unobstructed_anatomy"]
            grey_gens = [g for g in p_final["generations"] if g["coverage_mode"] == "minimal_neutral_cover"]
            self.assertEqual(len(bare_gens), 3)
            self.assertEqual(len(grey_gens), 3)
            # Every bare roll has a matching grey partner via pair_id
            bare_pair_ids = {g["pair_id"] for g in bare_gens}
            grey_pair_ids = {g["pair_id"] for g in grey_gens}
            self.assertEqual(bare_pair_ids, grey_pair_ids)
            self.assertNotIn(None, bare_pair_ids)

            # Execution order: grey #1 (already running) -> new bare (priority!) -> grey #2 -> grey #3
            self.assertEqual(
                call_order,
                ["minimal_neutral_cover", "unobstructed_anatomy", "minimal_neutral_cover", "minimal_neutral_cover"],
            )


if __name__ == "__main__":
    unittest.main()
