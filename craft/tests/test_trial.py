"""A whole run of sheets on the made-up card: what the Sheets page is told about it, what becomes of the portraits that are held in a sheet, and of machines that stand still. No GPU, no model, no internet."""

import io
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from thrum_pipeline.playground.sheets.sheets import SHEETS
from thrum_pipeline.playground.trial import Trial


class Case(unittest.TestCase):
    story = "rough"

    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.trial = Trial(Path(self.folder.name), self.story, speed=5000, slow=0.0, small=True, pause=0.02)
        self.client = TestClient(self.trial.app)
        self.url = f"/api/projects/{self.trial.person}/sheets"

    def tearDown(self) -> None:
        self.trial.close()
        self.folder.cleanup()

    def play(self, body: dict | None = None, most_s: float = 90.0) -> tuple[dict, list[dict]]:
        """Everything in one go. The job at its end, and what it said of itself on the way."""
        job, seen, until = self.client.post(f"{self.url}/draw-all", json=body or {}).json()["job"]["id"], [], time.time() + most_s
        while time.time() < until:
            got = self.client.get(f"/api/jobs/{job}").json()["job"]
            if not seen or got["now"] != seen[-1]:
                seen.append(got["now"])
            if got["status"] not in ("queued", "running"):
                return got, seen
            time.sleep(0.005)
        self.fail(f"the run was not through after {most_s:.0f} seconds: {got['progress_detail']}")

    def step(self, job: dict, sheet: str, step: str) -> dict:
        return next(s for i in job["items"] if i["view"] == sheet for s in i["steps"] if s["id"] == step)


class RoughRun(Case):
    """Sheet 1 fails once in full size and once in grey, the calm face and its feelings never pass."""

    def test_everything_is_told(self) -> None:
        plan = self.client.get(self.url).json()
        self.assertEqual((plan["card"]["connected"], plan["card"]["gpu"]), (True, "NVIDIA A40"))
        job, seen = self.play()
        self.assertEqual(job["status"], "error")
        self.assertIn("Still open: Expressions", job["progress_detail"])
        self.assertEqual({i["view"]: i["status"] for i in job["items"]}, {**dict.fromkeys(("body", "hair", "hands_feet", "face", "skin", "hair_close"), "done"), "expressions": "error"})
        self.assertEqual([s["id"] for s in job["items"][0]["steps"]], ["figure", "draft", "final", "grey", "maps"])
        self.assertTrue(all(s["status"] == "done" and s["took_s"] is not None for s in job["items"][0]["steps"]))

        final = self.step(job, "body", "final")
        self.assertEqual([t["ok"] for t in final["tries"]], [False, True])
        bad = final["tries"][0]
        self.assertEqual((bad["bad"], {c["id"] for c in bad["failed"]}), (3, {"turned", "lamp"}))
        self.assertTrue(all(c["meaning"] and c["field"] for c in bad["failed"]))
        self.assertTrue(self.trial.store.resolve_asset_path(self.trial.person, bad["look"]).is_file(), "a failed try can be looked at while the next one is drawn")
        self.assertEqual([t["ok"] for t in self.step(job, "body", "grey")["tries"]], [False, True])
        self.assertEqual([t["ok"] for t in self.step(job, "expressions", "draft")["tries"]], [False, False, False])
        self.assertEqual(len([t for t in self.step(job, "skin", "final")["tries"] if t["ok"]]), 14)

        words = {n.get("text") for n in seen}
        self.assertLessEqual({"Drawing", "Checking", "Reading normals and depth"}, words)
        self.assertTrue(all(n["usual_s"] for n in seen if n.get("text") == "Drawing"), "how long a drawing usually takes is always said")
        self.assertIn({"part": 2, "parts": 14}, [{k: n.get(k) for k in ("part", "parts")} for n in seen])

        kept = json.loads((self.trial.store.root / "_machines.json").read_text())["times"]["NVIDIA A40"]
        self.assertIn("body final", kept)
        self.assertNotIn("expressions draft", kept, "a step that did not work says nothing about how long it takes")
        again = {s["id"]: s for s in self.client.get(self.url).json()["sheets"]}
        self.assertEqual([k for k, s in again.items() if not s["accepted"]], ["expressions"])


class SmoothRun(Case):
    story = "smooth"

    def test_all_seven_and_then_another_casting(self) -> None:
        job, _ = self.play()
        self.assertEqual((job["status"], [i["status"] for i in job["items"]]), ("done", ["done"] * 7), job["errors"])
        over = self.client.get(self.url).json()
        self.assertEqual((over["everything"]["seconds"], {s["stale_why"] for s in over["sheets"]}), (0, {""}))
        self.trial.cast("gen-aaaaaa03", "gen-aaaaaa04", "pair-2")
        over = self.client.get(self.url).json()
        self.assertEqual({s["stale_why"] for s in over["sheets"]}, {"casting"})
        self.assertGreater(over["everything"]["seconds"], 0)

    def test_the_limit_ends_it(self) -> None:
        job, _ = self.play({"most_usd": 0.1})
        self.assertEqual(job["status"], "error")
        self.assertIn("limit of $0.10", job["progress_detail"])


class HeldPortraits(Case):
    """The sheet with the hair: laying out, sending, keeping to the mask and laying back in are the real work, only the heads are painted."""

    story = "smooth"

    def setUp(self) -> None:
        holds = patch.dict(SHEETS, {"hair": replace(SHEETS["hair"], holds=True)})
        holds.start()
        self.addCleanup(holds.stop)
        super().setUp()

    def test_the_sheet_shows_the_portraits_themselves(self) -> None:
        sheets, proj, said = self.trial.sheets, self.trial.store.load(self.trial.person), []
        pixels = lambda p, mode="RGB": np.asarray(Image.open(p).convert(mode)).astype(int)
        for size in ("draft", "final"):
            body = sheets.draw(proj, "body", size, say=said.append)
        sheets.accept(proj, "body", body["id"])
        self.assertFalse(any(p["held"] for p in self.trial.card.asked))
        for size in ("draft", "final"):
            rec = sheets.draw(proj, "hair", size, say=said.append)
            self.assertTrue(rec["ok"], rec)
            at = sheets.folder(proj.id, "hair", rec["id"])
            held = json.loads((at / "order_hair.json").read_text())["settings"]["held"]
            self.assertEqual(set(held["places"]), {"hair_front", "hair_left"})
            sent = self.trial.card.asked[-1]
            self.assertEqual(sent["size"], tuple(sheets.engine.SHEETS["hair"].sizes[size]))
            for name, file in zip(sent["held"], (held["picture"], held["mask"])):
                self.assertEqual(self.trial.card.files[name], Path(file).read_bytes(), "sent as it is")
            drawn, own, soft = pixels(at / "hair.png"), pixels(held["picture"]), pixels(held["soft"], "L")
            self.assertGreater((soft == 255).sum(), 20000)
            self.assertLessEqual(np.abs(drawn - own)[soft == 255].max(), 1)
            mask = np.kron(pixels(held["mask"], "L"), np.ones((16, 16), int))
            painted = pixels(io.BytesIO(self.trial.card.picture(sent["id"])))
            self.assertTrue((drawn == painted)[mask == 255].all(), "the seven others are what the card drew")
            checks = {(c["id"], c["field"]): c["ok"] for c in rec["orders"][0]["check"]["checks"]}
            self.assertEqual([checks["held", i] for i in ("hair_front", "hair_left")], [True, True])
        self.assertEqual(said.count("Laying the portraits back in"), 2)

    def test_a_card_that_draws_over_them_is_found_out(self) -> None:
        sheets, proj = self.trial.sheets, self.trial.store.load(self.trial.person)
        for size in ("draft", "final"):
            body = sheets.draw(proj, "body", size, say=lambda line: None)
        sheets.accept(proj, "body", body["id"])
        with patch("thrum_pipeline.playground.trial.held_by", lambda graph: None), patch("thrum_pipeline.playground.trial.HAIR", (150, 60, 40)):
            rec = sheets.draw(proj, "hair", "draft", say=lambda line: None)
        self.assertFalse(rec["ok"])
        self.assertEqual({c["id"] for c in rec["orders"][0]["check"]["checks"] if not c["ok"]}, {"held"})


class LostCard(Case):
    story = "lost"

    def test_a_card_that_no_longer_answers_ends_the_run_and_keeps_what_is_done(self) -> None:
        with patch("thrum_pipeline.playground.providers.H3_SILENT_S", 0.2):
            job, _ = self.play()
        self.assertEqual([i["status"] for i in job["items"][:3]], ["done", "done", "error"])
        self.assertTrue(job["items"][3]["status"] in ("queued", "cancelled"))
        self.assertEqual(self.step(job, "hands_feet", "draft")["status"], "failed")
        self.assertTrue(self.step(job, "hands_feet", "draft")["note"])
        self.assertEqual([bool(s["accepted"]) for s in self.client.get(self.url).json()["sheets"]][:3], [True, True, False])


class Machines(Case):
    story = "smooth"

    def pods(self) -> dict[str, dict]:
        return {p["id"]: p for p in self.client.get("/api/runpod/overview").json()["pods"]}

    def test_each_says_how_it_ends_and_an_idle_one_ends_itself(self) -> None:
        self.trial.guard.check()
        pods = self.pods()
        self.assertEqual({k: p["ends_by"] for k, p in pods.items()}, {"pod-a": "itself", "pod-b": "itself", "pod-c": "studio", "pod-d": "nobody", "pod-e": ""})
        self.assertAlmostEqual(pods["pod-a"]["end_at"], time.time() + 12 * 3600, delta=60)
        idle = self.trial.account.dogs["pod-b"]
        idle.say(limit_min=0.02)  # a little over a second
        self.assertTrue(idle.wait(lambda: self.pods()["pod-b"]["status"] == "EXITED", 15), "the machine asks RunPod to end it, without the studio")
        self.assertEqual(self.pods()["pod-a"]["status"], "RUNNING")

    def test_the_latest_end_can_be_moved_and_a_watchdog_can_be_added(self) -> None:
        self.trial.guard.check()
        got = self.client.patch("/api/runpod/pods/pod-a/lease", json={"lease_minutes": 2880})
        self.assertEqual(got.status_code, 200, got.text)
        self.assertAlmostEqual(self.pods()["pod-a"]["end_at"], time.time() + 48 * 3600, delta=60)
        got = self.client.post("/api/runpod/pods/pod-c/watchdog")
        self.assertEqual(got.status_code, 200, got.text)
        self.assertEqual(self.pods()["pod-c"]["ends_by"], "itself")


if __name__ == "__main__":
    unittest.main()
