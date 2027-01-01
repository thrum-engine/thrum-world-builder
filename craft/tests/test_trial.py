"""A whole run of sheets on the made-up card: what the Sheets page is told about it, and what becomes of machines that stand still. No GPU, no model, no internet."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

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
