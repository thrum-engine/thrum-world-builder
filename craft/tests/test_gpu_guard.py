"""The idle switch ends only machines that have done nothing themselves."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from thrum_pipeline.playground.gpu_guard import EVERY_S, GpuGuard, checked


class Cloud:
    """Rented machines for a test: each does the work it is told to do, minute by minute."""

    def __init__(self, folder: Path, **work: dict) -> None:
        self.now, self.work, self.ended, self.notes, self.using = 1000.0, work, [], [], []
        self.total = {k: [0.0, 0.0] for k in work}
        self.stop_at = {k: "2026-12-30T12:00:00Z" for k in work}
        self.guard = GpuGuard(folder / "_gpu_guard.json", machines=self.machines, probe=self.probe, end=self.end, note=lambda *a: self.notes.append(a), in_use=lambda: self.using, clock=lambda: self.now)

    def machines(self) -> list[dict]:
        return [{"id": k, "name": f"thrum-{k}-1a2b", "status": "RUNNING", "gpu": "NVIDIA A40", "stop_at": self.stop_at[k]} for k in self.work if k not in self.ended]

    def probe(self, pod: dict) -> dict | None:
        w = self.work[pod["id"]]
        return None if w is None else {"gpu_pct": w.get("gpu", 0), "cpu_s": self.total[pod["id"]][0], "net_mb": self.total[pod["id"]][1]}

    def end(self, pod_id: str, action: str) -> None:
        self.ended.append(pod_id)
        self.action = action

    def minutes(self, n: float, step: float = EVERY_S) -> None:
        for _ in range(round(n * 60 / step)):
            self.now += step
            for k, w in self.work.items():
                self.total[k][0] += (w or {}).get("cores", 0.02) * step
                self.total[k][1] += (w or {}).get("net", 0.1) * step / 60
            self.guard.check()


class IdleSwitch(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name)

    def test_only_the_idle_machine_is_ended(self) -> None:
        c = Cloud(self.path, idle={}, film={"gpu": 97}, sculpt={"cores": 6}, loading={"net": 900})
        c.minutes(14)
        self.assertEqual(c.ended, [])
        c.minutes(3)
        self.assertEqual(c.ended, ["idle"])
        self.assertEqual(c.action, "terminate")
        self.assertIn("thrum-idle-1a2b", c.notes[0][1])
        c.minutes(120)
        self.assertEqual(c.ended, ["idle"])

    def test_the_time_starts_again_with_every_bit_of_work(self) -> None:
        c = Cloud(self.path, a={})
        for _ in range(4):
            c.minutes(12)
            c.work["a"] = {"gpu": 60}
            c.minutes(1)
            c.work["a"] = {}
        self.assertEqual(c.ended, [])
        c.minutes(16)
        self.assertEqual(c.ended, ["a"])

    def test_a_machine_that_cannot_be_asked_is_left_alone_and_reported_once(self) -> None:
        c = Cloud(self.path, silent=None, dated=None)
        c.stop_at["silent"] = None
        c.minutes(200)
        self.assertEqual(c.ended, [])
        self.assertEqual([n[2] for n in c.notes], ["idle_unknown"])

    def test_minutes_without_an_answer_do_not_count(self) -> None:
        c = Cloud(self.path, a={})
        c.minutes(10)
        c.work["a"] = None
        c.minutes(60)
        c.work["a"] = {}
        c.minutes(4)
        self.assertEqual(c.ended, [])
        c.minutes(6)
        self.assertEqual(c.ended, ["a"])

    def test_a_long_sleep_of_this_computer_is_not_idle_time(self) -> None:
        c = Cloud(self.path, a={})
        c.minutes(5)
        c.minutes(480, step=28800)
        self.assertEqual(c.ended, [])

    def test_what_the_playground_uses_is_working(self) -> None:
        c = Cloud(self.path, a={}, b={})
        c.using = ["a"]
        c.minutes(30)
        self.assertEqual(c.ended, ["b"])

    def test_keep_alive_is_for_one_machine(self) -> None:
        c = Cloud(self.path, a={}, b={})
        c.minutes(12)
        c.guard.touch("a")
        c.minutes(6)
        self.assertEqual(c.ended, ["b"])
        c.guard.touch("a")
        c.minutes(12)
        self.assertEqual(c.ended, ["b"])

    def test_limits_by_id_name_and_pattern(self) -> None:
        c = Cloud(self.path, film={}, sculpt={}, other={})
        c.guard.update({"idle_timeout_min": 10, "idle_action": "stop", "pods": {"thrum-film-*": 40, "sculpt": 0}})
        c.minutes(12)
        self.assertEqual((c.ended, c.action), (["other"], "stop"))
        c.minutes(30)
        self.assertEqual(c.ended, ["other", "film"])
        c.guard.update({"pods": {"sculpt": None}})
        self.assertEqual(c.guard.config["pods"], {"thrum-film-*": 40})
        c.minutes(2)
        self.assertIn("sculpt", c.ended)

    def test_off_means_off(self) -> None:
        c = Cloud(self.path, a={})
        c.guard.update({"idle_timeout_min": 0})
        c.minutes(600)
        self.assertEqual(c.ended, [])

    def test_the_file_is_read_again_when_it_changes(self) -> None:
        c = Cloud(self.path, a={})
        self.assertEqual(c.guard.config["idle_timeout_min"], 15)
        (self.path / "_gpu_guard.json").write_text(json.dumps({"idle_timeout_min": 45, "busy": {"cpu_cores": 0.01}}))
        self.assertEqual(c.guard.config["idle_timeout_min"], 45)
        self.assertEqual(c.guard.config["busy"], {"gpu_pct": 5.0, "cpu_cores": 0.01, "net_mb_per_min": 20.0})
        (self.path / "_gpu_guard.json").write_text("{broken")
        self.assertEqual(c.guard.config["idle_timeout_min"], 45)

    def test_settings_out_of_range(self) -> None:
        self.assertEqual(checked({"idle_timeout_min": 1})["idle_timeout_min"], 3)
        self.assertEqual(checked({"idle_action": "explode"})["idle_action"], "terminate")
        self.assertEqual(checked({"pods": {"x": 9999, "y": -4}})["pods"], {"x": 360, "y": 0})

    def test_what_the_page_shows(self) -> None:
        c = Cloud(self.path, a={}, b={"gpu": 80})
        c.minutes(6)
        shown = c.guard.snapshot()
        self.assertEqual((shown["machines"]["a"]["state"], shown["machines"]["b"]["state"]), ("idle", "working"))
        self.assertAlmostEqual(shown["machines"]["a"]["idle_min"] + shown["idle_remaining_min"], 15)
        self.assertTrue(c.guard.snapshot("b")["busy"])


class Probe(unittest.TestCase):
    """What the machine answers, read from a stand-in for ssh."""

    def ask(self, pod: dict, answer: str, code: int = 0):
        from thrum_pipeline.playground import runpod_client as rp

        said = mock.Mock(returncode=code, stdout=answer)
        whole = {"ssh": {"direct": {"host": "10.0.0.1", "port": 22}}}
        with mock.patch.object(rp, "_rp_request", return_value=whole if pod.get("up") else {"ssh": {"direct": None}}), mock.patch.object(rp, "ensure_ssh_key", return_value=(Path("key"), "pub")), mock.patch.object(rp.sp, "run", return_value=said) as run:
            return rp.probe_pod_work({"id": "x", "ssh_direct": None}), run

    def test_three_numbers(self) -> None:
        got, run = self.ask({"up": True}, "97\n\n12.5\n\n830.25\n")
        self.assertEqual(got, {"gpu_pct": 97.0, "cpu_s": 12.5, "net_mb": 830.25})
        self.assertIn("root@10.0.0.1", run.call_args[0][0])

    def test_no_answer_is_no_reading(self) -> None:
        self.assertIsNone(self.ask({"up": True}, "97\n\n12.5\n")[0])
        self.assertIsNone(self.ask({"up": True}, "", 255)[0])
        self.assertIsNone(self.ask({"up": False}, "1 2 3")[0])


if __name__ == "__main__":
    unittest.main()
