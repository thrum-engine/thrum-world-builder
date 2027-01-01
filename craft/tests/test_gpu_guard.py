"""Machines end when their work is done: by their own watchdog, and without one by the studio, which then judges each by its own work."""

from __future__ import annotations

import base64
import json
import subprocess as sp
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from thrum_pipeline.playground.gpu_guard import ALONE, EVERY_S, LONGEST, OVERDUE_S, GpuGuard, checked


class Cloud:
    """Rented machines for a test: each does the work it is told to do, minute by minute."""

    def __init__(self, folder: Path, **work: dict) -> None:
        self.now, self.work, self.ended, self.notes, self.using = 1000.0, work, [], [], []
        self.total = {k: [0.0, 0.0] for k in work}
        self.stop_at = {k: "2026-12-30T12:00:00Z" for k in work}
        self.dogs, self.told, self.nets, self.refuses, self.ours = {}, {}, {}, set(), set()
        self.guard = GpuGuard(folder / "_gpu_guard.json", machines=self.machines, probe=self.probe, end=self.end, note=lambda *a: self.notes.append(a), in_use=lambda: self.using, clock=lambda: self.now,
                              put=self.put, net=lambda pod, when: self.nets.update({pod["id"]: when}))

    def machines(self) -> list[dict]:
        return [{"id": k, "name": f"thrum-{k}-1a2b", "status": "RUNNING", "gpu": "NVIDIA A40", "stop_at": self.stop_at[k], "ours": k in self.ours} for k in self.work if k not in self.ended]

    def put(self, pod: dict, wishes: dict) -> dict | None:
        """A watchdog comes onto the machine and has looked once."""
        if pod["id"] in self.refuses:
            raise RuntimeError("no way in")
        self.dogs[pod["id"]] = {"state": "idle", "idle_s": 0.0, "can_end": True, "end_at": self.now + 7200, "said": ""}
        return self.probe(pod, wishes)["own"]

    def probe(self, pod: dict, wishes: dict) -> dict | None:
        w = self.work[pod["id"]]
        if w is not None and pod["id"] in self.dogs:
            self.told[pod["id"]] = wishes
            dog = self.dogs[pod["id"]]
            dog["end_at"] = wishes.get("end_at") or dog["end_at"]
            return {"own": dict(dog)}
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
        self.assertEqual(checked({"hard_cutoff_min": 99999})["hard_cutoff_min"], LONGEST)

    def test_what_the_page_shows(self) -> None:
        c = Cloud(self.path, a={}, b={"gpu": 80})
        c.minutes(6)
        shown = c.guard.snapshot()
        self.assertEqual((shown["machines"]["a"]["state"], shown["machines"]["b"]["state"]), ("idle", "working"))
        self.assertAlmostEqual(shown["machines"]["a"]["idle_min"] + shown["idle_remaining_min"], 15)
        self.assertTrue(c.guard.snapshot("b")["busy"])


class OwnWatchdog(unittest.TestCase):
    """What the studio does for a machine that can end itself."""

    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name)

    def test_a_machine_of_this_studio_gets_one_and_others_do_not(self) -> None:
        c = Cloud(self.path, mine={}, theirs={})
        c.ours = {"mine"}
        c.minutes(2)
        self.assertEqual(list(c.dogs), ["mine"])
        shown = c.guard.snapshot()["machines"]
        self.assertEqual((shown["mine"]["ends_by"], shown["theirs"]["ends_by"]), ("itself", "studio"))
        self.assertEqual(c.nets["mine"], c.dogs["mine"]["end_at"] + 600)  # RunPod's own stop time lies behind it
        self.assertEqual([n[2] for n in c.notes], ["watchdog_on"])

    def test_the_studio_leaves_the_end_to_the_machine_unless_it_is_overdue(self) -> None:
        c = Cloud(self.path, a={})
        c.ours = {"a"}
        c.minutes(1)
        c.dogs["a"]["idle_s"] = 15 * 60 + OVERDUE_S - 1
        c.minutes(1)
        self.assertEqual(c.ended, [])
        c.dogs["a"]["idle_s"] = 15 * 60 + OVERDUE_S
        c.minutes(1)
        self.assertEqual(c.ended, ["a"])
        late = Cloud(self.path, b={"gpu": 99})
        late.ours = {"b"}
        late.minutes(1)
        late.dogs["b"]["end_at"] = late.now - OVERDUE_S
        late.minutes(1)
        self.assertEqual(late.ended, ["b"])

    def test_it_is_said_when_a_machine_has_switched_itself_off_and_why(self) -> None:
        for idle_min, end_in_min, says in ((14, 120, "no work for 15 minutes"), (0, 1, "its latest end had come"), (3, 120, None)):
            c = Cloud(self.path, mine={})
            c.ours = {"mine"}
            c.minutes(1)
            c.dogs["mine"].update(idle_s=60.0 * idle_min, end_at=c.now + 60 * end_in_min, state="idle")
            c.minutes(1)
            self.assertEqual([n for n in c.notes if n[2] == "ended_itself"], [])
            del c.work["mine"]
            c.minutes(2)
            said = [n[1] for n in c.notes if n[2] == "ended_itself"]
            self.assertEqual(len(said), 1 if says else 0)
            self.assertIn(says or "", "".join(said))

    def test_one_that_cannot_end_itself_is_ended_from_here_in_time(self) -> None:
        c = Cloud(self.path, a={})
        c.dogs["a"] = {"state": "idle", "idle_s": 15 * 60, "can_end": False, "end_at": 0, "said": "no key"}
        c.guard.check()
        self.assertEqual((c.ended, c.guard.snapshot()["machines"]["a"]["ends_by"]), (["a"], "studio"))

    def test_it_hears_what_was_set_and_whether_there_is_more_work(self) -> None:
        c = Cloud(self.path, a={})
        c.ours, c.using = {"a"}, ["a"]
        c.guard.update({"idle_timeout_min": 30, "idle_action": "stop"})
        c.minutes(2)
        self.assertEqual((c.told["a"]["limit_min"], c.told["a"]["action"]), (30, "stop"))
        self.assertGreater(c.told["a"]["used_until"], c.now + 240)
        c.using = []
        c.minutes(1)
        self.assertEqual(c.told["a"]["used_until"], 0)
        c.guard.touch("a")
        c.minutes(1)
        self.assertGreater(c.told["a"]["used_until"], c.now)

    def test_where_it_cannot_be_put_the_studio_watches_and_tries_again_later(self) -> None:
        c = Cloud(self.path, a={})
        c.ours, c.refuses = {"a"}, {"a"}
        c.minutes(4)
        self.assertEqual([n[2] for n in c.notes], ["watchdog_failed"])
        c.refuses = set()
        c.minutes(3)
        self.assertEqual(c.guard.snapshot()["machines"]["a"]["ends_by"], "itself")

    def test_moving_the_latest_end(self) -> None:
        c = Cloud(self.path, mine={}, theirs={})
        c.ours = {"mine"}
        c.minutes(1)
        mine, theirs = sorted(c.machines(), key=lambda p: p["id"])
        at = c.guard.move_end(mine, 24 * 60)
        self.assertEqual((at, c.told["mine"]["end_at"], c.nets["mine"]), (c.now + 86400, c.now + 86400, c.now + 87000))
        self.assertEqual(c.guard.snapshot()["machines"]["mine"]["end_at"], at)
        self.assertEqual(c.guard.move_end(mine, 9e9), c.now + LONGEST * 60)
        self.assertEqual(c.guard.move_end(theirs, 9e9), c.now + ALONE * 60)  # nobody is on that machine to end it, so it gets no long time
        self.assertNotIn("theirs", c.dogs)
        c.work["mine"] = None
        c.refuses = {"mine"}
        with self.assertRaises(RuntimeError):
            c.guard.move_end(mine, 60)


class Renting(unittest.TestCase):
    """What RunPod is asked for, and the start command, run here with stand-ins for what the machine has."""

    def test_a_new_machine_carries_its_watchdog_and_runpod_stops_it_soon_until_that_was_seen(self) -> None:
        from datetime import datetime, timezone

        from thrum_pipeline.playground import runpod_client as rp

        with mock.patch.object(rp, "_rp_request", side_effect=lambda how, path, **k: {"id": "x", "status": "RUNNING", "stopAt": k["body"]["stopAt"]}) as ask, mock.patch.object(rp, "gpu_stock", return_value={}), \
                mock.patch.object(rp, "ensure_ssh_key", return_value=(Path("key"), "pub")):
            rp.create_h3_pod(lease_minutes=9999, global_volume_id="none", wishes={"limit_min": 20, "action": "terminate"})
        body = ask.call_args.kwargs["body"]
        wants = json.loads(body["env"]["THRUM_WATCHDOG_WANTS"])
        self.assertEqual((wants["limit_min"], wants["lease_min"]), (20, rp.LEASE_MOST))
        self.assertLess((datetime.fromisoformat(body["stopAt"]) - datetime.now(timezone.utc)).total_seconds(), 60 * rp.FIRST_STOP + 5)
        self.assertEqual(body["cmd"][:2], ["bash", "-c"])

    def test_the_start_command(self) -> None:
        from thrum_pipeline.playground import runpod_client as rp

        with tempfile.TemporaryDirectory() as top:
            for name, does in {"setsid": 'exec "$@"', "start.sh": f"echo started > {top}/started; sleep 3", "python3": f'exec {sys.executable} "$@"', "runpodctl": "echo pod1", "nvidia-smi": "echo 0"}.items():
                Path(top, name).write_text(f"#!/bin/bash\n{does}\n")
                Path(top, name).chmod(0o755)
            words = rp._WATCHDOG_START.replace(rp.WATCHDOG_AT, f"{top}/dog").replace("/start.sh", f"{top}/start.sh")
            env = {"PATH": f"{top}:/usr/bin:/bin", "THRUM_WATCHDOG": rp.watchdog_packed(), "THRUM_WATCHDOG_WANTS": '{"lease_min": 600}', "THRUM_WATCHDOG_AT": f"{top}/dog", "THRUM_WATCHDOG_PROC": top, "RUNPOD_POD_ID": "pod1", "RUNPOD_API_KEY": "k"}
            run = sp.Popen(["bash", "-c", words], env=env, start_new_session=True, stdout=sp.DEVNULL, stderr=sp.DEVNULL)
            try:
                until = time.time() + 20
                while time.time() < until and not Path(top, "dog", "state.json").is_file():
                    time.sleep(0.2)
                self.assertTrue(Path(top, "started").is_file())
                state = json.loads(Path(top, "dog", "state.json").read_text())
                self.assertTrue(state["can_end"])
                self.assertAlmostEqual(state["end_at"], time.time() + 36000, delta=60)
            finally:
                import os
                import signal

                os.killpg(run.pid, signal.SIGKILL)
                run.wait()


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

    def test_a_watchdog_answers_for_its_machine(self) -> None:
        said = '{"state": "working", "idle_s": 0, "can_end": true, "age_s": 7.5}'
        got, run = self.ask({"up": True}, said)
        self.assertEqual((got["own"]["state"], list(got)), ("working", ["own"]))
        self.assertIn(base64.b64encode(b"{}").decode(), run.call_args[0][0][-1])
        gone = said.replace("7.5", "900")  # it stopped looking a while ago: the machine is asked itself
        self.assertEqual(self.ask({"up": True}, f"{gone}\n0\n\n12.5\n\n830.25\n")[0], {"gpu_pct": 0.0, "cpu_s": 12.5, "net_mb": 830.25})

    def test_no_answer_is_no_reading(self) -> None:
        self.assertIsNone(self.ask({"up": True}, "97\n\n12.5\n")[0])
        self.assertIsNone(self.ask({"up": True}, "", 255)[0])
        self.assertIsNone(self.ask({"up": False}, "1 2 3")[0])


if __name__ == "__main__":
    unittest.main()
