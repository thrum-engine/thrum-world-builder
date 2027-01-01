"""The watchdog that runs on a rented machine, here on a made-up one: its own folder, a `runpodctl` and an `nvidia-smi` that only write down what they are asked."""

import base64
import json
import os
import stat
import subprocess as sp
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from thrum_pipeline.playground import runpod_client as R
from thrum_pipeline.playground import watchdog as W
from thrum_pipeline.playground.trial import Machine

WANT = {**W.WANTS, "busy": dict(W.WANTS["busy"])}
still = {"gpu_pct": 0.0, "cpu_s": 100.0, "net_mb": 500.0}


class Judging(unittest.TestCase):
    def look(self, seen, gap=20.0, want=WANT, now=0.0, **reading):
        return W.judged(seen, {**still, **reading}, gap, want, now)

    def test_idle_time_adds_up_and_any_work_starts_it_again(self):
        seen = self.look({"idle_s": 0.0})
        self.assertEqual((seen["state"], seen["idle_s"]), ("idle", 0.0))  # one look alone says nothing about processor and network
        for _ in range(3):
            seen = self.look(seen)
        self.assertEqual((seen["state"], seen["idle_s"]), ("idle", 60.0))
        for work in ({"gpu_pct": 5.0}, {"cpu_s": 106.0}, {"net_mb": 510.0}):
            self.assertEqual((self.look(seen, **work)["state"], self.look(seen, **work)["idle_s"]), ("working", 0.0), work)
        for little in ({"gpu_pct": 4.0}, {"cpu_s": 104.0}, {"net_mb": 506.0}):
            self.assertEqual(self.look(seen, **little)["state"], "idle", little)

    def test_work_the_studio_still_has_counts_until_it_runs_out(self):
        seen = {"idle_s": 400.0, "reading": dict(still)}
        self.assertEqual(self.look(seen, want={**WANT, "used_until": 100}, now=99.0)["idle_s"], 0.0)
        self.assertEqual(self.look(seen, want={**WANT, "used_until": 100}, now=101.0)["idle_s"], 420.0)

    def test_time_it_did_not_see_is_not_all_idle(self):
        self.assertLessEqual(self.look({"idle_s": 0.0, "reading": dict(still)}, gap=4000.0)["idle_s"], 3 * W.LOOK_S)

    def test_why_end(self):
        want = {**WANT, "limit_min": 15, "lease_min": 120}
        self.assertEqual(W.why_end({"idle_s": 899.0}, want, 1000.0, 1000.0), ("", 1000.0 + 7200))
        self.assertIn("nothing for 15 minutes", W.why_end({"idle_s": 900.0}, want, 1000.0, 1000.0)[0])
        self.assertIn("latest end", W.why_end({"idle_s": 0.0}, want, 8200.0, 1000.0)[0])
        self.assertEqual(W.why_end({"idle_s": 0.0}, {**want, "end_at": 9000.0}, 8200.0, 1000.0), ("", 9000.0))  # the end was moved
        self.assertEqual(W.why_end({"idle_s": 9e9}, {**want, "limit_min": 0, "lease_min": 0}, 9e9, 0.0), ("", 0.0))  # both turned off

    def test_deleting_comes_before_stopping(self):
        names = [n for n, _ in W.ways("terminate", {"RUNPOD_POD_ID": "p"})]
        self.assertEqual(names, ["pod delete", "remove pod", "over http", "pod stop", "stop pod"])
        self.assertEqual([n for n, _ in W.ways("stop", {"RUNPOD_POD_ID": "p"})], ["pod stop", "stop pod"])


class OnAMachine(unittest.TestCase):
    def machine(self, wants: dict, **how) -> Machine:
        m = Machine(wants, **how)
        self.addCleanup(m.close)
        m.start()
        return m

    def test_an_idle_machine_ends_itself(self):
        m = self.machine({"limit_min": 0.02, "lease_min": 600})
        self.assertTrue(m.wait(lambda: "pod delete pod1" in m.asked()), m.asked())
        said = m.say()
        self.assertEqual((said["state"], said["can_end"]), ("ending", True))
        self.assertIn("done nothing", said["why"])

    def test_the_latest_end_comes_even_while_it_works(self):
        m = self.machine({"limit_min": 15, "lease_min": 0.1}, gpu="98")
        self.assertTrue(m.wait(lambda: m.say().get("state") == "working"))
        self.assertTrue(m.wait(lambda: "pod delete pod1" in m.asked()), m.asked())
        self.assertIn("latest end", m.say()["why"])

    def test_a_working_machine_goes_on_and_hears_what_changes(self):
        m = self.machine({"limit_min": 0.02, "lease_min": 600}, gpu="98")
        self.assertTrue(m.wait(lambda: "at" in m.say()))
        end = time.time() + 5000
        m.say(limit_min=30, end_at=end, nonsense=1)
        self.assertTrue(m.wait(lambda: m.say().get("limit_min") == 30))
        said = m.say()
        self.assertEqual((said["end_at"], said["state"]), (end, "working"))
        self.assertLess(said["age_s"], 5)
        self.assertNotIn("nonsense", json.loads((m.top / "dog" / "wants.json").read_text()))
        self.assertFalse([a for a in m.asked() if "delete" in a or "remove" in a or "stop" in a])

    def test_an_old_runpodctl_and_a_refusal(self):
        """The one on today's image knows neither `pod get` nor `pod delete`."""
        m = self.machine({"limit_min": 0.02}, ctl='echo "$@" >> "$(dirname "$0")/asked"; [ "$1" = pod ] && { echo unknown command; exit 1; }; echo pod1 RUNNING')
        self.assertTrue(m.wait(lambda: "remove pod pod1" in m.asked()), m.asked())
        self.assertLess(m.asked().index("pod delete pod1"), m.asked().index("remove pod pod1"))

    def test_without_a_key_it_says_that_it_cannot_end_itself(self):
        m = self.machine({"limit_min": 15}, key="")
        self.assertTrue(m.wait(lambda: "can_end" in m.say()))
        said = m.say()
        self.assertFalse(said["can_end"])
        self.assertIn("key", said["said"])

    def test_it_can_be_put_on_a_machine_that_is_already_running(self):
        """The very commands that go over SSH, run here."""
        m = Machine({})
        self.addCleanup(m.close)
        at = str(m.top / "dog")
        self.addCleanup(sp.run, ["pkill", "-f", at])
        m.put("setsid", '[ "$1" = -f ] && shift; nohup "$@" &')  # a Mac has none
        m.put("python3", f'exec {sys.executable} "$@"')
        with mock.patch.dict(os.environ, m.env, clear=True), mock.patch.multiple(R, WATCHDOG_AT=at, _WATCHDOG_LOOP=R._WATCHDOG_LOOP.replace(R.WATCHDOG_AT, at), _ssh_to=lambda pod: ["bash", "-c"]):
            end = time.time() + 3600
            for limit in (15, 30):  # the second time it is there already, and only hears what has changed
                own = R.put_watchdog({"id": "pod1"}, {"limit_min": limit, "end_at": end}, wait_s=20)
                self.assertTrue(own and own["can_end"], own)
                now = lambda: R._own_state(sp.run(["bash", "-c", R._say({})], capture_output=True, text=True).stdout)
                self.assertTrue(m.wait(lambda: (now()["limit_min"], now()["end_at"]) == (limit, end)), "what it was told counts from its next look on")
        loops = sp.run(["pgrep", "-f", f"{at}/watchdog.py; sleep"], capture_output=True, text=True).stdout.split()
        self.assertEqual(len(loops), 1)

    def test_only_one_watches_and_the_idle_time_survives_a_new_start(self):
        m = self.machine({"limit_min": 15, "lease_min": 600})
        self.assertTrue(m.wait(lambda: m.say().get("idle_s", 0) > 0.5))
        born = m.say()["born"]
        second = sp.Popen([sys.executable, W.__file__], env=m.env, stderr=sp.PIPE)
        self.addCleanup(lambda: (second.kill(), second.communicate()))
        time.sleep(0.6)
        self.assertIsNone(second.poll())
        m.close()
        was = m.say()["idle_s"]
        self.assertTrue(m.wait(lambda: m.say()["idle_s"] > was))
        self.assertEqual(m.say()["born"], born)


if __name__ == "__main__":
    unittest.main()
