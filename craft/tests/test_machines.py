import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ["THRUM_OFFLINE"] = "1"

from thrum_pipeline.playground import machines

FAKE_SSH = "import sys, socket, time; a = sys.argv; port = int(a[a.index('-L') + 1].split(':')[1]); s = socket.socket(); s.bind(('127.0.0.1', port)); s.listen(); time.sleep(60)"


class Several(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.book = Path(self.tmp.name) / "_machines.json"
        self.asked = []

        def ssh_for(pod_id: str) -> list[str]:
            self.asked.append(pod_id)
            return [sys.executable, "-c", FAKE_SSH, f"root@{pod_id}"]

        self.t = machines.Tunnels(ssh_for, self.book)
        self.addCleanup(lambda: [self.t.close(p) for p in ("a", "b")])

    def at(self, port: str):
        return mock.patch.dict(os.environ, {"THRUM_STUDIO_PORT": port})

    def test_two_studios_on_two_machines(self) -> None:
        with self.at("5210"):
            one = self.t.connect("a")
        with self.at("5211"):
            two = self.t.connect("b")
            self.assertEqual(self.t.pod(), "b")
        with self.at("5210"):
            self.assertEqual(self.t.pod(), "a")  # the second one did not push the first one off
            self.assertNotEqual(one["local_port"], two["local_port"])
            self.assertEqual(self.t.connect("b")["local_port"], two["local_port"])  # the connection that stands is used
            self.assertEqual(self.asked, ["a", "b"])
            self.assertTrue(machines.alive(machines.read(self.book)["tunnels"]["a"]))  # and the machine it left goes on for others
            self.t.close("b")
            self.assertEqual(self.t.pod(), "")
            self.assertEqual(self.t.endpoint_url, "")

    def test_who_draws_on_a_machine(self) -> None:
        with self.at("5210"):
            self.t.connect("a")
            machines.use("a", "Claude", "sheet tests", 10, self.book)
            machines.use("b", "Claude", "over", -1, self.book)
            self.assertEqual(machines.users("a", self.book), ["Claude: sheet tests"])
            self.assertEqual(machines.users("b", self.book), [])

    def test_no_connection_says_why(self) -> None:
        t = machines.Tunnels(lambda p: [sys.executable, "-c", "import sys; sys.exit('Permission denied')", "x"], self.book)
        with self.assertRaisesRegex(RuntimeError, "Permission denied"):
            t.open("a")


class Choice(unittest.TestCase):
    GPUS = [
        {"id": "NVIDIA A40", "memory_gb": 48, "price": .59, "approval": "auto"},
        {"id": "NVIDIA L40", "memory_gb": 48, "price": .82, "approval": "auto"},
        {"id": "NVIDIA L40S", "memory_gb": 48, "price": 1.09, "approval": "auto"},
        {"id": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "memory_gb": 96, "price": 2.69, "approval": "auto_burst"},
        {"id": "NVIDIA H200", "memory_gb": 141, "price": 5.29, "approval": "explicit"},
        {"id": "NVIDIA B200", "memory_gb": 180, "price": 8.99, "approval": "explicit"},
        {"id": "NVIDIA RTX A6000", "memory_gb": 48, "price": .69, "approval": "auto"},
        {"id": "NVIDIA GeForce RTX 5090", "memory_gb": 32, "price": 1.39, "approval": "auto"},
        {"id": "NVIDIA RTX A5000", "memory_gb": 24, "price": .27, "approval": "auto"},
        {"id": "NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb", "memory_gb": 48, "price": 1.39, "approval": "auto"},
    ]

    def test_what_a_picture_costs_and_workflow_tradeoffs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            book = Path(d) / "b.json"
            stock = {
                "NVIDIA A40": {"level": "Low", "regions": [{"id": "CA-MTL-1", "stock": "Low", "global_net": True}]},
                "NVIDIA L40": {"level": "Low", "regions": [{"id": "EU-RO-1", "stock": "Low", "global_net": True}]},
                "NVIDIA L40S": {"level": "High", "regions": [{"id": "EU-RO-1", "stock": "High", "global_net": True}, {"id": "CA-MTL-3", "stock": "Low", "global_net": True}]},
                "NVIDIA RTX PRO 6000 Blackwell Server Edition": {"level": "Low", "regions": [{"id": "EU-CZ-1", "stock": "Low", "global_net": True}]},
                "NVIDIA GeForce RTX 5090": {"level": "Low", "regions": [{"id": "EUR-NO-1", "stock": "Low", "global_net": False}]},
                "NVIDIA RTX A6000": None,
            }
            got = {g["name"]: g for g in machines.choice(self.GPUS, stock, book)}
            # 24 GB cards and MIG slices are excluded; 32 GB RTX 5090 and 48-180 GB cards are surfaced
            self.assertNotIn("RTX A5000", got)
            self.assertFalse(any("MIG" in k for k in got))
            self.assertIn("RTX 5090", got)
            self.assertIn("RTX PRO 6000 Blackwell", got)

            # L40S is >2x faster than L40 (and cheaper per picture!)
            self.assertGreater(got["L40"]["master"]["seconds"], got["L40S"]["master"]["seconds"] * 2.0)
            self.assertGreater(got["L40"]["master"]["usd"], got["L40S"]["master"]["usd"])
            self.assertIn("Half L40S tensor speed", got["L40"]["warn_tags"])
            self.assertTrue(any("Slower & costlier/pic than" in w for w in got["L40"]["warn_tags"]))

            # Per-datacenter regions, swap-inclusive interactive draft times, and VRAM fit notes are preserved
            self.assertEqual((got["A40"]["stock"], got["L40S"]["stock"], got["RTX A6000"]["stock"]), ("few", "plenty", "none"))
            self.assertEqual(got["L40S"]["regions"], ["EU-RO-1", "CA-MTL-3"])
            self.assertEqual(got["L40S"]["region_count"], 2)
            self.assertIn("0s swap", got["RTX PRO 6000 Blackwell"]["vram_note"])
            self.assertLess(got["RTX PRO 6000 Blackwell"]["swap_factor"], 1.0)
            # 96 GB RTX PRO 6000 pays 0s prompt-swap penalty (draft ~4s), beating 32 GB RTX 5090 (~23s with RAM swap)
            self.assertLess(got["RTX PRO 6000 Blackwell"]["draft"]["seconds"], got["RTX 5090"]["draft"]["seconds"])
            self.assertIn("Recommended", got["RTX PRO 6000 Blackwell"]["tags"])
            self.assertEqual(got["RTX 5090"]["tags"], [])
            self.assertTrue(any("32 GB tight VRAM" in w for w in got["RTX 5090"]["warn_tags"]))

            self.assertAlmostEqual(got["L40S"]["master"]["usd"], 130 / 3600 * 1.09, 4)
            self.assertEqual((got["L40S"]["master"]["known"], got["RTX A6000"]["master"]["known"], got["H200"]["master"]["known"]), ("measured", "estimate", "estimate"))
            self.assertIn("Cheapest per picture", got["L40S"]["tags"])
            for s in (100, 104, 90):
                machines.took("NVIDIA H200", "master", s, book)
            self.assertEqual(machines.seconds_on("NVIDIA H200", "master", book), (100.0, "measured"))  # what was drawn here counts from the third picture on


if __name__ == "__main__":
    unittest.main()
