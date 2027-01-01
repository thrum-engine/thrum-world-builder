import json
from pathlib import Path
import unittest

from thrum_pipeline.buildings.city.street import layout


class StreetTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((Path(__file__).parents[1] / "examples/assets/street.json").read_text())

    def test_swap_keeps_addresses(self):
        plans, mixed = layout(**self.spec)
        _, sealed = layout(**self.spec, sealed=True)
        self.assertEqual(sum(l["enterable"] for l in mixed["lots"]), 2)
        self.assertFalse(any(l["enterable"] for l in sealed["lots"]))
        last = 0
        for a, b in zip(mixed["lots"], sealed["lots"], strict=True):
            self.assertEqual(a["at"], b["at"])
            p = plans[a["design"]]
            self.assertGreater(a["at"][0] - p.a, last)
            last = a["at"][0] + p.a
            self.assertEqual(a["at"][2], -p.b)
        self.assertEqual(sealed["lots"][0]["model"], sealed["lots"][-1]["model"])

    def test_reorder_preserves_designs(self):
        plans, _ = layout(**self.spec)
        self.spec["row"].reverse()
        self.assertEqual(plans, layout(**self.spec)[0])

    def test_invalid_members(self):
        for name in ("clock/shell", "inn/unknown", "unknown", "../mill"):
            with self.assertRaises(ValueError):
                layout(**(self.spec | dict(row=[name])))
