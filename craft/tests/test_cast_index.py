import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from thrum_pipeline.sculpt.joint import animation_pool as pool, cast_index


class CurrentCast(unittest.TestCase):
    def setUp(self):
        self.spec = dict(performer="takes", movements=["Walk"], members=[
            dict(subject="north-new", tag="v3", label="North", aliases=["north", "north-v9"],
                 sheets="workspace/north", featured=True),
            dict(subject="bay", tag="v1", sheets="workspace/bay"),
        ])

    def test_featured_build_replaces_only_its_registered_lineage(self):
        actors = ["bay-v1", "bay-v2", "north-v9", "north-new-v1", "north", "north-new-v3", "north-cousin"]
        group = pool.members(self.spec)
        view = cast_index.current([dict(id=a, name=a) for a in actors], group)
        self.assertEqual([r["id"] for r in view], ["north-new-v3", "bay-v1", "bay-v2", "north-cousin"])
        self.assertEqual(view[0]["aliases"], ["north", "north-new-v1", "north-v9"])
        self.assertEqual(view[0]["name"], "North")
        self.assertEqual(cast_index.current(view, group), view)

    def test_an_older_numbered_export_cannot_restore_an_alias_to_the_menu(self):
        group = pool.members(self.spec)
        actors = ["north-new-v3", "north-v15", "north-west-v4", "north-v15-test"]
        rows = cast_index.current([dict(id=a) for a in actors], group)
        self.assertEqual([r["id"] for r in rows], ["north-new-v3", "north-v15-test", "north-west-v4"])
        self.assertIn("north-v15", rows[0]["aliases"])
        self.assertEqual(cast_index.current(rows, group), rows)

    def test_publication_order_and_republication_cannot_undo_the_selection(self):
        with tempfile.TemporaryDirectory() as path:
            home = Path(path)
            config = home / "cast.json"
            config.write_text(json.dumps(self.spec))
            with patch.object(cast_index, "DEFAULT_POOL", config):
                for actor in ["north", "north-new-v3", "north-v9", "north-new-v3"]:
                    cast_index.refresh(home, dict(id=actor, name=actor))
                rows = json.loads((home / "index.json").read_text())
                self.assertEqual([r["id"] for r in rows], ["north-new-v3"])
                self.assertEqual(rows[0]["name"], "North")
                self.assertTrue(rows[0]["featured"])

    def test_only_installed_replacements_hide_an_old_build(self):
        rows = [dict(id="north-v9", name="North")]
        self.assertEqual(cast_index.current(rows, pool.members(self.spec)), rows)

    def test_reject_ambiguous_or_malformed_aliases(self):
        for bad in (["bay-v1"], ["north"], ["id", "id"], ["../sibling"], "bay", [3]):
            self.spec["members"][1]["aliases"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pool.members(self.spec)
        self.spec["members"][1].update(aliases=[], featured=True)
        with self.assertRaises(ValueError):
            pool.members(self.spec)

    def test_installed_public_id_is_unique(self):
        group = pool.members(json.loads(pool.DEFAULT_POOL.read_text()))
        ids = ["ciara", "ciara-v7", "ciara-v8", "ciara-new-v1", "rehearsal-new-v2"]
        rows = cast_index.current([dict(id=k, name=k) for k in ids], group)
        self.assertEqual([r["id"] for r in rows], ["ciara-new-v1", "rehearsal-new-v2"])
        self.assertEqual(rows[0]["name"], "Ciara")
        self.assertEqual(set(rows[0]["aliases"]), set(ids[:3]))
