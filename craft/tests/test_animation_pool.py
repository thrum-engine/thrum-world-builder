"""Cross-character checks compare independently built rigs on one recorded library."""
import copy
import unittest
from pathlib import Path

from thrum_pipeline.sculpt.joint import animation_pool as pool


class AnimationPoolTests(unittest.TestCase):
    def setUp(self):
        self.spec = dict(performer="shared", movements=["Bend"], members=[
            dict(subject=key, tag="v1", sheets="workspace/source/"+key, speech=key=="a")
            for key in ("a", "b", "c")])
        self.rows = [dict(actor=key+"-v1", body=key, skeleton="rig"+key, joints=89, clips=2, tracks={"Bend":key, "Idle":key},
                          transfers={"Bend":dict(track="chosen", cameras=[0,2], exposures=65,
                                                 scale=s, grasp=[[9,14],[-1,-1]])},
                          face="face"+key, mouth="teeth"+key, expressions=["Sad","Happy"], performer="shared",
                          motion_movies={"Bend":"demo.mp4"})
                     for key,s in zip(("a","b","c"),(1.,.91,1.12))]
        self.rows[0].update(captures=2,readings=3)

    def test_complete_even_when_a_new_member_has_no_speech_yet(self):
        self.assertEqual(pool.compare(self.spec,self.rows), ["Bend"])
        self.assertEqual([x.actor for x in pool.members(self.spec)], ["a-v1","b-v1","c-v1"])

    def test_compare_every_pair_including_later_additions(self):
        for field in ("body", "skeleton", "face", "mouth"):
            other=copy.deepcopy(self.rows)
            other[2][field]=other[1][field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                pool.compare(self.spec,other)

    def test_wrong_actor_missing_takes_or_changed_finger_timing_fail(self):
        for key,v in (("actor","other"),("captures",0),("tracks",{"Bend":"a"}),("expressions",["Sad"]),
                      ("motion_movies",{}),("performer","other"),("transfers",{})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                pool.compare(self.spec,[{**self.rows[0],key:v},*self.rows[1:]])
        for key,v in (("cameras",[1,2]),("grasp",[[8,14],[-1,-1]]),("track","else"),("exposures",62)):
            other=copy.deepcopy(self.rows)
            other[2]["transfers"]["Bend"][key]=v
            with self.subTest(field=key), self.assertRaises(ValueError):
                pool.compare(self.spec,other)
        with self.assertRaises(ValueError):
            pool.compare(self.spec,self.rows[:2])
        with self.assertRaises(ValueError):
            pool.compare({**self.spec,"movements":["Bend","Turn"]},self.rows)

    def test_one_independent_command_per_member(self):
        a,b,c=pool.members(self.spec)
        command = pool.command(b, self.spec["performer"],"build")
        self.assertIn("workspace/joint/b",command)
        self.assertIn("b-v1",command)
        self.assertIn("workspace/source/b",command)
        self.assertIn("--animate",command)
        self.assertNotIn("--list",command)
        self.assertIn("--list",pool.command(c,"shared","list"))
        self.assertIn("check: animation files",pool.command(a,"shared","check"))

    def test_bad_members_fail_before_any_job(self):
        for update in (dict(subject="a"),dict(subject="../d"),dict(subject="b;exit"),dict(sheets="../folder"),
                       dict(sheets="/tmp"),dict(sheets="workspace/source/a"),dict(tag="--skip"),dict(speech="no")):
            other=copy.deepcopy(self.spec)
            other["members"][1].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                pool.members(other)

    def test_studio_pool_is_registered_and_extensible(self):
        import json
        spec=json.loads(pool.DEFAULT_POOL.read_text())
        self.assertTrue({"ciara-new-v1","rehearsal-new-v2"} <= {x.actor for x in pool.members(spec)})
        self.assertTrue({"Walk","Jog","Jump","Wave","Turn","PickUp","Run"} <= set(spec["movements"]))
        self.assertTrue({"back","keys"} <= set(spec["shared_lines"]))
        self.assertTrue({"ciara-new-v1","rehearsal-new-v2"} <= {x.actor for x in pool.members(spec) if x.speech})

    def test_only_a_complete_pool_supplies_the_viewer(self):
        import json
        import tempfile
        from unittest.mock import patch, Mock
        self.spec["members"][0]["label"]="Speaker A"
        with tempfile.TemporaryDirectory() as sandbox, patch.object(pool, "ROOT", Path(sandbox)):
            with patch.object(pool.subprocess, "run",return_value=Mock(returncode=0)) as build, \
                    patch.object(pool.receipt, "read",side_effect=[{"verified":r} for r in self.rows]):
                pool.run(self.spec,"check")
                self.assertEqual(build.call_count,3)
                for call in build.call_args_list:
                    self.assertEqual(call.kwargs["env"]["THRUM_OFFLINE"],"1")
            index=Path(sandbox)/"web/.local-reference/pool.json"
            members=json.loads(index.read_text())["members"]
            self.assertEqual([m["id"] for m in members],["a-v1","b-v1","c-v1"])
            self.assertEqual(members[0]["label"],"Speaker A")
            self.assertTrue(members[0]["speech"])
            self.assertFalse(members[1]["speech"])
            self.assertNotIn("sheets",index.read_text())
            self.assertEqual(members[2]["body"],"c")

    def test_failure_does_not_skip_other_members_or_trust_an_old_receipt(self):
        from unittest.mock import patch, Mock
        import tempfile
        with tempfile.TemporaryDirectory() as sandbox, patch.object(pool, "ROOT", Path(sandbox)), \
                patch.object(pool.subprocess, "run",side_effect=[Mock(returncode=i) for i in [1,0,0]]) as build, \
                patch.object(pool.receipt, "read",side_effect=[ValueError("old"),{"verified":self.rows[2]}]) as read:
            with self.assertRaisesRegex(ValueError, "a-v1.*b-v1"):
                pool.run(self.spec,"build")
            self.assertEqual(build.call_count,3)
            self.assertEqual(read.call_count,2)
            self.assertFalse((Path(sandbox)/"web/.local-reference/pool.json").exists())

    def test_listing_does_not_export_or_validate_previous_runs(self):
        from unittest.mock import patch, Mock
        import tempfile
        with tempfile.TemporaryDirectory() as sandbox, patch.object(pool, "ROOT", Path(sandbox)), \
                patch.object(pool.subprocess, "run",return_value=Mock(returncode=0)), patch.object(pool.receipt, "read") as read:
            pool.run(self.spec,"list")
            read.assert_not_called()
            self.assertFalse((Path(sandbox)/"web").exists())

    def test_staged_listing_never_publishes_and_does_not_read_old_receipts(self):
        import tempfile
        from unittest.mock import patch, Mock
        with tempfile.TemporaryDirectory() as sandbox, patch.object(pool, "ROOT", Path(sandbox)), \
                patch.object(pool.subprocess, "run",return_value=Mock(returncode=0)) as build, \
                patch.object(pool.receipt, "read") as read:
            pool.run(self.spec, "list", Path(sandbox)/"studio")
            self.assertIn("--list", build.call_args.args[0])
            self.assertEqual(build.call_count, 3)
            read.assert_not_called()
            self.assertFalse((Path(sandbox)/"studio").exists())

    def test_recheck_cannot_approve_a_changed_solver_input(self):
        from unittest.mock import patch, Mock
        from thrum_pipeline.sculpt.joint import person
        member = pool.members(self.spec)[0]
        with patch.object(person, "animation_steps", return_value=[
                Mock(check=True), person.Step("rig", (), (), (), (), 1)]), \
                patch.object(person, "Book"), patch.object(person, "stale", return_value="changed: face"):
            with self.assertRaisesRegex(ValueError, "needs --build.*rig, changed: face"):
                pool.require_current(member, self.spec["performer"])

    def test_labels_are_optional_distinct_nonempty_names(self):
        for label in ["  ", 42, "b"]:
            spec=copy.deepcopy(self.spec)
            spec["members"][0].update(label=label)
            with self.subTest(label=label), self.assertRaises(ValueError):
                pool.members(spec)

    def test_same_lines_require_independent_films_and_the_same_words(self):
        self.spec["shared_lines"] = ["reply"]
        for index in (0, 2):
            self.spec["members"][index]["speech"] = True
            self.rows[index].update(captures=1, readings=2, dialogue={
                "reply": {"words":["maybe", "later"], "movies":[str(index)*64]}})
        self.assertEqual(pool.compare(self.spec, self.rows), ["Bend"])
        for bad in (None, {}, {"reply":{"words":["tonight"], "movies":["2"*64]}},
                    {"reply":{"words":["maybe","later"], "movies":[]}},
                    {"reply":{"words":["maybe","later"], "movies":["2"*64, "0"*64]}}):
            changed = copy.deepcopy(self.rows)
            changed[2]["dialogue"] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "c-v1.*reply"):
                pool.compare(self.spec, changed)

    def test_shared_lines_must_name_comparable_readings(self):
        for bad in ("reply", [None], [""], ["yes", "yes"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pool.members({**self.spec, "shared_lines":bad})

    def test_repeated_voice_uses_one_movie(self):
        from thrum_pipeline.sculpt.joint.mocap.verify import spoken
        take = {"id":"reply", "text":"Maybe later!", "words":[[0,5,.1,.4],[6,11,.4,.7]]}
        dialogue = {}
        spoken(dialogue, take, "a"*64)
        spoken(dialogue, {**take, "text":"maybe later."}, "a"*64)
        spoken(dialogue, take, "b"*64)
        self.assertEqual(dialogue, {"reply":{"words":["maybe", "later"], "movies":["a"*64,"b"*64]}})
        for row in ({**take, "text":"Maybe today!"}, {**take, "words":[]},
                    {**take, "words":[[6,150,.1,.4]]}):
            with self.assertRaises(ValueError):
                spoken(dialogue, row, "c"*64)
