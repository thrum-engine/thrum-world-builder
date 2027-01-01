"""The one command for a whole person: order, what counts as out of date, and what a failure stops. No real step runs here."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from thrum_pipeline.sculpt.joint import person
from thrum_pipeline.sculpt.joint.person import STEPS, Book, Step, builds_on, stale, words


class Table(unittest.TestCase):
    def test_motion_and_lip_checks_wait_for_their_inputs(self):
        steps = {s.name: s for s in STEPS}
        self.assertIn("motion", builds_on("expressions"))
        for expression in ("Calm", "Smile", "SmileTeeth"):
            self.assertTrue(any(f.endswith(f"/pictures/{expression}.jpg") for f in steps["motion"].reads))
        for name in ("voice", "lips", "expressions"):
            self.assertIn("check: lips", builds_on(name))
        self.assertIn("check: body language", builds_on("clothing"))

    def test_every_step_comes_after_what_it_needs(self):
        seen = set()
        for s in STEPS:
            self.assertLessEqual(set(s.after), seen, s.name)
            seen.add(s.name)

    def test_no_step_names_a_person(self):
        for s in STEPS:
            text = " ".join((*s.run, *s.reads, *s.makes)).lower()
            for name in ("ciara", "henrik", "/users/"):
                self.assertNotIn(name, text, s.name)

    def test_every_command_can_be_written_out(self):
        w = words(Path("workspace/joint/nobody"), "v1", "nobody-v1", "nobody", "")
        for s in STEPS:
            for t in (*s.run, *s.reads, *s.makes):
                self.assertNotIn("{", t.format(**w))

    def test_a_new_body_reaches_everything_made_from_it(self):
        self.assertLessEqual({"actor", "skin", "hair", "clothing", "flesh", "rest", "check: likeness"}, builds_on("sculpt"))
        self.assertNotIn("sculpt", builds_on("hair"))


class Films(unittest.TestCase):
    """A person without films, and files no step makes."""

    def setUp(self):
        self.old = person.ROOT
        self.tmp = tempfile.TemporaryDirectory()
        person.ROOT = Path(self.tmp.name)
        self.w = words(Path("workspace/joint/nobody"), "v1", "nobody-v1", "nobody", "")

    def tearDown(self):
        person.ROOT = self.old
        self.tmp.cleanup()

    def put(self, path):
        f = person.ROOT / path.format(**self.w)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")

    def test_a_step_over_films_is_idle_until_there_is_one(self):
        step = Step("films", (), ("{A}/filmed/*.npz", "{A}/face.json"), (), ())
        self.assertTrue(person.idle(step, self.w))
        self.put("{A}/face.json")
        self.assertTrue(person.idle(step, self.w))  # only the first entry decides
        self.put("{A}/filmed/one.npz")
        self.assertFalse(person.idle(step, self.w))

    def test_a_step_that_reads_one_named_file_is_never_idle(self):
        self.assertFalse(person.idle(Step("x", (), ("{A}/face.json",), (), ()), self.w))
        self.assertFalse(person.idle(Step("x", (), (), (), ()), self.w))

    def test_files_no_step_makes_are_named(self):
        self.put("{A}/character.glb")
        self.put("{L}/hair/{id}/hair.bin")
        self.assertEqual([], person.orphans(self.w))
        self.put("{A}/somebody_tried_this.json")
        self.assertEqual(["{A}/somebody_tried_this.json".format(**self.w)], person.orphans(self.w))


class Stale(unittest.TestCase):
    def setUp(self):
        self.old = person.ROOT
        self.tmp = tempfile.TemporaryDirectory()
        person.ROOT = Path(self.tmp.name)
        (person.ROOT / "in.txt").write_text("one")
        self.book, self.step = Book(person.ROOT / "book"), Step("x", (), ("in.txt",), ("out.txt",), ())

    def tearDown(self):
        person.ROOT = self.old
        self.tmp.cleanup()

    def test_missing_then_known_then_changed(self):
        self.assertIn("missing", stale(self.step, {}, self.book))
        (person.ROOT / "out.txt").write_text("made")
        self.assertIn("never", stale(self.step, {}, self.book))
        self.book.note("x", ok=True, read=self.book.reading(["in.txt"]))
        self.assertEqual("", stale(self.step, {}, self.book))
        (person.ROOT / "in.txt").write_text("one")  # written again with the same content
        self.assertEqual("", stale(self.step, {}, self.book))
        (person.ROOT / "in.txt").write_text("two")
        self.assertIn("changed", stale(self.step, {}, self.book))

    def test_a_failure_is_tried_again(self):
        (person.ROOT / "out.txt").write_text("half made")
        self.book.note("x", ok=False, read=self.book.reading(["in.txt"]))
        self.assertIn("failed", stale(self.step, {}, self.book))


    def test_what_a_later_step_writes_on_purpose_is_no_news(self):
        (person.ROOT / "out.txt").write_text("made")
        self.book.note("x", ok=True, read=self.book.reading(["in.txt"]))
        (person.ROOT / "in.txt").write_text("written over again")
        self.book.knows("x", ["in.txt"], ["other.txt"])
        self.assertIn("changed", stale(self.step, {}, self.book))
        self.book.knows("x", ["in.txt"], ["in.txt"])
        self.assertEqual("", stale(self.step, {}, self.book))

    def test_of_a_shared_book_only_ones_own_entry_counts(self):
        shelf = person.ROOT / "cast.json"
        shelf.write_text('{"ann": 1, "bob": 1}')
        before = self.book.reading(["cast.json#ann"])
        shelf.write_text('{"ann": 1, "bob": 2, "new": 3}')
        self.assertEqual(before, self.book.reading(["cast.json#ann"]))
        shelf.write_text('{"ann": 2, "bob": 2}')
        self.assertNotEqual(before, self.book.reading(["cast.json#ann"]))

    def test_nested_cast_tracks_changes_to_the_actors_own_lines_and_voices(self):
        book = {
            "cast": {"ann": {"voices": ["a"], "lines": ["hello"]}},
            "voices": {"a": {"name": "First"}, "b": {"name": "Other"}},
            "lines": {"hello": {"text": "Hi.", "mood": "Warm"}},
            "moods": {"Warm": {"breath": 1}},
        }

        def read():
            (person.ROOT / "cast.json").write_text(json.dumps(book))
            return self.book.reading(["cast.json#cast/ann"])

        before = read()
        book["voices"]["b"]["name"] = "Somebody else"
        book["lines"]["bye"] = {"text": "Bye.", "mood": "Cold"}
        self.assertEqual(before, read())
        for field in (book["voices"]["a"], book["lines"]["hello"], book["moods"]["Warm"]):
            before = read()
            field["changed"] = True
            self.assertNotEqual(before, read())
        before = read()
        book["cast"]["ann"]["voices"].append("b")
        self.assertNotEqual(before, read())


class Commands(unittest.TestCase):
    def test_those_for_the_rented_machine_travel_together(self):
        step = Step("x", (), (), (), ("a", person.Away("b"), person.Away("c"), person.Page("d"), "e"))
        self.assertEqual([(str, ["a"]), (person.Away, ["b", "c"]), (person.Page, ["d"]), (str, ["e"])], person.commands(step))

    def test_hyphenated_studio_subject_does_not_inherit_the_wrong_pictures(self):
        w = words(Path("workspace/joint/nora-lee"), "v2", "nora-lee-v2", "nora-lee", "", "studio-test")
        self.assertEqual((w["who"], w["performer"]), ("nora-lee", "studio-test"))
        motion = next(s for s in STEPS if s.name == "motion")
        self.assertIn("motion/studio-test/", motion.reads[0].format(**w))
        self.assertIn("films.json#studio-test", motion.reads[1].format(**w))
        self.assertIn("mocap.fit nora-lee-v2 --performer studio-test", motion.run[1].format(**w))
        self.assertIn("expressions/nora-lee-v2", " ".join(motion.reads).format(**w))
        for step in (s for s in STEPS if s.name != "motion"):
            self.assertNotIn("studio-test", " ".join((*step.run, *step.reads, *step.makes)).format(**w))
        self.assertEqual(words(Path("ws"), "v1", "nora-lee-v1", "nora-lee", "")["performer"], "nora-lee")

    def test_an_id_is_a_person_and_a_version(self):
        for given in ("nora", "nora-p1", "nora--lee-v1", "nora-lee-v", "-lee-v1"):
            with mock.patch("sys.argv", ["person", "ws", "--tag", "v1", "--id", given]), self.assertRaises(SystemExit):
                person.main()


class Running(unittest.TestCase):
    def run_table(self, table, fails=(), only=()):
        ran = []

        def perform(step, w, book, machine):
            ran.append(step.name)
            ok = step.name not in fails
            book.note(step.name, ok=ok, read="", seconds=0)
            return ok

        with tempfile.TemporaryDirectory() as t, mock.patch.object(person, "ROOT", Path(t)), mock.patch.object(person, "STEPS", table), mock.patch.object(person, "perform", perform), mock.patch("sys.argv", ["person", "ws", "--tag", "v1", "--id", "a-v1", "--pictures", "a", *only]):
            code = person.main()
        return ran, code

    TABLE = (Step("a", (), (), ("a",), ()), Step("b", ("a",), (), ("b",), ()), Step("c", ("a",), (), ("c",), ()), Step("d", ("b", "c"), (), ("d",), ()))

    def test_order(self):
        ran, code = self.run_table(self.TABLE)
        self.assertEqual(("a", "d", 0), (ran[0], ran[-1], code))
        self.assertEqual({"a", "b", "c", "d"}, set(ran))

    def test_partial_run_never_claims_full_success(self):
        for args in (("--only", "a, c"), ("--from", "c")):
            with self.subTest(args=args), redirect_stdout(io.StringIO()) as out:
                ran, code = self.run_table(self.TABLE, only=args)
                self.assertEqual(code, 0)
                self.assertEqual(len(ran), 2)
                self.assertIn("2 of 4", out.getvalue())
                self.assertNotIn("every check passed", out.getvalue())

    def test_empty_check_selection_is_an_error(self):
        with self.assertRaisesRegex(SystemExit, "No steps match"):
            self.run_table(self.TABLE, only=("--only", "a", "--checks"))

    def test_order_holds_through_a_step_nobody_asked_for(self):
        chain = (Step("a", (), (), ("a",), ()), Step("b", ("a",), (), ("b",), ()), Step("c", ("b",), (), ("c",), ()))
        ran, _ = self.run_table(chain, fails=("a",), only=("--only", "a,c"))
        self.assertEqual(["a"], ran)

    def test_a_failure_stops_only_what_builds_on_it(self):
        ran, code = self.run_table(self.TABLE, fails=("b",))
        self.assertEqual({"a", "b", "c"}, set(ran))
        self.assertEqual(1, code)


if __name__ == "__main__":
    unittest.main()
