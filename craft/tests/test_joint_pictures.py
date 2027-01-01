"""The pictures of a person: the whole way for somebody who does not exist, without a rented card, and the rules that every tool keeps."""

import ast
import builtins
import contextlib
import importlib
import io
import json
import os
import re
import subprocess as sp
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

from thrum_pipeline.sculpt.joint import pictures
from thrum_pipeline.sculpt.joint.pictures import go, people, pods, rehearse, run, steps, video_files, ways, whole
from thrum_pipeline.sculpt.joint.pictures import queue_ as q

HERE = Path(pictures.__file__).parent
MODELS = [pictures.CRAFT / ".cache" / n for n in ("face_landmarker.task", "body83/hand_landmarker.task", "gnm")]  # pipeline/landmarks.py and proof/83-body/samples.py fetch the first two, docs/architecture.md tells of the third


class Way(unittest.TestCase):
    @unittest.skipUnless(all(m.exists() for m in MODELS), f"needs {' and '.join(map(str, MODELS))}")
    def test_from_words_to_the_finished_list(self):
        with tempfile.TemporaryDirectory() as folder:
            done = sp.run([sys.executable, "-W", "ignore", "-m", f"{pictures.__name__}.rehearse", folder], cwd=pictures.CRAFT, env=os.environ | {"THRUM_WORKSPACE": ""}, capture_output=True, text=True)
            self.assertEqual(0, done.returncode, "\n".join((done.stdout + done.stderr).splitlines()[-25:]))
            home = Path(folder) / "workspace/studies/pictures"
            jobs, made = json.loads((home / "jobs.json").read_text()), json.loads((home / "index.json").read_text())["pictures"]
            self.assertEqual({"made"}, {j["state"] for j in jobs.values()})
            self.assertLessEqual({n for n, j in jobs.items() if "machine" in j}, {p["name"] for p in made})
            self.assertTrue(all((home / p["file"]).is_file() for p in made))
            self.assertGreater(len(jobs), 200)
            self.assertGreater(sum(j.get("kind") == "clip" for j in jobs.values()), 20)
            text = json.dumps(jobs)
            self.assertNotIn(folder, text)  # a job names its files as "workspace/...", so that it can be read elsewhere
            self.assertNotRegex(text.lower(), r"\{[a-z_]+\}|\bciara\b|\bhenrik\b|\birish\b")
            self.assertEqual([], [n for n, j in jobs.items() if "how" in j and "machine" in j and (j["how"].get("sampler"), j["how"].get("steps")) != ("euler", 6)])
            self.assertFalse((home / "pods.json").exists())


class Drawing(unittest.TestCase):
    """The two ways that won, and nothing else unless a job says so."""

    def graph(self, how: dict, names: list[str]) -> dict:
        g = run.text_graph({"prompt": "skin", "seed": 7, "size": [4096, 4096], "how": how}, names)
        self.assertEqual(("euler", 6), (g["63"]["inputs"]["sampler_name"], g["64"]["inputs"]["steps"]))
        self.assertEqual((4096, 4096), (g["20"]["inputs"]["width"], g["20"]["inputs"]["height"]))
        self.assertEqual(["20", 1], g["65"]["inputs"]["latent_image"])  # drawn from noise alone
        return g

    def test_from_words_and_a_seed(self):
        g = self.graph(ways.WORDS, [])
        self.assertEqual("EmptyImage", g[g["20"]["inputs"]["images.image_1"][0]]["class_type"])

    def test_after_a_picture_that_has_to_hold(self):
        g = self.graph(ways.SHOWN, ["start.png"])
        self.assertEqual("start.png", g[g[g["20"]["inputs"]["images.image_1"][0]]["inputs"]["image"][0]]["inputs"]["image"])

    def test_sixteen_megapixels(self):
        if not os.environ.get("THRUM_PICTURE_SIDE"):
            for w, h in (ways.SQUARE, ways.TALL, ways.LONG, ways.WIDE):
                self.assertAlmostEqual(16.4, w * h / 1e6, delta=.6)


class Elsewhere(unittest.TestCase):
    """Everything a tool writes lands in an empty folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        for where, names in ((q, {"PICTURES": "", "KEEP": "state", "JOBS": "jobs.json", "PICKS": "picks.json", "INDEX": "index.json"}), (people, {"PICTURES": "", "PLAYGROUND": "playground"}), (go, {"PICTURES": ""}),
                             (pods, {"STATE": "pods.json", "KEEP": "state", "LIMITS": "limits.json", "LEDGER": "LEDGER.md"})):
            for name, file in names.items():
                self.enterContext(mock.patch.object(where, name, self.home / file))


class Rules(Elsewhere):
    def test_nothing_is_rented_without_leave(self):
        with mock.patch.object(pods, "_rp_request", side_effect=AssertionError("asked the provider")), mock.patch.object(pods, "ensure_ssh_key", side_effect=AssertionError("made a key")):
            for limits in (None, {"most_at_once": 0, "most_per_hour": 9, "cap": 99}, {"most_at_once": 1, "most_per_hour": 9, "cap": 0}):
                if limits:
                    pods.LIMITS.write_text(json.dumps(limits))
                    pods.STATE.write_text(json.dumps({"old": {"rate": 1, "started": 0, "ended": 3600}}))
                with self.assertRaises(SystemExit):
                    pods.rent(60)

    def test_nobody_kept_for_the_final_test(self):
        for name in ("sanaa", "lev", "holdout_unseen_a", "holdout_01_ananya"):
            with self.assertRaisesRegex(SystemExit, "final test"):
                people.draft(name, name, f"cohort_{name}")

    def test_nothing_is_asked_for_before_the_words_are_read_over(self):
        job = {"name": "juna_x", "person": "juna", "sources": [{"pick": "juna_neutral"}], "seed": 1, "priority": 1}
        (self.home / "juna").mkdir()
        (self.home / "juna/words.json").write_text('{"read_over": false}')
        with self.assertRaisesRegex(SystemExit, "read_over"):
            q.add([job])
        (self.home / "juna/words.json").write_text('{"read_over": true}')
        self.assertEqual(1, q.add([job]))

    def test_a_picture_waits_for_the_choice_it_is_built_on(self):
        q.add([{"name": "juna_laugh", "person": "juna", "sources": [{"pick": "juna_neutral"}], "seed": 1, "priority": 1}])
        self.assertIsNone(q.claim("m"))
        q.INDEX.write_text(json.dumps({"pictures": [{"name": "juna_neutral_s2", "file": "juna/juna_neutral_s2.png"}]}))
        with mock.patch.object(sys, "argv", ["queue_", "keep", "juna_neutral_s2"]):
            q.main()
        self.assertEqual("juna_laugh", q.claim("m")["name"])
        self.assertIsNone(q.claim("m"))

    def test_a_whole_figure_wears_the_same_as_everybody(self):
        """And one without it is not even saved."""
        for frame, wears in (("female", "tank top"), ("male", "singlet")):
            (self.home / frame).mkdir()
            (self.home / frame / "words.json").write_text(json.dumps(people.described(rehearse.RECORD | {"frame": frame})))
            text = whole.words(frame)
            self.assertIn(whole.WEAR[frame == "female"], text)
            self.assertIn(wears, text)
            self.assertNotRegex(text, r"\{|, ,|  |,\.")
        for skin in ((226, 190, 170), (150, 105, 80), (82, 62, 52)):  # from fair to very dark
            for cloth, saved in (((150, 151, 154), True), (skin, False)):
                im = Image.new("RGB", (400, 600), (236, 236, 233))
                d = ImageDraw.Draw(im)
                for box in ((178, 40, 222, 108), (100, 130, 130, 330), (270, 130, 300, 330), (150, 300, 196, 560), (204, 300, 250, 560)):  # head, arms, legs
                    d.ellipse(box, fill=skin)
                d.rectangle((130, 120, 270, 312), fill=cloth), d.rectangle((188, 95, 212, 125), fill=skin)
                d.rectangle((120, 135, 280, 155), fill=cloth)
                png = io.BytesIO()
                im.save(png, "PNG")
                self.assertEqual(saved, not run.refused({"study": "whole", "sources": []}, png.getvalue()), (skin, cloth))

    def test_a_script_for_the_rented_machine_knows_all_its_names(self):
        """It runs only there: a missing import would show when the card is paid for."""
        for script in (video_files.REMOTE, pods.REMOTE_BOOTSTRAP_SCRIPT):
            nodes = list(ast.walk(ast.parse(script)))
            known = set(dir(builtins)) | {"__file__", "__name__"} | {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | {n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.ExceptHandler))}
            known |= {n.arg for n in nodes if isinstance(n, ast.arg)} | {(a.asname or a.name).split(".")[0] for n in nodes if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
            self.assertEqual(set(), {n.id for n in nodes if isinstance(n, ast.Name)} - known)

    def test_no_tool_knows_a_person(self):
        """Neither words, nor choices, nor names: those lie in the person's folder. Explanations may name one as an example."""
        for f in HERE.glob("*.py"):
            tree = ast.parse(f.read_text())
            told = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr)}
            for n in ast.walk(tree):
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in told and not (f.stem == "steps" and " " in n.value):
                    self.assertNotRegex(n.value.lower(), r"ciara|henrik|idris|zuri|/users/", f"{f.name}:{n.lineno}")


class Next(Elsewhere):
    """go.py: what comes next, and with which number it stops."""

    A, B, C, D = (steps.Step("Asks for two heads.", ("ask x",), ("job:juna_a",)), steps.Step("Which head?", ("queue_ keep juna_a",), ("pick:juna_a",), eye=True), steps.Step("Which hand?", ("queue_ keep juna_b",), ("pick:juna_b",), eye=True),
                  steps.Step("Lays them side by side.", ("lamps put",), ("sheet.json",)))
    WAY = {"1. One": (A, steps.CARD, B, C, D), "2. Two": (steps.Step("Asks for a neck.", ("ask y",), ("job:juna_n",), needs=("workspace/body.npz",)), steps.ON)}

    def job(self, name: str, state: str, **more) -> None:
        with q.opened(q.JOBS, {}) as jobs:
            jobs[name] = {"name": name, "person": "juna", "state": state, "sources": [], **more}

    def next(self, to: int = 9) -> tuple[str, list[str]]:
        why, some = go.next_up({"pictures": "juna", "ws": "juna1", "tag": "v1"}, to)
        return why, [s.what.split()[-1] for s in some]

    def test_the_order(self):
        (self.home / "juna").mkdir()
        with mock.patch.object(steps, "WAY", self.WAY), mock.patch.object(go, "found", lambda f: self.home / f):
            self.assertEqual(("do", ["heads."]), self.next())
            self.job("juna_a", "new"), self.job("juna_b", "new"), self.job("juna_later", "new", sources=[{"pick": "juna_a"}])
            self.assertEqual("card", self.next()[0])
            self.job("juna_a", "made"), self.job("juna_b", "made")
            self.assertEqual(("choose", ["head?", "hand?"]), self.next())  # everything that can be looked at at the same time
            q.PICKS.write_text('{"juna_a": "a.png"}')
            self.assertEqual(("choose", ["hand?"]), self.next())  # what waits for a card since that choice does not stand in the way
            q.PICKS.write_text('{"juna_a": "a.png", "juna_b": "b.png"}')
            self.assertEqual(("do", ["side."]), self.next())
            (self.home / "juna/sheet.json").write_text("{}")
            self.assertEqual("done", self.next(to=1)[0])
            self.assertEqual("wait", self.next()[0])
            (self.home / "workspace").mkdir(), (self.home / "workspace/body.npz").touch()
            self.assertEqual(("do", ["neck."]), self.next())
            self.job("juna_n", "new")
            self.assertEqual("card", self.next()[0])
            self.job("juna_n", "failed"), self.job("juna_later", "made")
            self.assertEqual("done", self.next()[0])

    def test_the_number_it_stops_with(self):
        (self.home / "juna").mkdir()
        said = io.StringIO()
        with mock.patch.object(steps, "WAY", self.WAY), mock.patch.object(go, "found", lambda f: self.home / f), mock.patch.object(sys, "argv", ["go", "juna", "--ws", "juna1", "--tag", "v1"]), contextlib.redirect_stdout(said):
            for state, number in (("new", 4), ("made", 3)):
                with mock.patch.object(go, "do", lambda line, gb: self.job("juna_a", state)), self.assertRaises(SystemExit) as end:  # the tool that asks for it
                    go.main()
                self.assertEqual(number, end.exception.code)
                self.job("juna_a", "made")
            q.PICKS.write_text('{"juna_a": "a.png", "juna_b": "b.png"}')
            with mock.patch.object(go, "do"), self.assertRaisesRegex(SystemExit, "did not leave sheet.json"):
                go.main()
            (self.home / "juna/words.json").write_text('{"done": true}')
            go.main()
        self.assertIn("only with the owner's yes. pictures: 1, films: 0. About $0.01", said.getvalue())
        self.assertIn(".queue_ keep juna_b", said.getvalue())


class Table(unittest.TestCase):
    def test_every_command_is_a_tool_that_exists(self):
        for title, way in steps.WAY.items():
            for line in (l for s in (*way, steps.AGAIN) for l in (*s.sheet, *s.run, *s.other)):
                self.assertTrue(callable(importlib.import_module(f"{pictures.__name__}.{line.split()[0]}").main), line)

    def test_every_step_can_be_seen_to_be_done(self):
        for s in (s for way in steps.WAY.values() for s in way):
            self.assertTrue(s.paid or s.leaves, s.what)
            self.assertEqual(s.eye, bool(s.program and s.person), s.what)  # what a program could choose, and what a person has to

    def test_what_needs_an_eye_or_money_never_runs_by_itself(self):
        written = steps.text({"pictures": "juna", "ws": "juna1", "tag": "v1"})
        self.assertNotRegex(written, r"\{(pictures|ws|tag)\}")
        by_itself = "\n".join(l for l in written.splitlines() if l and not l.startswith("#"))
        self.assertIn(".sharpen start workspace/joint/juna1", by_itself)
        self.assertNotRegex(by_itself, r"\.pods |\.run |\.approve |queue_ (pick|keep)|--idle-minutes")
        self.assertTrue(all("THRUM_OFFLINE=1" in l for l in by_itself.splitlines()))


class OldPlace(unittest.TestCase):
    def test_a_line_at_the_old_place_leads_here(self):
        """Other studies call workspace/studies/pictures/tools/<tool>.py and import those files."""
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            (home / "queue_.py").write_text(f'import sys; sys.path.insert(0, {str(pictures.CRAFT)!r}); from {pictures.__name__} import stand_in; stand_in(__name__, "queue_")\n')
            (home / "other.py").write_text("import queue_ as q\nprint(q.__name__, q.PICKS.name)\n")
            env = os.environ | {"THRUM_WORKSPACE": folder}
            out = [sp.run([sys.executable, str(home / f"{n}.py")], capture_output=True, text=True, env=env, check=True).stdout for n in ("queue_", "other")]
        self.assertRegex(out[0], r"^\{\}\nwaiting for: \{\}")
        self.assertEqual(f"{pictures.__name__}.queue_ picks.json\n", out[1])


if __name__ == "__main__":
    unittest.main()
