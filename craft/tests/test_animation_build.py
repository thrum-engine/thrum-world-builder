"""Exercise the studio continuation without rendering or using a paid service."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tests.test_performance_refs import HeadArchive
from thrum_pipeline.sculpt.joint import person
from thrum_pipeline.sculpt.joint.mocap.library import available
from thrum_pipeline.sculpt.joint.mocap.verify import read_clip


class Performances(HeadArchive, unittest.TestCase):
    def test_animation_uses_the_locked_cast_even_when_another_crop_is_sharper(self):
        from unittest.mock import patch
        from thrum_pipeline.sculpt.joint import mouth_lips

        with patch.object(person, "ROOT", self.root):
            w = person.words(Path("workspace/joint/model"), "v3", "model-v3", "different-name", "")
            folder = self.root/w["P"]
            folder.mkdir(parents=True)
            redrawn = folder/"model_neutral.png"
            redrawn.touch()
            self.assertNotIn("fitted lids", {s.name for s in person.animation_steps(w, self.root)})
            def step():
                return next(s for s in person.animation_steps(w, self.root) if s.name == "mouth")
            self.assertIn("--portrait", step().run[-1])
            self.assertEqual(mouth_lips.portraits([folder]), [redrawn])
            master = folder/"different-name_cast.png"
            master.touch()
            command = step().run[-1].format(**w)
            self.assertTrue(command.endswith(str(master.relative_to(self.root))))
            self.assertNotIn("neutral", command)
            self.assertIn("{P}/{pictures}_cast.png", step().reads)
            self.assertIn("workspace/studies/mouth/real/{id}/lips.json", step().makes)
            self.assertEqual(mouth_lips.portraits([folder]), [master])
            self.assertEqual(mouth_lips.portraits([redrawn, master]), [master])
            graph = {s.name: s for s in person.animation_steps(w, self.root)}
            lids = graph["fitted lids"]
            self.assertEqual(lids.after, ("rig",))
            self.assertIn("fitted lids", graph["check: animation files"].after)
            self.assertIn("{V}/onto_cast.json", lids.reads)
            self.assertIn("{P}/{pictures}_cast.png", lids.reads)
            for path in ("{L}/skin/{id}/skin.json", "{L}/skin/{id}/pigment.webp", "{L}/skin/model.npz"):
                self.assertIn(path, lids.reads)
            self.assertIn("{L}/eyes/{id}/lids.bin", lids.makes)
            self.assertIn(str(master.relative_to(self.root)), lids.run[0].format(**w))
            (folder/"other_cast.png").touch()
            with self.assertRaisesRegex(ValueError, "one casting"):
                mouth_lips.portraits([folder])

    def test_eyelid_motion_uses_only_the_matching_cast_camera(self):
        from unittest.mock import patch
        from thrum_pipeline.sculpt.joint import animation_lids, eyelids

        version = self.root / "v1"
        version.mkdir()
        note = version / "onto_cast.json"
        portrait = self.root / "different-name_cast.png"
        shut = self.root / "different-name_eyes_closed.png"
        camera = {"position": [0.0, 0.1, 0.6]}
        args = (self.root, "v1", "model-v1", portrait)
        with patch.object(eyelids, "build") as build:
            note.write_text(json.dumps({"picture": "another_cast", "camera": camera}))
            with self.assertRaisesRegex(ValueError, "face alignment"):
                animation_lids.fit(*args, shut)
            build.assert_not_called()
            note.write_text(json.dumps({"picture": portrait.stem, "camera": camera}))
            animation_lids.fit(*args, shut)
            build.assert_called_once_with(*args, shut=shut, camera=camera)
            note.unlink()
            animation_lids.fit(*args, shut)
            build.assert_called_with(*args, shut=shut, camera=None)

    def test_expression_geometry_matches_the_exported_rest(self):
        from unittest.mock import patch
        from thrum_pipeline.sculpt.joint import expressions

        class ReachedGeometry(Exception):
            pass

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            home = ws / "v1"
            home.mkdir()
            for filename in ("refined_rest.npy", "detail_rest.npy", "form_rest.npy"):
                (home / filename).touch()
                with (
                    self.subTest(filename),
                    patch.object(expressions, "Skin"),
                    patch.object(expressions, "Fine"),
                    patch.object(expressions.State, "load"),
                    patch.object(expressions, "body_vertices", return_value=(None, None, None)),
                    patch.object(expressions.np, "load", side_effect=ReachedGeometry) as load,
                ):
                    with self.assertRaises(ReachedGeometry):
                        expressions.build(ws, "v1", "subject-v1")
                    load.assert_called_once_with(home / filename)

    def test_capture_before_crowns_even_when_only_recordings_change(self):
        from unittest.mock import patch
        with patch.object(person, "ROOT", self.root):
            w = person.words(Path("workspace/joint/test-student"), "v3", "test-student-v3", "test-student", "", "model")
            marker = self.root/"workspace/studies/speech/capture/test-student/takes.json"
            marker.parent.mkdir(parents=True)
            record = {"slate_sha256": "a"*64, "movie_sha256": "b"*64}
            other = dict(record, movie_sha256="e"*64)
            marker.write_text(json.dumps({"lines": {"greeting": dict(record, additional=[other])}}))
            graph = person.animation_steps(w, self.root, voice=True)
            done = set()
            for step in graph:
                self.assertFalse(set(step.after)-done, step.name)
                done.add(step.name)
            self.assertNotIn("voice", done)
            speech = next(s for s in graph if s.name == "captured speech")
            self.assertIsNotNone(speech.incomplete)
            from dataclasses import replace
            from unittest.mock import Mock
            history=Mock(done={speech.name:{"ok":True,"read":{}}})
            history.reading.return_value={}
            ready=replace(speech,reads=(),makes=(),incomplete=lambda w:"missing: a.face.bin")
            self.assertIn("a.face.bin",person.stale(ready,{},history))
            frozen=replace(ready,incomplete=lambda w:"")
            folder="thrum_pipeline/sculpt/joint/speech/"
            history.reading.return_value={folder+name+".py":"2" for name in ("archive","direct")}
            self.assertEqual(person.stale(frozen,{},history),"")
            history.reading.return_value[folder+"capture.py"]="2"
            self.assertEqual(person.stale(frozen,{},history),"changed: "+folder+"capture.py")
            self.assertIn("web/.local-reference/{id}/index.json", speech.makes)
            mouth = next(s for s in graph if s.name == "mouth")
            for step in (speech,mouth):
                self.assertTrue(any(f.endswith("/lip_boundary.py") for f in step.reads), step.name)
            for char in ("b", "e"):
                name = "a"*16 + "-" + char*16 + ".mp4"
                self.assertIn("web/.local-reference/{id}/" + name, speech.makes)
            planning = [line for line in speech.run if " --measure " in line]
            self.assertEqual(len(planning), 2)
            self.assertEqual(speech.reservations(), (17, 17, 5, 1))
            self.assertIn(" --measured-only", speech.run[-2])
            self.assertIn("speech.comparison", speech.run[-1])
            self.assertIn("{L}/speech/{id}/speech.json",speech.makes)
            self.assertTrue(all("--actor {id}" in cmd for cmd in speech.run[-2:]))
            crowns = next(s for s in graph if s.name == "crowns")
            self.assertIn("{L}/speech/{id}/speech.json",crowns.reads)
            self.assertTrue(any("--edge-library {id}" in cmd for cmd in crowns.run))
            self.assertIn("--rest ",graph[-1].run[0])
            self.assertIn("{L}/speech/lips.json", graph[-1].makes)
            self.assertIn("crowns", person.builds_on("captured speech", graph))
            self.assertIn("captured speech", person.before("crowns", graph))
            self.assertIn("captured speech", person.before("speech folds", graph))
            self.assertIn("speech folds", person.before("living", graph))
            self.assertNotIn("speech folds", person.before("crowns", graph))
            lines = next(s for s in graph if s.name == "living")
            self.assertTrue(any(f.endswith("{id}_films.npz") for f in lines.reads))
            self.assertEqual(sum("--sources speech" in cmd for cmd in lines.run), 2)
            self.assertIn("captured speech", person.before("check: animation files", graph))
            with self.assertRaises(ValueError):
                person.animation_steps(w, None)

    def test_master_library_drives_lips_and_crowns_even_if_legacy_takes_exist(self):
        from unittest.mock import patch
        from thrum_pipeline.sculpt.joint.speech import replay

        home = self.root/"workspace/studies/speech"
        who = "test-student"
        old = home/"capture"/who
        old.mkdir(parents=True)
        (old/"takes.json").write_text("legacy library must remain untouched")
        source = home/"from-master"/who
        source.mkdir(parents=True)
        row = dict(slate_sha256="b"*64, movie_sha256="c"*64)
        (source/"takes.json").write_text(json.dumps(dict(format="multiview-1", character=who,
            lines=dict(keys=row), master="cast-v2")))
        with patch.object(person, "ROOT", self.root), patch.object(replay, "pending", return_value=[]):
            w = person.words(Path("workspace/joint")/who, "v1", who+"-v1", who, "", "model")
            graph = {s.name:s for s in person.animation_steps(w, self.root, voice=True)}
        folder = "workspace/studies/speech/from-master/{who}"
        self.assertIn(folder+"/master/cast-v2/profile.png", graph["captured speech"].reads)
        self.assertTrue(any(c.endswith(folder+"/master/cast-v2/head.png") for c in graph["mouth"].run))
        self.assertTrue(any(c.endswith("--master-library "+folder) for c in graph["crowns"].run))
        self.assertFalse(any("/speech/capture/" in name for s in graph.values() for name in s.reads))

    def test_master_fit_tracks_changes_to_the_deformation_solver(self):
        from unittest.mock import patch
        from thrum_pipeline.sculpt.joint.speech import replay

        actor = "test-student"
        marker = self.root/"workspace/studies/speech/capture"/actor/"takes.json"
        marker.parent.mkdir(parents=True)
        record = {"slate_sha256": "a"*64, "movie_sha256": "b"*64}
        marker.write_text(json.dumps({"lines": {"greeting": record}, "master": "same-head"}))
        with patch.object(person, "ROOT", self.root), patch.object(replay, "pending", return_value=[]):
            w = person.words(Path("workspace/joint")/actor, "v3", actor+"-v3", actor, "", "model")
            graph = person.animation_steps(w, self.root, voice=True)
        crowns = next(s for s in graph if s.name == "crowns")
        self.assertTrue(any("--master-library" in cmd for cmd in crowns.run))
        capture = next(s for s in graph if s.name == "captured speech")
        self.assertTrue(any(f.endswith("/mouth_edges.py") for f in capture.reads))
        for tool in ("mouth_motion", "mouth_folds", "mouth_roll", "mouth_performance",
                     "mouth_membrane", "lip_flow", "lip_capture", "mouth_teeth", "mouth_anatomy",
                     "mouth_contact", "mouth_occlusion", "mouth_gum", "mouth_data", "mouth_edges",
                     "mouth_incisal", "mouth_margin"):
            self.assertTrue(any(f.endswith("/"+tool+".py") for f in crowns.reads), tool)

    def test_partial_capture_reserves_a_new_slot_only_for_missing_pairs(self):
        from unittest.mock import patch
        from thrum_pipeline.sculpt.joint.speech import replay

        w = person.words(Path("workspace/joint/test-student"), "v3", "test-student-v3", "test-student", "", "model")
        record = {"slate_sha256": "a"*64, "movie_sha256": "b"*64}
        other = dict(record, movie_sha256="e"*64)
        marker = self.root / "workspace/studies/speech/capture/test-student/takes.json"
        marker.parent.mkdir(parents=True)
        marker.write_text(json.dumps({"lines": {"greeting": dict(record, additional=[other])}}))
        key = "a"*16 + "-" + "e"*16
        for missing, expected in (({key}, [17, 5, 1]), (set(), [5, 1])):
            with self.subTest(missing=missing), patch.object(person, "ROOT", self.root), \
                    patch.object(replay, "pending", return_value=missing):
                graph = person.animation_steps(w, self.root)
                step = next(s for s in graph if s.name == "captured speech")
                book = person.Book(self.root / "proof")
                # A nonzero return at binding must prevent publication of comparison video.
                codes = [0] * (len(expected)-2) + [2]
                for result, budget in ((codes, expected[:-1]), ([0]*len(expected), expected)):
                    with patch.object(person, "there", return_value=True), \
                            patch.object(person, "launch", side_effect=result) as launch:
                        self.assertEqual(person.perform(step, w, book, False), not any(result))
                    lines = [call.args[0] for call in launch.call_args_list]
                    self.assertEqual([float(q[q.index("--gb")+1]) for q in lines], budget)
                    self.assertTrue(all(q[1].endswith("/turn.py") and ".venv/bin/python" in q[-1] for q in lines))
                    self.assertIn("--measured-only", lines[len(missing)][-1])
                    if any(result):
                        self.assertTrue(all("speech.comparison" not in q[-1] for q in lines))
                    else:
                        self.assertIn("speech.comparison", lines[-1][-1])
                    self.assertEqual([q[-1].split()[-1] for q in lines if " --measure " in q[-1]], sorted(missing))

    def test_mismatched_budget_cannot_start_a_command(self):
        from unittest.mock import patch
        step = person.Step("short", (), (), (), ("python a", "python b"), local_gb=(1,))
        with patch.object(person, "launch") as launch, self.assertRaisesRegex(ValueError, "each command"):
            person.perform(step, {"id":"other"}, person.Book(self.root / "proof"), False)
        launch.assert_not_called()

    def test_one_command_orders_the_facial_steps(self):
        from unittest.mock import patch
        with patch.object(person, "ROOT", self.root):
            w = person.words(Path("workspace/joint/test-student"), "v3", "test-student-v3", "test-student", "", "model")
            graph = person.animation_steps(w, self.root)
            by = {q.name: q for q in graph}
            self.assertIn("performance pictures", person.before("motion", graph))
            self.assertIn("mouth", person.before("crowns", graph))
            self.assertIn("expressions", person.before("living", graph))
            self.assertNotIn("speech folds", by)
            self.assertEqual(sum("--sources photos" in cmd for cmd in by["living"].run), 2)
            self.assertTrue(any("test-student_laugh" in x.format(**w) for x in by["expressions"].reads))


class Continuation(unittest.TestCase):
    def setUp(self):
        self.w = person.words(Path("workspace/joint/long-name"), "v9", "long-name-v9", "long-name", "", "actor")
        self.plan = person.animation_steps(self.w, None)

    def test_only_speaking_builds_write_the_contact_table(self):
        path = "{L}/speech/lips.json"
        self.assertNotIn(path, self.plan[-1].makes)
        spoken = person.animation_steps({**self.w, "about": "test voice"}, None, voice=True)
        self.assertIn(path, spoken[-1].makes)

    def test_motion_checks_do_not_force_another_fit(self):
        from unittest.mock import Mock
        from dataclasses import replace
        step = next(s for s in self.plan if s.name == "motion")
        self.assertIsNotNone(step.incomplete)
        step = replace(step, makes=(), incomplete=lambda w:"")
        folder = "thrum_pipeline/sculpt/joint/mocap/"
        files = {folder+f+".py": "1" for f in ("verify", "stereo")}
        book = Mock(done={"motion": dict(ok=True, read=files)})
        book.reading.return_value = {**files, **{folder+k+".py": "2" for k in ("verify","check","comparison","receipt","showcase")}}
        self.assertEqual(person.stale(step, self.w, book), "")
        book.reading.return_value[folder+"stereo.py"] = "2"
        self.assertEqual(person.stale(step, self.w, book), "changed: "+folder+"stereo.py")

    def test_only_a_complete_frozen_library_is_independent_of_camera_capture(self):
        from dataclasses import replace
        from unittest.mock import Mock, patch

        with tempfile.TemporaryDirectory() as name, patch.object(person, "ROOT", Path(name)):
            home = Path(name)/"workspace/studies/motion/actor"
            home.mkdir(parents=True)
            take = dict(film="turn", kind="act", track_sha256="b"*64)
            for ext in (".mp4", ".json", ".performance.npz"):
                (home/("turn"+ext)).touch()
            def step():
                (home/"takes.json").write_text(json.dumps({"format":"multiview-1", "clips":{"Turn":take}}))
                motion = next(s for s in person.animation_steps(self.w, None) if s.name == "motion")
                return replace(motion, makes=(), incomplete=lambda w:"")

            driver = "web/lab/motion/tools/look.mjs"
            frozen = step()
            book = Mock(done={"motion":dict(ok=True, read={})})
            book.reading.return_value = {driver:"changed"}
            self.assertEqual(person.stale(frozen, self.w, book), "")
            del take["track_sha256"]
            self.assertIn(driver, person.stale(step(), self.w, book))
            for path in ("web/lab/motion/tools/seat.mjs", "workspace/studies/motion/actor/turn.performance.npz",
                         "workspace/studies/motion/actor/turn.json", "web/lab/softbody/flesh.rs"):
                book.reading.return_value = {path:"changed"}
                self.assertIn(path, person.stale(frozen, self.w, book))

    def test_build_binds_motion_to_the_new_body(self):
        by = {s.name: s for s in self.plan}
        commands = [c.format(**self.w) for s in self.plan for c in s.run]
        self.assertIn("--fit-rig", commands[0])
        self.assertTrue(all(c.startswith(person.HERE) for c in commands))
        self.assertTrue(all("--performer actor" in c and "long-name-v9" in c for c in commands if "mocap.fit" in c))
        self.assertFalse(any("runpod" in c or "from_studio" in c for c in commands))
        self.assertIn("flesh", by["motion"].after)
        self.assertTrue({"{L}/softbody/{id}/flesh.bin", "{L}/softbody/body.json",
                         "{L}/softbody/body.bin", "web/lab/softbody/flesh.rs"}.issubset(by["motion"].reads))
        self.assertIn("web/lab/softbody/flesh.rs", by["flesh"].reads)
        self.assertIn("motion", by["clothing"].after)
        self.assertEqual(person.before("check: animation files", self.plan), set(by) - {"check: animation files"})
        self.assertNotIn("voice", by)

    def test_unrelated_or_speech_only_mp4_does_not_count_as_motion(self):
        with tempfile.TemporaryDirectory() as root:
            home = Path(root)
            films = {"Pose": {"film": "pose", "kind": "picture"}, "SayHello": {"film": "line", "kind": "act"},
                     "Walk": {"film": "walk", "kind": "cycle", "also": ["other"]}}
            (home / "films.json").write_text(json.dumps({"actor": films}))
            (home / "actor").mkdir()
            for stem in ["pose", "line", "miscellaneous"]:
                (home / "actor" / f"{stem}.mp4").touch()
            with self.assertRaisesRegex(ValueError, "No usable motion"):
                available(home, "long-name-v9", "actor")
            (home / "actor/walk.mp4").touch()
            self.assertEqual(set(available(home, "long-name-v9", "actor")), {"Pose", "Walk"})


class CheckTrack(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros((3, 2, 4), dtype="<i2")
        self.q[..., 3] = 32767
        self.x = np.zeros((3, 3), dtype="<f4")
        self.row = dict(name="Go", samples=3, fps=60, body="model", bones=["Hips", "Head"])

    def pack(self):
        self.data = self.q.tobytes() + self.x.tobytes()
        key = hashlib.sha1(self.data).hexdigest()[:8]
        self.row.update(file=f"Go.{key}.bin", bytes=len(self.data))

    def read(self):
        return read_clip(self.row, self.data, "model", {"Hips", "Head"})

    def test_partial_body_transfer_needs_recovery(self):
        from thrum_pipeline.sculpt.joint.mocap import verify
        from unittest.mock import patch
        actor="target-v2"
        source=dict(film="turn",performer="artist",paired=True,track_sha256="sha",views=3)
        self.pack()
        with tempfile.TemporaryDirectory() as tmp, patch(
                "thrum_pipeline.sculpt.joint.mocap.library.available",
                return_value={"Go": dict(source,kind="action")}):
            home = Path(tmp)
            folder = home/"web/public/lab/motion"/actor
            folder.mkdir(parents=True)
            meta = home/"web/public/actors"/actor
            meta.mkdir(parents=True)
            (meta/"actor.json").write_text(json.dumps(dict(sha256="model")))
            solve = home/"workspace/studies/motion/solve/turn"/actor
            solve.mkdir(parents=True)
            rows = [dict(self.row,source=source), dict(self.row,name="Range",source={},
                    file=self.row["file"].replace("Go.", "Range."))]
            index = folder/"clips.json"
            index.write_text(json.dumps(rows))
            check = lambda: verify.incomplete(home, actor, "artist")
            for row in rows:
                (folder/row["file"]).write_bytes(self.data)
            self.assertIn("Go.json",check())
            info = solve/"Go.json"
            info.write_text(json.dumps(dict(target="model",source="camera",cameras=[1,2,3],track_sha256="sha")))
            self.assertIn("gait.npz",check())
            for tag in ("stale", "model"):
                np.savez(solve/"gait.npz", target=tag, source="camera")
                if tag == "stale":
                    self.assertIn("gait.npz",check())
            self.assertEqual(check(), "")
            index.write_text(json.dumps(rows[:1]))
            self.assertIn("Range",check())
            index.write_text(json.dumps(rows))
            binary = folder/rows[1]["file"]
            binary.write_bytes(bytes(len(self.data)))
            self.assertIn("Range",check())
            binary.unlink()
            self.assertIn("Range",check())
            index.write_text("[")
            self.assertTrue(check())

    def test_still_and_travelling(self):
        for pace in (False, True):
            self.x = np.ones((3, 5 if pace else 3), dtype="<f4")
            self.row["pace"] = pace
            self.pack()
            self.assertEqual(self.read(), hashlib.sha256(self.data).hexdigest())

    def test_changed_index_or_wrong_rest_pose(self):
        self.pack()
        for key, value in [("samples", 4), ("fps", 0), ("bones", ["Head", "Head"]), ("bones", ["Hips", "New"]),
                           ("file", "Go.00000000.bin"), ("body", "other")]:
            was = self.row[key]
            self.row[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.read()
            self.row[key] = was

    def test_valid_hash_of_invalid_values(self):
        self.x[2, 1] = np.nan
        self.pack()
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.read()
        self.x.fill(0)
        self.q[0, 1] = 0
        self.pack()
        with self.assertRaisesRegex(ValueError, "turns"):
            self.read()
