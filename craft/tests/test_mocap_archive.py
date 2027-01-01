"""A moving body is a recording, independent of the export that takes the part."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_mocap_plates import fixture
from thrum_pipeline.sculpt.joint.mocap import library, stereo
from thrum_pipeline.sculpt.joint.mocap.recording import digest


class Portable(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stage = self.root / "stage"
        self.stage.mkdir()
        self.movie = self.stage / "step.mp4"
        self.sheet = self.movie.with_suffix(".json")
        self.movie.write_bytes(b"the same two cameras")
        self.sheet.write_text(json.dumps(fixture() | {"model":"1"*64, "id":"performer-v1"}))
        self.clip = dict(film="step",kind="cycle")
        self.info = dict(format="multiview-1", clips={"Walk":self.clip})
        (self.stage / "takes.json").write_text(json.dumps(self.info))
        self.dest = self.root / "troupe"
        self.track = self.root / "solve/step/performance.npz"
        self.track.parent.mkdir(parents=True)
        self.rows = dict(th=np.arange(20.).reshape(5,4), channels=["x","y","z","hip"],
                         belt=np.array([.5,-1.]), leg=1., fps=24., rate=1.,
                         planted=np.ones((5,6),bool), stands=np.ones((5,6)),
                         ticks=[0,0,2,3,4], index=[0,1,2,3,4], retained=[0,1],
                         source=stereo.fingerprint(self.sheet,self.movie,"cycle","1"*64))
        np.savez(self.track, **self.rows)

    def test_measurement_proof_binds_the_exact_file_even_after_replay(self):
        from thrum_pipeline.sculpt.joint.mocap import archive
        self.save()
        proof = dict(track=digest(self.track), missing=[], conflicts=[], misses=[])
        target = self.root / "second"
        with patch.object(archive, "measured", return_value=proof) as measure:
            archive.freeze(self.dest, target, measure=True)
        measure.assert_called_once_with(self.dest/"step.mp4", self.track.parent, "cycle")
        self.assertEqual(json.loads((target/"step.projection.json").read_text()), proof)
        self.assertEqual(digest(target/"step.performance.npz"), proof["track"])

    def test_changed_or_failed_measurement_cannot_publish(self):
        from thrum_pipeline.sculpt.joint.mocap import archive
        with patch.object(archive, "measured", return_value=dict(track="0"*64)):
            with self.assertRaisesRegex(ValueError, "changed"):
                archive.freeze(self.stage, self.dest, measure=True)
        self.assertFalse(self.dest.exists())
        with patch.object(archive, "measured", side_effect=ValueError("missed marker")):
            with self.assertRaisesRegex(ValueError, "missed marker"):
                archive.freeze(self.stage, self.dest, measure=True)
        self.assertFalse(self.dest.exists())

    def save(self):
        from thrum_pipeline.sculpt.joint.mocap import archive
        archive.freeze(self.stage,self.dest)
        return library.available(self.root,"second-v1","troupe")["Walk"]["track_sha256"]

    def test_planner_requires_frozen_track_if_promised(self):
        self.clip["track_sha256"] = "0"*64
        (self.stage / "takes.json").write_text(json.dumps(self.info))
        with self.assertRaisesRegex(ValueError,"Missing.*track"):
            library.available(self.root,"test-v1","stage")

    def test_retarget_without_performer_or_solver_cache(self):
        proof = self.save()
        self.assertEqual(digest(self.track),proof)
        self.track.unlink()
        self.movie.unlink()
        self.sheet.unlink()
        rig = SimpleNamespace(sha="2"*64,who="other-v1")
        mp4 = self.dest/"step.mp4"
        target = self.root/"empty"/"step"
        with patch.object(stereo.plates,"read",side_effect=AssertionError("detector ran")), \
             patch("thrum_pipeline.sculpt.joint.mocap.solve.Moves",return_value=SimpleNamespace(names=self.rows["channels"])), \
             patch.object(stereo,"span",return_value=.75):
            data = stereo.solution(rig,mp4,mp4.with_suffix(".json"),target,track_sha256=proof)
        np.testing.assert_array_equal(data["th"][:,:3], self.rows["th"][:,:3]*.75)
        np.testing.assert_array_equal(data["th"][:,3:], self.rows["th"][:,3:])
        np.testing.assert_array_equal(data["belt"], self.rows["belt"]*.75)
        for k in ("planted","stands","index","ticks","retained"):
            np.testing.assert_array_equal(data[k],self.rows[k])
        self.assertEqual(data["target"],rig.sha)
        self.assertIn(proof,data["source"])
        self.assertFalse((target/"performance.npz").exists())
        self.assertTrue((target/rig.who/"gait.npz").is_file())

    def test_do_not_silently_change_a_recording_or_retrack(self):
        from thrum_pipeline.sculpt.joint.mocap import archive
        proof = self.save()
        mp4 = self.dest/"step.mp4"
        for file in (mp4,mp4.with_suffix(".json"),mp4.with_suffix(".performance.npz")):
            with self.subTest(file=file):
                raw = file.read_bytes()
                file.write_bytes(raw+b" ")
                with self.assertRaisesRegex(ValueError,"changed|match"):
                    archive.replay(mp4,"cycle",proof)
                file.write_bytes(raw)
        with self.assertRaises(ValueError):
            archive.replay(mp4,"act",proof)
        with self.assertRaisesRegex(ValueError,"fresh"):
            stereo.solution(None,mp4,mp4.with_suffix(".json"),self.root,fresh=True,track_sha256=proof)

    def test_bad_first_pose_track_or_clock_has_no_publishable_index(self):
        for change in (dict(retained=[0,0]),dict(leg=0),dict(ticks=[0,1,0,3,4]),
                       dict(index=[1,1,2,3,4]),dict(belt=[0,np.nan]),dict(fps=0),
                       dict(source="unknown"),dict(stands=np.ones((4,6))),
                       dict(channels=["x","y","hip","z"]),dict(th=np.full((5,4),np.inf))):
            with self.subTest(change=list(change)):
                np.savez(self.track,**(self.rows|change))
                with self.assertRaises(ValueError):
                    self.save()
                self.assertFalse(self.dest.exists())

    def test_frozen_movement_does_not_replace_an_existing_library(self):
        self.dest.mkdir()
        old = self.dest/"takes.json"
        old.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            self.save()
        self.assertEqual(old.read_bytes(),b"existing")

    def test_planner_checks_film_and_calibration_before_reuse(self):
        proof = self.save()
        from thrum_pipeline.sculpt.joint.mocap import fit
        explain = []
        with patch.object(fit, "HOME", self.root), patch.object(fit, "Body", return_value=object()), \
             patch.object(fit, "quiet"), patch.object(fit.faces, "know", side_effect=AssertionError("face model ran")), \
             patch.object(stereo.plates, "read", side_effect=AssertionError("body detector ran")):
            fit.look("new-v1", performer="troupe", log=explain.append)
            self.assertEqual(len(explain), 1)
            (self.dest / "step.mp4").write_bytes(b"other take")
            with self.assertRaisesRegex(ValueError, "does not match"):
                fit.look("new-v1", performer="troupe")
        self.assertEqual(proof, digest(self.track))

    def test_new_channel_order_requires_explicit_conversion(self):
        proof = self.save()
        from thrum_pipeline.sculpt.joint.mocap import archive
        data = archive.replay(self.dest/"step.mp4","cycle",proof)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            stereo.transfer(data, ["x","y","z","shoulder"],1.)

    def test_recorded_flight_requires_a_measured_rate(self):
        from thrum_pipeline.sculpt.joint.mocap import archive
        rows = {k:np.asarray(v) for k,v in self.rows.items() if k != "rate"}
        rows["planted"][2] = False
        with self.assertRaisesRegex(ValueError, "rate"):
            archive.validate(rows, 2, "act")

    def test_cannot_freeze_already_scaled_root_motion(self):
        np.savez(self.track, **self.rows, target="2"*64, scale=1.1)
        with self.assertRaisesRegex(ValueError, "before retargeting"):
            self.save()

    def test_missing_clip_does_not_create_partial_archive(self):
        from thrum_pipeline.sculpt.joint.mocap import archive
        with self.assertRaises(ValueError):
            archive.freeze(self.stage,self.dest,("Walk","Run"))
        self.assertFalse(self.dest.exists())

    def test_freeze_keeps_a_selected_subset(self):
        from thrum_pipeline.sculpt.joint.mocap import archive
        self.info["clips"]["Jog"] = dict(film="faster", kind="cycle")
        (self.stage / "takes.json").write_text(json.dumps(self.info))
        archive.freeze(self.stage,self.dest,("Walk",))
        self.assertEqual(list(library.available(self.root,"test-v1","troupe")), ["Walk"])

    def test_only_described_solver_revisions_can_supply_the_camera_track(self):
        from thrum_pipeline.sculpt.joint.mocap import archive
        suffix = "cycle:" + "1"*64 + ":" + digest(self.sheet) + ":" + digest(self.movie)
        for tag in ("plate-5", "plate-5:bands-3", "plate-6:bands-4", "plate-7:bands-4", "plate-8:bands-4"):
            with self.subTest(tag=tag):
                source = tag + ":" + suffix
                np.savez(self.track, **dict(self.rows, source=source))
                dest = self.root/tag.replace(":", "-")
                made = archive.freeze(self.stage, dest)
                proof = made["clips"]["Walk"]["track_sha256"]
                self.assertTrue(archive.replay(dest/"step.mp4","cycle",proof)["source"].endswith(source))
        for tag in ("plate-6", "plate-7", "plate-7:bands-missing", "plate-8", "plate-8:bands-bad", "plate-999:bands-4"):
            with self.subTest(tag=tag):
                np.savez(self.track, **dict(self.rows, source=tag+":"+suffix))
                with self.assertRaisesRegex(ValueError, "does not match"):
                    archive.freeze(self.stage, self.dest)
                self.assertFalse(self.dest.exists())

    def test_old_solve_keeps_its_own_detector_revision_and_clock(self):
        source = "plate-4:cycle:" + "1"*64 + ":" + digest(self.sheet) + ":" + digest(self.movie)
        before = dict(self.rows,source=source)
        del before["rate"],before["retained"]
        np.savez(self.track,**before)
        proof = self.save()
        from thrum_pipeline.sculpt.joint.mocap import archive
        data = archive.replay(self.dest/"step.mp4","cycle",proof)
        self.assertTrue(data["source"].endswith(source))
        self.assertEqual(data["rate"],1.)
        np.testing.assert_array_equal(data["retained"],[0,1])

    def test_receipt_checks_the_new_hierarchy_clock_support_and_world_distances(self):
        from thrum_pipeline.sculpt.joint.mocap import verify
        track = {k:np.asarray(v) for k,v in self.rows.items()}
        adapted = stereo.transfer(track, track["channels"], .85) | dict(target="2"*64)
        info = dict(scale=.85, ticks=track["ticks"].tolist(), retained=[0,1], fps=24.)
        def check(data=adapted, meta=info):
            verify.transfer(track, data, meta, "2"*64, .85)
        check()
        for key in ("index","planted","stands","ticks","th","belt","retained","channels","target","source","scale","rate","fps","leg"):
            altered = np.array(adapted[key], copy=True)
            if altered.dtype.kind == "U":
                altered.flat[-1] = "?"
            elif altered.dtype.kind == "b":
                altered.flat[-1] = not altered.flat[-1]
            else:
                altered.flat[-1] += 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "transfer"):
                check(adapted | {key: altered})
        for alteration in (dict(ticks=[0,1,2,3,4]), dict(retained=[0,2]), dict(scale=1.),dict(fps=48.)):
            with self.subTest(alteration=alteration), self.assertRaisesRegex(ValueError, "transfer"):
                check(meta=info | alteration)
        th = adapted["th"].copy()
        th[:,1] = track["th"][:,1]
        with self.assertRaisesRegex(ValueError,"transfer"):
            check(adapted | dict(th=th))

    def test_invalid_cached_body_must_not_replace_a_missing_dependency(self):
        from thrum_pipeline.sculpt.joint.mocap import rig
        actor = self.root / "web/public/actors/new-v1"
        actor.mkdir(parents=True)
        model = actor / "character.glb"
        model.write_bytes(b"the replacement body")
        (actor / "actor.json").write_text(json.dumps(dict(sha256=digest(model))))
        (self.root/"body").mkdir()
        np.savez(self.root/"body/new-v1.npz", sha="1"*64, names=["old"])
        with patch.object(rig, "ROOT", self.root), patch.object(rig, "HOME", self.root), \
             patch.object(rig.Body, "_read", side_effect=ModuleNotFoundError("bpy")):
            with self.assertRaises(ModuleNotFoundError):
                rig.Body("new-v1")
            model.write_bytes(b"changed halfway through")
            with self.assertRaisesRegex(ValueError, "export"):
                rig.Body("new-v1")

    def test_motion_only_plan_uses_no_picture_checklist(self):
        import contextlib
        import io
        from thrum_pipeline.sculpt.joint import person
        from thrum_pipeline.sculpt.joint.mocap import library
        stream = io.StringIO()
        with patch.object(person, "ROOT", self.root), patch.object(library, "available", return_value={"Walk": {}}), \
             patch("sys.argv", ["person", "workspace/joint/other", "--id", "other-v1", "--tag", "v1",
                                "--only", "motion", "--performer", "troupe", "--list"]), \
             contextlib.redirect_stdout(stream):
            self.assertEqual(person.main(), 0)
        self.assertIn("motion", stream.getvalue())
        self.assertNotIn("films.json", stream.getvalue())

    def test_partial_resolve_keeps_the_same_viewer_order_as_a_complete_run(self):
        self.save()
        names = self.stage_fit([dict(name="Range", body="target", file="Range.bin")])
        prior = [dict(name=k, body="target", file=k+".bin") for k in names]
        self.assertEqual(self.stage_fit(prior, "Walk"), names)

    def test_replacing_one_clip_keeps_its_slot_and_repairs_duplicate_names(self):
        from thrum_pipeline.sculpt.joint.mocap.clip import put
        rows = [dict(name=k, file=k+".bin") for k in ("Walk","PickUp","Turn","PickUp","Idle")]
        new = dict(name="PickUp", file="replacement.bin")
        put(rows, new)
        self.assertEqual([r["name"] for r in rows], ["Walk","PickUp","Turn","Idle"])
        self.assertEqual(rows[1], new)
        put(rows, dict(name="Range", file="extra.bin"))
        self.assertEqual(rows[-1]['name'], 'Range')

    def stage_fit(self, old, *selection, fail=None):
        """Use real publication but stand in for the expensive geometric solve."""
        import contextlib
        from thrum_pipeline.sculpt.joint.mocap import fit
        directory = self.root / "page" / "test-v1"
        directory.mkdir(parents=True, exist_ok=True)
        index = directory / "clips.json"
        index.write_text(json.dumps(old))
        before = index.read_bytes()
        def add(name, shelf):
            row = dict(name=name, file=name + ".bin", body="target", source={})
            if shelf is None:
                rows = json.loads(index.read_text())
                fit.put(rows, row)
                index.write_text(json.dumps(rows))
            else:
                fit.put(shelf, row)
        def publish(own, body, clip, movie, *, shelf=None, **options):
            add(clip, shelf)
        def join(*a, shelf=None, **k):
            if fail:
                raise RuntimeError("interrupted")
            for name in ("Idle", "Start", "Stop"):
                add(name, shelf)
        with contextlib.ExitStack() as stack:
            for module, attribute, stub in (
                (fit, "HOME", self.root), (fit, "OUT", directory.parent),
                (fit, "Body", lambda name: SimpleNamespace(who=name, sha="target")),
                (stereo, "pack", lambda *a, **k: SimpleNamespace(notes={})),
                (fit, "publish", publish), (fit, "join", join), (fit, "gaits", lambda *a, **k: None)
            ):
                stack.enter_context(patch.object(module, attribute, stub))
            if fail:
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    fit.fit("test-v1", selection, performer="troupe", log=lambda *a: None)
                self.assertEqual(index.read_bytes(), before)
            else:
                fit.fit("test-v1", selection, performer="troupe", log=lambda *a: None)
        return [r["name"] for r in json.loads(index.read_text())]

    def test_fresh_set_cannot_inherit_a_gait_or_transition_from_other_library(self):
        self.save()
        old = [dict(name=k, body="target", file=k+".bin") for k in ("Range", "Walk", "Jog", "WalkToJog")]
        self.assertCountEqual(self.stage_fit(old), ["Range", "Walk", "Start", "Stop", "Idle"])
        self.assertIn("Jog", self.stage_fit(old, "Walk"))
        old[0]["body"] = "previous"
        self.assertNotIn("Range", self.stage_fit(old))

    def test_failure_after_an_action_preserves_the_previous_set(self):
        self.save()
        self.stage_fit([dict(name="Jog", file="Jog.bin")], fail=True)
