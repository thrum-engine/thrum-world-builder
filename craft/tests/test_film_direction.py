"""An acting direction changes the brief. The guide and cameras stay put."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
from scipy.io.wavfile import write
from thrum_pipeline.sculpt.joint.speech import direct, capture, slate


class Plate(unittest.TestCase):
    def test_equal_scale_at_different_sheet_resolutions_and_at_edges(self):
        fields = [dict(x=i*900, y=12, w=800, h=999, mm_per_px=m)
                  for i, m in enumerate((.5, .375, .75))]
        # Rigid face sizes are in millimetres. Centres are relative to each tile.
        boxes = [([400, 450], [128, 120]), ([138, 182], [100, 133]),
                 ([741, 891], [70, 145])]
        frames, scale = slate.close_views(fields, boxes, 512, 640)
        self.assertAlmostEqual(scale, .375)
        self.assertEqual(frames[0], (208, 222, 384, 480))
        self.assertEqual(frames[1], (900, 12, 512, 640))
        self.assertEqual(frames[2], (2344, 691, 256, 320))
        for field, frame, (centre, size) in zip(fields, frames, boxes, strict=True):
            corner = np.array(frame[:2]) - [field["x"], field["y"]]
            edge = np.array(frame[2:]) + corner
            half = np.array(size) / (2 * field["mm_per_px"])
            self.assertTrue(np.all(centre - half >= corner))
            self.assertTrue(np.all(centre + half <= edge))

    def test_reject_insufficient_or_unknown_margin(self):
        fields = [dict(x=0, y=0, w=330, h=999, mm_per_px=.5)]
        for size in ([128, 120], [0, 0], [np.nan, 99]):
            with self.subTest(size=size), self.assertRaises(ValueError):
                slate.close_views(fields, [([140, 400], size)], 512, 640)


class Direct(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = self.home = Path(tmp.name)
        self.image = home/"view.png"
        Image.new("RGB",(192,96)).save(self.image)
        self.slate = self.image.with_suffix(".json")
        self.vars = dict(version=1, size=[192,96], first_sha256=direct.digest(self.image),
                         views=[dict(yaw=0,panel=[0,0,96,96]),dict(yaw=-37,panel=[96,0,96,96])])
        self.slate.write_text(json.dumps(self.vars))
        self.line = dict(id="reply", voice="person-one", text="You're here!", file="reply.wav")
        write(home/"reply.wav", 24000, np.r_[np.int16(9),np.zeros(24000,np.int16)])
        (home/"speech.json").write_text(json.dumps(dict(character="person-a",voices={"person-one":{}},takes=[self.line])))
        self.trial = dict(id="reply", voice="person-one", name="reply_a", moment="They notice someone beside them.")
        self.dest = self.home/"results"

    def test_first_script_for_a_new_subject(self):
        new = dict(id="first", name="first", audio="camera", text="Right by the door.",
                   seconds=4.4, style="routine", moment="They are looking for their bag.")
        with self.assertRaises(ValueError):
            direct.prepare(self.home, self.image, [new], self.dest, character="next")
        jobs = direct.prepare(None, self.image, [new], self.dest, character="next")
        slate = json.loads((self.dest/"inputs/first.json").read_text())
        self.assertEqual(slate["script"]["character"], "next")
        self.assertTrue(jobs["first"]["sound"])

    def test_new_words_do_not_require_a_guide(self):
        new = dict(id="directions", name="first", audio="camera", text="Right by the door.",
                   seconds=4.4, style="passing", moment="They are looking for their bag.")
        for trial in [dict(new, seconds=-1), dict(new, id="reply"), dict(new, voice="person-one"),
                      dict(new, audio="guide"), dict(new, seconds=float("nan"))]:
            with self.assertRaises(ValueError):
                direct.prepare(self.home, self.image, [trial], self.dest)
        jobs = direct.prepare(self.home, self.image, [new], self.dest)
        slate = json.loads((self.dest/"inputs/first.json").read_text())
        self.assertEqual(slate["script"], dict(character="person-a", id="directions", frames=107))
        self.assertEqual(slate["line"], new["text"])
        self.assertEqual(jobs["first"]["frames"], 107)
        self.assertTrue(jobs["first"]["sound"])
        self.assertNotIn("track", jobs["first"])

    def test_third_panel_is_explicit_in_the_words_and_geometry(self):
        Image.new("RGB",(288,96)).save(self.image)
        self.vars.update(size=[288,96], first_sha256=direct.digest(self.image))
        self.vars["views"].append(dict(yaw=-70, panel=[192,0,96,96]))
        self.slate.write_text(json.dumps(self.vars))
        with self.assertRaisesRegex(ValueError, "profile"):
            direct.plate(self.image)
        self.vars["views"][-1]["yaw"] = -90
        self.slate.write_text(json.dumps(self.vars))
        trials = [dict(self.trial, style=s, name=s) for s in ("close","occupied","overheard")]
        jobs = direct.prepare(self.home,self.image,trials,self.dest)
        for job in jobs.values():
            self.assertIn("profile",job["prompt"])
            self.assertIn("37 degree",job["prompt"])
            self.assertNotIn("Both",job["prompt"])
            self.assertEqual(job["size"],[288,96])

    def test_only_the_direction_changes(self):
        trials = [dict(self.trial,style=s,name=f"reply_{s}") for s in ("close","overheard","discreet")]
        records = direct.prepare(self.home, self.image, trials, self.dest)
        self.assertEqual(len(set(t["prompt"] for t in records.values())),3)
        for k in ("seed","voice_sha256","still_sha256","frames"):
            self.assertEqual(len(set(t[k] for t in records.values())),1)
        for key,job in records.items():
            meta = json.loads((self.dest/"inputs"/(key+".json")).read_text())
            self.assertEqual(self.vars["views"],meta["views"])
            self.assertEqual(direct.digest(Path(job["track"])),meta["voice_sha256"])
            self.assertEqual(job["frames"],capture.validate_guide(self.line,meta,self.home))
            self.assertIn("37 degree",job["prompt"])
            self.assertIn("You're here.",job["prompt"])
            self.assertIn("entire line",job["prompt"])
        with self.assertRaises(FileExistsError):
            direct.prepare(self.home,self.image,trials,self.dest)

    def test_decide_between_an_exact_guide_and_the_camera_track(self):
        pair = [dict(self.trial, style="discreet", name="guide"),
                dict(self.trial, style="discreet", name="film", audio="camera")]
        rows = direct.prepare(self.home, self.image, pair, self.dest)
        a,b = rows["guide"], rows["film"]
        self.assertEqual((a["frames"],a["seed"],a["sources"]), (b["frames"],b["seed"],b["sources"]))
        self.assertNotIn("track", b)
        self.assertTrue(b["sound"])
        self.assertEqual(b["before"], 0)
        self.assertNotIn("supplied", b["prompt"])
        self.assertIn("one quiet, spontaneous english voice", b["prompt"].lower())
        self.assertIn("in unison", b["prompt"])
        self.assertNotIn("voice_sha256",json.loads((self.dest/"inputs/film.json").read_text()))
        self.assertFalse((self.dest/"inputs/film.wav").exists())
        self.assertIn("supplied recording", a["prompt"])
        self.assertTrue(Path(a["track"]).exists())
        for style in ("overheard","discreet","close","beside","occupied"):
            s = direct.delivery.direct("The key has turned.", "Hello!", style=style, audio="camera")
            self.assertNotIn("supplied",s)
            self.assertIn("Hello.",s)
        with self.assertRaises(ValueError):
            direct.delivery.direct("The key has turned.", "Hello.", audio="mixed")

    def test_occupied_uses_a_target_before_the_line(self):
        moment = "They are following a trail on a map."
        script = "Wait a second. I see it."
        text = direct.delivery.direct(moment, script, style="occupied", audio="camera")
        self.assertLess(text.index(moment), text.index(script))
        self.assertEqual(text.count(script), 1)
        self.assertIn("blinks", text)
        self.assertIn("one adult speaker", text)

    def test_murmur_keeps_a_single_speaker_across_three_views(self):
        scene = "They are halfway down a page."
        words = "I left them by your keys."
        direction = direct.delivery.direct(scene, words, style="murmur", audio="camera", profile=True)
        self.assertIn("one adult speaker", direction)
        self.assertLess(direction.index(scene), direction.index(words))
        self.assertIn("All three panels speak", direction)
        self.assertIn("true profile", direction)
        self.assertEqual(direction.count(words), 1)
        self.assertNotIn("supplied", direction)
        self.assertNotIn("two people", direction)

    def test_voice_note_can_join_phrases_without_changing_the_script(self):
        new = dict(id="note", name="reminder", audio="camera", text="Right! I owe you 4.50. Don't wait.",
                   seconds=4.4, style="connected", moment="They are looking for their bag.")
        jobs = direct.prepare(self.home, self.image, [new], self.dest)
        slate = json.loads((self.dest/"inputs/reminder.json").read_text())
        self.assertEqual(slate["line"], new["text"])
        prompt = jobs["reminder"]["prompt"]
        self.assertIn("Right, I owe you 4.50, Don't wait.", prompt)
        self.assertIn("One adult alone", prompt)
        self.assertIn("37 degree view", prompt)
        control = direct.delivery.direct(new["moment"], new["text"], style="note", angle=-37, audio="camera")
        self.assertEqual(prompt.replace("Right, I owe you 4.50, Don't wait.", "Right. I owe you 4.50. Don't wait."), control)
        for style in ["connected", "note"]:
            with self.assertRaisesRegex(ValueError, "camera"):
                direct.delivery.direct(new["moment"], new["text"], style=style)

    def test_routine_aside_has_one_utterance_and_no_instruction_to_pose(self):
        scene = "They are sorting several receipts on the counter."
        call = direct.delivery.direct
        words = "Oh! This one was 3.75. Did it change?"
        prompt = call(scene, words, style="routine", profile=True, audio="camera")
        self.assertIn("true profile", prompt)
        self.assertIn("Oh, This one was 3.75, Did it change?", prompt)
        self.assertEqual(prompt.count("“"), 1)
        self.assertLess(prompt.index(scene), prompt.index("Oh,"))
        for token in ("smile", "pause", "breath", "whisper", "sigh"):
            self.assertNotIn(token, prompt.lower())
        with self.assertRaisesRegex(ValueError, "camera voice"):
            call(scene, words, style="routine", audio="guide")
        with self.assertRaisesRegex(ValueError, "moment"):
            call("   ", words, style="routine", audio="camera")

    def test_incidental_uses_ordinary_voice_and_camera_clock(self):
        take = dict(self.trial, style="incidental", audio="camera", seconds=3.0)
        row = direct.prepare(self.home, self.image, [take], self.dest)["reply_a"]
        self.assertEqual(row["frames"], direct.perform.pictures(3.0))
        self.assertTrue(row["sound"])
        self.assertNotIn("track", row)
        prompt = row["prompt"]
        self.assertLess(prompt.index(take["moment"]), prompt.index("You're here."))
        self.assertEqual(prompt.count("You're here."), 1)
        self.assertIn("ordinary speaking voice", prompt)
        self.assertIn("37 degree view", prompt)
        self.assertNotRegex(prompt.lower(), "whisper|murmur|in unison|softly")
        self.assertEqual(json.loads((self.dest/"inputs/reply_a.json").read_text())["line"], self.line["text"])

    def test_guide_cannot_be_rushed(self):
        with self.assertRaisesRegex(ValueError, "guide"):
            direct.prepare(self.home, self.image, [dict(self.trial, seconds=.5)], self.dest)
        with self.assertRaisesRegex(ValueError, "camera"):
            direct.prepare(self.home, self.image, [dict(self.trial, style="incidental")], self.dest)
        for seconds in (None, True, 0, "4", np.nan, np.inf):
            with self.assertRaises(ValueError):
                direct.prepare(self.home, self.image, [dict(self.trial, audio="camera", seconds=seconds)], self.dest)
        self.assertFalse(self.dest.exists())

    def test_bad_reading_never_creates_a_partial_directory(self):
        for bad in [{"name":"../t"},{"id":"absent"},{"voice":"unknown"},{"seed":-1},{"style":"loud"},{"moment":"  "},{}]:
            with self.assertRaises(ValueError):
                direct.prepare(self.home,self.image,[self.trial,{**self.trial,"name":"other",**bad}] if bad else [self.trial]*2,self.dest)
            self.assertFalse(self.dest.exists())

    def test_no_single_or_unverified_plate(self):
        self.vars["views"].pop()
        self.slate.write_text(json.dumps(self.vars))
        with self.assertRaisesRegex(ValueError,"front view"):
            direct.prepare(self.home,self.image,[self.trial],self.dest)
        self.image.write_bytes(b"lost calibration")
        with self.assertRaisesRegex(ValueError,"calibration"):
            direct.prepare(self.home,self.image,[self.trial],self.dest)
