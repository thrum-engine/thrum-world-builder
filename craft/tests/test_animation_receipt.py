"""A finished animation has a comparable receipt even when the cache has older takes."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from thrum_pipeline.sculpt.joint.mocap import receipt


class Receipt(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.root = Path(self.home.name)
        self.actor = "trial-v1"
        self.check = dict(actor=self.actor, performer="pair", body="A", skeleton="joints-A",
                          tracks=dict(Walk="clip-A"), clips=1, transfers=dict(
                          Walk=dict(scale=1., cameras=[0,1], track="take", exposures=5)))
        self.lab = self.root / "public" / "lab"

    def put(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def products(self):
        for folder,files in (("actors","actor.json character.glb flesh.json flesh.bin"),
                             ("lab/softbody","flesh.bin flesh.json"),
                             ("lab/motion","walk.bin old.bin"),
                             ("lab/clothing","a.json a.bin b.json b.bin extra.bin")):
            for name in files.split():
                self.put(self.root/"public"/folder/self.actor/name, {})
        motion = self.lab/"motion"/self.actor
        self.put(motion/"clips.json",[dict(file="walk.bin")])
        clothing = self.lab/"clothing"/self.actor
        rows=[dict(id="sport",file="a"),dict(id="base",file="b")]
        self.put(clothing/"wardrobe.json",dict(sets=rows))
        return motion, clothing, rows

    def test_only_referenced_files_and_standard_wardrobe(self):
        motion, clothing, rows = self.products()
        left=receipt.collect(self.root,self.check)
        self.put(clothing/"wardrobe.json",dict(sets=rows+[dict(id="extra",file="extra")]))
        self.put(motion/"old.bin", "not in use")
        self.assertEqual(left,receipt.collect(self.root,self.check))
        self.put(clothing/"b.bin", "a")
        right=receipt.collect(self.root,self.check)
        self.assertIn("b.bin"," ".join(receipt.differences(left,right)))
        self.put(motion/"clips.json",[dict(file="../abandoned.bin")])
        with self.assertRaises(ValueError):
            receipt.collect(self.root,self.check)

    def test_master_rest_pose_travels_with_its_displacements(self):
        self.products()
        self.check["expressions"] = ["Smile"]
        mouth = self.lab/"mouth"/self.actor
        for base, names in [
            (mouth, "average.bin average.json fitted.bin fitted.json lips.png"),
            (self.lab/"expressions"/self.actor, "face.bin face.json pictures/Smile.jpg pictures/Calm.jpg"),
            (self.lab/"living"/self.actor, "own.json own.bin lines.webp moods.webp"),
        ]:
            for name in names.split():
                self.put(base/name, {})
        portrait = mouth/"portrait.json"
        key = portrait.relative_to(self.root).as_posix()
        self.put(portrait, {"shape": "unused"})
        self.assertNotIn(key, receipt.collect(self.root, self.check)["files"])
        self.put(mouth/"fitted.json", {"registration": {"master": "one"}})
        self.put(portrait, {"shape": "first"})
        first = receipt.collect(self.root, self.check)
        self.assertIn(key, first["files"])
        self.put(portrait, {"shape": "other"})
        self.assertEqual(receipt.differences(first, receipt.collect(self.root, self.check)), ["changed "+key])
        portrait.unlink()
        with self.assertRaises(FileNotFoundError):
            receipt.collect(self.root, self.check)

    def test_camera_alternates_and_associated_audio(self):
        movie=self.root/".local-reference"/self.actor
        base=self.lab/"speech"/self.actor
        for label in ["one.mp4","alternate.mp4","stale.mp4"]:
            self.put(movie/label, {})
        self.put(movie/"index.json",dict(test=dict(file="one.mp4",alternates=[dict(file="alternate.mp4")])))
        self.put(base/"speech.json",dict(takes=[dict(file="one.wav",face=dict(file="one.face.bin"))]))
        for f in ["one.wav","one.face.bin","old.face.bin"]:
            self.put(base/f,{})
        self.products()
        checked = dict(self.check, captures=1)
        with self.assertRaisesRegex(FileNotFoundError, "lips.json"):
            receipt.collect(self.root, checked)
        self.put(self.lab/"speech/lips.json", dict(upper_lip=[], lower_lip=[]))
        self.assertIn("public/lab/speech/lips.json", receipt.collect(self.root, checked)["files"])
        names={p.name for p in receipt.speech(self.root,self.actor,True)}
        self.assertEqual(names,{"one.mp4","alternate.mp4","one.wav","one.face.bin","speech.json","index.json"})

    def test_same_size_change_and_missing_file_are_distinct(self):
        a=dict(files={"x":"0123","y":"5678"}, verified=self.check)
        b=copy.deepcopy(a)
        b["files"]["x"]="5678"
        del b["files"]["y"]
        self.assertEqual(receipt.differences(a,b), ["changed x", "removed y"])

    def test_repaint_is_not_a_new_skeleton(self):
        right=copy.deepcopy(self.check)
        right.update(actor="other-v1",body="B")
        with self.assertRaisesRegex(ValueError,"same.*joint"):
            receipt.transfer(self.check,right)
        right["skeleton"]="joints-B"
        right["transfers"]["Walk"]["scale"]=1.3
        right["tracks"]["Walk"]="clip-B"
        self.assertEqual(receipt.transfer(self.check,right), ["Walk"])
        for k,wrong in (("track","replaced"),("cameras",[0,2]),("grasp",[[1,2],[-1,-1]]),("exposures",8)):
            other=copy.deepcopy(right)
            other["transfers"]["Walk"][k]=wrong
            with self.assertRaisesRegex(ValueError,"Walk"):
                receipt.transfer(self.check,other)
        with self.assertRaises(ValueError):
            receipt.transfer({**self.check,"transfers":{}},{**right,"transfers":{}})
