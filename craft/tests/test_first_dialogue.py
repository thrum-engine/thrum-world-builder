"""An actor can begin with reviewed, synchronized films and no prior speech assets."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from thrum_pipeline.sculpt.joint.speech import archive, camera_audio, perform, replay


class FirstDialogue(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.root = Path(home.name)
        self.out = self.root / "library"
        self.choices = self.root / "chosen.json"
        self.items = []
        for key, line in (("arrived", "I'm here."), ("keys", "By the door.")):
            item = dict(id=key, movie=key+".mp4", calibration=key+".json", transcript=line)
            self.items.append(item)
            (self.root/item["movie"]).write_bytes((key+" example").encode())
            (self.root/item["calibration"]).write_text(json.dumps(
                dict(fps=perform.RATE, before=0., views=[{}, {}], line=line,
                     script=dict(character="new-one", id=key, frames=90))))

    def freeze(self, actor="new-one"):
        def extract(movie, sound):
            sound.write_bytes(movie.read_bytes())
            return 90
        self.choices.write_text(json.dumps(self.items))
        with patch.object(camera_audio,"extract",side_effect=extract), \
                patch.object(camera_audio,"aligned",side_effect=lambda _,text,v:dict(text=text,words=[])):
            return archive.first(actor,self.choices,self.out)

    def test_imports_independent_takes_without_a_prebuilt_voice(self):
        info = self.freeze()
        self.assertEqual(info["character"],"new-one")
        self.assertEqual(set(info["lines"]),{"arrived","keys"})
        self.assertEqual(len(replay.files("new-one",self.out,info)),2)
        doc = json.loads((self.out/"speech.json").read_text())
        self.assertEqual(doc["loud_hz"],100)
        self.assertEqual(set(doc["voices"]),{"new-one-camera"})
        self.assertEqual([x["text"] for x in doc["takes"]],[x["transcript"] for x in self.items])
        self.assertTrue(all(x["camera_audio"]["frames"]==90 for x in doc["takes"]))
        with self.assertRaises(FileExistsError):
            self.freeze()

    def test_never_mix_subjects_or_publish_the_first_half(self):
        with self.assertRaises(ValueError):
            self.freeze("someone-else")
        self.assertFalse(self.out.exists())
        self.items[-1]["transcript"]="Different words."
        with self.assertRaises(ValueError):
            self.freeze()
        self.assertFalse(self.out.exists())

    def test_each_line_requires_a_transcript_and_its_own_slate(self):
        for key in ["transcript","movie","calibration","id"]:
            with self.subTest(field=key):
                saved=self.items[-1].pop(key)
                with self.assertRaises(ValueError):
                    self.freeze()
                self.items[-1][key]=saved
        self.items.append(self.items[0])
        with self.assertRaises(ValueError):
            self.freeze()
        self.assertFalse(self.out.exists())
