"""Voice and talking face (thrum_pipeline/sculpt/joint/speech/), checked on made-up recordings, films and faces whose truth is known.

Nothing here needs the voice model, a film, a rented card or anything built. What the drawn lips do is another check: node web/lab/speech/check.mjs <character>.
"""

import ast
import json
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation

from thrum_pipeline.sculpt.joint.speech import align, beside, breaths, describe, films, heard, learn, perform, readers, takes, voices, wishes, words
from thrum_pipeline.sculpt.joint.speech.__main__ import laughs

HZ = 16000
QUIET = align.QUIET


# ---- made-up things
def face_rows(*names: str) -> np.ndarray:
    """A face whose first numbers are its measures, in mm: number 0 opens the left lid, 1 the right one, 2 to 5 are the brows, 300 to 304 part the lips at five places."""
    at = {n: i for i, n in enumerate((*perform.LIDS, *perform.BROWS))} | {"jaw drop": 310}
    out = np.zeros((len(names) + 4 * names.count("gap"), 383))
    i = 0
    for n in names:
        for k in range(300, 305) if n == "gap" else (at[n],):
            out[i, k] = 1
            i += 1
    return out


def voice(parts, hz: int = HZ, pitch: float = 120.0) -> np.ndarray:
    """[(kind, seconds)]: "a" a vowel, "." silence, "m" a hum behind shut lips, "!" the burst with which they part."""
    n = sum(round(s * hz) for _, s in parts)
    pulses = np.zeros(n)
    pulses[(np.arange(int(n / hz * pitch)) * hz / pitch).astype(int)] = 1
    ring = lambda x, f, wide: lfilter([1], [1, -2 * np.exp(-np.pi * wide / hz) * np.cos(2 * np.pi * f / hz), np.exp(-2 * np.pi * wide / hz)], x)
    vowel = ring(ring(ring(pulses, 700, 90), 1200, 110), 2600, 160)
    hum, noise = ring(ring(pulses, 200, 60), 260, 60), np.random.default_rng(0).standard_normal(n)
    kinds = {"a": 0.3 * vowel / np.abs(vowel).max(), "m": 0.08 * hum / np.abs(hum).max(), "!": 0.12 * noise, ".": np.zeros(n)}
    out, i = 1e-5 * noise, 0
    for kind, s in parts:
        j = i + round(s * hz)
        out[i:j] += kinds[kind][i:j]
        i = j
    return out.astype(np.float32)


class FromASentence(unittest.TestCase):
    def test_age_country_and_voice_count_and_looks_do_not(self):
        dials, missed = describe.wish("a 64-year-old Danish man with deep dark-ebony skin and high cheekbones, a little raspy")
        self.assertEqual((dials["sex"], dials["danish"], missed), ("M", 1.8, []))
        self.assertAlmostEqual(dials["age"], (64 - 35) / 17, 2)
        self.assertAlmostEqual(dials["raspy"], 0.65 * 1.3, 1)
        self.assertNotIn("deep", dials)
        self.assertNotIn("pitch", dials)

    def test_how_much_of_it(self):
        some, much = (describe.wish(f"a young Irish woman, {how} husky")[0] for how in ("a little", "very"))
        self.assertLess(some["husky"], much["husky"])

    def test_a_country_without_an_accent_is_said_and_neither_man_nor_woman_is_refused(self):
        dials, missed = describe.wish("a young woman from Kenya")
        self.assertEqual((dials["british"], missed), (1.0, ["Kenya"]))
        with self.assertRaises(SystemExit):
            describe.wish("somebody with a deep voice")

    def test_the_voice_model_knows_every_dial(self):
        # zonos.py runs in an environment of its own, so its table is read and not imported. An accent that the maker has none for is a file beside the voices.
        tree = ast.parse(Path(voices.__file__).with_name("zonos.py").read_text())
        table = next(n.value for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "DIAL")
        dial = {*eval(compile(ast.Expression(table), "zonos.py", "eval"), {}), *(f.stem.removeprefix("accent-") for f in voices.VOICES.glob("accent-*.json"))}
        asked = {k for t in describe.TRAITS.values() for k in t} | set(describe.ACCENTS.values()) | {"feminine", "melody", "clean", "age"}
        asked |= {k for v in voices.CAST["voices"].values() for k in v["wish"] if k != "sex"} | {k for m in voices.CAST["moods"].values() for d in m["dials"] for k in d}
        self.assertEqual({k for k in asked if k not in dial and "." not in k}, set())  # with a point it is the maker's own name


class Cast(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        cast = json.loads(json.dumps(voices.CAST))
        for m in (mock.patch.object(voices, "CAST", cast), mock.patch.object(voices, "CAST_FILE", Path(folder.name) / "cast.json")):
            m.start()
            self.addCleanup(m.stop)
        self.kept = lambda: json.loads(voices.CAST_FILE.read_text())

    def test_somebody_new_gets_two_voices_two_more_and_a_first_one(self):
        voices.newcomer("mia", "a young Scottish woman", log=mock.Mock())
        self.assertEqual(self.kept()["cast"]["mia"], {"voices": ["mia-one", "mia-two"], "lines": voices.CAST["anybody"]})
        voices.newcomer("mia", None, log=mock.Mock())
        voices.prefer("mia", "three")
        kept = self.kept()
        self.assertEqual(kept["cast"]["mia"]["voices"], ["mia-three", "mia-one", "mia-two", "mia-four"])
        self.assertEqual(kept["voices"]["mia-four"]["wish"]["scottish"], 1.8)
        self.assertEqual(kept["cast"]["ciara"], voices.CAST["cast"]["ciara"])
        with self.assertRaises(SystemExit):
            voices.prefer("mia", "nine")

    def test_every_line_can_be_spoken(self):
        for who, him in voices.CAST["cast"].items():
            for line in him["lines"]:
                jobs = voices.tries(line, him["voices"][0])
                self.assertGreaterEqual(len(jobs), voices.SEEDS)
                self.assertEqual(len({j["out"] for j in jobs}), len(jobs))
                for a, b, _ in jobs[0].get("spans", []):
                    self.assertIn(jobs[0]["text"][a:b], voices.CAST["lines"][line]["stress"])

    def test_a_laugh_is_worth_most_when_it_is_neither_one_burst_nor_a_machine(self):
        self.assertGreater(voices.laugh(6, 6), voices.laugh(1, 6))
        self.assertGreater(voices.laugh(6, 6), voices.laugh(16, 6))


class SoundsInARecording(unittest.TestCase):
    """A voice in which every sound is one point among 39 numbers, and a finder that knows these points."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        U = len(align.UNITS)
        cls.point = 3 * rng.standard_normal((U, align.STATES, 1, 39))
        cls.model = align.Model(cls.point, np.ones_like(cls.point), np.ones((U, align.STATES, 1)), {"": (np.zeros(39), np.ones(39))})

    def said(self, sounds, wrote=None):
        """[(sound, looks)] spoken; wrote: the words of the text."""
        F = np.concatenate([self.point[align.UNITS.index(u), np.arange(n) * align.STATES // n, 0] for u, n in sounds])
        F = F + 0.5 * np.random.default_rng(1).standard_normal(F.shape)
        loud = np.concatenate([np.full(n, -60.0 if u == QUIET else -3.0) for u, n in sounds])
        return align.Speech(F, [(w, i, tuple(s)) for i, (w, s) in enumerate(wrote)], None, loud, "", " ".join(w for w, _ in wrote))

    def test_borders_and_a_pause_where_there_is_one(self):
        spoken = [(QUIET, 60), ("B", 12), ("AE", 30), ("K", 14), (QUIET, 40), ("AE", 24), ("M", 20), (QUIET, 50)]
        found = align.align(self.model, self.said(spoken, [("back", ["B", "AE1", "K"]), ("am", ["AE1", "M"])]))
        self.assertEqual([u for u, *_ in found], [u for u, _ in spoken])
        self.assertEqual([w for *_, w in found], [-1, 0, 0, 0, -1, 1, 1, -1])
        ends = np.cumsum([n for _, n in spoken]) * align.HOP
        self.assertLess(np.abs(np.array([b for _, _, b, _ in found]) - ends).max(), 0.011)

    def test_words_that_run_into_each_other_and_a_sound_left_out(self):
        found = align.align(self.model, self.said([("K", 12), ("AA", 30), ("AE", 24), ("M", 20)], [("car", ["K", "AA1", "(R)"]), ("am", ["AE1", "M"])]))
        self.assertEqual([u for u, *_ in found], ["K", "AA", "AE", "M"])

    def test_a_word_nobody_said_and_a_pause_in_the_middle_of_a_phrase(self):
        speech = self.said([("B", 12), ("AE", 30), (QUIET, 90), ("K", 14), ("IY", 24)], [("ba", ["B", "AE1"]), ("moo", ["M", "UW1"]), ("key", ["K", "IY1"])])
        gaps, pauses = align.doubt(self.model, speech)
        self.assertEqual(max(gaps, key=lambda g: g[1])[0], "moo")
        self.assertGreater(dict(gaps)["moo"], 15)
        self.assertLess(dict(gaps)["ba"], 5)
        self.assertTrue(all(not stop for *_, stop in pauses))

    def test_truncation_cannot_hide_inside_a_long_final_vowel(self):
        words = [("ba", ["B", "AE1"]), ("moo", ["M", "UW1"]), ("key", ["K", "IY1"])]
        for spoken, expected in (([], ["moo", "key"]), ([("M", 22), ("UW", 29)], ["key"]),
                                 ([("M", 22), ("UW", 29), ("K", 15), ("IY", 25)], [])):
            with self.subTest(expected=expected):
                speech = self.said([("B", 15), ("AE", 70), *spoken, (QUIET, 30)], words)
                missing = []
                align.doubt(self.model, speech, missing=missing)
                self.assertEqual(missing, expected)

    def test_too_much_text_is_refused(self):
        with self.assertRaises(ValueError):
            align.align(self.model, self.said([("B", 4)], [("baobab", ["B", "EY1", "OW0", "B", "AE2", "B"])]))

    def test_as_many_has_as_were_laughed(self):
        speech = self.said([u for _ in range(5) for u in (("HH", 10), ("AA", 14))] + [(QUIET, 40)], [("ha", ["HH", "AA1"])])
        speech.text = "Ha ha ha!"
        with mock.patch.object(voices, "spell", lambda t: [("ha", 3 * i, ("HH", "AA1")) for i in range(t.lower().count("ha"))]):
            self.assertEqual(voices.as_laughed(self.model, speech).text.lower().count("ha"), 5)

    def test_every_sound_of_the_practice_sentences_has_a_name(self):
        if not words.CMU.exists():
            self.skipTest("the CMU dictionary is not on this machine")
        for line in words.PRACTICE:
            for word, at, sounds in words.spell(line):
                self.assertEqual(line[at : at + len(word)].replace("’", "'"), word)
                self.assertLessEqual({s.strip("()012") for s in sounds}, set(words.SOUNDS), word)


class WhatARecordingSays(unittest.TestCase):
    def test_when_the_lips_are_shut(self):
        # "aba amba": the lips shut at .5 and .97 and part at .58 and 1.07.
        x = voice([(".", 0.3), ("a", 0.2), (".", 0.08), ("!", 0.01), ("a", 0.38), ("m", 0.1), ("!", 0.01), ("a", 0.22), (".", 0.2)])
        sounds = [(QUIET, 0, 0.3), ("AA", 0.3, 0.5), ("B", 0.5, 0.59), ("AA", 0.59, 0.97), ("M", 0.97, 1.05), ("B", 1.05, 1.08), ("AA", 1.08, 1.3), (QUIET, 1.3, 1.5)]
        shut = takes.closures(x, HZ, sounds)
        self.assertEqual([(c["sounds"], c["rested"], c["final"]) for c in shut], [([2, 2], False, False), ([4, 5], False, False)])
        for c, (a, b) in zip(shut, ((0.5, 0.58), (0.97, 1.07))):
            self.assertAlmostEqual(c["shut"], a, delta=0.02)
            self.assertAlmostEqual(c["open"], b, delta=0.01)

    def test_lips_that_are_shut_before_the_line_begins(self):
        x = voice([(".", 0.3), ("!", 0.01), ("a", 0.3), (".", 0.2)])
        c = takes.closures(x, HZ, [(QUIET, 0, 0.29), ("P", 0.29, 0.31), ("AA", 0.31, 0.61), (QUIET, 0.61, 0.81)])[0]
        self.assertTrue(c["rested"])
        self.assertLess(c["shut"], c["open"] - 0.05)
        self.assertAlmostEqual(c["open"], 0.3, delta=0.01)

    def test_how_high_how_loud_and_what_is_stressed(self):
        x = voice([("a", 0.5), (".", 0.3), ("a", 0.5)], pitch=125)
        x[int(0.8 * HZ) :] *= 0.1
        hz, dB = takes.pitch(x, HZ), takes.loudness(x, HZ)
        self.assertAlmostEqual(float(np.median(hz[hz > 0])), 125, delta=2)
        self.assertAlmostEqual(float(np.median(dB[10:40]) - np.median(dB[90:120])), 20, delta=1)
        strong = takes.stress([("AA", 0.0, 0.5, 0), (QUIET, 0.5, 0.8, -1), ("AA", 0.8, 0.95, 1)], dB, hz, [1, 0, 1])
        self.assertEqual(list(strong), [0])

    def test_when_somebody_laughs(self):
        t = {"text": "Ha ha! No.", "words": [[0, 2, 0.5, 0.7], [3, 5, 0.75, 0.9], [7, 9, 2.0, 2.3]], "loud": [-60] * 60 + [-3] + [-60] * 22 + [-5] + [-60] * 200}
        self.assertEqual(laughs(t), {"laughs": [[0.5, 0.9]], "ha": [0.6, 0.83]})
        self.assertEqual(laughs({"text": "No.", "words": [[0, 2, 0.5, 0.7]], "loud": []}), {})

    def test_the_mood_in_the_words_of_the_ears(self):
        self.assertEqual(heard.mood_of({"feel": {"Warmth": 0.3}}), {})
        self.assertEqual(heard.mood_of({"feel": {"Sadness": 1.0}}), {"grief": 0.8})
        self.assertEqual(learn.feeling({"feel": {"Joy": 0.6}}), "happy")


class Breath(unittest.TestCase):
    SOUNDS = [(QUIET, 0, 0.56), ("AA", 0.56, 1.0), (QUIET, 1.0, 1.4), ("AA", 1.4, 2.6), (QUIET, 2.6, 2.7), ("AA", 2.7, 3.0), (QUIET, 3.0, 3.5), ("AA", 3.5, 4.0), (QUIET, 4.0, 4.3)]

    def test_only_where_there_is_time_and_need(self):
        # Before the first word and before the last phrase. Not at 1.0, she has only just begun; not at 2.6, too short.
        at = breaths.where(self.SOUNDS)
        self.assertEqual(len(at), 2)
        self.assertLess(at[0][1], 0.56)
        self.assertTrue(3.0 < at[1][0] < at[1][1] < 3.5)

    def test_air_is_heard_in_the_silences_and_the_words_stay_as_they_are(self):
        x = voice([(".", 0.56), ("a", 0.44), (".", 0.4), ("a", 1.2), (".", 0.1), ("a", 0.3), (".", 0.5), ("a", 0.5), (".", 0.3)], 44100)
        y, at = breaths.breathe(x, 44100, self.SOUNDS, np.array([1.0, -0.5]), level=-27)
        rms = lambda s, a, b: 20 * np.log10(np.sqrt((s[int(a * 44100) : int(b * 44100)] ** 2).mean()))
        self.assertAlmostEqual(rms(y, 1.6, 2.4), rms(x, 1.6, 2.4), delta=0.05)
        self.assertGreater(rms(y, *at[1]), rms(y, 1.05, 1.35) + 15)
        self.assertLess(rms(y, *at[1]), rms(y, 1.6, 2.4) - 15)

    def test_the_same_silence_before_every_line(self):
        for quiet in (0.02, 0.9):
            y = breaths.trim(voice([(".", quiet), ("a", 0.5), (".", 0.7)]), HZ)
            self.assertAlmostEqual(np.flatnonzero(np.abs(y) > 0.03)[0] / HZ, 0.56, delta=0.03)
            self.assertAlmostEqual(len(y) / HZ, 0.56 + 0.5 + 0.3, delta=0.05)

    def test_a_whisper_gives_a_filter_that_does_not_run_away(self):
        rng = np.random.default_rng(2)
        a = breaths.tract(lfilter([1], [1, -1.2, 0.8], rng.standard_normal(44100)).astype(np.float32), 22050)
        self.assertEqual((a[0], len(a)), (1.0, 21))
        self.assertLess(np.abs(np.roots(a)).max(), 1)


class AFilmBecomesAFace(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.at = Path(folder.name)
        m = mock.patch.object(perform, "rows", face_rows)
        m.start()
        self.addCleanup(m.stop)

    def test_the_sound_track_is_as_long_as_a_film_can_be(self):
        x = voice([("a", 2.0)], 44100)
        n = perform.track(x, 44100, self.at / "a.wav")
        self.assertEqual((n - 5) % 17, 0)
        self.assertGreaterEqual(n / perform.RATE, 0.5 + 2.0 + 0.5)
        with wave.open(str(self.at / "a.wav")) as f:
            self.assertEqual((f.getnchannels(), f.getframerate(), f.getnframes()), (2, 32000, round(n / 24 * 32000)))
            y = np.frombuffer(f.readframes(f.getnframes()), "<i2")[::2] / 32768
        self.assertLess(np.abs(y[:15900]).max(), 1e-3)
        self.assertGreater(np.abs(y[16000:17000]).max(), 0.1)

    def test_what_is_written_is_what_was_read(self):
        at = np.arange(80) / 24 - 0.5
        psi, turns = np.outer(np.sin(2 * at), np.arange(383) / 383), np.stack([at, -at, 0 * at], 1)
        about = perform.store(at, psi, turns, 2.0, self.at / "x.face.bin", film="x")
        data = np.fromfile(self.at / "x.face.bin", "<i2").reshape(about["samples"], about["numbers"] + 3)
        t = np.arange(about["samples"]) / about["rate"] - about["from"] / about["rate"]
        self.assertAlmostEqual(t[0], -0.5)
        self.assertLess(np.abs(data[:, 382] * about["scale"] - np.sin(2 * t) * 382 / 383).max(), 2e-3)
        self.assertLess(np.abs(data[:, 384] * about["turn"] + t).max(), 3e-3)

    def test_the_last_take_that_somebody_has_read_counts(self):
        from thrum_pipeline.sculpt.joint import filmed

        (self.at / "ann").mkdir()
        for i, n in enumerate(("ann_say_a", "ann_say_a_b", "ann_say_a_s2", "ann_say_ab")):
            (self.at / "ann" / f"{n}.mp4").touch()
            os.utime(self.at / "ann" / f"{n}.mp4", (100 + i, 100 + i))
        with mock.patch.object(perform, "FILMS", self.at), mock.patch.object(filmed, "KEEP", self.at):
            self.assertEqual(perform.film_of("ann_say_a").stem, "ann_say_a")
            (self.at / "ann_say_a_b_clean.npz").touch()
            self.assertEqual(perform.film_of("ann_say_a").stem, "ann_say_a_b")
            (self.at / "ann_say_a_s2.npz").touch()
            self.assertEqual(perform.film_of("ann_say_a").stem, "ann_say_a_s2")

    def test_blinks_go_and_everything_else_stays(self):
        psi = np.zeros((60, 383))
        psi[:, 300] = np.sin(np.arange(60) / 5)
        psi[20:24, :2] = [[-3, -3], [-8, -9], [-6, -6], [-3, -3]]
        psi[40, :2] = -1  # only a glance down
        out, at = perform.blinks(psi)
        self.assertEqual(at, [21])
        self.assertGreater(out[10:35, :2].min(), -0.01)
        self.assertEqual(out[40, 0], -1)
        np.testing.assert_array_equal(out[:, 300], psi[:, 300])

    def test_eyes_shut_together_and_a_wink_stays_a_wink(self):
        psi = np.zeros((3, 383))
        psi[:, :2] = [[-6.6, -6], [-7, 0], [-0.6, 0]]  # all but shut, a wink, open
        out = perform.together(psi)
        self.assertAlmostEqual(out[0, 0], out[0, 1])
        np.testing.assert_allclose(out[1:], psi[1:], atol=1e-9)

    def test_lids_that_went_down_with_the_eye_are_given_back(self):
        psi = np.zeros((2, 383))
        psi[1, :2] = -0.94
        out = perform.lids_free(psi, np.array([0.0, 10.0]))
        np.testing.assert_allclose(out[:, :2], 0, atol=1e-9)

    def test_a_film_that_runs_ahead_is_laid_on_its_sound(self):
        at = np.arange(96) / 24 - 0.5
        shut = [0.4, 1.1, 1.9, 2.7]
        psi = np.zeros((96, 383))
        psi[:, 300:305] = (6 - 6 * np.exp(-(((at[:, None] - (np.array(shut) - 0.05)) / 0.06) ** 2)).max(1))[:, None]
        take = {"shut": [{"shut": s - 0.04, "open": s + 0.04, "final": False} for s in shut]}
        sound, film, late, said = perform.in_time(psi, at, take)
        self.assertAlmostEqual(late, -0.05, delta=0.012)
        self.assertLess(np.abs(np.interp(np.array(shut) - 0.05, film, sound) - shut).max(), 0.015)
        self.assertIn("4 of 4", said)

    def test_looking_away_is_more_than_a_blink(self):
        gaze = np.zeros((60, 2, 2))
        gaze[20:32, :, 0] = np.radians(20)
        gaze[45:47, :, 1] = np.radians(30)
        self.assertEqual(perform.looks(gaze, slice(0, 8)), [(20, 31, 20, 0)])

    def test_up_to_her_left_and_tilted_to_her_right(self):
        for k, angles in enumerate(((0, -12, 0), (12, 0, 0), (0, 0, -12))):
            turn = np.repeat(np.eye(3)[None], 30, 0)
            turn[15:] = Rotation.from_euler("YXZ", angles, degrees=True).as_matrix()
            held = perform.head(turn, slice(0, 8))
            self.assertAlmostEqual(held[-1, k], 12, 2)
            self.assertLess(np.abs(np.delete(held[-1], k)).max(), 0.01)


class WhatFilmsTeach(unittest.TestCase):
    TAKE = {"text": "a", "seconds": 3.0, "loud": [0] * 300, "sounds": [[QUIET, 0, 0.5, 0], ["AA", 0.5, 0.9, 0.2], ["M", 0.9, 1.0, 0], ["IY", 1.0, 1.4, 0.9], [QUIET, 1.4, 1.8, 0], ["UW", 1.8, 2.5, 0], [QUIET, 2.5, 3.0, 0]]}

    def test_the_rule_knows_a_sentence_it_never_saw(self):
        rng = np.random.default_rng(0)
        true = rng.standard_normal((12, 386)) * 0.4
        clips = []
        for k in range(8):
            t = np.arange(200) / 48
            X = np.stack([np.sin(t * f + p) for f, p in zip(rng.uniform(4, 25, 12), rng.uniform(0, 6, 12))], 1)
            clips.append({"X": X, "Y": X @ true + 0.05 * rng.standard_normal((200, 386)), "on": np.ones(200, bool), "who": "ann", "take": {"feel": {}}, "unseen": False})
        rule = learn.Rule(clips[1:], {}, ["ann"], "ann")
        said, seen = rule(clips[0]["X"], "ann", "calm"), clips[0]["Y"]
        self.assertGreater(np.corrcoef(said.ravel(), seen.ravel())[0, 1], 0.95)
        # A rule moves less than what it has learned from, the more so the less that was; widening gives it the size of the films again.
        P = learn.padded(rng.standard_normal((20, 383)))
        size = lambda y: ((y - y.mean(0)) @ P.T).std()
        self.assertLess(size(said) / size(seen), 0.75)
        rule.widen(said, seen, P)
        self.assertAlmostEqual(size(said @ rule.gain) / size(seen), 1, delta=0.05)

    def test_how_late_a_film_is(self):
        t = np.arange(240)
        said = 6 * np.stack([np.sin(t / 7), np.cos(t / 11), np.sin(t / 5 + 1)], 1)  # mm: a mouth that moves less says nothing about when
        seen = np.roll(said, 3, 0)
        late = learn.lateness(said, seen, (t > 10) & (t < 230), np.eye(3))
        self.assertAlmostEqual(float(np.median(late[30:210])), 3 / learn.STEPS, delta=0.005)

    def test_the_same_words_at_another_pace(self):
        slow = {"sounds": [[s, 1.5 * a + 0.2, 1.5 * b + 0.2, 0] for s, a, b, _ in self.TAKE["sounds"]]}
        a, b = learn.same_words(self.TAKE, slow)
        np.testing.assert_allclose(b, 1.5 * a + 0.2, atol=1e-9)
        np.testing.assert_allclose(learn.carry(np.array([0.7, 1.2]), a, b), 1.5 * np.array([0.7, 1.2]) + 0.2)
        self.assertIsNone(learn.same_words(self.TAKE, {"sounds": [["K", 0, 1, 0], ["OW", 1, 2, 0], ["S", 2, 3, 0]]}))

    def test_phrases_and_their_strongest_word(self):
        (a, b) = learn.phrases(self.TAKE)
        self.assertEqual((a["from"], a["to"], a["stress"]), (0.5, 1.4, 1.2))
        self.assertEqual((b["from"], b["to"]), (1.8, 2.5))

    def test_nobody_talks_for_long_without_a_blink(self):
        mine = [{"from": 3 * k, "to": 3 * k + 2.5} for k in range(5)]
        shut = learn.blinking([], mine)
        self.assertLess(np.diff([-1.5, *shut, 14.5]).max(), 4.5 + 3)  # the first pause after four and a half seconds
        self.assertEqual(learn.blinking([1.0, 1.2, 4.0], mine[:2]), [1.0, 4.0])  # two within half a second are one

    def test_a_moment_is_known_by_the_sounds_around_it(self):
        X = learn.around(self.TAKE, np.array([0.7, 1.2, 2.2, 2.9]))
        self.assertEqual(X.shape[0], 4)
        now = 6 * (X.shape[1] // len(learn.LOOK))  # what it sounds like at this very moment
        self.assertGreater(X[0, now], 0.9)  # AA: open
        self.assertGreater(X[1, now + 1], 0.9)  # IY: spread
        self.assertGreater(X[2, now + 2], 0.9)  # UW: round
        self.assertLess(np.abs(X[3, now : now + 11]).max(), 0.05)

    def test_without_the_recordings_to_learn_from_it_says_where_they_are(self):
        with mock.patch.object(readers, "ARCHIVE", Path("/nowhere/dev-clean-2.tar.gz")), self.assertRaisesRegex(SystemExit, "openslr.org/31"):
            readers.readers()


class BesideTheFilm(unittest.TestCase):
    def test_alike_as_large_and_not_seen(self):
        t = np.arange(100)[:, None]
        film, sure = np.sin(t / 6) * np.ones((1, 5)), np.ones((100, 5))
        alike, size = beside.against(film, 0.8 * film, sure)
        self.assertAlmostEqual(alike, 1)
        self.assertAlmostEqual(size, 0.8)
        self.assertEqual(beside.against(film, film, 0 * sure), "not seen")
        self.assertEqual(beside.against(0.01 * film, film, sure), "still")
        # What the film does not show does not count.
        off, blind = film.copy(), sure.copy()
        off[:, 4], blind[:, 4] = 50, 0
        self.assertAlmostEqual(beside.against(film, off, blind)[0], 1)

    def test_only_what_is_lost_on_the_way_is_the_lines_fault(self):
        read = {"chin": (1.0, 1.0), "cheeks": (0.98, 1.17), "corners": (0.99, 1.0), "nostrils": "still"}
        self.assertEqual(beside.lost(read, dict(read)), [])  # the cheeks miss, but they were read like that
        self.assertEqual(beside.lost(read, read | {"corners": (0.7, 1.0), "chin": (1.0, 0.7)}), ["chin", "corners"])
        self.assertEqual(beside.lost(read, {}), [])


class FilmsStillToMake(unittest.TestCase):
    def test_times_are_words_and_people_are_he_or_she(self):
        self.assertEqual([wishes.spoken(t) for t in (0.5, 1.1, 2.4, 6.0)], ["half a second", "one", "two and a half", "six"])
        for w, said in (({"they": "She", "their": "her"}, "Her friend looks at her. She nods after one and a half seconds."), ({"they": "He", "their": "his"}, "His friend looks at him. He nods after one and a half seconds.")):
            self.assertEqual(wishes.filled("{Her} friend looks at {him}. {She} nods after @.2 seconds.", w, 5.0), said)
            for *_, text in wishes.LISTENS.values():
                self.assertNotRegex(wishes.filled(text, w, 5.0), r"[@{}]")
        self.assertEqual({m for m in voices.CAST["moods"]} - set(wishes.LISTENS), set())
        self.assertEqual({m for m in voices.CAST["moods"]} - set(wishes.HOW), set())

    def test_what_is_new(self):
        with tempfile.TemporaryDirectory() as folder:
            P, F = Path(folder, "pictures"), Path(folder, "filmed")
            (P / "ann").mkdir(parents=True), F.mkdir()
            (P / "index.json").write_text(json.dumps({"pictures": [{"name": "ann_say_bad", "verdict": "failed"}, {"name": "ann_say_a", "verdict": "good"}]}))
            for n in ("ann_say_a", "ann_say_b", "ann_say_bad", "ann_hear_c", "ann_turn_sad", "ann_clip_walk", "ann_clip_talk_happy_side"):
                (P / "ann" / f"{n}.mp4").touch()
            (F / "ann_say_a_clean.npz").touch()
            os.utime(P / "ann" / "ann_say_a.mp4", (1, 1))
            with mock.patch.object(films, "P", P), mock.patch.object(films, "F", F):
                every, new = films.unread("ann", [])
                self.assertEqual([f.stem for f in new], ["ann_hear_c", "ann_say_b", "ann_turn_sad"])
                self.assertEqual(len(every), 4)
                self.assertEqual([f.stem for f in films.unread("ann", ["ann_say_bad"])[1]], ["ann_say_bad"])  # by name even that one


if __name__ == "__main__":
    unittest.main()
