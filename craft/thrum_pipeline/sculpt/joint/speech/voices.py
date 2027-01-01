"""Where the recordings come from: voices of our own, made from a description and spoken on this Mac by ZONOS3-Mini (zonos.py, in an environment of its own).

A voice is a file in voices/: 192 numbers, how it was made, and the shape of its mouth for the sound of its breath. A line is spoken several times, a little
differently each time, and the best is kept: all words there, still the same person, the right pitch for the mood, no odd pauses. What "best" means is
written in `judge`; the numbers behind it are by measurement, but nobody has listened yet, so the runners-up stay on disk.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np

from ....contract import ROOT
from .align import Model, Speech, doubt, likeliest
from .describe import wish
from .takes import PAUSE, pitch
from .words import PRACTICE, spell

HOME = ROOT / "workspace" / "studies" / "speech"
VOICES = Path(__file__).with_name("voices")
CAST_FILE = Path(__file__).with_name("cast.json")
CAST = json.loads(CAST_FILE.read_text())
NUMBERS = {"one": "First", "two": "Second", "three": "Third", "four": "Fourth", "five": "Fifth", "six": "Sixth", "seven": "Seventh", "eight": "Eighth"}
SEEDS = 3  # tries for each way of saying a line
LAUGH = re.compile(r"\bha(?:[ ,]+ha)+\b", re.I)
WHISPER = "How far? Half an hour, perhaps. Ah, over here."


def zonos(command: str, what, log=print) -> None:
    """Runs zonos.py in its own environment, with `what` as its orders."""
    env = HOME / "env" / "bin" / "python"
    if not env.exists():
        raise SystemExit(f"The voice model needs its own Python at {env}; how to make it is in workspace/studies/speech/PLAN.md.")
    orders = HOME / "tools" / f"{command}.json"
    orders.parent.mkdir(parents=True, exist_ok=True)
    orders.write_text(json.dumps(what, ensure_ascii=False))
    subprocess.run([env, Path(__file__).with_name("zonos.py"), command, orders], check=True, stdout=None if log else subprocess.DEVNULL)


def same_recording(job: dict) -> bool:
    """A take number can be reused after the script or delivery has changed."""
    wav = Path(job["out"] + ".wav")
    try:
        note = json.loads(wav.with_suffix(".json").read_text())
        if not isinstance(note, dict) or not wav.is_file() or not wav.stat().st_size:
            return False
        with wave.open(str(wav)) as f:
            if f.getnchannels() != 1 or f.getsampwidth() != 2 or not f.getnframes():
                return False
            f.setpos(f.getnframes() - 1)
            if len(f.readframes(1)) != 2:
                return False
        # Older recordings already carry all these fields. A new recording
        # also knows the print that was used, even if the filename stays put.
        if "print_hash" in note and note["print_hash"] != print_hash(job):
            return False
        return (job["text"] == note["text"]
                and job.get("seed", 1) == note.get("seed", 1)
                and all((job.get(k) or None) == (note.get(k) or None) for k in ("dials", "spans", "more")))
    except (EOFError, wave.Error, OSError, KeyError, TypeError, ValueError):
        return False


def print_hash(job: dict) -> str:
    return hashlib.sha256(Path(job["print"]).read_bytes()).hexdigest()


def speak(jobs: list[dict], log=print) -> set[str]:
    """Return the requested takes that need to be recorded or replaced."""
    jobs = [j for j in jobs if not same_recording(j)]
    if jobs:
        log(f"[speech] {len(jobs)} recordings to make")
        zonos("speak", [dict(j, print_hash=print_hash(j)) for j in jobs], log)
    return {j["out"] for j in jobs}


def newcomer(who: str, about: str | None, log=print) -> None:
    """Gives somebody two voices to choose from and the lines that suit anybody, in cast.json; or two more, from the same description or another."""
    him = CAST["cast"].setdefault(who, {"voices": [], "lines": CAST["anybody"]})
    about = about or CAST["voices"][him["voices"][0]]["about"]
    dials, missed = wish(about)
    if missed:
        log(f"[speech] the voice model has no accent for {', '.join(missed)}: {who} speaks plain British English")
    new = [(k, n) for k, n in NUMBERS.items() if f"{who}-{k}" not in him["voices"]][:2]
    for (k, name), told in zip(new, (about, "The same description, another person")):
        CAST["voices"][f"{who}-{k}"] = {"name": f"{name} voice", "about": told, "wish": dials}
        him["voices"].append(f"{who}-{k}")
    write_cast()


def prefer(who: str, voice: str) -> None:
    """This voice comes first from now on: the one that is used wherever nobody asks for another."""
    him = CAST["cast"][who]
    if (first := voice if voice in him["voices"] else f"{who}-{voice}") not in him["voices"]:
        raise SystemExit(f"{who} has these voices: {', '.join(v.removeprefix(who + '-') for v in him['voices'])}.")
    him["voices"].sort(key=lambda v: v != first)
    write_cast()


def write_cast() -> None:
    row = lambda x: json.dumps(x, ensure_ascii=False)
    part = lambda v: "{\n" + ",\n".join(f"  {row(k)}: {row(x)}" for k, x in v.items()) + "\n }" if isinstance(v, dict) else "[\n" + ",\n".join("  " + row(x) for x in v) + "\n ]" if isinstance(v, list) and isinstance(v[0], list) else row(v)
    CAST_FILE.write_text("{\n" + ",\n".join(f" {row(k)}: {part(v)}" for k, v in CAST.items()) + "\n}\n")


def design(voice: str, tries: int = 10, log=print) -> None:
    """Makes voices/<voice>.json from the wish in cast.json, unless it is there: a voice once chosen stays."""
    if (VOICES / f"{voice}.json").exists():
        return
    v = CAST["voices"][voice]
    wish = dict(v["wish"])
    zonos("design", {"out": str(HOME / "design"), "keep": str(VOICES), voice: {"sex": wish.pop("sex"), "dials": wish, "tries": tries, "seed": sum(map(ord, voice)), "about": v["about"], "lines": ["I left the kettle on again, would you believe it?", "Come here and look at this, there is a robin in the garden."]}}, log)


def practice_jobs(voices) -> list[dict]:
    """Sentences with known words in every voice and three moods, for the sound finder to learn from."""
    moods = ({"warm": 1.5}, {"happy": 1}, {"sad": 3})
    return [{"out": str(HOME / "practice" / v / f"{i:02d}"), "text": t, "print": str(VOICES / f"{v}.json"), "dials": moods[i % 3], "seed": 100 + i} for i, t in enumerate(PRACTICE) for v in voices]


def tries(line: str, voice: str) -> list[dict]:
    """Every way a line is tried in a voice."""
    said = CAST["lines"][line]
    ways = said.get("dials") or CAST["moods"][said["mood"]]["dials"]
    spans = [[said["text"].index(s), said["text"].index(s) + len(s), {"stress": 4, "excited": 1}] for s in said.get("stress", [])]
    return [{"out": str(HOME / "tries" / voice / f"{line}_{w}{s}"), "text": said["text"], "print": str(VOICES / f"{voice}.json"), "dials": d, "seed": 10 * w + s + 1, **({"spans": spans} if spans else {})} for w, d in enumerate(ways) for s in range(SEEDS)]


def whispers(voices) -> list[dict]:
    return [{"out": str(HOME / "whisper" / v), "text": WHISPER, "print": str(VOICES / f"{v}.json"), "dials": {"whisper": 3}, "seed": 5} for v in voices]


def sound(path) -> tuple[np.ndarray, int]:
    """A recording as numbers from -1 to 1, and its rate."""
    with wave.open(str(path)) as f:
        assert f.getsampwidth() == 2 and f.getnchannels() == 1, f"{path} is not 16-bit mono"
        return np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768, f.getframerate()


def store(path, x: np.ndarray, hz: int) -> None:
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, hz, 0, "NONE", ""))
        f.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def as_laughed(model: Model, s: Speech) -> Speech:
    """Somebody who laughs says as many ha's as they like, whatever the text says. The same recording, with as many as fit it best."""
    laugh = LAUGH.search(s.text)
    if not laugh:
        return s
    texts = [s.text[: laugh.start()] + "Ha" + " ha" * (n - 1) + s.text[laugh.end() :] for n in range(2, 19)]
    return likeliest(model, [replace(s, text=t, words=spell(t)) for t in texts])


def laugh(times: int, height: float) -> float:
    """What a laugh is worth: well above talk, a few more bursts than were written, but not a machine that goes on and on."""
    return 0.0 if times < 2 else 0.1 * min(8.0, height) + 0.12 * min(4, times - 3) - 0.15 * max(0, times - 9)


def carried(x: np.ndarray, hz: int, text: str) -> dict:
    """What a voice carries besides its words: how fast it goes (syllables a second), how sharp it sounds (dB of the high tones), how far it falls at the end (semitones)."""
    n, h = int(0.04 * hz), int(0.01 * hz)
    at = np.arange(len(x) // h) * h
    S = np.abs(np.fft.rfft(np.pad(x, (n // 2, n))[at[:, None] + np.arange(n)] * np.hanning(n), 4096)) ** 2
    fr, e = np.fft.rfftfreq(4096, 1 / hz), S.sum(1)
    on = e > e.max() * 10**-3.2
    p = pitch(x, hz)[: len(on)]
    v = (p > 0) & on[: len(p)]
    if v.sum() < 40:
        return {"pace": 0.0, "bright": 0.0, "fall": 0.0}
    band = lambda lo, hi: S[: len(p)][v][:, (fr > lo) & (fr < hi)].sum(1)
    q = 12 * np.log2(p[v])
    beats = sum(max(1, len(re.findall(r"[aeiouy]+", w.lower().rstrip("e")))) for w in re.findall(r"[A-Za-z']+", text))
    return {"pace": float(beats / (on.sum() * 0.01)), "bright": float(np.median(10 * np.log10(band(1000, 4000) / band(80, 1000)))), "fall": float(np.median(q[-30:]) - np.median(q))}


def judge(model: Model, speech: Speech, x: np.ndarray, hz: int, told: dict, mood: dict, calm: float, usual: dict) -> tuple[float, dict]:
    """How good one try is, and why. calm: the usual pitch of this voice. usual: what it carries when calm."""
    missing = []
    gaps, pauses = doubt(model, speech, missing=missing)
    if missing:
        return -99.0, {"score": -99.0, "missing ending": " ".join(missing)}
    now = carried(x, hz, speech.text)
    f = pitch(x, hz)
    f = f[f > 0]
    height = 12 * np.log2(np.median(f) / calm) if len(f) > 20 else 12.0
    low, high = mood["pitch"]
    word, worst = max(gaps, key=lambda g: g[1])
    odd = [round(b - a, 2) for a, b, stop in pauses if (b - a > 1.0) or (not stop and b - a > 0.3)]
    points = {
        "words": -0.25 * float(np.mean([g for _, g in gaps])) - 0.25 * max(0.0, worst - 12),
        "same person": 6 * min(0, told["same"] - 0.82),
        "pitch": -0.35 * max(0, low - height, height - high),
        "melody": mood.get("melody", 0.18) * min(told["wander"], 4.5),
        "laugh": laugh(len(re.findall(r"\bha\b", speech.text.lower())), 12 * np.log2(np.percentile(f, 92) / calm)) if len(f) > 20 else 0,
        "pauses": -0.8 * len(odd),
        "feeling": sum(w * float(np.clip(now[k] / usual[k] - 1 if k == "pace" else now[k] - usual[k], -8, 8)) for k, w in mood.get("carry", {}).items()),
    }
    why = {"score": round(float(sum(points.values())), 2), "worst word": f"{word} {worst:.0f}", "same": told["same"], "semitones from calm": round(float(height), 1), "wander": told["wander"], "odd pauses": odd, **{k: round(v, 2) for k, v in now.items()}}
    return why["score"], why


def choose(model: Model, voice: str, lines: list[str], log=print) -> dict[str, Path]:
    """The best try of every line in one voice."""
    found = {}
    for line in lines:
        for j in tries(line, voice):
            if same_recording(j):
                x, hz = sound(j["out"] + ".wav")
                found.setdefault(line, []).append((Path(j["out"]), x, hz, json.loads(Path(j["out"] + ".json").read_text()), Speech.of(x, hz, {"text": j["text"]}, voice)))
    if not found:
        return {}
    every = [t for ts in found.values() for t in ts]
    model.fit_level(voice, [t[4] for t in every])
    middle = lambda ts: float(np.median([t[3]["hz"] for t in ts]))
    calm = middle([t for line, ts in found.items() for t in ts if CAST["lines"][line]["mood"] == "Calm"] or every)
    quiet = [carried(x, hz, s.text) for line, ts in found.items() for _, x, hz, _, s in ts if CAST["lines"][line]["mood"] == "Calm"] or [carried(x, hz, s.text) for _, x, hz, _, s in every]
    usual = {k: float(np.median([c[k] for c in quiet])) for k in quiet[0]}
    best = {}
    for line, ts in found.items():
        rows = sorted(((*judge(model, as_laughed(model, s), x, hz, told, CAST["moods"][CAST["lines"][line]["mood"]], calm, usual), p) for p, x, hz, told, s in ts), key=lambda r: -r[0])
        if rows[0][0] > -3:
            best[line] = rows[0][2]
        else:
            log(f"[speech] {voice} {line}: in no try are all words there, so it is left out. More tries: raise SEEDS")
        (HOME / "tries" / voice / f"{line}.json").write_text(json.dumps([{"try": p.name, **why} for _, why, p in rows], indent=1))
        log(f"[speech] {voice} {line}: {rows[0][2].name} {rows[0][1]} · next {rows[1][2].name if len(rows) > 1 else '-'} {rows[1][0] if len(rows) > 1 else ''}")
    return best
