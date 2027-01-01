"""Make voices, record the lines, find every sound in them, and write what the page plays.

    python -m thrum_pipeline.sculpt.joint.speech person <who> ["a 64-year-old Danish man, deep, a little raspy"]     all of the following for one person, 10 minutes
    python -m thrum_pipeline.sculpt.joint.speech person <who> --more ["another sentence"]     two further voices to choose from
    python -m thrum_pipeline.sculpt.joint.speech person <who> --first two     the second voice is the one from now on
    python -m thrum_pipeline.sculpt.joint.speech line <who> <name> "Any sentence." [--mood Calm]     one more line for one person, spoken in every voice of theirs and with a face, 2 minutes
    python -m thrum_pipeline.sculpt.joint.speech design     a voice for everybody in cast.json who has none yet, from the description there
    python -m thrum_pipeline.sculpt.joint.speech record     speak every line several times, and a whisper to take the breath from
    python -m thrum_pipeline.sculpt.joint.speech build      choose the best take of every line, give it breath, write web/public/lab/speech/<character>/
    python -m thrum_pipeline.sculpt.joint.speech film <who> [line]     the face of every line, from its own film if there is one (perform.py); else the sound track to film to is written. And how
                                                                        they listen, if there are films of that (<who>_hear_*)
    python -m thrum_pipeline.sculpt.joint.speech faces      learn from all films how a face goes with speech, for lines nobody filmed (learn.py); `exam <who> <line>` shows one beside its film
    python -m thrum_pipeline.sculpt.joint.speech wishes <who> [--show]     the films this person still needs, for somebody to draw them (wishes.py)
    python -m thrum_pipeline.sculpt.joint.speech films <who> [film,film] [--list]     reads the films that are new and gives the lines their faces: everything from the finished film on (films.py)
    python -m thrum_pipeline.sculpt.joint.speech beside <character> [line,line]     does the skin go on the page as in the film (beside.py); ends with 1 if not
    python -m thrum_pipeline.sculpt.joint.speech lips       write the list of lip triangles the check on the page measures with

A new character needs one sentence that describes the voice; lines of their own in cast.json if they are to say something else than everybody. A new body of somebody who speaks already needs nothing. The sound finder has been taught and works for new voices too;
to teach it again: `practice` speaks 47 sentences in one or more voices, `learn` learns from 26 people reading aloud (readers.py), from them and from the best tries of every line.

A recording from anywhere else goes into workspace/studies/speech/takes/ as <line>-<voice>.wav with <line>-<voice>.words.json beside it, {"text": …}; `build` takes it instead of its own.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import re
import time
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path

from ....contract import ROOT
from .align import Speech, learn
from .breaths import breathe, tract, trim
from .perform import listens, perform
from .takes import take
from .voices import CAST, HOME, as_laughed, choose, design, newcomer, practice_jobs, prefer, sound, speak, store, tries, whispers, write_cast

OUT = ROOT / "web" / "public" / "lab" / "speech"
MODEL = HOME / "aligner.pkl"
NOTE = "Spoken by ZONOS3-Mini (weights Apache 2.0) in voices made up from a description. Nobody was recorded or copied. Not yet judged by ear."


def everybody() -> list[str]:
    return [v for who in CAST["cast"].values() for v in who["voices"]]


def check_recordings(book: dict, folder: Path, stage: Path | None = None) -> None:
    """Validate everything the browser will fetch, including silent listening clips."""
    if not book.get("takes"):
        raise ValueError(f"No recordings for {folder.name}")

    def track(filename: str, new: bool = False) -> Path:
        if not filename or Path(filename).name != filename:
            raise ValueError(f"Expected a single track name in {folder.name}")
        candidate = folder / filename
        if stage and (new or (stage / filename).exists()):
            candidate = stage / filename
        if not candidate.is_file():
            raise FileNotFoundError(f"Missing recording {filename} for {folder.name}")
        if not candidate.stat().st_size:
            raise ValueError(f"Empty recording {filename} for {folder.name}")
        return candidate

    def face(row: dict, new: bool = False) -> None:
        source = track(row["file"], new)
        # Filmed reads signed 16-bit coefficients and three angles per sample.
        n, samples = row["numbers"], row["samples"]
        if n < 1 or samples < 1 or source.stat().st_size != 2 * (n + 3) * samples:
            raise ValueError(f"Incomplete face track {source.name} for {folder.name}")
        if "mouth" in row:
            from .aperture import COLUMNS, WITH_CONTACT, WITH_MOTION, WITH_RAYS, WIDTHS

            rows = row["mouth"]
            if not isinstance(rows, list) or len(rows) < 2:
                raise ValueError(f"Empty lip track in {source.name}")
            width = len(rows[0]) if isinstance(rows[0], list) else 0
            confidence = (5, 7, 9, COLUMNS) + tuple(i for i in (WITH_CONTACT, WITH_CONTACT+1) if i < width)
            before = -math.inf
            for sample in rows:
                if (not isinstance(sample, list) or len(sample) != width or width-1 not in WIDTHS
                        or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in sample)
                        or sample[0] <= before or any(not 0 <= sample[i] <= 1 for i in confidence)
                        or (width-1 >= WITH_RAYS and not sample[WITH_RAYS-1] < 0 < sample[WITH_RAYS])
                        or (width-1 == WITH_MOTION and sample[WITH_RAYS+1] != 1.)
                        or min(sample[10:43]) < 0):
                    raise ValueError(f"Invalid lip track in {source.name}")
                before = sample[0]
        if "gaze" in row:
            gaze = row["gaze"]
            if not isinstance(gaze, list) or not gaze:
                raise ValueError(f"Empty gaze in {source.name}")
            before = -math.inf
            for sample in gaze:
                if (not isinstance(sample, list) or len(sample) != 3
                        or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in sample)
                        or sample[0] <= before):
                    raise ValueError(f"Invalid gaze in {source.name}")
                before = sample[0]

    for take in book["takes"]:
        audio = track(take["file"])
        if take.get("face"):
            face(take["face"], new=audio.parent == stage)
    for hearing in book.get("hears", []):
        face(hearing)


def cue(voice: str, line: str) -> str:
    """Source of a published line, independent of which numbered take won."""
    said = CAST["lines"][line]
    h = hashlib.sha256(json.dumps([said, CAST["moods"][said["mood"]]], sort_keys=True, ensure_ascii=False).encode())
    other = HOME / "takes" / f"{line}-{voice}.wav"
    if other.is_file():
        h.update(other.read_bytes())
        h.update(other.with_suffix(".words.json").read_bytes())
    return h.hexdigest()


def changed(book: dict, made: set[str]) -> set[str]:
    """Limit a rebuild to the affected lines. Other voices may have films
    timed to the existing, sample-exact audio."""
    result = set()
    for t in book["takes"]:
        line, voice = t["id"], t["voice"]
        if "cue" in t:
            if t["cue"] != cue(voice, line):
                result.add(line)
        else:
            # The first generation of the book predates cue hashes.
            words = HOME / "takes" / f"{line}-{voice}.words.json"
            said = CAST["lines"][line]
            text = json.loads(words.read_text())["text"] if words.is_file() else said["text"]
            if t.get("text") != text or t.get("mood") != said["mood"]:
                result.add(line)
        if made and any(j["out"] in made for j in [*whispers([voice]), *tries(line, voice)]):
            result.add(line)
    return result


def recorded(folder: Path, voices: list[str], lines: list[str]) -> bool:
    """A surviving index alone does not mean all the takes are playable."""
    try:
        book = json.loads((folder / "speech.json").read_text())
        if set(book["voices"]) != set(voices):
            return False
        existing = {(t["voice"], t["id"]) for t in book["takes"]}
        if existing != {(v, line) for v in voices for line in lines} or len(existing) != len(book["takes"]):
            return False
        check_recordings(book, folder)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


@contextmanager
def recording(folder: Path):
    """Build audio and animation together. Keep the last playable set if a recording or fit fails."""
    folder.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=f".{folder.name}-", dir=folder.parent) as temp:
        stage = Path(temp)
        yield stage
        manifest = stage / "speech.json"
        book = json.loads(manifest.read_text())
        check_recordings(book, folder, stage)
        # A partial build references untouched tracks where they are. Publish
        # only files this invocation wrote. The index is the last file switched.
        for source in stage.iterdir():
            if source != manifest:
                source.replace(folder / source.name)
        manifest.replace(folder / manifest.name)


def build(only: str | None = None, lines: list[str] | None = None, log=print) -> None:
    """lines: only these are made; all others stay as they are, to the sample, because films may have been made to them."""
    model = pickle.loads(MODEL.read_bytes())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ".gitignore").write_text("# Made by `python -m thrum_pipeline.sculpt.joint.speech build`.\n*\n")
    for name, who in CAST["cast"].items():
        if only and name != only:
            continue
        t0, takes, voices = time.monotonic(), [], {}
        (OUT / name).mkdir(exist_ok=True)
        told = json.loads((OUT / name / "speech.json").read_text()) if (OUT / name / "speech.json").exists() else {}
        have = {(t["id"], t["voice"]): t for t in told.get("takes", [])} if lines else {}
        with recording(OUT / name) as stage:
            for voice in who["voices"]:
                best = choose(model, voice, who["lines"], log)
                if not best and not any((HOME / "takes" / f"{line}-{voice}.wav").is_file() for line in who["lines"]):
                    log(f"[speech] {voice} has not been recorded yet")
                    continue
                voices[voice] = {k: CAST["voices"][voice][k] for k in ("name", "about")}
                mouth = tract(*sound(HOME / "whisper" / f"{voice}.wav"))
                dry = {}
                for line in who["lines"]:
                    other = HOME / "takes" / f"{line}-{voice}.wav"
                    if line in best or other.exists():
                        x, hz = sound(other if other.exists() else f"{best[line]}.wav")
                        x = trim(x, hz)
                        text = json.loads(other.with_suffix(".words.json").read_text())["text"] if other.exists() else CAST["lines"][line]["text"]
                        dry[line] = x, hz, Speech.of(x, hz, {"text": text}, voice)
                model.fit_level(voice, [s for *_, s in dry.values()])
                for k, (line, (x, hz, s)) in enumerate(dry.items()):
                    if lines and line not in lines and (line, voice) in have:
                        takes.append(have[line, voice])
                        continue
                    mood = CAST["moods"][CAST["lines"][line]["mood"]]
                    t = take(model, x, hz, {"text": as_laughed(model, s).text}, voice, None)
                    y, breaths = breathe(x, hz, t["sounds"], mouth, level=mood["breath"], shaky=mood.get("shaky", 0), seed=k)
                    store(stage / f"{line}-{voice}.wav", y, hz)
                    takes.append({"id": line, "voice": voice, "cue": cue(voice, line), "mood": CAST["lines"][line]["mood"], "effort": mood["effort"], "feel": mood["feel"], "file": f"{line}-{voice}.wav", "breaths": breaths, **laughs(t), **t})
            needed = {(line, voice) for voice in who["voices"] for line in who["lines"]}
            absent = needed - {(t["id"], t["voice"]) for t in takes}
            if absent:
                raise ValueError(f"No complete recording for {name}: " + ", ".join(f"{line} ({v})" for line, v in sorted(absent)))
            (stage / "speech.json").write_text(json.dumps({"character": name, "note": NOTE, "voices": voices, "loud_hz": 100, "takes": takes, "hears": told.get("hears", [])}, ensure_ascii=False, separators=(",", ":")))
            log(f"[speech] {name}: {len(takes)} recordings, {sum(t['seconds'] for t in takes):.0f} s, {sum(len(t['shut']) for t in takes)} times the lips must shut, {time.monotonic() - t0:.1f}s")
            perform(name, lines, log=log, output=stage)
    (OUT / "conversations.json").write_text(json.dumps(CAST.get("conversations", [])))


def laughs(t: dict) -> dict:
    """Laughter in a line: from when to when, and the moment of every ha."""
    out, ha = [], []
    for a, b, start, end in t["words"]:
        if t["text"][a:b].lower() == "ha":
            i, j = int(start * 100), int(end * 100) + 1
            ha.append(round((i + max(range(j - i), key=lambda k: t["loud"][i + k] if i + k < len(t["loud"]) else -99)) / 100, 2))
            if out and start - out[-1][1] < 0.3:
                out[-1][1] = end
            else:
                out.append([start, end])
    return {"laughs": out, "ha": ha} if out else {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job", choices=("person", "line", "design", "record", "practice", "learn", "build", "film", "faces", "exam", "wishes", "films", "beside", "lips"))
    ap.add_argument("only", nargs="?", help="one character, or one voice (design, record, practice)")
    ap.add_argument("about", nargs="?", help="person: what the voice is like, in one sentence. Say the age, whether woman or man, and the accent. film: one line. exam, beside: lines, with commas. films: names of films, with commas")
    ap.add_argument("text", nargs="?", help="line: what is said")
    ap.add_argument("--mood", default="Calm", choices=list(CAST["moods"]), help="line: how it is said")
    ap.add_argument("--more", action="store_true", help="person: two further voices, from this sentence or the one before")
    ap.add_argument("--first", metavar="VOICE", help="person: which voice is the one from now on, for example two")
    ap.add_argument("--show", action="store_true", help="wishes: only say what they would be")
    ap.add_argument("--list", action="store_true", help="films: only say which are new")
    ap.add_argument("--faces", action="store_true", help="films: make the faces of the lines again even if no film is new")
    a = ap.parse_args()
    who = re.sub(r"-v\d+$", "", a.only or "")  # a voice belongs to the person, not to one version of the body
    if a.job == "person" and who not in CAST["cast"]:
        if not a.about:
            raise SystemExit(f"Nobody has said yet what {who or 'this person'} sounds like. Put it behind the name, in one sentence.")
        newcomer(who, a.about)
    elif a.job == "person" and a.more:
        newcomer(who, a.about)
    if a.job == "person" and a.first:
        prefer(who, a.first)
    mine = [v for name, x in CAST["cast"].items() for v in x["voices"] if a.only in (None, v) or who == name]
    if a.job == "person":
        for v in mine:
            design(v)
        jobs = whispers(mine) + [j for v in mine for line in CAST["cast"][who]["lines"] for j in tries(line, v)]
        made = speak(jobs)
        there = OUT / who / "speech.json"
        if not recorded(there.parent, mine, CAST["cast"][who]["lines"]):
            build(who)
        elif due := changed(json.loads(there.read_text()), made):
            build(who, sorted(due))
        elif a.first:  # the recordings are the same, only their order changes
            told = json.loads(there.read_text())
            there.write_text(json.dumps(told | {"voices": {v: told["voices"][v] for v in mine}}, ensure_ascii=False, separators=(",", ":")))
            print(f"[speech] {who} speaks with {CAST['voices'][mine[0]]['name'].lower()} from now on")
        else:
            print(f"[speech] {who} speaks already: {len(CAST['cast'][who]['lines'])} lines in {len(mine)} voices")
    elif a.job == "line":
        if a.text:
            CAST["lines"][a.about] = {"mood": a.mood, "text": a.text}
        CAST["cast"][who]["lines"] += [a.about] if a.about not in CAST["cast"][who]["lines"] else []
        write_cast()
        speak([j for v in mine for j in tries(a.about, v)])
        build(who, [a.about])
    elif a.job == "design":
        for v in mine:
            design(v)
    elif a.job == "record":
        speak(whispers(mine) + [j for who in CAST["cast"].values() for v in who["voices"] if v in mine for line in who["lines"] for j in tries(line, v)])
    elif a.job == "practice":
        speak(practice_jobs(mine))
    elif a.job == "learn":
        from .readers import readers

        speech = readers()
        for v in everybody():  # and our own: the practice sentences, and the three best tries of every line once somebody has ranked them
            ranked = [r for f in sorted((HOME / "tries" / v).glob("*.json")) if isinstance(r := json.loads(f.read_text()), list)]
            best = [HOME / "tries" / v / f"{t['try']}.wav" for r in ranked for t in r[:3]]
            for f in sorted((HOME / "practice" / v).glob("*.wav")) + best:
                about = json.loads(f.with_suffix(".json").read_text())
                if "ha ha" not in about["text"].lower():  # a laugh would spoil what it learns about h and ah
                    speech.append(Speech.of(*sound(f), about, v))
        MODEL.write_bytes(pickle.dumps(learn(speech, log=lambda m: print(m, flush=True))))
    elif a.job == "film":
        perform(who, [a.about] if a.about else None)
        if not a.about:
            listens(who)
    elif a.job == "faces":
        from . import learn as faces

        faces.learn()
    elif a.job == "exam":
        from . import learn as faces

        faces.exam(who, (a.about or "unseen").split(","))
    elif a.job == "wishes":
        from .wishes import wishes

        wishes(who, a.show)
    elif a.job == "films":
        from .films import films

        raise SystemExit(films(who, (a.about or "").split(",") if a.about else [], a.list, a.faces))
    elif a.job == "beside":
        from .beside import beside

        raise SystemExit(0 if beside(a.only, a.about.split(",") if a.about else None) else 1)
    elif a.job == "lips":
        from .surface import lips

        OUT.mkdir(parents=True, exist_ok=True)
        lips(OUT / "lips.json")
    else:
        build(who or None)


if __name__ == "__main__":
    main()
