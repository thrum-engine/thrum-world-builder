"""The films a person still needs so that the page can take how they talk and how they listen from them. For anybody who has a voice (`speech person`).

    python -m thrum_pipeline.sculpt.joint.speech wishes <who> [--show]

Asks for every line of their first voice that nobody has filmed, drawn to that very recording, and for one film of them listening to a line of each mood. Writes the wishes into
workspace/studies/speech/pictures.json, where `python -m thrum_pipeline.sculpt.joint.pictures.talk` takes them from, and their sound tracks into workspace/studies/speech/say/. What is wished for or filmed
already stays as it is. --show only says what it would be. Costs nothing: drawing them does (9 cents for seven seconds).

While somebody listens, nobody's voice may be in the sound track: the film model would let them speak it. So it holds a quiet room and their own breath.
"""
from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

from ....contract import ROOT
from .perform import BEFORE, HZ, PAGE, RATE, SAY, film_of, pictures, sound, track
from .voices import CAST, HOME

WISHES = HOME / "pictures.json"
FRAMING = ("Head and neck only, crown to collarbones, in a plain grey round-neck T-shirt, the head filling about 80% of the height. Square, 24 pictures a second. The camera is locked straight in front at mouth height and never moves")
STAYS = "The person, light and white background exactly as in {who}_neutral. Hairless as in the reference. The head faces the lens. Nothing passes in front of the mouth. No cuts, no zoom, no music, no other voice"
HOW = {"Calm": "calmly and clearly, at an ordinary pace, to a friend", "Happy": "delighted, a little breathless, smiling while {she} speaks", "Laughing": "laughing while {she} speaks",
       "Angry": "sharply and loudly, brows down, without shouting", "Sad": "sadly and quietly, unhurried, brows drawn up in the middle", "Near tears": "close to tears, the voice catching"}
# How somebody listens, by the mood of what is said to them. @.5 is a time: half way through the line. Seconds after the line, breaths (when, how loud), what happens.
# A feeling has to be named together with what it does to the face, in full strength: "draws up a little" shows nothing at all in these films.
LISTENS = {
    "Calm": (1.4, ((.3, .5), (1.1, .8)), "{She} follows a calm story with real interest. After about @.3 seconds {her} brows lift a little and stay up for a second; {her} head tilts slightly to one side; at about @.65 seconds {she} gives a small nod. {She} blinks at an ordinary "
             "rate. At about @1 seconds, as the story ends, {she} nods once more, the corners of {her} mouth soften into the beginning of a smile, and in the last second {her} lips part on a quiet breath, as somebody who is about to answer but has not begun."),
    "Happy": (1.6, ((.2, .5), (.9, .8)), "{Her} friend is glad to see {him}. For the first second {she} only listens. Then {her} eyes warm first, the lower lids rise, the cheeks lift, and a real smile grows over a full second, the lips parting a little over the upper teeth; it stays, now "
              "stronger, now weaker. At about @.5 seconds {she} nods twice, quickly and lightly. {She} blinks naturally. At about @.95 seconds the smile settles into a warm one with the lips nearly closed, and {she} is still smiling in the last frame."),
    "Sad": (1.6, ((.3, .5), (1.05, 1.)), "{Her} friend tells {him} that he has lost his father and never thanked him. It goes to {her} heart. After about @.25 seconds the inner ends of {her} brows pull up high and together and stay up, fine lines cross the middle of {her} forehead, the lids sink "
            "a little and the eyes fill with tears. {Her} head tilts to one side. At about @.55 seconds {she} presses {her} lips together and the chin tightens for a moment. At about @.85 seconds {she} closes {her} eyes slowly, nods once and swallows, then looks at {her} friend again, full "
            "of pity, the brows still drawn up, and breathes out slowly through the nose. So {she} stays, silent, to the last frame."),
    "Angry": (1.8, ((.13, .9), (1., 1.)), "{Her} friend is suddenly angry with {him}. At about one second {she} starts: {her} eyes widen, {she} blinks, {her} head draws back a little. Then {her} brows draw together and up in the middle and {her} lips tighten. At about @.65 seconds {her} eyes go down to "
              "one side for half a second and come back to the lens. {She} looks hurt and worried, draws a breath through slightly parted lips as if to answer, and does not. In the last two seconds the tension lets go a little."),
    "Laughing": (1.0, ((.13, .4), (.55, .6), (.95, 1.)), "{Her} friend tells a funny story. For the first two and a half seconds {she} only looks curious, one brow a little higher. Then it catches {him}: {she} presses {her} lips together to hold back a smile, the corners of the mouth escape, and {she} laughs without a "
                 "sound, short breaths through the nose, shoulders shaking a little, eyes narrowed, cheeks high, lower lids pushed up, the head tipping forward. At about @.75 seconds {she} catches {her} breath, shakes {her} head once, amused, and is still smiling broadly in the last frame."),
}
LISTENS["Near tears"] = LISTENS["Sad"]
COUNT = "no one two three four five six seven eight nine ten eleven twelve".split()


def spoken(t: float) -> str:
    """2.4 -> two and a half: the film model reads times in words."""
    h = max(1, round(2 * t))
    return f"{COUNT[h // 2]}{' and a half' if h % 2 else ''}" if h > 1 else "half a second"


def filled(text: str, w: dict, seconds: float) -> str:
    text = text.format(she=w["they"].lower(), She=w["they"], her=w["their"], Her=w["their"].capitalize(), him="her" if w["they"] == "She" else "him")
    for k in sorted({p.split()[0] for p in text.split("@")[1:]}, key=len, reverse=True):
        text = text.replace(f"@{k}", spoken(BEFORE + float(k) * seconds))
    return text


def quiet(who: str, seconds: float, after: float, breaths, to: Path) -> int:
    """A quiet room and the person's own breath, out of their recordings. Returns how many pictures the film has."""
    takes = [t for t in json.loads((PAGE / who / "speech.json").read_text())["takes"] if t["breaths"]]
    take = max(takes, key=lambda t: max(b - a for a, b in t["breaths"][1:] or t["breaths"]))  # not the one before the first word: that one was made up from the others
    a, b = max(take["breaths"][1:] or take["breaths"], key=lambda q: q[1] - q[0])
    x, hz = sound(PAGE / who / take["file"])
    air = resample_poly(x[max(0, int((a - 0.05) * hz)) : int((b + 0.05) * hz)], HZ, hz)
    air *= np.minimum(1, np.minimum(np.arange(len(air)), np.arange(len(air))[::-1]) / (0.05 * HZ))
    n = pictures(BEFORE + seconds + after)
    room = sosfilt(butter(2, 900, fs=HZ, output="sos"), np.random.default_rng(7).normal(size=round(n / RATE * HZ)))
    room *= 10 ** (-62 / 20) / room.std()
    for share, loud in breaths:
        i = int((BEFORE + share * seconds) * HZ)
        m = min(len(air), len(room) - i)
        if m > 0:
            room[i : i + m] += loud * air[:m]
    with wave.open(str(to), "wb") as f:
        f.setparams((2, 2, HZ, 0, "NONE", ""))
        f.writeframes((np.clip(np.stack([room, room], 1), -1, 1) * 32767).astype("<i2").tobytes())
    return n


def words(who: str) -> dict:
    """The person in the words that their pictures are made from: who, iris, marks, they, their."""
    from ..pictures import ask

    if who not in ask.WHO:
        raise SystemExit(f"Nobody has described {who} yet: the words for the pictures come first (workspace/studies/lead/person/pictures.txt, B1).")
    return ask.WHO[who]


def wishes(who: str, show: bool = False, log=print) -> None:
    w, book = words(who), json.loads((PAGE / who / "speech.json").read_text())
    first, rows = next(iter(book["voices"])), json.loads(WISHES.read_text())
    have, new = {r["name"] for r in rows}, []
    one = "woman" if w["they"] == "She" else "man"
    base = {"person": who, "kind": "clip", "framing": FRAMING, "what must stay": STAYS.format(who=who), "made from": f"{who}_neutral as the first frame", "seeds": 1, "size": [768, 768]}
    for order, t in enumerate(t for t in book["takes"] if t["voice"] == first):
        name = f"{who}_say_{t['id']}"
        if name in have or film_of(name).exists() or "pace" not in (t.get("face") or {"pace": 0}) and "film" in t["face"]:  # said in the middle of another film
            continue
        how, wav = HOW[t["mood"]].format(she=w["they"].lower()), SAY / f"{name}.wav"
        n = pictures(BEFORE + t["seconds"] + 0.6)
        if not show and not wav.exists():
            n = track(*sound(PAGE / who / t["file"]), wav)
            wav.with_suffix(".json").write_text(json.dumps({"name": name, "before": BEFORE, "frames": n, "take": {k: v for k, v in t.items() if k != "face"}}))
        n = json.loads(wav.with_suffix(".json").read_text())["frames"] if wav.exists() else n
        new.append(base | {"name": name, "seconds": round(n / RATE, 2), "frames": n, "priority": order, "sound": str(wav.relative_to(ROOT)), "why": "The line's own film: the page plays the face read from it",
                           "what must change": f"Mouth closed and still for half a second, then says {how}: \"{t['text']}\" Then the mouth closes and rests",
                           "prompt": f"A locked-off studio close-up of the person in the reference picture, {w['who']}, against plain white, soft even light. Half a second of silence with the lips closed. Then the person says {how}: \"{t['text']}\" Precise, natural lip movement in time "
                                     "with the voice. Then the lips close and the face rests. One continuous take. Clean dry voice in a quiet room, no music."})
    others = [(o, k) for c in CAST["conversations"] for o, k in c if o != who]
    heard = {json.loads(f.read_text())["parts"][0]["line"] for f in SAY.glob(f"{who}_hear_*.json")}
    moods = {CAST["lines"][k]["mood"] for k in heard}
    for o, k in others:
        mood = CAST["lines"][k]["mood"]
        if mood in moods or (mood == "Near tears" and "Sad" in moods):  # one of each is enough: the page takes the one that fits best
            continue
        moods.add(mood)
        t = next(t for t in json.loads((PAGE / o / "speech.json").read_text())["takes"] if t["id"] == k)
        after, breaths, text = LISTENS[mood]
        name, n = f"{who}_hear_{k}_quiet", pictures(BEFORE + t["seconds"] + after)
        wav = SAY / f"{name}.wav"
        if not show:
            n = quiet(who, t["seconds"], after, breaths, wav)
            wav.with_suffix(".json").write_text(json.dumps({"name": name, "before": BEFORE, "frames": n, "quiet": True, "parts": [{"who": o, "line": k, "voice": t["voice"], "from": 0.0, "to": round(t["seconds"], 4)}]}))
        she, her = w["they"], w["their"]
        prompt = (f"[Shot 1] Live-action studio footage, photorealistic, one continuous take. A locked-off tight close-up of the face of {w['who']}, from the forehead to the collar, against an empty, evenly lit pure white background. <Picture 1> remains the first frame, preserving {her} exact "
                  f"face, {w['iris']}, {w['marks']}, teeth, bare shaved head, the collar of the plain grey T-shirt, the empty pure white background, the soft even light and the framing throughout. The {one} (S1) is silent for the whole film. {she} never speaks and {her} lips never form a word: they "
                  f"rest together or barely apart. {she} listens to a friend who sits right behind the camera, not seen and not heard in this recording; {her} eyes rest on the lens and move now and then by a hair, as one looks from one eye of a friend to the other. {filled(text, w, t['seconds'])} "
                  f"{she} behaves as people do in life and not as an actor on a stage. The camera stands on a tripod and is completely still from the first frame to the last. Filmed with a very short exposure: every single frame is as sharp as a photograph, without motion blur, in focus from the tip "
                  f"of the nose to the ears, and skin, freckles and teeth stay exactly the same from the first frame to the last. Audio: only {her} own soft breath through the nose in a quiet studio. Nobody speaks. No music, no other sounds.")
        new.append(base | {"name": name, "seconds": round(n / RATE, 2), "frames": n, "priority": 20 + len(moods), "sound": str(wav.relative_to(ROOT)), "why": f"How {she.lower()} listens to something {mood.lower()}", "what must change": f"{she} listens and does not speak at all", "prompt": prompt})
    for r in new:
        log(f"{r['name']:32s}{r['seconds']:6.2f} s  {r['what must change'][:150]}")
    log(f"{len(new)} films to ask for, about ${0.09 / 7 * sum(r['seconds'] for r in new):.2f} to draw" + ("" if show or not new else f"; now: python -m thrum_pipeline.sculpt.joint.pictures.talk {who} add"))
    if new and not show:
        WISHES.write_text(json.dumps(rows + new, indent=1, ensure_ascii=False))
