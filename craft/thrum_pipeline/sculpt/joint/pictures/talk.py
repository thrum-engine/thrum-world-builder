"""Close films of a person: talking and listening with sound, laughing, and holding one expression while the head turns. The truth for mouth, teeth, folds and the movement of the face.

    talk <person> first                            only makes a sheet of the first frames, to look at: <person>/talk/first.jpg
    talk <person> add [--20] [name[:take] ...]     puts talking and listening films into the queue, by their full names; no name: all of `wanted` that are not there yet. --20: where in the queue
                                                   the first of them stands
    talk <person> laugh [--60]                     LAUGHS, two takes of each: into a laugh and out of it, cut closer, from brows to chin
    talk <person> turn [mood ...] [--tries 1,2] [--order 0]    TURNS: one expression held while the head turns from the left through the front to the right, and the stills these films need
    talk <person> sound [<name> ...]               lays the whole track under a film that was drawn to the person's own voice alone (BOTH); no name: under all of them that have not got it yet
    talk <person> judge <name> "good: <why>"       writes beside the film what was seen in it, its words and its sound track

Which talking films a person gets: the lines of TALK in whatever voice the model gives them; one for every recording of their own voice that waits in studies/speech/say
(`python -m thrum_pipeline.sculpt.joint.speech film <person>` puts them there), drawn to that very sound; and what studies/expressions/pictures.json and studies/speech/pictures.json
ask for by themselves.

A film begins with one of the person's still pictures (4096 square), cut close: forehead to collar fills the height, the ears may be cut. All stills of a person are framed alike, so the
cut is the same for everybody. 896 x 1216 costs as much as 1024 square and shows the mouth 1.6 times as large as the first talking films did.

What H3 does with a feeling: mild words show nothing. Either name the feeling at full strength, or give it a still that shows the feeling: as the last picture (ENDS, LAUGHS), or pinned to a
picture in the middle of the film (`at`, TURNS).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import wave

import numpy as np
from PIL import Image

from . import PICTURES, ask, found, named, people
from . import queue_ as q

SPEECH = PICTURES.parent / "speech"
SIZE, READ = [896, 1216], [768, 768]  # to look at; and only to read movement from, in a third of the time
TALL = .666  # of the still, from the middle of the forehead to the collar
TOP = .262
CUT, CUT_TOP = .70, .235  # the same for a square film
# Where the frame begins on the left, as a share of the still. From the side and from three quarters there is room before the lips, which come forward in "oo".
FIRST = {"front": ("neutral", .5 - TALL * SIZE[0] / SIZE[1] / 2), "34": ("neutral_34", .165), "side": ("head_side", .085)}
SEEN = {"front": "looks into the lens", "34": "is seen from three quarters and looks past the camera at a friend", "side": "is seen exactly from the side and looks straight ahead at a friend"}

# How somebody speaks in a mood, and the lines everybody says in whatever voice the model gives them. Name: from where, how, words; the first six are 7 seconds long.
HOW = {"Calm": "says calmly and clearly, at an ordinary pace", "Happy": "says delighted, a little breathless, smiling while {she} speaks", "Angry": "says sharply and loudly, brows down, without shouting",
       "Sad": "says sadly and quietly, unhurried, brows drawn up in the middle", "Near tears": "says close to tears, the voice catching", "Laughing": "says laughing while {she} speaks"}
CALM = "says calmly and quietly, at an ordinary pace, as one talks to a friend across the table"
TALK = {
    "talk_plain_34": ("34", HOW["Calm"], "My mam packed five big boxes for the move, and I forgot every single one."),
    "talk_plain_side": ("side", HOW["Calm"], "My mam packed five big boxes for the move, and I forgot every single one."),
    "sounds_slow": ("front", "forms single sounds very slowly and clearly, as for a speech lesson, and holds each for half a second with the lips resting closed in between", "Aah. Ee. Oo. Oh. Mm. Fff. Shh. Wow."),
    "talk_lively": ("front", "says, surprised and delighted, brows and eyes lively", "Wait, what? You did all that by yourself? No! That is wonderful."),
    "talk_rich": ("front", HOW["Calm"], "Those five wet sheep would rather chew on yellow flowers than walk through our garden."),
    "talk_happy_34": ("34", HOW["Happy"], "You came back! I was beginning to believe you'd never make it."),
    # everyday talk
    "talk_calm_tea": ("front", CALM, "I put the kettle on before you rang, so give me a minute and we can have tea."),
    "talk_calm_shop": ("front", CALM, "We need bread, milk and maybe a few apples. I'll pop down before the shop shuts."),
    "talk_sad": ("front", "says softly and sadly, the inner ends of {her} eyebrows drawn up a little, {her} voice low", "I kept hoping he would phone. But he never did, and I stopped waiting."),
    "talk_amused": ("front", "says amused, one corner of {her} mouth a little higher, trying not to laugh", "So the dog jumped in the river, and my father went in after him, boots and all."),
    "talk_tired": ("front", "says tired and slowly, {her} eyelids heavy, hardly moving {her} mouth", "It was a very long week. I think I'll just go home and sleep for two days."),
}
SEVEN = tuple(TALK)[:6]

# Words spoken through laughter: the last still, so that the eyes laugh along, and what happens round the words. For every recording that has a laugh in it (`laughs`).
ENDS = ("smile_teeth",
        "Then something is truly funny, and {she} laughs out loud with the whole face and speaks through the laughter <d>[English] {line}</d>. On every ha the cheeks rise high and push the lower lids up, the eyes narrow to slits, fine folds fan out from the outer corners of "
        "the eyes, the brows stay low and loose, and the head tips back a little and bobs. On the words after that {she} is still catching {her} breath, the eyes half closed with laughing. With the last sentence the eyes open again and look into the lens, bright, the cheeks and the "
        "lower lids still raised. The lips press fully together on every m, b and p, and the lower lip touches the edges of the upper front teeth on every f and v. After the last word a broad, warm smile that shows the upper teeth stays, exactly as in the last frame. ")

# Listening. With another voice in the sound track H3 puts its words into the one mouth it sees, whatever the text says. So the track of a listening film (`quiet`) holds only breath, and the text
# tells what the other one's words do to the face. By the line that the other one says: what happens, and for some the still it ends in.
SILENT = ("The {one} (S1) is silent for the whole film. {She} never speaks and {her} lips never form a word: they rest together or barely apart. {She} listens to a friend who sits right behind the camera, not seen and not heard in this recording; "
          "{her} eyes rest on the lens and move now and then by a hair, as one looks from one eye of a friend to the other. ")
HEARS = {
    "horn": ("{She} follows a calm story with real interest. After about two and a half seconds {her} brows lift a little and stay up for a second; {her} head tilts slightly to one side; at about five seconds {she} gives a small nod. {She} blinks at an ordinary rate. At about seven and a half "
             "seconds, as the story ends, {she} nods once more, the corners of {her} mouth soften into the beginning of a smile, and in the last second {her} lips part on a quiet breath, as somebody who is about to answer but has not begun. ", None),
    "welcome": ("{Her} friend is glad to see {them}. For the first second {she} only listens. Then {her} eyes warm first, the lower lids rise, the cheeks lift, and a real smile grows over a full second, the lips parting a little over the upper teeth; it stays, now stronger, now weaker. At about four "
                "seconds {she} nods twice, quickly and lightly. {She} blinks naturally. At about seven seconds the smile settles into a warm one with the lips nearly closed, and {she} is still smiling in the last frame. ", None),
    "boat": ("{Her} friend tells {them} something that hurts him, and it goes to {her} heart. For the first two seconds {she} only listens. Then, little by little, the inner ends of {her} brows draw up and together and faint folds come between them, {her} eyes stay wide and soft on the lens, and {her} "
             "head tilts slowly to one side. At about four and a half seconds {her} lips press together for a moment and let go. At about six and a half seconds {she} nods once, slowly. In the last second {her} lips part as if to say something kind, and in the last frame {she} looks at {her} friend "
             "with worry and pity, exactly as in <Picture 2>. ", "worry"),
    "truth": ("{Her} friend is suddenly angry with {them}. At about one second {she} starts: {her} eyes widen, {she} blinks, {her} head draws back a little. Then {her} brows draw together and up in the middle and {her} lips tighten. At about four seconds {her} eyes go down to one side for half a second "
              "and come back to the lens. {She} looks hurt and worried, draws a breath through slightly parted lips as if to answer, and does not. In the last two seconds the tension lets go a little. ", None),
    "goose": ("{Her} friend tells a funny story. For the first two and a half seconds {she} only looks curious, one brow a little higher. Then it catches {them}: {she} presses {her} lips together to hold back a smile, the corners of the mouth escape, and {she} laughs without a sound, short breaths through "
              "the nose, shoulders shaking a little, eyes narrowed, cheeks high, lower lids pushed up, the head tipping forward. At about seven seconds {she} catches {her} breath, shakes {her} head once, amused, and is still smiling broadly in the last frame. ", None),
}
# Listening and then answering in one film: the other voice is taken out of the track, nobody else is named, the times are written down ({end}: when the other one has finished), and the whole
# track is laid under the finished film again (`sound`).
BOTH = ("{She} listens in silence, with quiet attention. For the first {end:.0f} seconds {she} says nothing: {her} lips rest lightly together and do not move, the jaw rests, {she} blinks, the eyes stay on the lens, and at about {end:.0f} seconds {she} gives one small nod. "
        "Only then {her} lips part, {she} draws a quick breath through the mouth, {her} brows lift, and {she} (S1) answers, bright and glad <d>[English] {line}</d>. The lips press fully together on every m, b and p. After the last word the lips close and {her} face comes slowly to rest. ")

# Laughs that reach the eyes. From a first picture alone H3 moves the mouth and leaves lids and brows nearly as they were; with a last picture it has to bring the eyes there too.
# A picture of a laugh at its widest (laugh_s2) freezes into a shout for a second and a half when a film begins with it, so the second takes use milder ones, and a sound that beats.
# name: for each take the first still, the last still, from where, what happens, and the sound: the person's own "ha ha ha" growing ("in") or dying away ("out"), or the film's own.
INTO = ("For the first half second {her} face is at rest with the lips closed. Then something strikes {them} as truly funny: a short breath goes out through the nose, the corners of the mouth spread, and {she} breaks into a real, helpless laugh with the "
        "whole face. The cheeks rise high and push the lower lids up, the eyes narrow to slits, fine folds fan out from the outer corners of the eyes, the nose crinkles, the brows stay low and loose. The head tips back a little and bobs with every ha, the jaw "
        "beats with the laugh, and on the strongest ha the eyes squeeze shut for a moment. The laugh does not let go, and in the last frame {she} is in the middle of it.")
OUT = ("In the first frame {she} is in the middle of a real, helpless laugh. It shakes on for about a second and a half, every ha a little weaker, the jaw closing step by step, the head coming forward again. Then {she} breathes in, the lips close, the cheeks "
       "sink slowly, the eyes open little by little, and the fine folds at the outer corners of the eyes let go last. A warm smile with closed lips remains, and in the last frame {her} face is calm and smiling.")
LET_GO = INTO.replace("The laugh does not let go, and in the last frame {she} is in the middle of it.", "Then the laugh lets go little by little, and in the last frame it has become a broad, warm smile that shows the upper teeth, the cheeks still high and the eyes still narrow with laughing.")
LAUGHS = {"laugh_in": (("neutral", "laugh_s2", "front", INTO, "in"), ("neutral", "laugh", "front", INTO, None)),
          "laugh_out": (("laugh_s2", "smile_soft", "front", OUT, None), ("laugh", "smile_soft", "front", OUT, "out")),
          "laugh_in_34": (("neutral_34", "laugh_34", "34", INTO, "in"), ("neutral_34", "smile_teeth_34", "34", LET_GO, None))}
NEAR = {"front": [.24, .318, .79, .868], "34": [.165, .318, .715, .868]}

# One expression, held while the head turns: the same folds from all sides, so that their shape can be measured and not guessed. Half a second at rest, then the still of the expression from
# the same side stands at picture TURN_AT: so it is there at full strength before the head begins to turn. The first try carries it on to the other side by itself, so that nothing pulls at the
# folds; the second ends in a still of the same expression from there.
# name: the person's still, the feeling, what the face does.
TURN_AT, TURN_FRAMES = 34, 158
TURN_BOX = [.20, .245, .80, .845]  # of the still: forehead to neck, with room for the tip of the nose on both sides
TURNS = {
    "turn_smile": ("smile_teeth", "a broad, happy smile", "the corners of the mouth are pulled far back and up, the lips are parted and show the upper teeth along their whole width, the cheeks are raised high and round and push the lower lids up, the eyes are narrow, and fine folds fan out from their outer corners"),
    "turn_anger": ("anger", "hot anger", "the brows are pulled hard down and together with a deep upright crease between them, the upper lids are tense, the eyes are narrow and stare, the lips are pressed together, the corners of the mouth are low and the jaw is set"),
    "turn_sad": ("sad", "deep sadness, close to tears", "the inner ends of the brows are pulled high up and together with folds in the middle of the forehead, the upper lids are heavy, the corners of the mouth are pulled far down, the lower lip is pushed up, and the chin is bunched and dimpled"),
    "turn_disgust": ("disgust", "strong disgust", "the nose is wrinkled so that creases cross its bridge and run down its sides, the upper lip is raised towards the nose and shows the edge of the upper teeth, the cheeks are pushed up, and the brows are low"),
    "turn_surprise": ("surprise", "great surprise", "both brows are lifted as high as they go, long level folds cross the whole forehead, the upper lids are raised so that white shows above the irises, the jaw has dropped, and the lips are loose and parted"),
}
STILL_CAMERA = ("The camera stands on a tripod and is completely still from the first frame to the last. Filmed with a very short exposure: every single frame is as sharp as a photograph, without motion blur, in focus from the tip of the nose to the ears, and "
                "{skin} and teeth stay exactly the same from the first frame to the last. ")


def forms(person: str) -> dict:
    """She or he, in every form the texts need."""
    w = ask.WHO[person]
    she, her = w["they"].lower(), w["their"]
    return {"camera": STILL_CAMERA.format(skin="skin, freckles" if people.freckled(person) else "skin"), "she": she, "She": w["they"], "her": her, "Her": her.capitalize(), "them": "her" if she == "she" else "him", "one": "woman" if she == "she" else "man"}


def still(person: str, name: str) -> dict:
    """One of the person's stills: the chosen one if a choice was made. One that nobody has drawn yet waits for the choice."""
    full = f"{person}_{name}"
    return {"file": f"{person}/{full}.png"} if full not in q.read(q.PICKS, {}) and (PICTURES / person / f"{full}.png").exists() else {"pick": full}


# ---------------------------------------------------------------- one expression while the head turns
def turns(person: str, names: list[str], tries: list[int], start: int) -> list[dict]:
    w, f, out, asked = ask.WHO[person], forms(person), [], set()
    she, her, one_ = f["she"], f["her"], f["one"]

    def drawn(name: str) -> dict:
        s = still(person, name)
        if name not in asked and "pick" in s and s["pick"] not in q.read(q.PICKS, {}):
            asked.add(name)
            out.extend(j | {"priority": 0, "order": start + len(out) + i} for i, j in enumerate(ask.expressions(ask.row(person, "expressions", name))))
        return s

    for name in names:
        mood, feeling, what = TURNS[name]
        for n in tries:
            ends = [drawn("neutral_34")] + ([drawn(f"{mood}_34r")] if n > 1 else [])
            middle = drawn(f"{mood}_34")
            full = f"{person}_{name}" + (f"_s{n}" if n > 1 else "")
            shown = "<Picture 1> is the first frame. Keep" if n == 1 else f"<Picture 1> is the first frame and <Picture 2> is the last frame, both of the same {one_} in the same light. Keep"
            text = (f"[Shot 1] Live-action studio footage, photorealistic, one continuous take. A locked-off tight close-up of the face of {w['who']}, from the forehead to the neck, against an empty, evenly lit pure white background. "
                    f"{shown} {her} exact face, {w['iris']}, {w['marks']}, teeth, bare shaved head, the empty pure white background, the soft even light and the framing throughout. "
                    f"For the first half second {her} face is at rest with the lips closed, and {her} head faces the left edge of the picture. Then, within less than a second, {her} whole face changes to {feeling} at full strength: {what}. "
                    f"From then on {she} keeps this expression completely frozen: the brows, the lids, the cheeks, the nose, the lips, the jaw and every single fold stay exactly as they are, at full strength, until the last frame. "
                    f"While {she} holds it, {her} head turns slowly and evenly, always at the same speed, from facing the left edge of the picture, through facing straight into the lens, to facing the right edge of the picture by just as much, where it arrives in the last frame. "
                    f"{f['Her']} neck turns with the head while the shoulders stay where they are, the head stays upright and in the middle of the picture, and {her} eyes stay open and look where the face points. "
                    f"{f['camera']}Audio: silence. No speech, no music.")
            src = [s | {"part": TURN_BOX} for s in ends] + [middle | {"part": TURN_BOX, "at": TURN_AT}]
            out.append({"name": full, "person": person, "study": "expressions", "answers": f"expressions/{person}_{name}", "kind": "clip", "priority": 0, "order": start + len(out), "prompt": " ".join(text.split()), "size": [896, 896], "frames": TURN_FRAMES, "sound": False,
                        "seed": ask.seed(full, 0), "sources": src, "base": None, "seen_from": "34", "how_said": f"holds {feeling} and turns"})
    return out


# ---------------------------------------------------------------- laughs
def ha(person: str, seconds: float, way: str) -> str | None:
    """The person's own laugh from a recording, again and again with small differences: a sound track for a laugh that breaks out after half a second and goes on ("in"), or for one that dies away
    ("out"). None: there is no recording with a laugh, so the film gets a sound of its own."""
    for f in sorted((SPEECH / "say").glob(f"{person}_say_*.json")):
        told = json.loads(f.read_text())
        if (told.get("take") or {}).get("laughs"):
            break
    else:
        return None
    with wave.open(str(f.with_suffix(".wav"))) as w:
        rate, many = w.getframerate(), w.getnchannels()
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, many).astype(np.float32)
    t0, t1 = (t + told["before"] for t in told["take"]["laughs"][0])
    one = a[int((t0 - .01) * rate):int((t1 + .02) * rate)]
    fade = np.minimum(1, np.minimum(np.arange(len(one)), np.arange(len(one))[::-1]) / (.012 * rate))[:, None]
    out, at = np.zeros((round(seconds * rate), many), np.float32), .6 if way == "in" else .04
    for loud, fast in ((.75, 1.0), (1.0, 1.04), (.95, .97), (.85, 1.02), (.7, .95), (.6, 1.0), (.5, .97)) if way == "in" else ((1.0, 1.0), (.65, .96), (.35, .92)):
        i = np.arange(0, len(one) - 1, fast)
        ha_ = np.stack([np.interp(i, np.arange(len(one)), (one * fade)[:, c]) for c in range(many)], 1) * loud
        k = int(at * rate)
        if k >= len(out):
            break
        n = min(len(ha_), len(out) - k)
        out[k:k + n] += ha_[:n]
        at += len(ha_) / rate + .16
    return written(person, f"ha_{way}", out, rate)


def written(person: str, name: str, x: np.ndarray, rate: int) -> str:
    """A sound track among the person's own files; how jobs name it."""
    f = PICTURES / person / f"talk/{name}.wav"
    f.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(f), "wb") as w:
        w.setnchannels(x.shape[1]), w.setsampwidth(2), w.setframerate(rate)
        w.writeframes(np.clip(x, -32767, 32767).astype(np.int16).tobytes())
    return named(f)


def laughs(person: str, start: int) -> list[dict]:
    w, f, n, out = ask.WHO[person], forms(person), 107, []
    her, one_ = f["her"], f["one"]
    for take in range(2):
        for name, takes in LAUGHS.items():
            first, last, where, what, way = takes[take]
            full = f"{person}_clip_{name}" + (f"_s{take + 1}" if take else "")
            text = (f"[Shot 1] Live-action studio footage, photorealistic, one continuous take. A locked-off tight close-up of the face of {w['who']}, from above the brows to below the chin, against an empty, evenly lit pure white background. "
                    f"<Picture 1> is the first frame and <Picture 2> is the last frame, both of the same {one_} in the same place and the same light. Keep {her} exact face, {w['iris']}, {w['marks']}, teeth, bare shaved head, the empty pure white background, "
                    f"the soft even light and the framing throughout. {what.format(**f)} {f['camera']}Audio: only the {one_}'s own breath and laugh, close and dry, in a quiet studio. No speech, no music.")
            own = ha(person, n / 24, way) if way else None
            out.append({"name": full, "person": person, "study": "speech", "answers": f"speech/{full}", "kind": "clip", "priority": 1, "order": start + len(out), "prompt": " ".join(text.split()), "size": [896, 896], "frames": n, "sound": True, "seed": ask.seed(full, 0),
                        "sources": [still(person, k) | {"part": NEAR[where]} for k in (first, last)], "base": None, "says": "ha ha ha" if own else None, "seen_from": where, "how_said": "laughs"} | ({"track": own} if own else {}))
    return out


# ---------------------------------------------------------------- talking and listening
def wanted(person: str) -> dict[str, dict]:
    """Every film with a voice, by its full name: from where, how the person speaks, the words, seconds, and for some the size and the sound track to speak to. What a study wrote down goes first."""
    out, say = {}, SPEECH / "say"
    line_of = lambda name: json.loads((say / f"{person}_say_{name}.json").read_text())["take"]["text"]
    for study in ("expressions", "speech"):
        f = PICTURES.parent / study / "pictures.json"
        rows = json.loads(f.read_text()) if f.is_file() else []
        for r in rows if isinstance(rows, list) else rows.get("pictures", []):
            if str(r.get("person", "")).lower() == person and (e := of_a_study(person, study, r)):
                out[r["name"]] = e
    for k, (where, how, line) in TALK.items():
        out.setdefault(f"{person}_clip_{k}", {"study": "speech", "where": where, "how": how.format(**forms(person)), "line": line, "seconds": 7.0 if k in SEVEN else max(6.0, .36 * len(line.split()) + 1.6), "size": SIZE, "track": None, "frames": None})
    for f in sorted(say.glob(f"{person}_say_*.json")):
        told = json.loads(f.read_text())
        t = told["take"]
        out.setdefault(f.stem, {"study": "speech", "where": "front", "how": HOW.get(t.get("mood"), "says in {her} ordinary voice").format(**forms(person)), "line": t["text"], "seconds": told["frames"] / 24, "size": READ, "track": named(f.with_suffix(".wav")), "frames": told["frames"], "laughs": bool(t.get("laughs"))})
    for f in sorted(say.glob(f"{person}_hear_*.json")):
        told = json.loads(f.read_text())
        own, other = ([p["line"] for p in told["parts"] if (p["who"] == person) == mine] for mine in (True, False))
        e = {"study": "speech", "where": "front", "how": "listens", "line": " ".join(map(line_of, own)) or None, "seconds": told["frames"] / 24, "size": READ, "track": named(f.with_suffix(".wav")), "frames": told["frames"]}
        if own:
            out.setdefault(f.stem, e | {"both": True})
        elif told.get("quiet") and other[0] in HEARS:
            out.setdefault(f.stem, e | {"hears": other[0], "last": HEARS[other[0]][1]})
        elif f.stem not in out:
            print(f"{f.stem}: not asked for. " + (f"HEARS says nothing yet about how one listens to `{other[0]}`" if told.get("quiet") else "Another voice in the track gets into the person's own mouth: give it breath alone (`quiet`)"))
    return out


def of_a_study(person: str, study: str, r: dict) -> dict | None:
    """One line of a study's pictures.json, if it is a film with a voice."""
    name = r["name"].removeprefix(f"{person}_").removeprefix("clip_")
    if name.startswith(("hear", "two")):  # somebody else speaks to them, or they speak twice: the study wrote the whole text
        told = json.loads(f.read_text()) if (f := found(r["sound"]).with_suffix(".json")).is_file() else {}
        own = [t for t, part in zip(re.findall(r"<d>\[English\] ([^<]*)</d>", r["prompt"]), told.get("parts", [])) if part["who"] == person]
        both = name.startswith("hear") and {p["who"] == person for p in told.get("parts", [])} == {True, False}
        return {"study": study, "where": "front", "how": "listens" if name.startswith("hear") else "speaks twice", "line": " ".join(own) or None, "whole": r["prompt"], "seconds": float(r["seconds"]), "size": r["size"], "track": r["sound"], "frames": r["frames"], "both": both,
                "last": next(iter(re.findall(rf"{person}_(\w+) as the last frame", str(r.get("made from")))), None)}
    if not str(r.get("kind", "")).startswith("clip") or not name.startswith(("talk", "sounds", "say")) or '"' not in r["prompt"] or not isinstance(r.get("made from"), str):
        return None
    start, how = r["made from"], r["prompt"].split('"')[0]
    for cut in ("Then the person ", "Then she ", "Then he "):
        how = how.split(cut)[-1]
    for gone in (", to a friend beside the camera", ", to a friend", " to a friend"):
        how = how.replace(gone, "")
    sound = r.get("sound") if isinstance(r.get("sound"), str) else None
    take = json.loads(f.read_text()).get("take", {}) if sound and (f := found(sound).with_suffix(".json")).is_file() else {}
    return {"study": study, "where": "side" if "side" in start else "34" if "_34" in start else "front", "how": how.rstrip(" :,"), "line": r["prompt"].split('"')[1], "seconds": float(r.get("seconds") or 7),
            "size": r.get("size") or (READ if study == "speech" else SIZE), "track": sound, "frames": r.get("frames"), "laughs": bool(take.get("laughs"))}


def box(where: str, size: list[int]) -> list[float]:
    if size[0] == size[1]:
        return [round(.5 - CUT / 2, 4), CUT_TOP, round(.5 + CUT / 2, 4), CUT_TOP + CUT]
    w = TALL * size[0] / size[1]
    return [round(FIRST[where][1], 4), TOP, round(FIRST[where][1] + w, 4), TOP + TALL]


def own_voice(person: str, name: str, track: str) -> tuple[str, float]:
    """The sound track with only the person's own voice in it, over the faint tone of a quiet room, and when the other one has finished."""
    told = json.loads(found(track).with_suffix(".json").read_text())
    with wave.open(str(found(track))) as w:
        rate, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, ch).astype(float) / 32768
    keep, end = np.zeros(len(x)), 0.0
    for part in told["parts"]:
        a, b = (round((told["before"] + part[k]) * rate) for k in ("from", "to"))
        if part["who"] == person:
            keep[a:b + rate // 2] = 1
        else:
            loud = np.flatnonzero(np.abs(x[a:b]).max(1) > .02)
            end = max(end, (a + (loud[-1] if len(loud) else b - a)) / rate)
    keep = np.convolve(keep, np.ones(rate // 50) / (rate // 50), "same")[:, None]
    x = x * keep + np.random.default_rng(1).normal(0, 4e-4, x.shape)
    return written(person, f"{name.removeprefix(person + '_')}_own", np.clip(x, -1, 1) * 32767, rate), end


def job(person: str, name: str, e: dict, n: int = 0) -> dict:
    w, f, where, how, last, track = ask.WHO[person], forms(person), e["where"], e["how"], e.get("last"), e["track"]
    she, her, one_, line = f["She"], f["her"], f["one"], e["line"]
    collar = "the collar of the plain grey T-shirt, " if where != "side" else "the bare neck, "
    slow = "sounds" in name
    seconds = max(e["seconds"], 10.0) if slow else e["seconds"]
    how = how.replace("for half a second", "for a full half second")
    speaks = f"For the first half second the {one_} (S1) is silent with {her} lips closed. The {one_} (S1), {w['voice']}, {SEEN[where]}. "
    acts = (f"Then {she.lower()} {how} <d>[English] {line}</d>. "
            + (f"Every sound is held still long enough to look at, and between two sounds {her} lips come to rest closed. The lips stretch wide for ee, push forward into a small round opening for oo, press together for mm, and the lower lip touches the edges of the upper front teeth for fff. "
               if slow else f"{she} speaks as people do in life and not as an actor on a stage: small, quick, natural movements. The lips press fully together on every m, b and p, and the lower lip touches the edges of the upper front teeth on every f and v, while the jaw, the cheeks, the chin and the folds beside the nose move with every word. ")
            + f"{f['Her']} head moves only a little. After the last word the lips close and {her} face comes to rest. ")
    audio = f"Audio: only the voice of the {one_} (S1), close and dry, in a quiet studio. No music, no other sounds."
    natural = f"{she} behaves as people do in life and not as an actor on a stage: small, quiet, natural movements"
    if e.get("laughs"):
        last, acts = ENDS[0], ENDS[1].format(**f, line=line)
    if e.get("hears"):
        speaks, acts, audio = SILENT.format(**f), HEARS[e["hears"]][0].format(**f) + f"{natural}, no grimaces. ", f"Audio: only the {one_}'s own quiet breath, close and dry, in a quiet studio. No speech, no music, no other sounds."
    if e.get("both"):  # a study's own text for such a film names the other one, and then H3 lets the person say his words
        track, end = own_voice(person, name, e["track"])
        speaks, acts = f"The {one_} (S1), {w['voice']}, looks into the lens. ", BOTH.format(**f, end=end, line=line) + f"{natural}. "
    keep = f"<Picture 1> is the first frame and <Picture 2> is the last frame, both of the same {one_} in the same place and the same light. Keep" if last else "<Picture 1> remains the first frame, preserving"
    text = (f"[Shot 1] Live-action studio footage, photorealistic, one continuous take. A locked-off tight close-up of the face of {w['who']}, from the forehead to the collar, against an empty, evenly lit pure white background. "
            f"{keep} {her} exact face, {w['iris']}, {w['marks']}, teeth, bare shaved head, {collar}the empty pure white background, the soft even light and the framing throughout. {speaks}{acts}{f['camera']}{audio}")
    if e.get("whole") and not e.get("both"):
        text = e["whole"]
    full = name + (f"_s{n + 1}" if n else "")
    return {"name": full, "person": person, "study": "speech", "answers": f"{e['study']}/{name}", "kind": "clip", "priority": 0, "order": 10, "prompt": " ".join(text.split()), "sources": [still(person, k) | {"part": box(where, e["size"])} for k in (FIRST[where][0], last) if k],
            "size": e["size"], "frames": e["frames"] or ask.frames(seconds), "sound": True, "seed": ask.seed(full, 0), "base": None, "says": line, "seen_from": where, "how_said": how} | ({"track": track} if track else {}) | ({"track_after": e["track"]} if track != e["track"] else {})


def first(person: str) -> None:
    out = [Image.open(PICTURES / q.read(q.PICKS, {}).get(f"{person}_{name}", f"{person}/{person}_{name}.png")).convert("RGB") for name, _ in FIRST.values()]
    out = [np.asarray(im.crop([round(v * im.width) for v in box(k, SIZE)]).resize(SIZE, Image.LANCZOS)) for k, im in zip(FIRST, out)]
    f = PICTURES / person / "talk/first.jpg"
    f.parent.mkdir(exist_ok=True)
    Image.fromarray(np.hstack(out)).save(f, quality=93)
    print(f)


def judge(name: str, words: str) -> None:
    """What somebody saw who looked at it: goes beside the film, with the exact words and the sound track it was drawn to."""
    j = q.read(q.JOBS, {}).get(name, {})
    with q.opened(q.INDEX, {"pictures": []}) as ix:
        for p in ix["pictures"]:
            if p["name"] == name:
                verdict, _, seen = words.partition(": ")
                p |= {"verdict": verdict, "checked": seen, "says": j.get("says"), "seen_from": j.get("seen_from")} | ({"track": j["track"]} if j.get("track") else {})
                print(p["name"], p["verdict"], p["checked"])


def sound(person: str, name: str) -> None:
    """The whole track, with the other voice in it, under the finished film."""
    film, full = PICTURES / person / f"{name}.mp4", found(q.read(q.JOBS, {})[name]["track_after"])
    new = film.with_name(f"{name}_full.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(film), "-i", str(full), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(new)], check=True)
    new.replace(film)
    with q.opened(q.INDEX, {"pictures": []}) as ix:
        next(e for e in ix["pictures"] if e["name"] == name)["whole_track"] = named(full)
    print(name, "now has", named(full))


def one_voice(person: str) -> list[str]:
    """The films in which two people speak, as long as only one of them can be heard."""
    jobs = q.read(q.JOBS, {})
    return [e["name"] for e in q.read(q.INDEX, {"pictures": []})["pictures"] if e["person"] == person and jobs.get(e["name"], {}).get("track_after") and not e.get("whole_track")]


def main() -> None:
    person, what, *names = sys.argv[1:]
    told = lambda jobs: print(q.add(jobs), "added:", *[f"\n  {j['name']} {j['frames']} pictures from {j['seen_from']}: {j.get('says') or j['how_said']}" if "frames" in j else f"\n  {j['name']}, a still" for j in jobs])
    start = lambda else_: int(next((n[2:] for n in names if re.fullmatch(r"--\d+", n)), else_))
    if what == "first":
        first(person)
    elif what == "judge":
        judge(*names[:2])
    elif what == "sound":
        for name in names or one_voice(person):
            sound(person, name)
    elif what == "turn":
        opt = {names[i]: names[i + 1] for i in range(len(names)) if names[i].startswith("--")}
        moods = [n for i, n in enumerate(names) if not n.startswith("--") and (i == 0 or not names[i - 1].startswith("--"))]
        told(turns(person, [f"turn_{m.removeprefix('turn_')}" for m in moods] or list(TURNS), [int(v) for v in opt.get("--tries", "1").split(",")], int(opt.get("--order", 0))))
    elif what == "laugh":
        told(laughs(person, start(60)))
    else:
        have, list_, jobs = q.read(q.JOBS, {}), wanted(person), []
        for i, k in enumerate([n for n in names if not n.startswith("--")] or [k for k in list_ if k not in have]):
            name, _, n = k.partition(":")
            jobs.append(job(person, name, list_[name], int(n or 1) - 1) | {"order": start(10) + i})
        told(jobs)


if __name__ == "__main__":
    main()
