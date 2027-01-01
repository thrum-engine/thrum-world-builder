"""A voice from a sentence: "a 64-year-old Danish man, deep and a little raspy, unhurried" becomes the dials that zonos.py turns.

The sentence a person's pictures are made from will do: what it says about skin, hair or build is passed over, age, sex and country count. Only words that change who
speaks are read. What a word is worth was set once for everybody, on the first four voices. A nationality the voice model has no accent for is reported, and the
voice speaks plain British English.
"""

from __future__ import annotations

import re

WOMAN, MAN = r"\b(woman|girl|lady|female|actress)\b", r"\b(man|boy|gentleman|male|actor)\b"
AGES = {r"teenage\w*": 17, r"young": 23, r"middle-aged": 48, r"elderly|old": 70, r"past fifty": 54, r"past sixty": 64, r"past seventy": 74, r"twenties": 25, r"thirties": 35, r"forties": 45, r"fifties": 55, r"sixties": 65, r"seventies": 75}
# trait: what one full dose of it is. Two numbers where a man's and a woman's differ.
TRAITS = {
    r"deep|low": {"deep": (2.4, 1.2), "pitch": (-0.6, -0.6)}, r"high|bright": {"pitch": 0.7}, r"husky|smoky|breathy": {"husky": 1.8}, r"raspy|rough|gravelly|hoarse": {"raspy": 1.3}, r"soft|gentle|quiet": {"soft": 0.9},
    r"lively|animated|bubbly|melodious": {"melody": 0.3}, r"commanding|firm|authoritative": {"authoritative": 1.2}, r"unhurried|slow|calm|measured|steady|warm|clear": {},
}  # fmt: skip
ACCENTS = {"irish": "irish", "scottish": "scottish", "welsh": "welsh", "english|british": "british", "american": "american", "australian": "australian", "indian": "indian", "danish": "danish", "german|austrian": "german",
           "french": "french", "polish": "polish", "portuguese|brazilian": "portuguese", "spanish|mexican": "spanish", "vietnamese": "vietnamese"}  # fmt: skip
LOOKS = r"\b(skin|skinned|complexion|undertone\w*|hair\w*|curl\w*|wave\w*|eye\w*|eyed|(?:eye)?brows?|lash\w*|forehead|build|built|face|features?|chin|jaw\w*|nose|cheek\w*|lips?|mouth|teeth|ears?|neck|shoulder\w*|waist|hips?|figure|muscle\w*|hands?|scars?|freckle\w*|beard)\b"
LESS, MORE = r"(?:a little|slightly|faintly|somewhat|light|slight|faint|a bit)", r"(?:very|strongly|strong|heavy|broad)"


def wish(about: str) -> tuple[dict, list[str]]:
    """The dials for a description, and the nationalities in it that no accent stands for."""
    s, man = about.lower(), re.search(MAN, about.lower())
    if not man and not re.search(WOMAN, s):
        raise SystemExit(f"Say whether it is a woman or a man: “{about}”.")
    # "Deep" in "deep dark-ebony skin" is not a voice.
    said = ", ".join(part for part in re.split(r"[,.;]|\bwith\b|\band\b", s) if not re.search(LOOKS, part))
    much = lambda word: 0.65 if re.search(rf"{LESS}\s+(?:\w+\s+)?(?:{word})\b", s) else 1.35 if re.search(rf"{MORE}\s+(?:{word})\b", s) else 1.0
    out = {"sex": "M" if man else "F", "feminine": -0.4 if man else 0.4, "melody": 0.7, "clean": 2.0}
    years = int(m[1]) if (m := re.search(r"(\d+)[- ]years?", s)) else next((v for k, v in AGES.items() if re.search(rf"\b(?:{k})\b", s)), 35)
    out["age"] = round(min(2.0, max(-1.2, (years - 35) / 17)), 2)
    for word, dials in TRAITS.items():
        if re.search(rf"\b(?:{word})\b(?!\s+accent)", said):
            for k, v in dials.items():
                out[k] = round(out.get(k, 0) + much(word) * (v[0 if man else 1] if isinstance(v, tuple) else v), 2)
    known = [v for k, v in ACCENTS.items() if re.search(rf"\b(?:{k})\b", s)]
    for k in known[:1]:
        out[k] = round(1.8 * much(next(w for w, v in ACCENTS.items() if v == k)), 2)
    # A capital letter inside the sentence is a place or a people.
    missed = [w for w in re.findall(r"(?<=[\w,] )[A-Z][a-z]+", about) if not any(re.fullmatch(k, w.lower()) for k in ACCENTS)]
    if known:
        return out, []
    out["british"] = 1.0
    return out, missed
