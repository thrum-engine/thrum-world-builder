"""How a face goes with speech, learned from films of people saying things, for every line that nobody filmed.

What goes in, for each moment: which sounds lie around it, how strongly they are stressed and how loud the voice is, what two networks hear in the recording (heard.py), who
speaks and in what mood. What comes out: all 383 numbers of the face, against rest. In between lies one matrix, found by least squares with a penalty on its size: 1,000 numbers
in, 4,000 moments of film to learn from, seconds to compute. Networks that learn all of that from scratch need hours of film of one person.

    python -m thrum_pipeline.sculpt.joint.speech learn      reads every film there is, lays each on its sound, fits, and prints how well a sentence comes out that was left out

An average of films moves less than any of them, so each way the mouth moves is widened to the size it has in the films. Brows, lids and the head follow the voice only loosely, and an
average of them has no life: half of theirs is what the rule expects, the other half the real course of that filmed phrase which comes nearest to it.

Nobody learns from `UNSEEN`: it is there to judge by.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .heard import RATE as HEARD, heard, mood_of
from .perform import BEFORE, FILMS, LINGER, RATE, SAY, SPACE, STEPS, blinks, eye_motion, film_of, gaze_track, head, in_time, lids_free, parts, rows, settled, store
from .voices import CAST, HOME

RULE = HOME / "learned.npz"
CLIPS = HOME / "tools" / "film" / "data"  # films that brought their own sound: {take} as json
UNSEEN = ("unseen",)
MOODS = ("calm", "happy", "sad", "angry")
WIDTH, STIFF = 300.0, 60.0  # the penalty; and how unwilling a film is to change its lead over the sound
FACE, EYES = 383, 200  # numbers of a face, and those below 200 belong to eyes and brows. After the face come three for the head: up, left, tilted
BROWS, OWN = 1.3, 0.5  # brows, lids and head: how far what the rule expects is widened, and how much of the outcome it is
QUIET, PAUSE = ".", 0.15
VOWELS = {"IY", "IH", "EH", "AE", "AA", "AH", "AX", "ER", "AO", "UH", "UW", "AY", "AW", "EY", "OW", "OY"}

# How each sound is made: mouth open, lips spread, lips round, tongue in front, tongue behind, jaw closed for a hiss, lips shut, lip to teeth, tip of the tongue up, back of it up, a vowel.
MADE = {
    "IY": (0.15, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1), "IH": (0.3, 0.7, 0, 0.8, 0, 0, 0, 0, 0, 0, 1), "EH": (0.65, 0.6, 0, 0.7, 0, 0, 0, 0, 0, 0, 1), "AE": (0.9, 0.8, 0, 0.7, 0, 0, 0, 0, 0, 0, 1),
    "AA": (1, 0.1, 0, 0, 0.8, 0, 0, 0, 0, 0, 1), "AH": (0.65, 0.1, 0, 0.2, 0.4, 0, 0, 0, 0, 0, 1), "AX": (0.3, 0.1, 0, 0.3, 0.3, 0, 0, 0, 0, 0, 1), "ER": (0.4, 0, 0.5, 0.3, 0.3, 0, 0, 0, 0, 0, 1),
    "AO": (0.7, 0, 0.8, 0, 1, 0, 0, 0, 0, 0, 1), "UH": (0.35, 0, 0.7, 0, 0.8, 0, 0, 0, 0, 0, 1), "UW": (0.15, 0, 1, 0, 0.9, 0, 0, 0, 0, 0, 1),
    "W": (0.1, 0, 1, 0, 0.8, 0, 0, 0, 0, 0.3, 0), "R": (0.25, 0, 0.6, 0, 0.2, 0, 0, 0, 0.3, 0, 0), "Y": (0.15, 0.8, 0, 1, 0, 0, 0, 0, 0, 0, 0), "L": (0.35, 0.2, 0, 0.2, 0, 0, 0, 0, 1, 0, 0),
    "T": (0.15, 0.3, 0, 0.2, 0, 0.6, 0, 0, 1, 0, 0), "D": (0.15, 0.3, 0, 0.2, 0, 0.5, 0, 0, 1, 0, 0), "N": (0.2, 0.3, 0, 0.2, 0, 0.3, 0, 0, 1, 0, 0),
    "TH": (0.2, 0.2, 0, 0.2, 0, 0.5, 0, 0, 0.8, 0, 0), "DH": (0.2, 0.2, 0, 0.2, 0, 0.4, 0, 0, 0.8, 0, 0), "S": (0.1, 0.6, 0, 0.3, 0, 1, 0, 0, 0.8, 0, 0), "Z": (0.1, 0.6, 0, 0.3, 0, 1, 0, 0, 0.8, 0, 0),
    "SH": (0.15, 0, 0.7, 0.2, 0, 1, 0, 0, 0.5, 0, 0), "ZH": (0.15, 0, 0.7, 0.2, 0, 1, 0, 0, 0.5, 0, 0), "CH": (0.15, 0, 0.7, 0.2, 0, 1, 0, 0, 0.6, 0, 0), "JH": (0.15, 0, 0.7, 0.2, 0, 1, 0, 0, 0.6, 0, 0),
    "K": (0.3, 0.2, 0, 0.1, 0.3, 0.1, 0, 0, 0, 1, 0), "G": (0.3, 0.2, 0, 0.1, 0.3, 0.1, 0, 0, 0, 1, 0), "NG": (0.3, 0.2, 0, 0.1, 0.3, 0.1, 0, 0, 0, 1, 0), "HH": (0.4, 0.1, 0, 0.1, 0.1, 0, 0, 0, 0, 0, 0),
    "F": (0.05, 0.1, 0, 0, 0, 0.4, 0, 1, 0, 0, 0), "V": (0.05, 0.1, 0, 0, 0, 0.4, 0, 1, 0, 0, 0), "M": (0, 0, 0, 0, 0, 0.2, 1, 0, 0, 0, 0), "B": (0, 0, 0, 0, 0, 0.3, 1, 0, 0, 0, 0), "P": (0, 0, 0, 0, 0, 0.3, 1, 0, 0, 0, 0),
    QUIET: (0,) * 11,
}
GLIDES = {"AY": ("AA", "IH"), "AW": ("AA", "UW"), "EY": ("EH", "IY"), "OW": ("AO", "UW"), "OY": ("AO", "IH")}
NAMES = [*MADE, *GLIDES]
LOOK = ((-0.28, 0.05), (-0.2, 0.04), (-0.14, 0.03), (-0.09, 0.024), (-0.05, 0.018), (-0.02, 0.015), (0.01, 0.015), (0.04, 0.018), (0.08, 0.024), (0.13, 0.03), (0.19, 0.04), (0.27, 0.05))  # seconds from now, and how wide


# ---- what is known about a moment
def edges(take: dict) -> tuple[float, float]:
    said = [s for s in take["sounds"] if s[0] != QUIET]
    return said[0][1], said[-1][2]


def around(take: dict, t: np.ndarray, fine: int = 200) -> np.ndarray:
    """The sounds before, at and after each moment, with stress and loudness."""
    g = np.arange(t.min() - 0.6, t.max() + 0.6, 1 / fine)
    made, name, stress = np.zeros((len(g), 11)), np.zeros((len(g), len(NAMES))), np.zeros(len(g))
    first, last = edges(take)
    for s, a, b, *how in take["sounds"]:
        m = (g >= a) & (g < b)
        if not m.any():
            continue
        name[m, NAMES.index(s)] = 1
        if s in GLIDES:
            w = np.clip(((g[m] - a) / max(b - a, 1e-3) - 0.35) / 0.4, 0, 1)[:, None]
            made[m] = np.array(MADE[GLIDES[s][0]]) * (1 - w) + np.array(MADE[GLIDES[s][1]]) * w
        else:
            made[m] = MADE[s]
        if s in VOWELS:
            stress[m] = how[0] if how else 0
    out = (g < first) | (g >= last)
    name[out], made[out] = 0, 0
    name[out, NAMES.index(QUIET)] = 1
    level = np.array(take["loud"], float)
    loud = np.clip((np.interp(g, np.arange(len(level)) / 100, level, left=-60, right=-60) + 40) / 45, 0, 1.2)
    X = np.concatenate([made, made[:, :3] * stress[:, None], made[:, :1] * loud[:, None], out[:, None], loud[:, None], 0.5 * name], 1)
    parts = []
    for off, wide in LOOK:
        k = np.exp(-0.5 * (np.arange(-int(3 * wide * fine), int(3 * wide * fine) + 1) / fine / wide) ** 2)
        soft = np.stack([np.convolve(X[:, j], k / k.sum(), "same") for j in range(X.shape[1])], 1)
        parts.append(soft[np.clip(np.round((t + off - g[0]) * fine).astype(int), 0, len(g) - 1)])
    return np.concatenate(parts, 1)


def listened(h: dict, t: np.ndarray, size: dict) -> np.ndarray:
    """What the networks hear a twelfth of a second before, now and after. t: seconds of the sound they heard."""
    out = []
    for off in (-1 / 12, 0, 1 / 12):
        for k in ("v3", "v2"):
            at = np.arange(len(h[k])) / HEARD
            out.append(np.stack([np.interp(t + off, at, h[k][:, j]) for j in range(h[k].shape[1])], 1) / size[k])
    return np.concatenate(out, 1)


def feeling(take: dict) -> str:
    return {"joy": "happy", "sadness": "sad", "grief": "sad", "anger": "angry"}.get(next(iter(mood_of(take)), ""), "calm")


# ---- the films
def films(log=print) -> list[dict]:
    """Every film that somebody has read, with what is said in it: numbers against rest on the clock of the film."""
    from ..filmed import KEEP, REST, reading

    out = []
    jobs = [(f, json.loads(f.read_text())["take"], f.stem, BEFORE, film_of(f.stem)) for f in sorted(SAY.glob("*_say_*.json"))]
    jobs, inside = [j for j in jobs if j[4].exists()], {}
    for p in parts():  # said in the middle of an exchange
        if (f := SAY / f"{p['who']}_say_{p['line']}.json").exists():
            inside[p["name"]] = p
            jobs.append((f, json.loads(f.read_text())["take"], p["name"], p["before"], p["clip"]))
    for f in sorted(CLIPS.glob("*_s?.json")):
        who, rest = f.stem.split("_", 1)
        take = json.loads(f.read_text())["take"]
        take.setdefault("feel", CAST["moods"][{"happy": "Happy", "angry": "Angry", "sad": "Sad"}.get(rest.split("_")[0], "Calm")]["feel"])  # these films say it in their name only
        jobs.append((f, take, f"film_{f.stem}", take["offset"], FILMS / who / f"{who}_clip_talk_{rest}.mp4"))
    for f, take, name, before, clip in jobs:
        who = name.removeprefix("film_").split("_")[0]
        if clip.exists() and any((KEEP / f"{clip.stem}{x}.npz").exists() for x in ("", "_clean")):
            r = reading(clip, log)
            psi, turn, fps, gaze = r["psi"], r["turn"], RATE, np.degrees(r["gaze"][:, :, 1]).mean(1)
        elif name.startswith("film_") and f.with_suffix(".npz").exists():  # read before there was a common reader
            j = json.loads(f.read_text())
            psi, turn, fps, gaze = np.array(j["psi"]), np.load(f.with_suffix(".npz"))["turn"], j["fps"], None
        else:
            continue
        psi, at = psi - np.median(psi[REST], 0), np.arange(len(psi)) / fps - before
        psi, shut = blinks(psi, lids=r.get("lids") if gaze is not None else None)
        eyes = eye_motion(r["gaze"], REST, shut) if gaze is not None else None
        if gaze is not None:
            psi = lids_free(psi, gaze - np.median(gaze[REST]))
        turned, closed = head(turn, REST), at[shut]
        if name in inside:  # only what belongs to this line, on the sound of this line alone
            mine = (at > -0.9) & (at < inside[name]["until"])
            psi, turned, at, before = psi[mine], turned[mine], at[mine], BEFORE
            if eyes is not None:
                eyes = eyes[mine]
            closed = closed[(closed > at[0]) & (closed < at[-1])]
        out.append({"name": name, "clip": clip.stem, "who": who, "take": take, "before": before, "psi": psi, "head": turned, "eyes": eyes, "at": at, "blinks": closed, "unseen": name.endswith(UNSEEN),
                    "wav": f.with_suffix(".wav") if not name.startswith("film_") else None})
    return out


def on_sound(c: dict, late: np.ndarray | None = None) -> None:
    """Lays a film on its sound: first by its closed lips, then by `late`, seconds for each of its rows."""
    from scipy.interpolate import CubicSpline

    if "map" not in c:
        sound, film, _, _ = in_time(c["psi"], c["at"], c["take"])
        c["map"] = np.interp(c["at"], film, sound)
        first, last = edges(c["take"])
        c["t"] = np.arange(np.ceil(max(c["map"][0], -0.4) * STEPS), np.floor(min(c["map"][-1], c["take"]["seconds"] + 0.5) * STEPS) + 1) / STEPS
        c["on"] = (c["t"] > first - 0.3) & (c["t"] < last + 0.35)
    if late is not None:
        c["late"] = late
    c["Y"] = CubicSpline(c["map"], np.concatenate([c["psi"], c["head"]], 1))(np.clip(c["t"] + c.get("late", 0), c["map"][0], c["map"][-1]))


# ---- the fit
def places() -> tuple[list[str], np.ndarray]:
    """What the numbers do to 23 places of the lower face, in mm, three rows for each: the measure of an error."""
    about = json.loads(SPACE.with_suffix(".json").read_text())
    raw = SPACE.with_suffix(".bin").read_bytes()
    kinds = {"int16": "<i2", "int32": "<i4", "uint32": "<u4", "uint8": "u1", "float32": "<f4"}
    get = lambda k: np.frombuffer(raw, kinds[about["arrays"][k]["type"]], int(np.prod(about["arrays"][k]["shape"])), about["arrays"][k]["at"]).reshape(about["arrays"][k]["shape"])
    low, row = get("low"), about["regions"]["left"][0] + about["regions"]["right"][0]
    slot = {int(v): int(w[2]) for v, w in zip(get("face"), get("where"))}
    out, names = [], [n for n in about["places"] if n.startswith(("rim", "mouth", "lip", "chin", "cheek", "alar"))]
    for n in names:
        for axis in range(3):
            r = np.zeros(len(about["numbers"]))
            r[row:] = 1e3 * np.array(about["scale"][row:]) * low[:, slot[about["places"][n]], axis]
            out.append(r)
    return names, padded(np.stack(out) @ get("pick").astype(float))


def padded(v: np.ndarray) -> np.ndarray:
    return np.concatenate([v, np.zeros((len(v), 3))], 1)


def looks() -> dict[str, np.ndarray]:
    """What one sees first in a talking mouth, in mm: one row for each."""
    names, P = places()
    at = lambda n, axis: P[3 * names.index(n) + axis]
    return {"opening": padded(rows("gap"))[1:4].mean(0), "jaw": padded(rows("jaw drop"))[0], "width": (at("mouthLeft", 0) - at("mouthRight", 0)) / 2, "forward": (at("lipTop", 2) + at("lipBottom", 2)) / 2,
            "upper lip": at("rimUp3", 1), "corners up": (at("mouthLeft", 1) + at("mouthRight", 1)) / 2}


class Rule:
    """numbers = V' (what is known − usual) + mean, then every way of moving widened by `gain`."""

    def __init__(self, clips: list[dict], sizes: dict, people: list[str], main: str):
        self.sizes, self.people = sizes, people
        X = np.concatenate([c["X"][c["on"]] for c in clips])
        self.usual = X.mean(0)
        A = np.concatenate([self.full(c["X"], c["who"], feeling(c["take"]))[c["on"]] for c in clips])
        Y, w = np.concatenate([c["Y"][c["on"]] for c in clips]), np.concatenate([np.full(c["on"].sum(), 1.0 if c["who"] == main else 0.5) for c in clips])
        self.mean = (w[:, None] * Y).sum(0) / w.sum()
        self.V = np.linalg.solve((A * w[:, None]).T @ A + WIDTH * np.eye(A.shape[1]), (A * w[:, None]).T @ (Y - self.mean))
        self.gain = np.eye(Y.shape[1])

    def full(self, X: np.ndarray, who: str, mood: str) -> np.ndarray:
        known = np.array([[float(who == p) for p in self.people]]) if who in self.people else np.full((1, len(self.people)), 1 / len(self.people))
        return np.concatenate([X - self.usual, np.repeat(known, len(X), 0), np.repeat([[float(mood == m) for m in MOODS]], len(X), 0)], 1)

    def __call__(self, X: np.ndarray, who: str, mood: str) -> np.ndarray:
        return self.full(X, who, mood) @ self.V @ self.gain + self.mean

    def widen(self, said: np.ndarray, seen: np.ndarray, P: np.ndarray, most: float = 1.4, ways: int = 14) -> None:
        """said: what the rule gives for sentences it had not learned; seen: the films. Along each of the main ways the lower face moves, the size is made that of the films."""
        a, b = (said - said.mean(0)) @ P.T, (seen - seen.mean(0)) @ P.T
        _, _, Vt = np.linalg.svd(b, full_matrices=False)
        U = Vt[:ways]  # directions in mm
        big = np.clip((b @ U.T).std(0) / (a @ U.T).std(0), 1.0, most)
        G = U.T @ np.diag(big - 1) @ U  # in mm; back into numbers by the smallest change that does it
        back = np.linalg.pinv(P, rcond=1e-3)
        self.gain = np.eye(P.shape[1]) + (P.T @ G @ back.T)
        self.big = big


def lateness(said: np.ndarray, seen: np.ndarray, on: np.ndarray, M: np.ndarray, reach: int = 7) -> np.ndarray:
    """By how many rows the film is late at each moment, against what other films would do with these sounds: the path that agrees best and changes least."""
    a, b = said @ M.T, seen @ M.T
    a, b = a - a[on].mean(0), b - b[on].mean(0)
    a *= b[on].std(0) / a[on].std(0)
    n, D = len(a), np.arange(-reach, reach + 1)
    cost = np.stack([((a - b[np.clip(np.arange(n) + d, 0, n - 1)]) ** 2).sum(1) for d in D], 1) * on[:, None] + 0.5 * np.abs(D)
    step = STIFF * np.abs(D[:, None] - D[None]).astype(float)
    step[np.abs(D[:, None] - D[None]) > 1] = 1e9
    S, back = cost[0] + 1.5 * np.abs(D), np.zeros((n, len(D)), int)
    for i in range(1, n):
        x = S[:, None] + step
        back[i], S = x.argmin(0), x.min(0) + cost[i]
    p = [int(S.argmin())]
    for i in range(n - 1, 0, -1):
        p.append(int(back[i][p[-1]]))
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(D[np.array(p[::-1])].astype(float), 0.12 * STEPS, mode="nearest") / STEPS


def learn(log=print) -> None:
    clips = films(log)
    hears = heard([(c["name"], c["wav"], c["take"]) for c in clips if c["wav"]], log)
    for c in clips:  # films that brought their own sound were heard on a rented machine, from the sound track itself
        c["heard"] = hears.get(c["name"]) or (dict(np.load(HOME / "heard" / f"{c['name']}.npz")) if (HOME / "heard" / f"{c['name']}.npz").exists() else None)
    clips = [c for c in clips if c["heard"]]
    teach = [c for c in clips if not c["unseen"]]
    sizes = {k: float(np.concatenate([c["heard"][k] for c in teach]).std(0).max()) for k in ("v3", "v2")}
    main = max({c["who"] for c in teach}, key=lambda p: sum(c["who"] == p for c in teach))
    people = sorted({c["who"] for c in teach})
    for c in clips:
        on_sound(c)
        c["X"] = np.concatenate([around(c["take"], c["t"]), listened(c["heard"], c["t"] + c["before"], sizes)], 1)
    _, P = places()
    M = np.stack([w * looks()[k] for k, w in (("opening", 1.0), ("jaw", 1.0), ("width", 1.2), ("forward", 1.2), ("upper lip", 1.0))])
    texts = sorted({c["take"]["text"] for c in clips})
    for turn in range(2):  # fit, lay every film anew on its sound by what the others say, fit again
        rules = {x: Rule([c for c in teach if c["take"]["text"] != x], sizes, people, main) for x in texts}
        for c in clips:
            c["said"] = rules[c["take"]["text"]](c["X"], c["who"], feeling(c["take"]))
            if turn == 0:
                on_sound(c, lateness(c["said"], c["Y"], c["on"], M))
    rule = Rule(teach, sizes, people, main)
    rule.widen(np.concatenate([c["said"][c["on"]] for c in teach]), np.concatenate([c["Y"][c["on"]] for c in teach]), P)
    log(f"[speech] learned from {len(teach)} films, {sum(c['on'].sum() for c in teach) / STEPS:.0f} s of speech; widened by {np.round(rule.big[:6], 2)}")
    marks(clips, rule.gain, log)
    np.savez_compressed(RULE, V=rule.V @ rule.gain, usual=rule.usual, mean=rule.mean, people=people, sizes=json.dumps(sizes), late=json.dumps({c["name"]: [np.round(c["t"], 3).tolist()[::6], np.round(c["late"], 4).tolist()[::6]] for c in clips}))
    np.savez_compressed(HOME / "learned_left_out.npz", **{c["name"]: (c["said"] - rule.mean) @ rule.gain + rule.mean for c in clips}, **{f"{c['name']}__t": c["t"] for c in clips})


def marks(clips: list[dict], gain: np.ndarray, log=print) -> None:
    """How a sentence comes out that nobody had learned from, against its film."""
    (_, P), look = places(), looks()
    log(f"{'':26s} error mm   " + "".join(f"{k:>18s}" for k in look) + "     (alike / size against the film)")
    all_ = []
    for c in clips:
        a, b = c["Y"][c["on"]], ((c["said"] - c["said"].mean(0)) @ gain + c["said"].mean(0))[c["on"]]
        e = float(np.sqrt((((a - b) @ P.T).reshape(len(a), -1, 3) ** 2).sum(2)).mean())
        r = [(np.corrcoef(a @ v, b @ v)[0, 1], (b @ v).std() / (a @ v).std()) for v in look.values()]
        if c["who"] == clips[0]["who"] and not c["unseen"]:
            all_.append([e, *np.ravel(r)])
        log(f"{c['name']:26s} {e:6.2f}     " + "".join(f"{x:11.2f} / {y:.2f}" for x, y in r) + ("     nobody learned from it" if c["unseen"] else ""))
    m = np.mean(all_, 0)
    log(f"{'middle, ' + clips[0]['who']:26s} {m[0]:6.2f}     " + "".join(f"{x:11.2f} / {y:.2f}" for x, y in m[1:].reshape(-1, 2)))


# ---- a line nobody filmed
def phrases(take: dict) -> list[dict]:
    """Stretches of talk between pauses, each with its strongest stress."""
    out, open_ = [], None
    for s, a, b, *how in take["sounds"]:
        if s == QUIET:
            if b - a >= PAUSE:
                open_ = None
            continue
        if open_ is None:
            open_ = {"from": a, "to": b, "stress": None, "much": 0.0}
            out.append(open_)
        open_["to"] = b
        if how and how[0] > open_["much"]:
            open_["much"], open_["stress"] = how[0], (a + b) / 2
    for p in out:
        p["stress"] = p["stress"] if p["stress"] is not None else (p["from"] + p["to"]) / 2
    return out


def carry(at: np.ndarray, sound: np.ndarray, film: np.ndarray) -> np.ndarray:
    """Moments of one line as moments of another, going by marks that belong together. Before the first and after the last mark time runs as usual."""
    return np.interp(at, np.r_[sound[0] - 9, sound, sound[-1] + 9], np.r_[film[0] - 9, film, film[-1] + 9])


def upper(take: dict, who: str, clips: list[dict], t: np.ndarray, said: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Brows, lids and head for a line, and when she blinks. said: what the rule expects at the times t. For each phrase that filmed one is taken whose brows and lids come nearest to
    it, and both are mixed; the filmed one is run a little faster or slower, so that it lasts as long."""
    from scipy.interpolate import CubicSpline

    see = np.stack([w * rows(f"{k} left", f"{k} right").mean(0)[:EYES] for k, w in (("brow raise", 1.0), ("brow draw", 0.7), ("lid gap", 1.5))])  # in mm, by how much each counts
    mine, mood = phrases(take), feeling(take)
    pool = [(c, q) for c in clips for q in phrases(c["take"])]
    wish = (said[:, :EYES] * BROWS) @ see.T
    eyes, turn, shut, used, sure = np.zeros((len(t), EYES)), np.zeros((len(t), 3)), [], [], np.zeros(len(t))
    runs = {id(c): CubicSpline(c["map"], np.concatenate([c["psi"][:, :EYES], c["head"]], 1)) for c in clips}
    for i, p in enumerate(mine):
        long, at = p["to"] - p["from"], (t > p["from"] - 0.15) & (t < p["to"] + 0.15)

        def seen(c, q) -> np.ndarray:
            return np.clip(q["from"] + np.clip((q["to"] - q["from"]) / long, 0.7, 1.4) * (t - p["from"]), c["map"][0], c["map"][-1])  # nobody moves half as fast again as they did

        def unlike(x) -> float:
            c, q = x
            off = runs[id(c)](seen(c, q)[at])[:, :EYES] @ see.T - wish[at]
            return float(np.sqrt((off**2).mean())) + 0.5 * abs(np.log((q["to"] - q["from"]) / long)) + (feeling(c["take"]) != mood) + 0.3 * (c["who"] != who) + 0.4 * sum(u is q for u in used)

        c, q = min(pool, key=unlike)
        used.append(q)
        # It takes over in the middle of the pause before and hands on in the middle of the pause after.
        begin = (mine[i - 1]["to"] + p["from"]) / 2 if i else -9
        end = (mine[i + 1]["from"] + p["to"]) / 2 if i + 1 < len(mine) else 1e3
        w = np.prod([(x := np.clip(v, 0, 1)) * x * (3 - 2 * x) for v in ((t - begin + 0.15) / 0.3, (end + 0.15 - t) / 0.3)], 0)
        then = seen(c, q)
        both = runs[id(c)](then)
        eyes, turn, sure = eyes + w[:, None] * both[:, :EYES], turn + w[:, None] * both[:, EYES:], sure + w
        shut += [float(t[k]) for x in np.interp(c["blinks"], c["at"], c["map"]) if abs(then[k := int(np.argmin(np.abs(then - x)))] - x) < 0.03 and w[k] > 0.5]
    sure = np.maximum(sure, 1e-3)[:, None]
    nods = np.array([OWN, 0, 0])  # a voice tells when a head goes up and down, but not when it turns or tilts
    eyes, turn = (1 - OWN) * eyes / sure + OWN * BROWS * said[:, :EYES], (1 - nods) * turn / sure + nods * BROWS * said[:, FACE:]
    return eyes, turn, blinking(shut, mine)


def blinking(shut: list[float], mine: list[dict], most: float = 4.5) -> list[float]:
    """Nobody talks for longer than a few seconds without a blink. Where the films left none, there is one as a phrase ends or begins, as people do it."""
    shut = [x for k, x in enumerate(sorted(shut)) if not k or x - sorted(shut)[k - 1] > 0.5]
    for x in sorted([p["to"] + 0.04 for p in mine] + [p["from"] - 0.12 for p in mine[1:]]):
        if x - max([b for b in shut if b <= x], default=mine[0]["from"] - 1.5) > most and min([b for b in shut if b > x], default=99) - x > 1.5:
            shut = sorted([*shut, x])
    return shut


def same_words(a: dict, b: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """Two recordings of the same sentence: moments of both that belong together. None when what is said differs too much."""
    from difflib import SequenceMatcher

    A, B = a["sounds"], b["sounds"]
    pairs = [(m.a + k, m.b + k) for m in SequenceMatcher(None, [s[0] for s in A], [s[0] for s in B], False).get_matching_blocks() for k in range(m.size)]
    if len(pairs) < 0.8 * max(len(A), len(B)):
        return None
    x, y = [], []
    for i, j in pairs:
        if (not x or A[i][1] > x[-1] + 0.02 and B[j][1] > y[-1] + 0.02):
            x.append(A[i][1]), y.append(B[j][1])
    if A[pairs[-1][0]][2] > x[-1] + 0.02 and B[pairs[-1][1]][2] > y[-1] + 0.02:
        x.append(A[pairs[-1][0]][2]), y.append(B[pairs[-1][1]][2])
    return np.array(x), np.array(y)


class Learned:
    """The rule and the films, ready to be asked for a line."""

    def __init__(self, log=print, but: str | None = None):
        z = np.load(RULE)
        self.V, self.usual, self.mean, self.people, self.sizes = z["V"], z["usual"], z["mean"], [str(p) for p in z["people"]], json.loads(str(z["sizes"]))
        self.films = [c for c in films(log) if not c["unseen"] and c["take"]["text"] != but]
        for c in self.films:
            on_sound(c)
            c["map"], _ = settled(c["name"], c["map"])
            after = c["map"] > edges(c["take"])[1] + 0.4
            c["left"] = np.concatenate([c["psi"][after], c["head"][after]], 1).mean(0) if after.sum() > 2 else None

    def leaves(self, who: str, mood: str) -> np.ndarray:
        """The face and the head somebody is left with when the last word is said: how their films of that mood end."""
        ends = [c for c in self.films if c["left"] is not None]
        ends = [c for c in ends if feeling(c["take"]) == mood] or ends
        return np.mean([c["left"] for c in ends if c["who"] == who] or [c["left"] for c in ends], 0)

    def at_the_pace_of(self, take: dict, c: dict, marks: tuple[np.ndarray, np.ndarray], to: Path) -> dict:
        """The face of a film for the same words spoken by somebody else."""
        from scipy.interpolate import CubicSpline

        t = np.arange(round((BEFORE + take["seconds"] + LINGER) * STEPS) + 1) / STEPS - BEFORE
        seen = np.clip(carry(t, *marks), c["map"][0], c["map"][-1])
        shut = [float(np.interp(x, seen, t)) for x in np.interp(c["blinks"], c["at"], c["map"]) if seen[0] < x < seen[-1]]
        pace = (marks[1][-1] - marks[1][0]) / (marks[0][-1] - marks[0][0])
        eyes = CubicSpline(c["map"], c["eyes"])(seen) if c.get("eyes") is not None else None
        return store(t, CubicSpline(c["map"], c["psi"])(seen), CubicSpline(c["map"], c["head"])(seen), take["seconds"], to, film=c["clip"], pace=round(float(pace), 2),
                     blinks=[round(x, 3) for x in shut], **gaze_track(t, eyes))

    def __call__(self, take: dict, who: str, h: dict, before: float = 0.0, psi: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
        """Times, 383 numbers, head and blinks for a line. h: what the networks heard, before: seconds of silence they heard first. psi: times and numbers of the face from elsewhere."""
        t = np.arange(round((BEFORE + take["seconds"] + 1.0) * STEPS) + 1) / STEPS - BEFORE
        if psi is None:
            X = np.concatenate([around(take, t), listened(h, t + before, self.sizes)], 1) - self.usual
            known = [float(who == p) for p in self.people] if who in self.people else [1 / len(self.people)] * len(self.people)
            Y = np.concatenate([X, np.repeat([known + [float(feeling(take) == m) for m in MOODS]], len(X), 0)], 1) @ self.V + self.mean
        else:
            from scipy.interpolate import CubicSpline

            Y = CubicSpline(psi[0], psi[1])(np.clip(t, psi[0][0], psi[0][-1]))
        first, last = edges(take)
        ease = lambda x: (x := np.clip(x, 0, 1)) * x * (3 - 2 * x)
        # What the rule says about silence is an average of all moods. Before the line there is rest, and after it what the films of this mood end on.
        end, before = self.leaves(who, feeling(take)), lambda a: ease((t - first + a) / 0.25)[:, None]
        after = lambda a, b: ease((last + b - t) / (b - a))[:, None]
        eyes, turn, shut = upper(take, who, self.films, t, Y * before(0.6) * after(0.7, 1.2))
        said, w, slow = Y[:, :FACE] * after(0.05, 0.5) + end[:FACE] * (1 - after(0.05, 0.5)), before(0.68), after(0.2, 0.9)  # her lips part for a breath half a second before the first sound
        said[:, :EYES] = eyes * slow + end[:EYES] * (1 - slow)
        said[:, EYES:] *= w
        # In her films a line begins with a blink, half a second before the first sound; an angry one never does.
        if feeling(take) != "angry" and not any(-0.8 < x - first < 0.1 for x in shut):
            shut = [first - 0.47, *shut]
        return t, said, turn * slow + end[FACE:] * (1 - slow), shut


def exam(who: str, lines: list[str], log=print) -> None:
    """Lines as the page would say them if nobody had filmed them: the rule that never saw the sentence, brows and head from other films. For laying beside the film that does exist:
    web/public/lab/speech/<who>/exam/<line>.json, a take the page can say."""
    from .perform import PAGE

    said, to = np.load(HOME / "learned_left_out.npz"), PAGE / who / "exam"
    to.mkdir(exist_ok=True)
    for line in lines:
        name = f"{who}_say_{line}"
        take = json.loads((SAY / f"{name}.json").read_text())["take"]
        knows = Learned(lambda *a: None, but=take["text"])
        h = dict(np.load(HOME / "heard" / f"{name}.npz"))
        t, psi, turns, shut = knows(take, who, h, BEFORE, (said[f"{name}__t"], said[name]))
        film = next(c for c in films(lambda *a: None) if c["name"] == name)
        on_sound(film)
        at, _ = settled(name, film["map"])
        take = {k: v for k, v in take.items() if k != "face"} | {"id": line, "face": store(t, psi, turns, take["seconds"], to / f"{line}.face.bin", learned=True, blinks=[round(x, 3) for x in shut])}
        take["face"]["file"] = f"exam/{line}.face.bin"
        take["face"]["late"] = round(float(np.median(film["at"] - at)), 3)
        (to / f"{line}.json").write_text(json.dumps(take, separators=(",", ":")))
        log(f"[speech] {who} says “{take['text']}” without its film: exam/{line}.json")
