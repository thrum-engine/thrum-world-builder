"""The face of a line out of a film of the person saying it: sound, film, face numbers, page.

A line is recorded first (voices.py). Then its film is made to exactly this sound (MiniMax H3 with the recording as its sound track), so that what the film shows at a moment
belongs to what the recording says at that moment. face_reader.py turns every picture into 383 numbers that mean the same on every character, and the page plays them
beside the sound. The film is private research; what the page gets is movement.

    sound     workspace/studies/speech/say/<who>_say_<line>.wav   the recording with half a second of silence before it, as long as the video model can make films
    film      workspace/studies/pictures/<who>/<who>_say_<line>.mp4
    page      web/public/lab/speech/<who>/<line>-<voice>.face.bin, and `face` in the take: numbers against rest, 48 rows a second, the last three how the head turns; when she blinks
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

from ....contract import ROOT
from .voices import HOME, sound

SAY = HOME / "say"
FILMS = ROOT / "workspace" / "studies" / "pictures"
PAGE = ROOT / "web" / "public" / "lab" / "speech"
SPACE = ROOT / "web" / "public" / "lab" / "expressions" / "space"
BEFORE, AFTER, HZ, RATE = 0.5, 0.5, 32000, 24
LINGER = 1.5  # seconds of the film after the last word that the page still gets: a smile outlasts what was said
STEPS, SCALE, TURN = 48, 0.0005, 0.002  # what the page gets: rows a second, the unit of a face number, the unit of a turn of the head in degrees


# ---- the sound a film is made to
def pictures(seconds: float) -> int:
    """The video model makes 17k + 5 pictures, 24 a second."""
    n = int(np.ceil(seconds * RATE))
    return n + (5 - n % 17) % 17


def track(x: np.ndarray, hz: int, to: Path) -> int:
    """Silence before and after, both channels, 32 kHz: what the model's sound encoder reads. Returns how many pictures the film has."""
    from scipy.signal import resample_poly

    n, y, a = pictures(BEFORE + len(x) / hz + AFTER), resample_poly(x, HZ, hz), int(BEFORE * HZ)
    out = np.zeros(round(n / RATE * HZ))
    out[a : a + len(y)] = y[: len(out) - a]
    to.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(to), "wb") as f:
        f.setparams((2, 2, HZ, 0, "NONE", ""))
        f.writeframes((np.clip(np.stack([out, out], 1), -1, 1) * 32767).astype("<i2").tobytes())
    return n


# ---- the film as numbers
def rows(*names: str) -> np.ndarray:
    """What the 383 numbers do to places a face is read by, in mm: one row for each name. Names of `measures` in space.json, or "gap": how far the rims of the lips are apart
    at five places."""
    about = json.loads(SPACE.with_suffix(".json").read_text())
    raw = SPACE.with_suffix(".bin").read_bytes()
    kinds = {"int16": "<i2", "int32": "<i4", "uint32": "<u4", "uint8": "u1", "float32": "<f4"}
    get = lambda k: np.frombuffer(raw, kinds[about["arrays"][k]["type"]], int(np.prod(about["arrays"][k]["shape"])), about["arrays"][k]["at"]).reshape(about["arrays"][k]["shape"])
    out = []
    for name in names:
        if name != "gap":
            out.append(get("measures")[about["measures"].index(name)])
            continue
        low, row, size = get("low"), about["regions"]["left"][0] + about["regions"]["right"][0], len(about["numbers"])
        slot = {int(v): int(w[2]) for v, w in zip(get("face"), get("where"))}
        for i in range(1, 6):
            r = np.zeros(size)
            r[row:] = 1e3 * np.array(about["scale"][row:]) * (low[:, slot[about["places"][f"rimUp{i}"]], 1].astype(float) - low[:, slot[about["places"][f"rimLow{i}"]], 1])
            out.append(r)
    return np.stack(out) @ get("pick").astype(float)


EYES = slice(0, 200)  # Google's numbers for the left and the right eye with its brow; from 200 on it is nose, cheeks, mouth and jaw
LIDS = ("lid gap left", "lid gap right")
BROWS = ("brow raise left", "brow raise right", "brow draw left", "brow draw right")


def blinks(psi: np.ndarray, shut: float = 2.2, *, lids: np.ndarray | None = None) -> tuple[np.ndarray, list[int]]:
    """The numbers with the blinks taken out, and in which picture each blink is deepest. The page closes the lids itself, exactly on the eyeball."""
    gap = (psi @ rows(*LIDS).T).mean(1)
    usual = np.array([np.median(gap[max(0, i - 14) : i + 15]) for i in range(len(gap))])
    low, out, at, i = gap < usual - shut, psi.copy(), [], 0
    still_open = None
    if lids is not None:
        # film_reader measures two borders along seven columns per eye.
        # A partial blink can be faster than a full one. Keep the original
        # eyelid and brow motion when the picture still resolves an opening
        # throughout the dip, even if the far eye has gone out of view.
        from .eyemotion import lid_height
        height = np.ma.masked_invalid(lid_height(lids))
        typical = np.ma.median(height, axis=0)
        open_at = (height > np.maximum(1.0, typical * 0.2)).filled(False)
        still_open = (open_at.sum(axis=2) >= 3).any(axis=1)
    while i < len(low):
        if not low[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(low) and low[j + 1]:
            j += 1
        if still_open is not None and still_open[i : j + 1].all():
            i = j + 1
            continue
        at.append(i + int(gap[i : j + 1].argmin()))
        a, b = max(0, i - 2), min(len(low) - 1, j + 4)  # they open more slowly than they close
        w = (np.arange(a, b + 1) - a)[:, None] / max(1, b - a)
        out[a : b + 1, EYES] = psi[a, EYES] * (1 - w) + psi[b, EYES] * w
        i = j + 1
    return out, at


SHOWS = 1.0  # mm that a face has to move, on average over brows, lids, cheeks and corners, for a film to stand for a feeling by itself
ALONG = 15.0  # mm a second: lips that move more than this while somebody else talks are talking too. Speech is about 45
def looks(gaze: np.ndarray, first: slice, far: float = 8.0, long: float = 0.2) -> list[tuple[int, int, int, int]]:
    """Where the eyes leave the lens for longer than a blink: first and last picture, degrees to her left, degrees down."""
    g = np.degrees(gaze).mean(1)
    g, out, i = g - np.median(g[first], 0), [], 0
    off = np.hypot(g[:, 0], g[:, 1]) > far
    while i < len(off):
        j = i
        while off[i] and j + 1 < len(off) and off[j + 1]:
            j += 1
        if off[i] and (j - i + 1) / RATE >= long:
            q = (j - i) // 4  # the way there and back does not count
            out.append((i, j, *(int(v) for v in np.round(np.median(g[i + q : j + 1 - q], 0)))))
        i = j + 1
    return out


FOLLOW = 0.094  # mm that the opening of the eye gets smaller for each degree the eye turns down: what face.js lets the lids do by themselves


def lids_free(psi: np.ndarray, down: np.ndarray) -> np.ndarray:
    """Lids go down with the eye. The page lets them do that with her own gaze, so what they did for the gaze of the film is taken out again; the brows stay."""
    M = rows(*LIDS, *BROWS)[:, EYES]
    open_ = np.linalg.pinv(M)[:, :2].sum(1)  # the smallest change that opens both eyes by a millimetre and leaves the brows alone
    out = psi.copy()
    out[:, EYES] += (FOLLOW * down)[:, None] * open_
    return together(out)


def together(psi: np.ndarray) -> np.ndarray:
    """Two eyes that are all but shut are shut alike. The reader is half a millimetre surer of one than of the other, and then one eye would open before the other. A wink stays."""
    M = np.linalg.pinv(rows(*LIDS, *BROWS)[:, EYES])[:, :2]  # what one eye alone needs to open by a millimetre
    gap = psi @ rows(*LIDS).T
    off, near = (gap[:, 0] - gap[:, 1]) / 2, np.clip((-gap.mean(1) - 2) / 2, 0, 1) * np.clip(3 - np.abs(gap[:, 0] - gap[:, 1]), 0, 1)
    out = psi.copy()
    out[:, EYES] += (near * off)[:, None] * (M[:, 1] - M[:, 0])
    return out


def in_time(psi: np.ndarray, at: np.ndarray, take: dict, near: float = 0.18, touch: float = 2.0) -> tuple[np.ndarray, np.ndarray, float, str]:
    """Which moment of the film belongs to which moment of the recording: a film may run a picture or two ahead of its sound, and not evenly. Where the recording has the lips
    shut, the film has them shut too: these moments are laid on each other and the time between them is stretched evenly. Also returned: by how much the whole film is late."""
    from scipy.interpolate import CubicSpline

    fine = np.arange(at[0], at[-1], 0.002)
    gap = (CubicSpline(at, psi)(fine) @ rows("gap").T)[:, 1:4].max(1)

    def shut(c: dict, late: float) -> tuple[float, float] | None:
        """The middle of a closure in the recording and in the film. After a silence nobody hears when the lips came together, and in the film they may have been shut for long:
        there the moment they part counts, and the middle lies as far before it as in the others."""
        a, b = c["shut"] + late, c["open"] + late
        i = np.flatnonzero((fine > a - near) & (fine < b + near) & (gap < touch))
        if not len(i):
            return None
        runs = np.split(i, np.flatnonzero(np.diff(i) > 1) + 1)
        r = min(runs, key=lambda r: abs((fine[r[0]] + fine[r[-1]]) / 2 - (a + b) / 2))
        half = 0.075
        return ((c["shut"] + c["open"]) / 2, (fine[r[0]] + fine[r[-1]]) / 2) if fine[r[-1]] - fine[r[0]] < 2.6 * half else (c["open"] - 0.045, fine[r[-1]] - half)

    late, pairs = 0.0, []
    for _ in range(3):  # first the whole film, then place by place
        pairs = [q for c in take["shut"] if not c["final"] and (q := shut(c, late))]
        if not pairs:
            return at, at, 0.0, "no closed lips to go by"
        late = float(np.median([f - s for s, f in pairs]))
    kept, last = [], (-9.0, -9.0)
    for s, f in pairs:  # one closure of the film belongs to one of the recording, in the same order, and none lies far from what the others say
        if abs(f - s - late) < 0.07 and s > last[0] + 0.05 and f > last[1] + 0.03:
            kept.append((s, f))
            last = (s, f)
    sound, film = (np.array(v) for v in zip(*kept)) if kept else (np.array([0.0]), np.array([late]))
    sound, film = np.r_[sound[0] - 9, sound, sound[-1] + 9], np.r_[film[0] - 9, film, film[-1] + 9]
    said = f"{len(kept)} of {len(take['shut'])} closed lips laid on the sound, the film was {-1e3 * late:+.0f} ms early, single ones by {np.ptp(film - sound) * 1e3:.0f} ms more or less"
    return sound, film, late, said


def settled(name: str, at: np.ndarray) -> tuple[np.ndarray, str]:
    """Closed lips can be mistaken for others, or be too few. What all other films do with the same sounds says how late a film still is (learn.py). Less than 20 ms is left alone."""
    rule = HOME / "learned.npz"
    known = json.loads(str(np.load(rule)["late"])).get(name) if rule.exists() else None
    if not known:
        return at, ""
    t, off = (np.array(v) for v in known)
    off = np.sign(off) * np.maximum(0, np.abs(off) - 0.02)
    if not off.any():
        return at, ""
    return np.interp(at, np.r_[t[0] - 9 + off[0], t + off, t[-1] + 9 + off[-1]], np.r_[t[0] - 9, t, t[-1] + 9]), f"{1e3 * off.min():+.0f} to {1e3 * off.max():+.0f} ms"


def head(turn: np.ndarray, first: slice, registered=None) -> np.ndarray:
    """How the head is held against the first pictures, in degrees: up, to her left, tilted to her right. As the presence study counts."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation

    if registered is None:
        r0 = Rotation.from_matrix(turn[first]).mean()
        registered = r0.inv() * Rotation.from_matrix(turn)
    H = registered.as_euler("YXZ", degrees=True)  # yaw to her left, pitch down, roll
    return gaussian_filter1d(np.stack([-H[:, 1], H[:, 0], -H[:, 2]], 1), 0.8, axis=0)


def eye_motion(gaze: np.ndarray, first: slice, shut: list[int]) -> np.ndarray | None:
    """Where the eyes turn in the head, in degrees to the left and up from rest.

    The face reader has a constant offset for each eye. Its absolute pitch
    would have the speaker looking at the floor. The head has its own track.
    When the eyes close we interpolate across the missing observations.
    """
    from scipy.ndimage import gaussian_filter1d

    raw = np.degrees(np.asarray(gaze, dtype=float))
    if raw.ndim != 3 or raw.shape[1:] != (2, 2):
        raise ValueError("A film needs two gaze angles per eye and frame")
    valid = np.isfinite(raw).all(axis=(1, 2))
    for i in shut:
        valid[max(0, i - 1) : i + 2] = False
    baseline = raw[first][valid[first]]
    good = np.flatnonzero(valid)
    if len(baseline) < 2 or len(good) < 2:
        return None
    delta = (raw - np.median(baseline, axis=0)).mean(axis=1)
    delta[:, 1] *= -1
    t = np.arange(len(raw))
    filled = np.column_stack([np.interp(t, good, values[good]) for values in delta.T])
    return gaussian_filter1d(filled, 0.8, axis=0, mode="nearest")


def gaze_track(at: np.ndarray, eyes: np.ndarray | None) -> dict:
    """Optional timed samples keep earlier face binaries compatible with the player."""
    if eyes is None:
        return {}
    if eyes.shape != (len(at), 2) or not np.isfinite(eyes).all() or not np.isfinite(at).all() or np.any(np.diff(at) <= 0):
        raise ValueError("Gaze and face must share a finite, strictly increasing clock")
    return {"gaze": np.column_stack((at, eyes)).round(5).tolist()}


def store(at: np.ndarray, psi: np.ndarray, turns: np.ndarray, seconds: float, to: Path, **about) -> dict:
    """Writes the face of a line as the page reads it: from half a second before the recording to where the film ends. at: when in the recording each row is."""
    from scipy.interpolate import CubicSpline

    t = np.arange(round((BEFORE + float(np.clip(at[-1], seconds + AFTER, seconds + LINGER))) * STEPS) + 1) / STEPS - BEFORE
    x = CubicSpline(at, np.concatenate([psi / SCALE, turns / TURN], 1))(np.clip(t, at[0], at[-1]))
    to.write_bytes(np.clip(np.round(x), -32767, 32767).astype("<i2").tobytes())
    return {"file": to.name, "numbers": psi.shape[1], "samples": len(t), "rate": STEPS, "from": BEFORE * STEPS, "scale": SCALE, "turn": TURN, **about}


def film_of(name: str) -> Path:
    """The film of a line. Nobody films a line again unless the first film was not good: the last take that somebody has read counts (`…_b.mp4`, `…_c.mp4`, `…_s2.mp4`)."""
    from ..filmed import KEEP

    folder = FILMS / name.split("_")[0]
    read = [f for f in [*folder.glob(f"{name}_[b-z].mp4"), *folder.glob(f"{name}_s[2-9].mp4")] if any((KEEP / f"{f.stem}{x}.npz").exists() for x in ("", "_clean"))]
    return max(read, key=lambda f: f.stat().st_mtime, default=folder / f"{name}.mp4")


def exchanges(who: str = "*") -> list[tuple[Path, list[dict], float]]:
    """The films of an exchange that somebody has read, `<who>_hear_*` (somebody else speaks, and perhaps she answers) and `<who>_two_*` (she says two lines, one after the other), further
    takes (`…_s2.mp4`) with them: the film, who says what when, and how fast the lips move while somebody else talks, in mm a second. The quietest take of each comes first."""
    from ..filmed import KEEP, REST, reading

    out = []
    for told in sorted([*SAY.glob(f"{who}_hear_*.json"), *SAY.glob(f"{who}_two_*.json")]):
        said, folder, takes = json.loads(told.read_text())["parts"], FILMS / told.stem.split("_")[0], []
        for clip in [folder / f"{told.stem}.mp4", *sorted(folder.glob(f"{told.stem}_s?.mp4"))]:
            if not clip.exists() or not any((KEEP / f"{clip.stem}{x}.npz").exists() for x in ("", "_clean")):
                continue
            psi = reading(clip, lambda *a: None)["psi"]
            gap, t = ((psi - np.median(psi[REST], 0)) @ rows("gap").T)[:, 1:4].mean(1), np.arange(len(psi)) / RATE - BEFORE
            other = np.any([(t > p["from"] + 0.9) & (t < p["to"] - 0.2) for p in said if p["who"] != clip.stem.split("_")[0]] or [np.zeros(len(t), bool)], 0)
            takes.append((clip, said, float(np.abs(np.diff(gap, prepend=gap[0]))[other].mean() * RATE) if other.any() else 0.0))
        out += sorted(takes, key=lambda x: x[2] > ALONG)
    return out


def parts(who: str = "*") -> list[dict]:
    """Lines somebody says in the middle of such a film: which film, how many seconds of it lie before the recording begins, and how long after that the next one speaks."""
    out = []
    for clip, said, _ in exchanges(who):
        me, rest = clip.stem.split("_", 1)
        for p, after in zip(said, [*said[1:], None]):
            if p["who"] == me:
                filmed = (FILMS / me / f"{me}_say_{p['line']}.mp4").exists() or any(q["who"] == me and q["line"] == p["line"] for q in out)
                out.append({"name": f"{me}_too_{p['line']}_{rest}" if filmed else f"{me}_say_{p['line']}", "who": me, "line": p["line"], "clip": clip, "before": BEFORE + p["from"],
                            "until": after["from"] - p["from"] if after else 99.0})
    return out


def timed_frames(r: dict, take: dict, before: float, until: float, name: str, log=print, *, registered=None, camera_clock=False, markers=None, closure=None):
    """Source frame indices and their times on the recording, including a reply partway into a film."""
    from . import eyemotion
    from ..filmed import REST

    psi, film = r["psi"] - np.median(r["psi"][REST], 0), np.arange(len(r["psi"])) / RATE - before
    original = psi
    psi, shut = blinks(original, lids=r.get("lids"))
    if camera_clock and closure is not None and shut:
        delta = ((psi - original) @ rows(*LIDS).T).mean(1)
        stroke = eyemotion.strokes(delta, shut, r.get("lids"))
    pitch = np.degrees(r["gaze"][:, :, 1]).mean(1)
    psi, turns = lids_free(psi, pitch - np.median(pitch[REST])), head(r["turn"], REST, registered)
    if markers is not None:
        observed = eyemotion.measured(markers, r)
        psi[:, EYES] = eyemotion.align(psi[:, EYES], observed, REST, shut, rows(*LIDS, *BROWS)[:, EYES])
    mine = np.flatnonzero((film > -0.9) & (film < until))
    if len(mine) < 2:
        raise ValueError(f"{name}: no usable film frames on the sound track")
    if camera_clock and closure is not None and shut:
        closure.extend(stroke[mine])
    psi, film, turns, shut = psi[mine], film[mine], turns[mine], [i - mine[0] for i in shut if i in mine]
    sound, seen, late, said = in_time(psi, film, take)
    if camera_clock:
        # The guide is hashed and placed on the first frame of the slate.
        # Compare plosives for diagnostics. A phoneme estimate must not
        # stretch the actor's blinks, gaze, smile and jaw at every closure.
        at = film.copy()
        said += ", using original camera times"
    else:
        at, moved = settled(name, np.interp(film, seen, sound))
        if moved:
            late, said = float(np.median(film - at)), f"{said}; then moved by {moved}, going by the other films"
    log(f"[speech] {name}: {len(psi)} pictures, {said}; {len(shut)} blinks; the head goes over {np.ptp(turns[:, 0]):.0f} degrees up and down, {np.ptp(turns[:, 1]):.0f} sideways")
    return mine, at, psi, turns, late, shut


def performance(clip: Path, take: dict, to: Path, before: float = BEFORE, until: float = 99.0, name: str | None = None, log=print, *, skull=None, camera_clock=False, markers=None, folder=None) -> dict:
    """Write a filmed line and preserve the source clip and offset for independent playback checks."""
    from . import aperture
    from ..filmed import KEEP, REST, reading

    if folder is None:
        data = reading(clip, log)
    else:
        with np.load(folder/(clip.stem+"_clean.npz")) as f:
            data = dict(f)
    from . import posture
    basis = registration = None
    if skull is not None:
        if camera_clock:
            registration, scale, rotation, travel = posture.calibrated(data, *skull, log=log, travel=True)
            basis = (scale, rotation)
        else:
            registration = posture.facing(data, *skull, log=log)
    from . import eyemotion
    closure = []
    mine, at, psi, turns, late, shut = timed_frames(data, take, before, until, name or clip.stem, log, registered=registration, camera_clock=camera_clock, markers=markers, closure=closure)
    eyes = eye_motion(data["gaze"], REST, [mine[i] for i in shut])
    measurements, tongue, heights, clearance = aperture.tracking(clip, folder=folder if folder is not None else KEEP)
    if measurements is not None and len(measurements) != len(data["psi"]):
        raise ValueError(f"{clip.name} has different frame counts for the face and the lips")
    if basis is not None and measurements is not None:
        measurements = aperture.on_actor(measurements, *basis)
        if measurements.shape[1] == aperture.WITH_RAYS:
            from .lip_motion import relative
            measurements = relative(measurements, data, scale, REST)
    mouth = aperture.pack(measurements[mine], at) if measurements is not None else {}
    if tongue is not None:
        from . import lingual
        mouth.update(lingual.pack(at, tongue[mine], heights=heights[mine] if heights is not None else None))
        if clearance is not None and np.any(clearance[mine] != tongue[mine]):
            spans = lingual.pack(at, clearance[mine])
            if "tongueLow" in spans:
                mouth["tongueClear"] = spans["tongueLow"]
    if basis is not None:
        mouth["projection"] = dict(actorScale=scale, headToActor=rotation.tolist())
        mouth["skull"] = posture.skull_path(travel, mine, at, turns)
    return store(at, psi, turns, take["seconds"], to, film=clip.stem, begins=round(before, 3), until=until, late=round(late, 3),
                 blinks=[round(float(at[i]), 3) for i in shut], **eyemotion.pack(at, closure), **gaze_track(at, eyes[mine] if eyes is not None else None), **mouth)


def listens(who: str, log=print) -> None:
    """How somebody listens, out of films in which they do nothing else (`<who>_hear_*.mp4`, as long as somebody else's line): their face while the other one talks, with what was said.
    The page lays the one that fits best under whatever is being said to them (hears.js). If the other one's voice is in the sound track of the film, the film model likes to put it into
    their mouth: such a film is left out."""
    from ..filmed import REST, reading

    out, hears = PAGE / who, []
    for clip, told, busy in exchanges(who):
        part = told[0]
        if part["who"] == who:
            continue
        if busy > ALONG:
            log(f"[speech] {clip.stem}: the lips speak along, {busy:.0f} mm a second. Not used")
            continue
        take = next(t for t in json.loads((PAGE / part["who"] / "speech.json").read_text())["takes"] if t["id"] == part["line"] and t["voice"] == part["voice"])
        r = reading(clip, log)
        psi, at = r["psi"] - np.median(r["psi"][REST], 0), np.arange(len(r["psi"])) / RATE - BEFORE
        psi, shut = blinks(psi, lids=r.get("lids"))
        pitch = np.degrees(r["gaze"][:, :, 1]).mean(1)
        psi, turns = lids_free(psi, pitch - np.median(pitch[REST])), head(r["turn"], REST)
        end = told[1]["from"] if told[1:] else at[-1]  # from there on it is her own line
        keep, away = at <= end + 1e-6, looks(r["gaze"], REST)
        # The blink with which she draws breath belongs to her answer; her line brings it along.
        shut = [i for i in shut if keep[i] and not (told[1:] and at[i] > end - 0.35) and not any(a - 2 <= i <= b + 2 for a, b, *_ in away)]
        said = [s for s in take["sounds"] if s[0] != "."]
        gap = (psi @ rows("gap").T)[:, 1:4].mean(1)
        # A film in which brows, lids, cheeks and corners hardly move says nothing about what the words do to her; then the page lets her own feeling show through it.
        late = (at > (said[0][1] + said[-1][2]) / 2) & (at < said[-1][2] + 0.3)
        shows = float(np.sqrt(((psi[late] @ rows(*BROWS, *LIDS, "cheek raise left", "cheek raise right", "corner raise left", "corner raise right").T).mean(0) ** 2).mean()))
        hears.append(store(at[keep], psi[keep], turns[keep], take["seconds"], out / f"hear-{clip.stem.split('_hear_')[1]}.face.bin", film=clip.stem, blinks=[round(float(at[i]), 3) for i in shut],
                           looks=[[round(float(at[a]), 3), round(float(at[b]), 3), left, down] for a, b, left, down in away if keep[a]], feel=take["feel"], heard=take["seconds"], said=[round(said[0][1], 3), round(said[-1][2], 3)], shows=round(min(1.0, shows / SHOWS), 2)))
        log(f"[speech] {clip.stem}: listens {at[keep][-1] + BEFORE:.1f} s, {len(hears[-1]['blinks'])} blinks, lips at most {gap[keep].max():.1f} mm apart and moving {busy:.0f} mm a second, the face shows {shows:.1f} mm of feeling, the head goes over {np.ptp(turns[keep], 0).round(0)} degrees")
    book = json.loads((out / "speech.json").read_text())
    book["hears"] = hears
    (out / "speech.json").write_text(json.dumps(book, ensure_ascii=False, separators=(",", ":")))


def perform(who: str, only: list[str] | None = None, log=print, *, output: Path | None = None) -> None:
    """Gives the lines of a person their faces. A line that was filmed gets the face of its film; the same words in another voice get that face too, at the pace of that voice; and
    whatever nobody filmed gets what the films have taught (learn.py). For lines of the first voice that could still be filmed, writes the sound track to film to."""
    from . import aperture, learn
    from .heard import heard, ready

    out = output if output is not None else PAGE / who
    book = json.loads((out / "speech.json").read_text())
    if not book.get("voices") or not book.get("takes"):
        raise ValueError(f"No recorded lines for {who} in {out}")
    takes, first = [t for t in book["takes"] if not only or t["id"] in only], next(iter(book["voices"]))
    # The acceptance manifest takes precedence over legacy single-camera
    # captures, including when a take with the same name was replaced.
    bound = set()
    from . import capture
    archive = capture.library(who, HOME)
    if (archive / "takes.json").is_file():
        from . import replay
        bound = replay.apply(book, archive, out, only=only, strict=False, log=log)
    clip = lambda t: film_of(f"{who}_say_{t['id']}")
    to = lambda t: out / f"{t['id']}-{t['voice']}.face.bin"
    left, missing, more = [], [], {p["line"]: p for p in parts(who) if "_say_" in p["name"]}
    for t in takes:
        if (t["id"], t["voice"]) in bound:
            continue
        t.pop("face", None)
        if t["voice"] == first and clip(t).exists():
            t["face"] = performance(clip(t), t, to(t), name=f"{who}_say_{t['id']}", log=log)
        elif t["voice"] == first and t["id"] in more:
            p = more[t["id"]]
            t["face"] = performance(p["clip"], t, to(t), p["before"], p["until"], p["name"], log)
        else:
            left.append(t)
            if t["voice"] == first:
                wav = SAY / f"{who}_say_{t['id']}.wav"
                if not wav.exists():
                    n = track(*sound(out / t["file"]), wav)
                    wav.with_suffix(".json").write_text(json.dumps({"name": wav.stem, "before": BEFORE, "frames": n, "take": t}))
                missing.append(t["id"])
    if left and learn.RULE.exists():
        knows = learn.Learned(log)
        filmed = {c["take"]["text"]: c for c in knows.films if c["who"] == who and "_say_" in c["name"]}
        primary = {(t["text"], t["face"]["film"]): t["face"] for t in takes
                   if t["voice"] == first and (t.get("face") or {}).get("film")}
        alike = {id(t): learn.same_words(t, filmed[t["text"]]["take"]) for t in left if t["text"] in filmed}
        alone = [t for t in left if alike.get(id(t)) is None]
        hears = heard([(f"{who}-{t['id']}-{t['voice']}", out / t["file"], t) for t in alone], log) if alone and ready() else {}
        for t in left:
            if alike.get(id(t)) is not None:
                t["face"] = knows.at_the_pace_of(t, filmed[t["text"]], alike[id(t)], to(t))
                source = primary.get((t["text"], t["face"]["film"]), {})
                t["face"].update(aperture.transfer(source, t["face"], alike[id(t)]))
            elif f"{who}-{t['id']}-{t['voice']}" in hears:
                at, psi, turns, shut = knows(t, who, hears[f"{who}-{t['id']}-{t['voice']}"])
                t["face"] = store(at, psi, turns, t["seconds"], to(t), learned=True, blinks=[round(x, 3) for x in shut])
    from ..mocap.recording import writing
    with writing(out / "speech.json") as f:
        f.write(json.dumps(book, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode())
    now = [t.get("face") or {} for t in takes]
    log(f"[speech] {who}: {sum('film' in f and 'pace' not in f for f in now)} lines with a film of their own, {sum('pace' in f for f in now)} with that of another voice, {sum('learned' in f for f in now)} by what the films taught, {sum(not f for f in now)} without a face")
    if missing:
        log(f"[speech] no film yet of {who} saying {', '.join(missing)}; their sound tracks are in {SAY.relative_to(ROOT)}")
