"""Speaks lines with ZONOS3-Mini on this Mac, in voices made from a description instead of a person.

Runs in an environment of its own (workspace/studies/speech/env), started by voices.py:

    env/bin/python zonos.py design wanted.json     make voice prints from descriptions, measured and ranked
    env/bin/python zonos.py speak  jobs.json       speak lines with them
    env/bin/python zonos.py accent job.json        find the direction of an accent the maker has none for

A print is 192 numbers. It starts as a mix of the maker's 27 sample voices, at most a quarter of any one of them, and is then moved along the maker's
directions for sex, age, accent, pitch and roughness. `design` keeps only prints that no single sample voice resembles.
Model and code: Zyphra/ZONOS3-Mini (weights Apache 2.0, code MIT), downloaded from the maker. No recording of anybody goes in.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
HOME = Path(__file__).resolve().parents[4] / "workspace"
Z = HOME / "downloads" / "zonos3_mini"
sys.path[:0] = [str(Z / "code/model/src"), str(Z / "code/servers/mlx/src")]

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)
HZ = 44100
VOICES = Path(__file__).with_name("voices")  # <name>.json: a print and where it comes from; accent-<name>.json: a direction found by `accent`
MADE = "{} with ZONOS3-Mini, from this description. A chance mix of the maker's sample voices, none more than a quarter, moved along the maker's directions; nobody was recorded or copied."
LENGTH = 3.9  # of a print; the sample voices have 3.7 to 4.0
# Short names for the maker's directions.
DIAL = {"feminine": "identity.gender", "age": "identity.age", "pitch": "pitch.pitch", "melody": "pitch.pitch_range", "clean": "room.clean", "warm": "mood.valence", "excited": "mood.arousal", "pace": "delivery.tempo", "chatty": "delivery.conversational",
        "whisper": "delivery.whisper", "loud": "delivery.loud", "lively": "expressive.expressive", "hesitant": "disfluency.disfluent", "stress": "emphasis_nv_nodur.emphasis", **{k: f"accents_en.{k}" for k in ("irish", "scottish", "british", "american", "australian", "welsh", "indian")},
        "german": "accents_l1.deu", "polish": "accents_l1.pol", "french": "accents_l1.fra", "portuguese": "accents_l1.por", "spanish": "accents_l1.spa", "vietnamese": "accents_l1.vie", **{k: f"texture.{k}" for k in ("deep", "shrill", "husky", "raspy", "soft", "authoritative")}, **{k: f"emotions.{k}" for k in ("happy", "sad", "angry", "scared", "relieved", "content", "distressed", "pained", "adoring", "proud", "interested", "serene")}}


class Studio:
    def __init__(self, batch: int = 4, tongues: tuple = ()):
        from zonos3.tts.plan import Speaker
        from zonos3_mlx.engine import Engine
        from zonos3_mlx.scheduler import Scheduler

        self.engine = Engine.load(Z / "gguf/backbone-ptq.gguf", laci_heads={k: str(Z / f"code/assets/laci_heads/zonos3_mini_heads{f}.json") for k, f in {"en_us": "", "en_gb": "", **{x: "_" + x for x in tongues}}.items()})
        self.batch, self.Speaker = batch, Speaker
        self.scheduler = Scheduler(self.engine, batch=batch)
        self.scheduler.start(warmup=False)

    def close(self) -> None:
        self.scheduler.stop()

    def controls(self, dials: dict) -> dict | None:
        return {DIAL.get(k, k): float(v) for k, v in dials.items() if v} or None

    def say(self, text: str, print_: np.ndarray, dials: dict = {}, seed: int = 1, **more) -> np.ndarray:
        request = {"text": text, "stream": False, "speaker_mode": "embedding", "controls": self.controls(dials), "seed": int(seed), "laci": True, "language": "en_gb", **more}
        spans = request.pop("spans", None)  # [[first letter, last letter, {dial: dose}]]: only for these words
        if spans:
            request["control_spans"] = [{"start": a, "end": b, "controls": self.controls(d)} for a, b, d in spans]
        try:
            return self.scheduler.synthesize(request, self.Speaker("embedding", embedding=torch.tensor(print_))).pcm
        except (RuntimeError, ValueError) as e:
            print("failed:", text[:40], e, file=sys.stderr)
            return np.zeros(0, np.float32)

    def many(self, jobs: list[dict]) -> list[np.ndarray]:
        with ThreadPoolExecutor(self.batch) as pool:
            return list(pool.map(lambda j: self.say(**j), jobs))

    def heard(self, pcm: np.ndarray) -> np.ndarray:
        """The print the model itself would take from this sound, length 1."""
        e = np.asarray(self.engine.speaker_encoder.embed(pcm), np.float32).ravel()
        return e / np.linalg.norm(e)



def direction(dial: str) -> np.ndarray:
    """One of the maker's directions for whole voices: a dose of 1 is added to a print."""
    if (own := VOICES / f"accent-{dial}.json").exists():
        return np.array(json.loads(own.read_text())["direction"], np.float32)
    name, one = DIAL.get(dial, dial).split(".")
    home = Z / "code/assets/steering"
    return np.load(home / json.loads((home / "studio_bundle_mect60k_x10.json").read_text())["sets"][name] / f"{one}.npy").astype(np.float32).ravel()


def of_voice(dial: str) -> bool:
    """Whether a dial changes who speaks, and not how."""
    return (VOICES / f"accent-{dial}.json").exists() or DIAL.get(dial, dial).split(".")[0] in ("identity", "accents_en", "accents_l1", "texture", "pitch", "room")


def shape(start: np.ndarray, dials: dict) -> np.ndarray:
    p = start + sum(d * direction(k) for k, d in dials.items() if of_voice(k))
    return LENGTH * p / np.linalg.norm(p)


def print_of(path: str) -> np.ndarray:
    p = Path(path)
    return np.load(p).ravel() if p.suffix == ".npy" else np.array(json.loads(p.read_text())["print"], np.float32)


def samples() -> tuple[list[str], np.ndarray]:
    """The maker's sample voices as prints of length 1."""
    files = sorted(f for f in glob.glob(str(Z / "code/assets/default_voices/*/*.embedding.npy")))
    v = np.array([np.load(f).astype(np.float32).ravel() for f in files])
    return [Path(f).name.split(".")[0] for f in files], v / np.linalg.norm(v, axis=1, keepdims=True)


def mix(names: list[str], v: np.ndarray, sex: str, rng, most: float = 0.25) -> np.ndarray:
    own = [i for i, n in enumerate(names) if f"_{sex}_" in n]
    while True:
        w = rng.dirichlet(np.full(len(own), 0.9))
        if w.max() < most:
            m = w @ v[own]
            return LENGTH * m / np.linalg.norm(m)


def save(path: str | Path, pcm: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, HZ, 0, "NONE", ""))
        f.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())


def pitch(x: np.ndarray, hz: int = HZ) -> np.ndarray:
    """Pitch in Hz, 100 times a second, 0 where there is none."""
    n, step = int(0.045 * hz), hz // 100
    y = np.pad(x, (n // 2, n))
    at = np.arange(len(x) // step + 1) * step
    w = y[at[:, None] + np.arange(n)] * np.hanning(n)
    r = np.fft.irfft(np.abs(np.fft.rfft(w, 2 * n)) ** 2)[:, : hz // 60 + 1]
    lo = hz // 480
    k = lo + r[:, lo:].argmax(1)
    top = r[np.arange(len(r)), k]
    return np.where((r[:, 0] > 3e-4 * max(r[:, 0].max(), 1e-9)) & (top > 0.42 * r[:, 0]), hz / k, 0.0)


def melody(x: np.ndarray) -> tuple[float, float]:
    """Middle of the pitch in Hz, and how far it wanders, in semitones."""
    f = pitch(x)
    f = f[f > 0]
    if len(f) < 20:
        return 0.0, 0.0
    s = 12 * np.log2(f / np.median(f))
    return float(np.median(f)), float(np.std(s[abs(s) < 11]))


def accent(job: dict) -> None:
    """An accent the maker has no direction for. The same made-up voices speak that language and English; what changes in how they sound is the accent.

    job: {tongue, about, text: [...], english: [...], sex, voices, out}. Writes the direction, sized like the maker's own.
    """
    studio, rng, (names, v) = Studio(tongues=(job["tongue"],)), np.random.default_rng(11), samples()
    prints = [mix(names, v, job["sex"], rng) for _ in range(job["voices"])]
    both = {k: studio.many([dict(text=t, print_=p, seed=7 * i + j, language=k) for i, p in enumerate(prints) for j, t in enumerate(job[w])]) for k, w in ((job["tongue"], "text"), ("en_gb", "english"))}
    H = {k: np.array([studio.heard(x) for x in s]).reshape(len(prints), -1, 192).mean(1) for k, s in both.items()}
    d = LENGTH * (H[job["tongue"]] - H["en_gb"])
    m = d.mean(0)
    half = [d[::2].mean(0), d[1::2].mean(0)]
    cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    print("length", round(float(np.linalg.norm(m)), 2), "| two halves of the voices agree", round(cos(*half), 2), "|", {k: round(cos(m, direction(k)), 2) for k in ("german", "polish", "british", "irish", "scottish", "american", "feminine", "age", "pitch", "melody", "clean")})
    for k in ("feminine", "age", "pitch", "melody", "clean"):  # who speaks and how it was recorded is not the accent
        u = direction(k) / np.linalg.norm(direction(k))
        m = m - (m @ u) * u
    m *= np.linalg.norm(direction("german")) / np.linalg.norm(m)
    Path(job["out"]).write_text(json.dumps({"about": job["about"], "text": job["text"], "english": job["english"], "direction": [round(float(x), 4) for x in m]}, ensure_ascii=False))
    studio.close()


def design(wanted: dict) -> None:
    """wanted: {name: {sex, dials, tries, seed, lines, about}, out, keep?}. The best of each goes to keep/<name>.json."""
    out, keep, studio = Path(wanted.pop("out")), wanted.pop("keep", None), Studio()
    out.mkdir(parents=True, exist_ok=True)
    names, v = samples()
    for who, w in wanted.items():
        rng = np.random.default_rng(w.get("seed", 1))
        prints = [shape(mix(names, v, w["sex"], rng), w["dials"]) for _ in range(w["tries"])]
        how = {k: d for k, d in w["dials"].items() if not of_voice(k)}
        sound = studio.many([dict(text=t, print_=p, dials=how, seed=10 * i + j) for i, p in enumerate(prints) for j, t in enumerate(w["lines"])])
        n, rows = len(w["lines"]), []
        for i, p in enumerate(prints):
            mine = sound[n * i : n * i + n]
            if min(map(len, mine)) < HZ // 2:
                continue
            H = np.array([studio.heard(x) for x in mine])
            e = H.mean(0) / np.linalg.norm(H.mean(0))
            same = float((H @ H.T)[np.triu_indices(n, 1)].mean())
            hz, wander = melody(np.concatenate(mine))
            near = max(zip((v @ e).round(2).tolist(), names))
            trait = {k: round(float(e @ direction(k) / np.linalg.norm(direction(k)) ** 2 * LENGTH), 2) for k in w["dials"] if of_voice(k)}
            rows.append({"try": i, "hz": round(hz), "wander": round(wander, 1), "same": round(same, 2), "nearest": near, "trait": trait, "seconds": [round(len(x) / HZ, 1) for x in mine]})
            np.save(out / f"{who}_{i:02d}.npy", (LENGTH * e).astype(np.float32))
            np.save(out / f"{who}_{i:02d}_drawn.npy", p.astype(np.float32))
            for j, x in enumerate(mine):
                save(out / f"{who}_{i:02d}_{j}.wav", x)
        # Best: sounds like itself in both lines, like none of the sample voices, and close to what was asked for.
        rows.sort(key=lambda r: -(2 * r["same"] - max(0, r["nearest"][0] - 0.3) - 0.25 * np.mean([abs(r["trait"][k] - w["dials"][k]) for k in r["trait"]])))
        (out / f"{who}.json").write_text(json.dumps(rows, indent=1))
        if keep and rows:
            r = rows[0]
            told = {"about": w["about"], "made": MADE.format(date.today()), "wish": {"sex": w["sex"], **w["dials"]}, "seed": w.get("seed", 1), "try": r["try"], "pitch_hz": r["hz"], "nearest_sample_voice": r["nearest"], "print": [round(float(x), 4) for x in np.load(out / f"{who}_{r['try']:02d}.npy")]}
            (Path(keep) / f"{who}.json").write_text(json.dumps(told, ensure_ascii=False))
        for r in rows:
            print(who, json.dumps(r))
    studio.close()


def speak(jobs: list[dict]) -> None:
    """jobs: [{out, text, print, dials, seed, spans?, more?}], print: a voice file or an .npy. Writes out.wav, and out.json with what can be measured: how much it is still the same person, pitch, how far it wanders."""
    studio = Studio()
    for i in range(0, len(jobs), 8):
        part = jobs[i : i + 8]
        prints = [print_of(j["print"]) for j in part]
        for j, p, x in zip(part, prints, studio.many([{"text": j["text"], "print_": p, "dials": j.get("dials", {}), "seed": j.get("seed", 1), **({"spans": j["spans"]} if j.get("spans") else {}), **j.get("more", {})} for j, p in zip(part, prints)])):
            if len(x) < HZ // 4:
                continue
            save(j["out"] + ".wav", x)
            hz, wander = melody(x)
            told = {"same": round(float(studio.heard(x) @ p / np.linalg.norm(p)), 3), "hz": round(hz, 1), "wander": round(wander, 2), "seconds": round(len(x) / HZ, 2), **{k: j[k] for k in ("text", "dials", "seed", "spans") if j.get(k)}}
            told.update({k: j[k] for k in ("print_hash", "more") if k in j})
            Path(j["out"] + ".json").write_text(json.dumps(told, ensure_ascii=False))
            print(Path(j["out"]).name, {k: told[k] for k in ("same", "hz", "wander", "seconds")}, flush=True)
    studio.close()


if __name__ == "__main__":
    {"design": design, "speak": speak, "accent": accent}[sys.argv[1]](json.loads(Path(sys.argv[2]).read_text()))
