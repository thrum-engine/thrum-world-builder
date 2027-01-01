"""Compile a scene-independent bank into mono Thrum assets and stereo review mixes."""

from __future__ import annotations

import inspect
import io
import json
import re
import wave
from pathlib import Path

import numpy as np

from ..receipts import atomic_write_bytes, atomic_write_json, sha256_bytes, sha256_file
from .dsp import RATE, add, band, db, fade, frames, join_loop, rms, stream, unit
from .voices import VOICES


def _check(test: bool, message: str) -> None:
    if not test:
        raise ValueError(message)


def _identifier(name: str) -> str:
    _check(isinstance(name, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,62}", name), f"Invalid sound ID {name!r}")
    return name


def _number(value: float, low: float, high: float, field: str) -> float:
    _check(type(value) in (float, int) and low <= value <= high, f"{field} must be in [{low}, {high}]")
    return value


def _fields(data, allowed, required=()):
    _check(isinstance(data, dict), "Expected a JSON object")
    missing, extra = set(required) - data.keys(), data.keys() - set(allowed)
    _check(not (missing or extra), f"Missing {sorted(missing)}, unexpected {sorted(extra)}")


def _layer(layer: dict, voices):
    _fields(layer, ("voice", "params", "gain"), ("voice",))
    name = _identifier(layer["voice"])
    _check(name in voices, f"Unknown voice {name}")
    params = layer.get("params", {})
    valid = {k: v.default for k, v in inspect.signature(voices[name]).parameters.items()
             if v.kind == inspect.Parameter.KEYWORD_ONLY}
    _fields(params, valid)
    for k, value in params.items():
        default = valid[k]
        if isinstance(default, bool):
            _check(isinstance(value, bool), f"{k} must be a boolean")
        elif k == "surface":
            _check(value in ("stone", "wood", "mud", "water"), f"Unknown walking surface {value}")
        else:
            _number(value, 0, 1, k)
    return name, params, _number(layer.get("gain", 1), .001, 4, "gain")


def _plan(recipe: dict, voices) -> dict:
    _fields(recipe, ("format", "id", "seed", "cues", "mixes"), ("format", "id", "seed", "cues"))
    _check(recipe["format"] == 1, "Unsupported foley format")
    _identifier(recipe["id"])
    _check(isinstance(recipe["seed"], str) and recipe["seed"], "Expected a seed string")
    _check(isinstance(recipe["cues"], list) and recipe["cues"], "Expected a list of cues")
    cues = {}
    total = 0
    for cue in recipe["cues"]:
        required = ("id", "seconds", "level", "volume")
        _fields(cue, (*required, "layers", "voice", "params", "takes", "loop"), required)
        key = _identifier(cue["id"])
        _number(cue["volume"], 0, 1, "volume")
        _number(cue["level"], -42, -12, "level")
        loop = cue.get("loop", False)
        _check(isinstance(loop, bool), "loop must be a boolean")
        seconds = _number(cue["seconds"], .25 if loop else .10, 60, "seconds")
        takes = cue.get("takes", 1)
        _check(type(takes) is int and 1 <= takes <= 16, "takes must be an integer from 1 to 16")
        if "layers" in cue:
            layers = cue["layers"]
            _check("voice" not in cue and "params" not in cue, "Use either layers or one voice")
            _check(isinstance(layers, list) and 1 <= len(layers) <= 8, "Expected 1 to 8 layers")
        else:
            layers = [dict(voice=cue.get("voice"), params=cue.get("params", {}))]
        layers = [_layer(layer, voices) for layer in layers]
        for i in range(takes):
            name = _identifier(f"{key}_{i + 1}" if takes > 1 else key)
            _check(name not in cues, f"Duplicate sound {name}")
            cues[name] = dict(seconds=seconds, level=cue["level"], loop=loop, volume=cue["volume"], layers=layers)
            total += seconds
    _check(total <= 600, "Split a bank over ten minutes into smaller banks")
    seen = set()
    for mix in recipe.get("mixes", []):
        _fields(mix, ("id", "seconds", "tracks"), ("id", "seconds", "tracks"))
        name = _identifier(mix["id"])
        _check(name not in seen, f"Duplicate review mix {name}")
        seen.add(name)
        seconds = _number(mix["seconds"], .25, 60, "mix duration")
        _check(isinstance(mix["tracks"], list) and mix["tracks"], "Empty review mix")
        for track in mix["tracks"]:
            _fields(track, ("cue", "at", "pan", "gain"), ("cue",))
            _check(track["cue"] in cues, f"Unknown cue in {name}")
            _number(track.get("at", 0), 0, seconds - .001, "at")
            _number(track.get("pan", 0), -1, 1, "pan")
            _number(track.get("gain", 1), 0, 2, "gain")
    return cues


def _render(seed, name, cue, voices):
    count = frames(cue["seconds"])
    n = count + min(count // 4, frames(.46)) if cue["loop"] else count
    x = np.zeros(n)
    instances = {}
    for voice, params, gain in cue["layers"]:
        take = instances.get(voice, 0)
        instances[voice] = take + 1
        signal = voices[voice](n, stream(seed, name, voice, str(take)), **params)
        _check(signal.shape == (n,) and np.isfinite(signal).all() and rms(signal) > 1e-8, f"Invalid source {voice}")
        x += gain * unit(signal)
    x = band(x, 32, 15700)
    x = join_loop(x, count) if cue["loop"] else fade(x, .0007, min(.072, cue["seconds"] * .17))
    limit = min(.77 / max(1e-10, np.max(np.abs(x))), 10 ** (cue["level"] / 20) / max(1e-10, rms(x)))
    return x * limit


def _wav(x: np.ndarray) -> bytes:
    _check(np.isfinite(x).all() and np.max(np.abs(x)) < .99, "Would clip, reduce the mix gains")
    output = io.BytesIO()
    with wave.open(output, "wb") as file:
        file.setnchannels(1 if x.ndim == 1 else x.shape[1])
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes(np.rint(x * 32767).astype("<i2").tobytes())
    return output.getvalue()


def _measure(raw: bytes, channels: int, loop: bool):
    with wave.open(io.BytesIO(raw)) as file:
        _check((file.getframerate(), file.getsampwidth(), file.getnchannels()) == (RATE, 2, channels),
               "Expected 48 kHz 16-bit PCM")
        n = file.getnframes()
        data = np.frombuffer(file.readframes(n), dtype="<i2")
        _check(data.size == n * channels and n > 0, "Truncated audio")
    x = data.astype(float).reshape(n, channels) / 32768
    peak = float(np.max(np.abs(x)))
    _check(peak < .99 and rms(x) > .0005, "Clipping or silent sound")
    _check(np.max(np.abs(x.mean(axis=0))) < .004, "Excessive DC offset")
    step = np.max(np.abs(x[0] - x[-1]))
    if loop:
        _check(step <= .0015, f"Loop seam discontinuity {step}")
    else:
        _check(np.max(np.abs(x[[0, -1]])) < .00004, "Untrimmed cue tail")
    start = int(np.flatnonzero(np.max(np.abs(x), axis=1) > peak * .015)[0])
    return dict(frames=n, peak_dbfs=round(db(peak), 2), rms_dbfs=round(db(rms(x)), 2),
                onset_ms=round(1000 * start / RATE, 2), seam_dbfs=round(db(step), 2))


def _preview(mix, cues, audio):
    total = frames(mix["seconds"])
    out = np.zeros((total, 2))
    for track in mix["tracks"]:
        name = track["cue"]
        gain = cues[name]["volume"] * track.get("gain", 1)
        pan = (1 + track.get("pan", 0)) * np.pi / 4
        clip = audio[name]
        if cues[name]["loop"]:
            clip = np.resize(clip, total)
        at = track.get("at", 0)
        add(out[:, 0], at, clip, gain * np.cos(pan))
        add(out[:, 1], at, clip, gain * np.sin(pan))
    return fade(out[:, 0], .024, .17), fade(out[:, 1], .024, .17)


def _save(path: Path, payload: bytes):
    if path.is_file() and not path.is_symlink() and sha256_file(path) == sha256_bytes(payload):
        return
    atomic_write_bytes(path, payload)


def build(recipe: dict, out: Path, *, voices=VOICES) -> dict:
    """Render from independent seeds. No runtime engine or sound device required."""
    plan = _plan(recipe, voices)
    audio, files, cues, mixes = {}, {}, {}, {}
    for name, cue in plan.items():
        clip = _render(recipe["seed"], name, cue, voices)
        raw = _wav(clip)
        audio[name] = clip
        files[f"sounds/{name}.wav"] = raw
        cues[name] = dict(**_measure(raw, 1, cue["loop"]), loop=cue["loop"], volume=cue["volume"],
                          sha256=sha256_bytes(raw))
    for mix in recipe.get("mixes", []):
        name = mix["id"]
        raw = _wav(np.column_stack(_preview(mix, plan, audio)))
        files[f"preview/{name}.wav"] = raw
        mixes[name] = dict(**_measure(raw, 2, False), sha256=sha256_bytes(raw))
    encoded = json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()
    manifest = dict(format=1, id=recipe["id"], license="MIT", source="Original procedural effects without samples",
                    sample_rate=RATE, bits=16, generator="thrum_pipeline.foley", recipe_sha256=sha256_bytes(encoded),
                    cues=cues, mixes=mixes, pcm_bytes=sum(c["frames"] * 2 for c in cues.values()))
    for path, data in files.items():
        _check(not (out / path).parent.is_symlink(), "Use a real directory for generated files")
        _save(out / path, data)
    atomic_write_json(out / "manifest.json", manifest)
    return verify(out)


def verify(out: Path) -> dict:
    manifest = json.loads((out / "manifest.json").read_text())
    _check(manifest["format"] == 1 and manifest["generator"] == "thrum_pipeline.foley", "Unknown sound bank")
    _check(manifest["sample_rate"] == RATE and manifest["bits"] == 16 and manifest["cues"], "Invalid bank format")
    for section, channels, directory in [("cues", 1, "sounds"), ("mixes", 2, "preview")]:
        for name, item in manifest[section].items():
            path = out / directory / f"{_identifier(name)}.wav"
            _check(not path.is_symlink() and not path.parent.is_symlink(), "Unexpected symlink in sound bank")
            raw = path.read_bytes()
            _check(sha256_bytes(raw) == item["sha256"], f"Checksum mismatch: {path.name}")
            result = _measure(raw, channels, item.get("loop", False))
            _check(all(item.get(k) == v for k, v in result.items()), f"Invalid measurements: {path.name}")
    return manifest


def install(out: Path, destination: Path) -> None:
    """Synchronize this bank only. Refuse unowned assets and edited WAV files."""
    manifest = verify(out)
    _check(not destination.is_symlink() and destination.resolve() != (out / "sounds").resolve(),
           "Use a separate game sound directory")
    receipt = out / "installed.json"
    previous = json.loads(receipt.read_text()) if receipt.is_file() else {}
    current = {name: item["sha256"] for name, item in manifest["cues"].items()}
    # Preflight the entire destination before touching a single waveform.
    for name in previous.keys() | current.keys():
        path = destination / f"{_identifier(name)}.wav"
        _check(not path.is_symlink(), f"Refusing symlink {path}")
        if path.exists():
            _check(sha256_file(path) in (current.get(name), previous.get(name)), f"Preserving edited sound {path}")
    for name in current:
        _save(destination / f"{name}.wav", (out / "sounds" / f"{name}.wav").read_bytes())
    for name in previous.keys() - current.keys():
        (destination / f"{name}.wav").unlink(missing_ok=True)
    atomic_write_json(receipt, current)
