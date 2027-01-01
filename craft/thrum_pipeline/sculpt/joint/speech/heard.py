"""What a recording sounds like to networks that have watched people talk: NVIDIA's Audio2Face-3D, on the processor of this Mac, in the voice model's own environment.

Two of them: version 3.0 (a diffusion model; hears a second at a time) and 2.3.1 "Claire" (hears half a second at a time). Each gives the whole moving skin of a stranger's face,
60 times a second. That face is not used. What learn.py takes from it is a hundred numbers a moment that say which sounds are being made, how strongly and how they run into each
other, better than the list of sounds alone: how a mouth of ours goes with them is learned from films.

    heard(who, name, wav, mood) -> {"v3": (n, 40), "v2": (n, 60)}, 60 rows a second from the first sample on; kept in workspace/studies/speech/heard/

Weights: huggingface.co/nvidia/Audio2Face-3D-v3.0 and …-v2.3.1-Claire, NVIDIA Open Model License (commercial use allowed). They stay here; nothing of them goes into a character.
"""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

HZ, RATE = 16000, 60


def hear(folder: Path, jobs: list[dict]) -> None:
    """Inside the environment that has onnxruntime. jobs: {sound, out, mood: {"joy": .6}}."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    net = lambda p: ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
    sounds = {j["out"]: np.load(j["sound"]) for j in jobs}  # 16 kHz, one channel
    got = {j["out"]: {} for j in jobs}

    # ---- version 3: windows of a second that begin a second before the sound; the middle half of each is used, and what it remembers is handed on
    info, base = json.loads((folder / "v3/network_info.json").read_text())["params"], np.load(folder / "basis_claire.npz")
    a, noise = net(folder / "v3/network.onnx"), np.random.default_rng(0).standard_normal((1, 3, 60, 88831), dtype=np.float32)
    basis, mean = base["basis"], base["mean"]
    for j in jobs:
        x, emo = sounds[j["out"]], np.zeros((1, 30, 10), np.float32)
        for k, v in j["mood"].items():
            emo[..., info["emotions"].index(k)] = v
        state, rows = np.zeros((2, 2, 1, 256), np.float32), []
        pad, frames = np.concatenate([np.zeros(HZ, np.float32), x, np.zeros(2 * HZ, np.float32)]), int(np.ceil(len(x) / HZ * RATE)) + 30
        while len(rows) * 30 < frames + 45:
            w = pad[len(rows) * 8000 : len(rows) * 8000 + HZ]
            r = a.run(None, {"window": np.pad(w, (0, HZ - len(w)))[None], "identity": np.eye(3, dtype=np.float32)[[0]], "emotion": emo, "input_latents": state, "noise": noise})
            pred, state = r if r[0].size > r[1].size else r[::-1]
            rows.append((pred.reshape(60, -1)[15:45, : len(mean)] - mean) @ basis.T)
        got[j["out"]]["v3"] = np.concatenate(rows)[45 : 45 + frames].astype(np.float32)
        print("heard", Path(j["out"]).stem, flush=True)
    del a

    # ---- version 2.3.1: half a second around every sixtieth of a second
    cfg, info = json.loads((folder / "v2-claire/model_config.json").read_text())["config"], json.loads((folder / "v2-claire/network_info.json").read_text())["params"]
    db = np.load(folder / "v2-claire/implicit_emo_db.npz")
    e = db[cfg["source_shot"]] if cfg["source_shot"] in db.files else None
    how = np.asarray(e[cfg["source_frame"]] if e is not None and e.ndim == 2 else np.zeros(16), np.float32).ravel()[:16]
    a = net(folder / "v2-claire/network.onnx")
    names = [i.name for i in a.get_inputs()]
    for j in jobs:
        x = sounds[j["out"]]
        pad, frames = np.concatenate([np.zeros(4160, np.float32), x, np.zeros(20000, np.float32)]), int(np.ceil(len(x) / HZ * RATE)) + 30
        W = np.stack([pad[k : k + 8320] for k in np.round(np.arange(frames) / RATE * HZ).astype(int)])[:, None]
        emo = np.zeros((frames, 1, 26), np.float32)
        emo[:, 0, :16] = how
        for k, v in j["mood"].items():
            emo[:, 0, 16 + info["explicit_emotions"].index(k)] = v
        rows = []
        for k in range(0, frames, 64):
            r = a.run(None, {names[0]: W[k : k + 64], names[1]: emo[k : k + 64]})
            rows.append(np.concatenate([q.reshape(len(q), -1) for q in r], 1) if len(r) > 1 else r[0].reshape(len(r[0]), -1))
        got[j["out"]]["v2"] = np.concatenate(rows)[:, :60].astype(np.float32)
    for out, r in got.items():
        np.savez_compressed(out, **r)


MOODS = {"Joy": "joy", "Warmth": None, "Laughter": "joy", "Anger": "anger", "Sadness": "sadness"}


def mood_of(take: dict) -> dict[str, float]:
    """The line's own feeling in the words of these networks."""
    feel = take.get("feel") or {}
    k = max(feel, key=feel.get) if feel else None
    name = MOODS.get(k)
    if not name:
        return {}
    return {"grief": 0.8} if name == "sadness" and feel[k] > 0.9 else {name: {"anger": 0.8, "sadness": 0.8}.get(name, 1.0 if k == "Laughter" else 0.6)}


def ready() -> bool:
    from ....contract import ROOT
    from .voices import HOME

    return (ROOT / "workspace/downloads/audio2face3d/v3/network.onnx").exists() and (HOME / "env/bin/python").exists()


def heard(jobs: list[tuple[str, Path, dict]], log=print) -> dict[str, dict]:
    """jobs: (name, recording, take). What is not there yet is made, all in one go."""
    from ....contract import ROOT
    from .voices import HOME

    keep = HOME / "heard"
    keep.mkdir(exist_ok=True)
    todo = []
    for name, wav, take in jobs:
        out = keep / f"{name}.npz"
        if not out.exists() or out.stat().st_mtime < Path(wav).stat().st_mtime:
            np.save(keep / f"{name}.npy", mono(wav))
            todo.append({"sound": str(keep / f"{name}.npy"), "out": str(out), "mood": mood_of(take)})
    if todo:
        log(f"[speech] {len(todo)} recordings to be heard")
        orders = keep / "orders.json"
        orders.write_text(json.dumps(todo))
        subprocess.run([str(HOME / "env/bin/python"), str(Path(__file__)), str(ROOT / "workspace/downloads/audio2face3d"), str(orders)], check=True)
        orders.unlink()
        for j in todo:
            Path(j["sound"]).unlink()
    return {name: dict(np.load(keep / f"{name}.npz")) for name, _, _ in jobs}


def mono(path: Path) -> np.ndarray:
    """Any 16-bit recording as 16 kHz, one channel."""
    from scipy.signal import resample_poly

    with wave.open(str(path)) as f:
        x = np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(-1, f.getnchannels()).mean(1) / 32768
        return resample_poly(x, HZ, f.getframerate()).astype(np.float32)


if __name__ == "__main__":
    hear(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()))
