"""Feed the queue to every prepared machine until it is empty. Two pictures are on each machine at once: one being made, one waiting. Leave it running while you choose: each choice sets free
what waits for it.

    run [--idle-minutes 6]     PAID as long as machines run. One with nothing to do for that long is given back; when the last one is gone this ends too. `touch state/stop` ends it at once
    run --dry                  everything that can be drawn now, by the stand-in instead of a machine (standin.py): free, and only in another workspace (THRUM_WORKSPACE)

How the model is asked for a picture (ways.py says why):
    edit_graph     a job without `how`: its sources are shown as <Picture 1>, <Picture 2> and so on, sampler LCM. Only for a changed face, in ask.py
    text_graph     a job with `how`: Euler, six steps, from words alone or with the start picture as <Picture 1>
    clip_graph     a film: the first source is its first picture, the next one its last. A source with `at` stands at that picture in between, so a film can be pinned to a still anywhere
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import json
import re
import subprocess as sp
import sys
import threading
import time
import traceback

import cv2
import numpy as np
import requests
from PIL import Image, ImageFilter

from . import CRAFT, PICTURES, WORKSPACE, crops, found, pods, ways
from . import queue_ as q

look = threading.Lock()
PAUSE = 1.5  # seconds between two looks at the machine
EVEN = "ThrumEvenLatent"  # our own node (even.py): takes the model's lattice of squares out of every still before it is decoded


def source_png(src: dict, exact: list[int] | None = None) -> bytes:
    """A source as sent: half as large as the picture to be made on its short side, optionally only a part of it. For a clip, exactly the clip's size."""
    rel = q.read(q.PICKS, {})[src["pick"]] if "pick" in src else src["file"]
    im = Image.open(PICTURES / rel).convert("RGB")
    if "part" in src:
        x0, y0, x1, y1 = src["part"]
        im = im.crop((round(x0 * im.width), round(y0 * im.height), round(x1 * im.width), round(y1 * im.height)))
    if src.get("blur"):  # in pixels of the source: takes out the grain it was drawn with, so that the second pass draws skin instead of copying grain
        im = im.filter(ImageFilter.GaussianBlur(src["blur"]))
    if exact:
        im = im.resize(tuple(exact), Image.LANCZOS)
    k = ways.SIDE / 2 / min(im.size)
    if abs(k - 1) > .01 and not exact and not src.get("as_it_is"):
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, format="PNG", compress_level=3)
    return b.getvalue()


def edit_graph(prompt: str, names: list[str], w: int, h: int, seed: int, tag: str, hold: float | None = None) -> dict:
    """`hold` below 1 starts from the first source instead of from noise, so that its layout stays; 1 minus hold is roughly how much of it is kept."""
    g = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_image_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
         "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "type": "minimax", "device": "default"}},
         "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_image_vae_fp16.safetensors"}},
         "20": {"class_type": "MiniMaxH3ImageConditioning", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": prompt, "width": w, "height": h}},
         "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
         "22": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["20", 0]}},
         "23": {"class_type": "SamplerLCM", "inputs": {"s_noise": 1.1, "s_noise_end": 0.9, "noise_clip_std": 0.0}},
         "24": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": 6, "denoise": 1.0}},
         "25": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["21", 0], "guider": ["22", 0], "sampler": ["23", 0], "sigmas": ["24", 0], "latent_image": ["20", 1]}},
         "28": {"class_type": EVEN, "inputs": {"samples": ["25", 0], "vae": ["3", 0]}},
         "26": {"class_type": "VAEDecode", "inputs": {"samples": ["28", 0], "vae": ["3", 0]}},
         "27": {"class_type": "SaveImage", "inputs": {"images": ["26", 0], "filename_prefix": tag}}}
    for i, n in enumerate(names, 1):
        g[str(9 + i)] = {"class_type": "LoadImage", "inputs": {"image": n}}
        g["20"]["inputs"][f"images.image_{i}"] = [str(9 + i), 0]
    if hold and hold < 1:
        g["40"] = {"class_type": "ImageScale", "inputs": {"image": ["10", 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "disabled"}}
        g["41"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["40", 0], "vae": ["3", 0]}}
        g["25"]["inputs"]["latent_image"] = ["41", 0]
        g["24"]["inputs"]["denoise"] = hold
    return g


INT8, FULL = "minimax_h3_image_pruned_int8_convrot.safetensors", "minimax_h3_image_pruned_bf16.safetensors"


def playground_graph(job: dict, names: list[str]) -> dict:
    """What the Playground sends for the same words, seed, size and pictures. A sheet (`order`, a file) is sent as the studio sends it."""
    from ....playground.sheets.graph import graph
    if job.get("order_file"):
        return graph(json.loads(found(job["order_file"]).read_text()), names)
    lcm = {"sampler": job["how"].get("sampler", "lcm"), "scheduler": "simple", "steps": 6, "s_noise": 1.1, "s_noise_end": 0.9}
    return graph({"prompt": job["prompt"], "width": job["size"][0], "height": job["size"][1], "seed": job["seed"], "references": [], "settings": lcm}, names)


def text_graph(job: dict, names: list[str]) -> dict:
    """A picture from its words and seed; `how` says in what way it is drawn. ways.WORDS and ways.SHOWN are the two that won:
      clean        a plain grey picture lies in the slot for reference pictures
      guide        the start picture (the first source) is shown to the model as <Picture 1>, further sources as <Picture 2> and so on
      playground   the Playground's own graph and setting (LCM, simple, 6 steps, noise 1.1 to .9), nothing of ours in it: to repeat one of its pictures
      from_noise   the new picture is drawn from nothing. Without it the start picture is covered with as much noise as `sigmas` begins with, and drawn over
    The rest was tried and lost, and stays for whoever wants to look again: mask (a second source, see below), weights full, sampler, noise [first, last], steps, scheduler, sigmas "0.53, 0.23, 0",
    grow {"size": [w, h], "sigmas": "...", "sampler", "noise"} for a second pass over the finished picture at a larger size, or a list of such passes."""
    h_ = job.get("how") or {}
    w, h = job["size"]
    if h_.get("playground"):
        return playground_graph(job, names)
    g = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": FULL if h_.get("weights") == "full" else INT8, "weight_dtype": "default"}},
         "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "type": "minimax", "device": "default"}},
         "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_image_vae_fp16.safetensors"}},
         "20": {"class_type": "MiniMaxH3ImageConditioning", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": job["prompt"], "width": w, "height": h}},
         "22": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["20", 0]}}}

    def a_pass(n: int, how: dict, latent: list, seed: int) -> list:
        g[f"{n}1"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
        name, noise = how.get("sampler", ways.SAMPLER), how.get("noise", [1.1, .9])
        g[f"{n}3"] = {"class_type": "SamplerLCM", "inputs": {"s_noise": noise[0], "s_noise_end": noise[1], "noise_clip_std": 0.0}} if name == "lcm" else {"class_type": "KSamplerSelect", "inputs": {"sampler_name": name}}
        g[f"{n}4"] = {"class_type": "ManualSigmas", "inputs": {"sigmas": how["sigmas"]}} if how.get("sigmas") else {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": how.get("scheduler", "simple"), "steps": how.get("steps", ways.STEPS), "denoise": 1.0}}
        g[f"{n}5"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": [f"{n}1", 0], "guider": ["22", 0], "sampler": [f"{n}3", 0], "sigmas": [f"{n}4", 0], "latent_image": latent}}
        g[f"{n}55"] = {"class_type": EVEN, "inputs": {"samples": [f"{n}5", 0], "vae": ["3", 0]}}
        g[f"{n}6"] = {"class_type": "VAEDecode", "inputs": {"samples": [f"{n}55", 0], "vae": ["3", 0]}}
        return [f"{n}6", 0]

    def enlarged(n: int, picture: list, size: list[int], blur: float = 0) -> list:
        if blur:
            g[f"{n}9"] = {"class_type": "ImageBlur", "inputs": {"image": picture, "blur_radius": max(1, round(blur * 3)), "sigma": blur}}
            picture = [f"{n}9", 0]
        g[f"{n}7"] = {"class_type": "ImageScale", "inputs": {"image": picture, "upscale_method": "lanczos", "width": size[0], "height": size[1], "crop": "disabled"}}
        g[f"{n}8"] = {"class_type": "VAEEncode", "inputs": {"pixels": [f"{n}7", 0], "vae": ["3", 0]}}
        return [f"{n}8", 0]

    if h_.get("clean"):  # a plain grey picture instead of a reference: the model then draws with less grain (rik-python/minimax-h3-image-workflow, group 3b)
        g["30"] = {"class_type": "EmptyImage", "inputs": {"width": 512, "height": 512, "batch_size": 1, "color": 8421504}}
        g["20"]["inputs"]["images.image_1"] = ["30", 0]
    start = ["20", 1]
    if names:
        g["10"] = {"class_type": "LoadImage", "inputs": {"image": names[0]}}
        if h_.get("guide"):  # the start picture is also shown to the model as <Picture 1>, so that shape and place hold while everything finer is drawn from noise
            g["31"] = {"class_type": "ImageScale", "inputs": {"image": ["10", 0], "upscale_method": "lanczos", "width": ways.SIDE // 2, "height": round(ways.SIDE / 2 * h / w / 16) * 16, "crop": "disabled"}}
            g["20"]["inputs"]["images.image_1"] = ["31", 0]
            for i, more in enumerate(names[2 if h_.get("mask") else 1:], 2):  # further pictures it may look at, as <Picture 2> and so on; a mask is not one of them
                g[f"3{i}"] = {"class_type": "LoadImage", "inputs": {"image": more}}
                g["20"]["inputs"][f"images.image_{i}"] = [f"3{i}", 0]
        if not h_.get("from_noise"):
            start = enlarged(5, ["10", 0], [w, h])
    if h_.get("mask"):  # a second source: white where everything may be drawn anew, darker where the start picture is held until less noise is left
        g["11"] = {"class_type": "LoadImageMask", "inputs": {"image": names[1], "channel": "red"}}
        g["12"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": start, "mask": ["11", 0]}}
        g["13"] = {"class_type": "DifferentialDiffusion", "inputs": {"model": ["1", 0], "strength": 1.0}}
        g["22"]["inputs"]["model"] = ["13", 0]
        start = ["12", 0]
    out = a_pass(6, h_, start, job["seed"])
    more = h_.get("grow") or []
    for i, k in enumerate(more if isinstance(more, list) else [more]):  # further passes, each over the finished picture at its own, larger size
        out = a_pass(7 if i == 0 else 100 + i, k, enlarged(8 if i == 0 else 200 + i, out, k["size"], k.get("blur", 0)), job["seed"] + 1 + i)
    g["27"] = {"class_type": "SaveImage", "inputs": {"images": out, "filename_prefix": "p"}}
    return g


def clip_graph(job: dict, names: list[str], track: str | None = None) -> dict:
    """The stock MiniMax H3 image-to-video graph: 20 steps, no guidance, one latent decoded twice (picture and sound). `track`: a sound file already on the
    machine. Then the film is drawn to that sound from its first picture on, and the sound itself goes into the film."""
    w, h = job["size"]
    g = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
         "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "type": "minimax", "device": "default"}},
         "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
         "10": {"class_type": "LoadImage", "inputs": {"image": names[0]}},
         "20": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": job["prompt"], "width": w, "height": h, "length": job["frames"], "first_frame": ["10", 0]}},
         "21": {"class_type": "RandomNoise", "inputs": {"noise_seed": job["seed"]}},
         "22": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["20", 0]}},
         "23": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
         "24": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": 20, "denoise": 1.0}},
         "25": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["21", 0], "guider": ["22", 0], "sampler": ["23", 0], "sigmas": ["24", 0], "latent_image": ["20", 1]}},
         "26": {"class_type": "VAEDecode", "inputs": {"samples": ["25", 0], "vae": ["3", 0]}},
         "29": {"class_type": "CreateVideo", "inputs": {"images": ["26", 0], "fps": 24.0}},
         "30": {"class_type": "SaveVideo", "inputs": {"video": ["29", 0], "filename_prefix": "c", "format": "mp4", "format.codec": "h264", "format.codec.encoding": "re-encode", "format.codec.encoding.crf": 10.0}}}
    ends = [n for n, s in zip(names, job["sources"]) if "at" not in s]
    if len(ends) > 1:
        g["11"] = {"class_type": "LoadImage", "inputs": {"image": ends[1]}}
        g["20"]["inputs"]["last_frame"] = ["11", 0]
    words = ["20", 0]
    for i, (n, s) in enumerate(zip(names, job["sources"])):  # a source with `at` is a picture the film passes through at that frame
        if "at" in s:
            g[f"5{i}"] = {"class_type": "LoadImage", "inputs": {"image": n}}
            g[f"6{i}"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {"positive": words, "latent": ["20", 1], "vae": ["3", 0], "image": [f"5{i}", 0], "frame_idx": s["at"]}}
            words = [f"6{i}", 0]
    g["22"]["inputs"]["conditioning"] = words
    if job.get("sound"):
        g["4"] = {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}}
        g["28"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["25", 0], "vae": ["4", 0]}}
        g["29"]["inputs"]["audio"] = ["28", 0]
    if track:
        g["12"] = {"class_type": "LoadAudio", "inputs": {"audio": track}}
        g["40"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {"positive": words, "latent": ["20", 1], "audio_vae": ["4", 0], "audio": ["12", 0], "frame_idx": 0}}
        g["22"]["inputs"]["conditioning"] = ["40", 0]
        g["29"]["inputs"]["audio"] = ["12", 0]
        del g["28"]
    return g


def already_there(job: dict, url: str) -> str | None:
    """The id of this very job if the machine has it from before a restart."""
    same = lambda g: (g.get("21") or g.get("61", {})).get("inputs", {}).get("noise_seed") == job["seed"] and g.get("20", {}).get("inputs", {}).get("prompt") == job["prompt"]
    if "how" in job:
        same = lambda g: any(n.get("inputs", {}).get(k) == job["seed"] for n in g.values() for k in ("noise_seed", "seed")) and json.dumps(job["prompt"]) in json.dumps(g)
    try:
        now = requests.get(f"{url}/queue", timeout=(10, 60)).json()
        for item in now.get("queue_running", []) + now.get("queue_pending", []):
            if same(item[2]):
                return item[1]
        for pid, h in reversed(list(requests.get(f"{url}/history", params={"max_items": 60}, timeout=(10, 120)).json().items())):
            if same(h["prompt"][2]) and (h.get("status") or {}).get("status_str") == "success":
                return pid
    except (requests.RequestException, KeyError, IndexError, ValueError):
        pass
    return None


def outline(rgb: np.ndarray) -> dict | None:
    """Crown height and the outermost points of both ears, in pixels of the full-size picture."""
    s = 1024 / rgb.shape[0]
    im = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.int16)
    fg = im.min(2) < 236
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
    if n < 2:
        return None
    fg = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    ys = np.flatnonzero(fg.sum(1) > 6)
    top = ys[0]
    band = fg[top + 150: top + 560]
    cols = np.flatnonzero(band.any(0))
    return {"crown": float(top / s), "left": float(cols[0] / s), "right": float(cols[-1] / s)}


def measure(rgb: np.ndarray, job: dict) -> dict:
    out = {}
    if job.get("face", True):
        with look:
            pts = crops.face(rgb)
            shapes = dict(getattr(crops.face, "shapes", {})) if pts is not None else {}
        if pts is not None:
            out["skin"] = crops.skin(rgb, pts)
            out["shapes"] = {k: v for k, v in shapes.items() if v >= .15}
    base = job.get("base")
    if base:
        p = PICTURES / (q.read(q.PICKS, {}).get(base) or base)
        if p.is_file():
            a, b = outline(np.asarray(Image.open(p).convert("RGB").resize(rgb.shape[1::-1]))), outline(rgb)
            if a and b:
                out["moved"] = {k: round(b[k] - a[k]) for k in a}
    return out


def refused(job: dict, png: bytes) -> str:
    """Why a picture may not even be saved: a cut-out limb must stay one, and a whole figure wears its underwear."""
    rgb = Image.open(io.BytesIO(png)).convert("RGB")
    if job["study"] == "sharp" or (job["sources"] and "/sharp/start/" in job["sources"][0].get("file", "")):
        from . import sharpen
        more = sharpen.strayed(np.asarray(Image.open(PICTURES / job["sources"][0]["file"]).convert("RGB")), np.asarray(rgb.resize((1024, 1024), Image.BILINEAR)))
        return f"skin drawn outside the limb, {100 * more:.1f} % of the picture" if more > .012 else ""
    if job["study"] == "whole":
        from . import whole
        there = whole.covered(np.asarray(rgb))
        return f"only {100 * there:.0f} % of the trunk is covered" if there < .9 else ""
    if job["study"] in ("two", "sheets"):  # the two-piece of the character sheets: chest and pelvis are covered, in a sheet wherever the clay is dark
        from ....playground.sheets import cover
        there = (cover.fields_covered(np.asarray(rgb), np.asarray(Image.open(PICTURES / job["cover"]).convert("L")) > 127, [tuple(b) for b in job["boxes"]]) if job.get("cover") else
                 cover.figure_covered(np.asarray(rgb)))
        bare = {k: round(v, 2) for k, v in there.items() if v < cover.LEAST}
        return f"not covered: {bare}" if bare else ""
    return ""


def one(job: dict, url: str, machine: str, resumed: bool = False) -> None:
    t0 = time.time()
    clip = job.get("kind") == "clip"
    pid = already_there(job, url) if resumed else None
    if not pid:
        names = []
        for src in job["sources"]:
            png = source_png(src, job["size"] if clip else None)
            n = f"s_{hashlib.sha256(png).hexdigest()[:16]}.png"
            r = requests.post(f"{url}/upload/image", files={"image": (n, png, "image/png")}, data={"overwrite": "true"}, timeout=(15, 180))
            r.raise_for_status()
            names.append(r.json()["name"])
        track = None
        if job.get("track"):
            wav = found(job["track"]).read_bytes()
            r = requests.post(f"{url}/upload/image", files={"image": (f"t_{hashlib.sha256(wav).hexdigest()[:16]}.wav", wav, "audio/wav")}, data={"overwrite": "true"}, timeout=(15, 180))
            r.raise_for_status()
            track = r.json()["name"]
        w, h = job["size"]
        r = requests.post(f"{url}/prompt", json={"prompt": clip_graph(job, names, track) if clip else text_graph(job, names) if "how" in job else edit_graph(job["prompt"], names, w, h, job["seed"], "p", job.get("hold"))}, timeout=(15, 60))
        if r.status_code != 200:
            raise RuntimeError(f"refused: {r.text[:300]}")
        pid = r.json()["prompt_id"]
    hist, silent = None, 0
    for i in range(4800 if clip else 900):
        time.sleep(PAUSE)
        try:
            r = requests.get(f"{url}/history/{pid}", timeout=(10, 30))
            hist, silent = r.json().get(pid) if r.ok else None, 0
            if not hist and i % 40 == 39 and pid not in json.dumps(requests.get(f"{url}/queue", timeout=(10, 30)).json()) and pid not in requests.get(f"{url}/history/{pid}", timeout=(10, 30)).text:
                raise RuntimeError("the picture program was started again and has forgotten this one")
        except requests.RequestException:
            silent += 1
            if silent % 40 == 0:  # a minute without an answer: the line is down or the program ended, which happens when a long film is too much for the machine's memory
                pods.revive(machine)
            continue
        if hist:
            break
    if not hist:
        raise RuntimeError("never finished")
    st = hist.get("status") or {}
    if st.get("status_str") != "success":
        raise RuntimeError("engine: " + str([m for m in st.get("messages", []) if m[0] == "execution_error"])[:500])
    took = {m[0]: m[1].get("timestamp") for m in st.get("messages", [])}
    gpu = round((took.get("execution_success", 0) - took.get("execution_start", 0)) / 1000, 1)
    if clip:
        return keep_clip(job, hist, url, machine, gpu, t0)
    im = next(i for o in hist["outputs"].values() for i in o.get("images", []))
    v = requests.get(f"{url}/view", params={"filename": im["filename"], "subfolder": im.get("subfolder", ""), "type": im.get("type", "output")}, timeout=(15, 240))
    v.raise_for_status()
    rel = f"{job.get('folder', job['person'])}/{job.get('file', job['name'])}.png"
    if why := refused(job, v.content):
        q.finish(job["name"], state="rejected", seconds=gpu, why=f"{why}; not saved")
        n = job.get("again", 0) + 1
        if n < 3:
            from . import ask
            q.add([{**{k: x for k, x in job.items() if k not in ("state", "machine", "sent", "seconds", "whole", "tries", "error", "added", "why")}, "name": f"{re.sub(r'_r[0-9]+$', '', job['name'])}_r{n}", "seed": ask.seed(job["name"], 50 + n), "again": n}])
        print(f"{time.strftime('%H:%M:%S')} REJECTED {job['name']}: {why}", flush=True)
        return
    (PICTURES / rel).parent.mkdir(parents=True, exist_ok=True)
    (PICTURES / rel).write_bytes(v.content)
    full = Image.open(io.BytesIO(v.content)).convert("RGB")
    half = rel.replace(".png", "_half.png")
    full.resize((full.width // 2, full.height // 2), Image.LANCZOS).save(PICTURES / half)
    seen = measure(np.asarray(full), job)
    picks = q.read(q.PICKS, {})
    q.record({"name": job["name"], "person": job["person"], "study": job["study"], "answers": job["answers"], "priority": job["priority"], "file": rel, "half": half, "size": list(full.size), "seed": job["seed"], "prompt": job["prompt"],
              "sources": [(picks[s["pick"]] if "pick" in s else s["file"]) + (f" part {s['part']}" if "part" in s else "") for s in job["sources"]], "machine": machine, "seconds": gpu, "made": time.strftime("%Y-%m-%d %H:%M:%S"), **({"how": job["how"]} if "how" in job else {}),
              **seen, "verdict": "not looked at yet", "checked": ""})
    q.finish(job["name"], state="made", seconds=gpu, whole=round(time.time() - t0, 1))
    print(f"{time.strftime('%H:%M:%S')} made {job['name']} on {machine} in {gpu:.0f} s ({len(v.content) / 1e6:.0f} MB) {seen.get('moved', '')} {seen.get('skin', '')}", flush=True)


def keep_clip(job: dict, hist: dict, url: str, machine: str, gpu: float, t0: float) -> None:
    out = next(i for o in hist["outputs"].values() for v in o.values() if isinstance(v, list) for i in v if isinstance(i, dict) and str(i.get("filename", "")).endswith((".mp4", ".mov", ".webm")))
    r = requests.get(f"{url}/view", params={"filename": out["filename"], "subfolder": out.get("subfolder", ""), "type": out.get("type", "output")}, timeout=(15, 300))
    r.raise_for_status()
    rel = f"{job['person']}/{job['name']}.mp4"
    (PICTURES / rel).write_bytes(r.content)
    info = json.loads(sp.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height,nb_frames,r_frame_rate,duration", "-of", "json", str(PICTURES / rel)], capture_output=True, text=True).stdout or "{}")
    seen = {s["codec_type"]: s for s in info.get("streams", [])}
    picks = q.read(q.PICKS, {})
    q.record({"name": job["name"], "person": job["person"], "study": job["study"], "answers": job["answers"], "kind": "clip", "priority": job["priority"], "file": rel, "size": job["size"], "frames": int(seen.get("video", {}).get("nb_frames") or 0),
              "frames_per_second": 24, "sound": "audio" in seen, "seed": job["seed"], "prompt": job["prompt"], "sources": [picks[s["pick"]] if "pick" in s else s["file"] for s in job["sources"]], "machine": machine, "seconds": gpu,
              "made": time.strftime("%Y-%m-%d %H:%M:%S"), "model": "MiniMax H3 video (fl2va, pruned int8), 20 steps", "verdict": "not looked at yet", "checked": ""})
    q.finish(job["name"], state="made", seconds=gpu, whole=round(time.time() - t0, 1))
    print(f"{time.strftime('%H:%M:%S')} made CLIP {job['name']} on {machine} in {gpu:.0f} s ({len(r.content) / 1e6:.0f} MB) {job['frames']} frames, sound {'audio' in seen}", flush=True)


LANES = 1 if "--one" in sys.argv else 2  # with --one nothing of ours waits on the machine while something of ours is drawn: for a machine that others draw on too
busy: dict[str, float] = {}
left: dict[str, list[dict]] = {}


clip_on: dict[str, bool] = {}


def lane(machine: str, k: int, gone: threading.Event) -> None:
    """Two lanes a machine, so that a still is always waiting while another is made. A clip takes many minutes, so nothing waits behind one:
    only the first lane takes clips and the second rests meanwhile. "clips": true in pods.json makes a machine prefer clips; any machine
    with the video model takes one when no still is left."""
    url = f"http://127.0.0.1:{pods.pods()[machine]['port']}"
    while not gone.is_set():
        old = left[machine].pop(0) if left.get(machine) else None
        me = pods.pods()[machine]
        kinds = ("still",) if k or not me.get("video") else ("clip", "still") if me.get("clips") else ("still", "clip")
        if k and not old and (clip_on.get(machine) or me.get("clips")):
            time.sleep(3)
            continue
        job = old or q.claim(machine, kinds)
        if not job:
            time.sleep(3)
            continue
        if job.get("kind") == "clip":
            clip_on[machine] = True
        busy[f"{machine} {k}"] = time.time() + 1e6
        try:
            one(job, url, machine, bool(old))
        except Exception as e:  # a lost line or a full card: put it back once, then give up on it
            tries = job.get("tries", 0) + 1
            q.finish(job["name"], state="new" if tries < 3 else "failed", tries=tries, error=str(e)[:400])
            print(f"{time.strftime('%H:%M:%S')} FAILED {job['name']} on {machine} (try {tries}): {str(e)[:300]}", flush=True)
            if "refused" not in str(e) and "engine" not in str(e):
                traceback.print_exc(limit=1)
            time.sleep(4)
        if job.get("kind") == "clip":
            clip_on[machine] = False
        busy[f"{machine} {k}"] = time.time()


def machine_thread(machine: str, idle: float) -> None:
    gone = threading.Event()
    line = pods.tunnel(machine)
    url = f"http://127.0.0.1:{pods.pods()[machine]['port']}"
    for _ in range(60):
        try:
            if requests.get(f"{url}/system_stats", timeout=4).ok:
                break
        except requests.RequestException:
            time.sleep(1)
    print(f"{time.strftime('%H:%M:%S')} {machine} takes work", flush=True)
    busy.update({f"{machine} {k}": time.time() for k in range(LANES)})
    last = lambda: max(busy[f"{machine} {k}"] for k in range(LANES))
    left[machine] = q.under_way(machine)
    if left[machine]:
        print(f"  {machine} already has {[j['name'] for j in left[machine]]}", flush=True)
    [threading.Thread(target=lane, args=(machine, k, gone), daemon=True).start() for k in range(LANES)]
    while True:
        time.sleep(5)
        p = pods.pods()[machine]
        if p.get("ended"):
            break
        if line.poll() is not None:
            print(f"{time.strftime('%H:%M:%S')} line to {machine} dropped, dialling again", flush=True)
            try:
                line = pods.tunnel(machine)
            except Exception as e:
                print("  ", e, flush=True)
        if p.get("release") or (time.time() - last() > idle * 60):
            if last() > time.time():
                gone.set()  # finish what is on it, take nothing new
                continue
            gone.set()
            print(f"{time.strftime('%H:%M:%S')} {machine} has nothing left to do", flush=True)
            pods.down(machine)
            break
    gone.set()
    line.terminate()


def dry() -> None:
    """Draw everything that can be drawn now with the stand-in. Nothing is rented, nothing costs anything."""
    from . import standin

    if WORKSPACE == (CRAFT / "workspace").resolve():
        raise SystemExit("not here: invented pictures would get among the real ones. Name another folder in THRUM_WORKSPACE")
    globals()["PAUSE"] = .02

    def work(url: str) -> None:
        while job := q.claim("stand-in", ("still", "clip")):
            try:
                one(job, url, "stand-in")
            except Exception as e:
                q.finish(job["name"], state="failed", error=str(e)[:400])
                traceback.print_exc()

    with standin.machine() as url:
        lanes = [threading.Thread(target=work, args=(url,)) for _ in range(4)]
        [w.start() for w in lanes]
        [w.join() for w in lanes]


def main() -> None:
    if "--dry" in sys.argv:
        return dry()
    idle = float(sys.argv[sys.argv.index("--idle-minutes") + 1]) if "--idle-minutes" in sys.argv else 6.0
    q.KEEP.mkdir(parents=True, exist_ok=True)
    alone = (q.KEEP / "run.lock").open("w")
    try:
        fcntl.flock(alone, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("a run is going already, and it takes up whatever is new by itself")
        return
    started: set[str] = set()
    while True:
        all_ = pods.pods()
        if started and all(p.get("ended") for p in all_.values()):
            print("all machines are back", flush=True)
            return
        for i, p in all_.items():
            if p["ready"] and i not in started and not p.get("ended"):
                started.add(i)
                threading.Thread(target=machine_thread, args=(i, idle), daemon=True).start()
        if (q.KEEP / "stop").exists():
            print("asked to stop", flush=True)
            return
        time.sleep(4)


if __name__ == "__main__":
    main()
