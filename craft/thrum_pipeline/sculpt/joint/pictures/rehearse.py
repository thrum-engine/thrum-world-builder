"""The whole way of steps.py for somebody who does not exist, in an empty folder, with a stand-in for the rented card: free, and in less than a minute. Do it after every change to these tools.

    rehearse <empty folder> [--keep-going]

The invented person is a posed body of the head and body model, rendered from ten sides in plain colours, with a few painted marks, a page of description, three made-up recordings and a made-up flat
skin. go.py says what comes next, as it would for a real person, and every command of steps.py runs in one process: what is free, what somebody has to look at, the choice that stands there as an
example, and the card. The stand-in gives every picture back as it was sent, so this says nothing about how good a drawing is, only that every tool finds what the one before it has left behind.

Two things are not allowed meanwhile and end the rehearsal: opening a file of the repository's own workspace, and any connection to another computer.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess as sp
import sys
import time
import traceback
import wave
from collections import Counter
from functools import cache
from importlib import import_module
from pathlib import Path

WHO, WS, TAG = "juna", "juna1", "v1"
WIDE, SIDE = 640, 448  # the ten views and the drawn pictures, in pixels; the real ones have 1664 and 4096
RECORD = {
    "frame": "female", "age": "34", "gender_presentation": "34-year-old Chilean woman", "ancestry_complexion": "light olive skin with warm undertones", "eyes": "hazel eyes", "hair_color": "dark brown", "hair_style": "loose, to the shoulders, parted in the middle",
    "face_structure": "oval face, soft jaw", "nose_lips": "straight nose, even lips", "distinctive_marks": "one small, flat, brown mole on the left cheek", "build": "average build", "name": "Juna"}


def fence() -> None:
    """From here on nothing of the real people is read, and nobody outside this computer is spoken to."""
    from . import CRAFT, WORKSPACE

    real = str((CRAFT / "workspace").resolve()) + os.sep

    @cache
    def kept_out(folder: str) -> bool:
        at = os.path.realpath(folder) + os.sep
        return at.startswith(real) and not at.startswith(f"{WORKSPACE}{os.sep}")

    def watch(event: str, args: tuple) -> None:
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            if kept_out(os.path.dirname(os.fsdecode(args[0]))):
                raise PermissionError(f"the rehearsal may not open {os.fsdecode(args[0])}")
        elif event == "socket.connect" and isinstance(args[1], tuple) and args[1][0] not in ("127.0.0.1", "::1"):
            raise PermissionError(f"the rehearsal may not talk to {args[1][0]}")

    sys.addaudithook(watch)


# ---------------------------------------------------------------- the invented person
def body(ws: Path) -> None:
    """Ten rendered views with masks, normals and cameras, and the body they were rendered from in the place of a fitted one."""
    import numpy as np
    import torch
    from PIL import Image

    from .. import synthetic
    from ..detail import Fine
    from ..expression_library import Places
    from ..fit import camera, pose_body, view_rotvec
    from ..model import VIEW_ORDER, Skin, View, barycentric, raster, to_world, vertex_normals

    skin = Skin()
    st = synthetic.make(ws, skin, heavy=0, seed=5, pose_jitter_deg=0, width=WIDE)
    (ws / TAG).mkdir(exist_ok=True), (ws / "views").mkdir(exist_ok=True)
    st.save(ws / TAG / "surface.npz")
    rest, joints = skin.rest(st.beta)
    np.save(ws / TAG / "detail_rest.npy", (Fine(skin).P @ (rest + st.offset).numpy().astype(np.float64)).astype(np.float32))

    # the eyeballs are not part of the skin, but a face finder needs them
    ad, r = skin.adapter, rest.numpy()
    eyes = np.flatnonzero((ad.vertex_groups["left_eye"] > .5) | (ad.vertex_groups["right_eye"] > .5))
    new = np.full(ad.num_vertices, -1)
    new[eyes] = np.arange(len(eyes))
    quads = new[ad.quads[np.isin(ad.quads, eyes).all(1)]]
    ball = skin.body.v_tmpl[eyes] + (st.beta @ skin.body.v_basis[skin.identity][:, eyes].reshape(len(skin.identity), -1)).view(-1, 3)
    turn, move = skin.transforms(joints, st.pose)
    h, middle = skin.joint["head"], torch.stack([joints[0, 0], joints[0, 1] - .12, joints[0, 2]])
    ball_posed = to_world(ball @ turn[h].T + move[h] - middle).numpy().astype(float)
    tris = np.vstack([skin.tris, len(r) + quads[:, [0, 1, 2]], len(r) + quads[:, [0, 2, 3]]])

    colour = np.tile(np.array([222, 184, 160.]), (len(r), 1))

    def paint(how_much: np.ndarray, rgb: tuple) -> None:
        m = np.clip(how_much, 0, 1)[:, None]
        colour[:] = colour * (1 - m) + np.array(rgb, float) * m

    paint(skin.groups["upper_lip"], (190, 95, 90)), paint(skin.groups["lower_lip"], (196, 100, 95))
    bones = lambda *names: (skin.lbs_w.numpy() * np.isin(skin.lbs_idx.numpy(), [skin.joint[n] for n in names])).sum(1)
    paint(bones("hips", "spine_1", "spine_2", "spine_3", "left_shoulder", "right_shoulder", "left_leg", "right_leg") > .5, (150, 150, 155))  # a plain grey vest and shorts to the knee
    full = np.zeros((ad.num_vertices, 3))
    full[skin.index], full[eyes] = r, ball.numpy()
    at = Places.find(skin).at
    for side in ("Left", "Right"):
        a, b, c = (full[at[f"brow{k}{side}"]] for k in ("In", "Mid", "Out"))
        line = np.vstack([a + (b - a) * np.linspace(0, 1, 12)[:, None], b + (c - b) * np.linspace(0, 1, 12)[:, None]])
        paint(.85 * np.clip(1.6 - np.linalg.norm(r[:, None] - line, axis=2).min(1) / .0035, 0, 1), (120, 85, 60))
    white = np.tile(np.array([238, 236, 232.]), (len(eyes), 1))
    white[ad.vertex_groups["irises"][eyes] > .5], white[ad.vertex_groups["pupils"][eyes] > .5] = (110, 95, 60), (15, 15, 18)
    colours = np.vstack([colour, white])

    seen = json.loads((ws / "cameras.json").read_text())
    for k, name in enumerate(VIEW_ORDER):
        c = seen[name]["camera"]
        view = View(name, WIDE, WIDE * 3 // 2, None, None, None, None, None, None, c["azimuth_deg"], c["elevation_deg"], c["ortho_scale_m"])
        v = np.vstack([pose_body(skin, st, rest + st.offset, joints, view_rotvec(skin, st, k))[0].numpy().astype(float), ball_posed])
        right, up, back, ppm, cx, cy = (x.numpy().astype(float) if x.ndim else float(x) for x in camera(st, view, k))
        shot, (hit, _) = raster(v, tris, right, up, back, ppm, cx, cy, view.width, view.height)
        y, x = np.nonzero(hit >= 0)
        inside = barycentric(shot, v, tris, hit[y, x], np.stack([x, y], 1).astype(float))
        blend = lambda values: np.einsum("ik,ikj->ij", inside, values[tris[hit[y, x]]])
        lamp = .35 * up + .25 * right + back
        light = .45 + .55 * np.clip(blend(vertex_normals(torch.as_tensor(v), torch.as_tensor(tris.astype(np.int64))).numpy()) @ lamp / np.linalg.norm(lamp), 0, 1)
        im = np.full((view.height, view.width, 3), 250.)
        im[y, x] = blend(colours) * light[:, None]
        Image.fromarray(im.clip(0, 255).astype(np.uint8)).save(ws / "views" / f"{name}.png")


def record(home: Path, front: Path) -> None:
    (home / "refs").mkdir(parents=True)
    (home / "project.json").write_text(json.dumps({"dna": RECORD}))
    (home / "refs/casting_studio_grey_front.png").write_bytes(front.read_bytes())


def recordings(say: Path) -> None:
    """She says a line, she says one while she laughs, somebody says one to her and she only breathes, and one film with both voices."""
    import numpy as np

    say.mkdir(parents=True)

    def save(name: str, frames: int, told: dict) -> None:
        n, rate = round(frames / 24 * 24000), 24000
        x = (np.sin(np.arange(n) * .06) * 6000 * (np.sin(np.arange(n) / rate * 9) > 0)).astype(np.int16)
        with wave.open(str(say / f"{name}.wav"), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(rate)
            w.writeframes(x.tobytes())
        (say / f"{name}.json").write_text(json.dumps({"name": name, "before": .5, "frames": frames, **told}))

    sounds = [[".", 0, .3, 0], ["M", .3, .4, 0], ["AY", .4, .7, 0], ["B", .7, .8, 0], ["OW", .8, 1.2, 0], ["F", 1.2, 1.3, 0], [".", 1.3, 2.5, 0]]
    save(f"{WHO}_say_tea", 90, {"take": {"mood": "Calm", "text": "My boat is full of tea.", "sounds": sounds}})
    save(f"{WHO}_say_goose", 90, {"take": {"mood": "Laughing", "text": "Ha ha! A goose, a real goose!", "sounds": sounds, "laughs": [[.3, .8]]}})
    save(f"{WHO}_hear_boat_quiet", 107, {"quiet": True, "parts": [{"who": "other", "line": "boat", "from": 0, "to": 3.5}]})
    save(f"{WHO}_hear_shop", 141, {"parts": [{"who": "other", "line": "shop", "from": 0, "to": 2.2}, {"who": WHO, "line": "tea", "from": 2.6, "to": 5.0}]})


def flat_skin(at: Path) -> None:
    """What the wrap would have laid out: skin with freckles, two holes for the eyes, a gap that nobody has seen, and how large a pixel is."""
    import cv2
    import numpy as np

    n, rng = 1024, np.random.default_rng(3)
    y, x = np.mgrid[:n, :n]
    skin = np.array([214, 178, 160.]) + 5 * np.sin(x / 90)[..., None] + rng.normal(0, 2, (n, n, 1))
    for cx, cy, r in np.c_[rng.uniform(80, n - 80, (90, 2)), rng.uniform(1.6, 4, 90)]:
        near = np.s_[int(cy) - 20:int(cy) + 21, int(cx) - 20:int(cx) + 21]
        skin[near] -= np.array([26, 38, 48.]) * np.exp(-((x[near] - cx) ** 2 + (y[near] - cy) ** 2) / (2 * r * r))[..., None]
    sheet = np.full((n, n), 255, np.uint8)
    for cx in (380, 640):
        cv2.ellipse(sheet, (cx, 420), (50, 26), 0, 0, 360, 0, -1)
    trust = sheet.copy()
    trust[700:760, 200:600] = 0
    at.mkdir(parents=True)
    cv2.imwrite(str(at / "flat.png"), skin.clip(0, 255).astype(np.uint8)[..., ::-1])
    cv2.imwrite(str(at / "trust.png"), trust), cv2.imwrite(str(at / "sheet.png"), sheet)
    np.save(at / "mm.npy", np.full((512, 512), .30, np.float32))


# ---------------------------------------------------------------- the way
def call(line: str) -> None:
    """One command of the table, in this process."""
    tool, *args = shlex.split(line)
    if tool == "pods":
        return
    if tool == "run":
        args = ["--dry"]
    if tool == "people" and args[0] == "show":  # somebody reads the words over
        from . import PICTURES
        f = PICTURES / WHO / "words.json"
        f.write_text(json.dumps(json.loads(f.read_text()) | {"read_over": True, "hairy": True}))
    sys.argv = [tool, *args]
    try:
        import_module(f"{__package__}.{tool}").main()
    except SystemExit as e:
        if e.code:
            raise RuntimeError(f"{tool} ended with {e.code}") from None


# What the sculpt, the wrap, the skin, the hair, the mouth and the expressions read from a person's folder
READ_LATER = ("words.json", "refs/refs.json", "parts/parts.json", "head/index.json", "head/bald_front.png", "head/bald_back.png", "head/hair_front.png", "head/only_back.png", "sharp/index.json", "sharp/left_hand_front.png",
              "sharp/left_foot_front_mask.png", "master/dressed_full.png", "master/head.png", "master/second/index.json", "master/second/face.png", "master/second/face_pigment.png", "master/second/face_west.png", "master/second/face_west_pigment.png", "master/second/neck.png", "master/second/upper_arm_right_back.png",
              "master/inner/index.json", "master/inner/leg_left.png", "flat/head.png", "flat/head_pigment.png", "{who}_neutral.png", "{who}_eye_macro_open.png", "{who}_say_tea.mp4", "{who}_hear_boat_quiet.mp4", "{who}_hear_shop.mp4", "{who}_clip_laugh_in.mp4", "{who}_turn_smile.mp4",
              "hands/left_hand_half_front.png", "hands/left_hand_fist_thumb.png", "hands/smile_front.png")


def missing(pictures: Path) -> list[str]:
    return [n for n in (t.format(who=WHO) for t in READ_LATER) if not (pictures / WHO / n).is_file()]


def walk(keep_going: bool) -> int:
    from .. import detail, model
    from . import JOINT, PICTURES, PLAYGROUND, WORKSPACE, go, steps
    from . import queue_ as q

    fence()
    clock, wrong = time.time(), []
    model.Skin, detail.Fine = cache(model.Skin), cache(detail.Fine)  # every tool loads the body model for itself; here one is enough
    body(JOINT / WS), record(PLAYGROUND / f"cohort_{WHO}", JOINT / WS / "views/front.png"), recordings(WORKSPACE / "studies/speech/say")
    print(f"{time.time() - clock:5.1f} s  the invented person", flush=True)
    names, ran, stops = {"pictures": WHO, "ws": WS, "tag": TAG}, [], Counter()

    def every(line: str) -> list[str]:
        """The commands that a line of the table stands for."""
        if " judge " in line:  # every film is looked at
            return [f'talk {WHO} judge {film} "good: as it was sent"' for film in go.Seen(WHO).films]
        return go.each_film(line.format(**names), WHO)

    while (up := go.next_up(names))[0] != "done":
        why, some = up
        stops[why] += 1
        if why == "wait":
            if stops[why] > 1:
                wrong.append(f"waits for {', '.join(some[0].needs)}")
                break
            flat_skin(JOINT / WS / TAG / "wrap")
            continue
        for step in some:
            if step in ran and not step.paid:
                wrong.append(f"has run, but go.py does not see that it left {', '.join(step.leaves)}")
                break
            ran.append(step)
            for line in (c for s in step.sheet + step.run for c in every(s)):
                t = time.time()
                try:
                    call(line)
                except Exception as e:
                    traceback.print_exc()
                    wrong.append(f"{line.split()[0]}: {e}")
                    if not keep_going:
                        print("STOPPED at", line, flush=True)
                        return 1
                print(f"{time.time() - t:5.1f} s  {line[:150]}", flush=True)
        if wrong:
            break
    wrong += [f"never came up: {s.what[:90]}" for way in steps.WAY.values() for s in way if s not in ran]
    print(f"\nIn between go.py stopped {stops['choose']} times for somebody to choose, {stops['card']} times for a card and {stops['wait']} time for the wrap", flush=True)
    jobs = q.read(q.JOBS, {})
    states, films = Counter(j["state"] for j in jobs.values()), sum(j.get("kind") == "clip" for j in jobs.values())
    left = [n for n, j in jobs.items() if j["state"] != "made"]
    print(f"\n{len(jobs) - films} pictures and {films} films asked for: {dict(states)}; {time.time() - clock:.0f} s in all")
    wrong += [f"not made: {n} ({jobs[n]['state']}) {jobs[n].get('error', '')}" for n in left] + [f"not there: {n}" for n in missing(PICTURES)]
    print("\n".join(wrong) or "every step ran, every picture and film was made, and everything that is read later is there", flush=True)
    return 1 if wrong else 0


def main() -> None:
    folder = Path(next(a for a in sys.argv[1:] if not a.startswith("--"))).resolve()
    here = folder / "workspace"
    if os.environ.get("THRUM_WORKSPACE") == str(here):
        raise SystemExit(walk("--keep-going" in sys.argv))
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"{folder} is not empty")
    here.mkdir(parents=True)
    # where the workspace is and how large a picture is are read once, when the package is loaded: so once more, with both of them set. One thread for each library: for work
    # in such small pieces more of them take half as long again
    env = os.environ | {"THRUM_WORKSPACE": str(here), "THRUM_PICTURE_SIDE": str(SIDE), "THRUM_OFFLINE": "1", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "PYTHONPATH": os.pathsep.join(filter(None, [str(Path(__file__).resolve().parents[4]), os.environ.get("PYTHONPATH")]))}
    raise SystemExit(sp.run([sys.executable, "-W", "ignore", "-m", re.sub(r"\.rehearse$", "", __spec__.name) + ".rehearse", *sys.argv[1:]], cwd=folder, env=env).returncode)


if __name__ == "__main__":
    main()
