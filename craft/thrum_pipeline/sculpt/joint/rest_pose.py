"""How a person's face rests, read from their own portrait: how wide the eyes are, where the brows lie, how the lips are closed. And how far their eyes
narrow and their brows go in every mood they have a photograph of.

    python -m thrum_pipeline.sculpt.joint.rest_pose ciara-v8 [--photo head]

The sculpt comes from other pictures than the portrait, and a face never rests the same way twice. So the finished page (web/lab/beside.html, which has to be
served on port 5173) shows the person through the portrait's own camera and in its light, a face finder measures both pictures, and every movement in MOVES is
tried once to see what it does to these distances. The mix that brings them nearest to the portrait goes into web/public/lab/expressions/<id>/rest.json.
It is held small: no part of the face goes further than relaxed skin does (the numbers in MOVES). What it cannot reach is printed and belongs to the sculpt.

Then the same for lids and brows in every mood, each held in front of its own photograph: the page shows an eye through lashes and a finished lid, which the
fit of the shapes (folds.py) does not know, and half a millimetre decides whether the eyes laugh along. It keeps the cameras for that in folds/<id>.npz.

Needs the finished person (skin, eyes, mouth, hair) and the portrait's camera from portrait.py. The finder judges photograph and page alike, so its own habits
cancel out. A minute and a half and 3 GB.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import lsq_linear

from ...contract import ROOT
from .viewer_page import beside

LAB = ROOT / "web" / "public" / "lab" / "expressions"
FOLDS = ROOT / "workspace" / "studies" / "expressions" / "folds"
PAGE = beside()
HIGH = 900  # pixels, both pictures

# Single movements a resting face is made of, with the most that any skin may go, in mm, and whether the opposite makes sense too. Left and right: her own.
# None that shows a muscle at work: with ChinUp in the list the lips fitted a little better, but the chin bunched up.
MOVES = {
    **{f"LidWide{s}": (1.2, True) for s in ("Left", "Right")},
    **{f"BrowInnerUp{s}": (1.5, True) for s in ("Left", "Right")},
    **{f"BrowOuterUp{s}": (1.5, True) for s in ("Left", "Right")},
    "LipsIn": (1.5, True),  # less than nothing: the lips roll out
    "LipsForward": (1.5, True),
    "UpperLipUp": (1.5, True),
    "LowerLipDown": (1.5, True),
    "CornerUp": (1.0, True),
    "CornerIn": (1.0, True),
    "JawOpen": (1.5, False),
}
PAIRS = ("CornerUp", "CornerIn")
# The same for lids and brows in a mood. The lower lid has a say of its own here: it rises in a smile that reaches the eyes.
TRIM = {f"{n}{s}": 1.5 for s in ("Left", "Right") for n in ("LidWide", "LidTight", "BrowInnerUp", "BrowOuterUp", "BrowDown")}
SHY = 0.45  # how much the full use of one movement has to gain, in units of the table below
STILL = 0.3  # mm that chin and jaw line may move at most: a face that rests otherwise is still as long as it was
WORSE = 0.15  # mm by which a distance may end up further from the portrait than it was. More, and it is asked for more firmly; if that does not help, the lips stay as sculpted
GIVE_UP = 1.5  # units off from which a distance begins to lose its say
EVEN = 1.5  # and how much more for doing it on one side only: a resting face is nearly even, and the finder lets one eye speak for the other

# Distances that make a resting face, by the face finder's point numbers, and how many mm off count as one. "right" is her right, on the left of the picture.
# Points that only the sculpt decides (skull, nose, jaw) are not asked for.
SKULL = [10, 234, 454, 127, 356, 168, 6, 195, 4, 98, 327, 133, 362, 33, 263]


def distances(p: np.ndarray) -> dict[str, tuple[float, float]]:
    """name: (mm, how many mm off count as one)"""
    gap = lambda *pairs: float(np.mean([np.linalg.norm(p[i] - p[j]) for i, j in pairs]))

    def above(points, a, b):  # how high points lie over the line from a to b
        way = (p[b] - p[a]) / np.linalg.norm(p[b] - p[a])
        up = np.array([way[1], -way[0]]) * np.sign(way[0])
        return float(np.mean([(p[k] - p[a]) @ up for k in points]))

    line = (p[13] + p[14]) / 2
    out = {}
    for side, eye, corners, brow in (("right", ((160, 144), (159, 145), (158, 153)), (33, 133), ((107, 55), (105, 52), (70, 46))), ("left", ((387, 373), (386, 374), (385, 380)), (263, 362), ((336, 285), (334, 282), (300, 276)))):
        out[f"eye opening {side}"] = gap(eye[1]), 0.25
        out[f"eye opening {side}, rest of it"] = gap(eye[0], eye[2]), 0.35
        for name, points in zip(("inner", "middle", "outer"), brow):
            out[f"brow {side}, {name}"] = above(points, *corners), 0.8
    out["lips open"] = gap((13, 14)), 0.25
    out["mouth width"] = gap((61, 291)), 1.0
    out["nose to mouth"] = float(np.linalg.norm(line - p[2])), 1.0
    return out


def lids_and_brows(p: np.ndarray) -> dict[str, tuple[float, float]]:
    """Both lids and three places of each brow, in mm over the line between the corners of that eye."""
    out = {}
    for side, corners, upper, lower, brow in (("right", (33, 133), (160, 159, 158), (144, 145, 153), ((107, 55), (105, 52), (70, 46))), ("left", (263, 362), (387, 386, 385), (373, 374, 380), ((336, 285), (334, 282), (300, 276)))):
        a, b = p[corners[0]], p[corners[1]]
        way = (b - a) / np.linalg.norm(b - a)
        up = np.array([way[1], -way[0]]) * np.sign(way[0])
        over = lambda ids: float(np.mean([(p[k] - a) @ up for k in ids]))
        out[f"upper lid {side}"], out[f"lower lid {side}"] = (over(upper), 0.25), (over(lower), 0.25)
        for name, points in zip(("inner", "middle", "outer"), brow):
            out[f"brow {side}, {name}"] = over(points), 0.6
    return out


def lids(rgb: np.ndarray, middles: np.ndarray, turn: np.ndarray, place: np.ndarray, focal: float, centre: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Upper and lower lid of her right eye and of her left (eye, 2), and how high the pupils stand (eye), in mm over the middles of the eyeballs, by their colour:
    the finder guesses narrow eyes wherever somebody smiles. nan where a lid is not seen well enough."""
    from .film_reader import PLACES
    from .replay import eyes_of

    _, pupils, edges = eyes_of(rgb, middles, turn, place, focal, centre)
    out = np.full((2, 2), np.nan)
    for s in (0, 1):
        for g in (0, 1):
            ok = np.isfinite(edges[s, :, g])
            if ok.sum() > 3 and np.ptp(PLACES[ok]) > 7:
                out[s, g] = np.polyval(np.polyfit(PLACES[ok], edges[s, ok, g], 2), PLACES[1:-1]).mean()
    return out, pupils[:, 1]


def path(score: np.ndarray, step: float, stiff: float = 1.2) -> np.ndarray:
    """The best way through a table from its first column to its last that never jumps: a row for each column. step: mm between rows."""
    off = np.arange(len(score)) * step
    jump = np.minimum(np.abs(off[:, None] - off[None]), 3)
    best, came = score[:, 0].copy(), []
    for t in range(1, score.shape[1]):
        way = best[None] - stiff * jump**2 - 0.02 * jump
        came.append(way.argmax(1))
        best = way.max(1) + score[:, t]
    rows = [int(best.argmax())]
    for back in reversed(came):
        rows.append(int(back[rows[-1]]))
    return np.convolve(np.pad(np.array(rows[::-1], float), 1, "edge"), [0.25, 0.5, 0.25], "valid")


def lips(rgb: np.ndarray, p: np.ndarray, mm: float) -> tuple[dict[str, tuple[float, float]], np.ndarray]:
    """Lips by the picture itself, because the finder only guesses at them: the dark line where they meet, and the two edges of the red. p in pixels."""
    a, b = p[61], p[291]
    way = (b - a) / np.linalg.norm(b - a)
    down, wide = np.array([-way[1], way[0]]), np.linalg.norm(b - a)
    t, off = np.linspace(0.04, 0.96, 93), np.arange(-16, 16.01, 0.1)
    at = (a + t[None, :, None] * wide * way + (off / mm)[:, None, None] * down).astype(np.float32)
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 0.2 / mm).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    light, red = (cv2.remap(lab[..., k], at[..., 0], at[..., 1], cv2.INTER_CUBIC) for k in (0, 1))
    where = lambda ids: np.interp(t, *(lambda q: (q @ way / wide, q @ down * mm))(p[ids] - a))
    near = lambda score, line, reach: np.where(np.abs(off[:, None] - line) < reach, score, -9)
    blur = lambda x, w: cv2.GaussianBlur(x, (1, 0) if w == 0 else (0, 0), sigmaX=1.0, sigmaY=w / 0.1)
    dark = np.log(np.maximum(blur(light, 1.8), 1)) - np.log(np.maximum(blur(light, 0.15), 1))
    seam = off[0] + 0.1 * path(near(6 * dark, where([61, 78, 81, 13, 311, 308, 291]), 4), 0.1)
    rise = np.gradient(blur(red, 0.5), 0.1, axis=0) / 4
    top = off[0] + 0.1 * path(near(rise, np.minimum(where([61, 40, 37, 0, 267, 270, 291]), seam - 1.5), 3), 0.1)
    low = off[0] + 0.1 * path(near(-rise, np.maximum(where([61, 91, 84, 17, 314, 321, 291]), seam + 1.5), 3.5), 0.1)
    get = lambda line, k: float(np.interp(k, t, line))
    ends = (get(seam, 0.08) + get(seam, 0.92)) / 2
    out = {f"line between the lips, {name}": (ends - np.mean([get(seam, k) for k in ks]), 0.3) for name, ks in (("middle", (0.46, 0.5, 0.54)), ("beside it", (0.34, 0.66)), ("near the corners", (0.2, 0.8)))}
    for name, line in (("upper lip", top), ("lower lip", low)):
        out[name] = abs(np.mean([get(line, k) - get(seam, k) for k in (0.46, 0.5, 0.54)])), 0.35
        out[f"{name}, sides"] = abs(np.mean([get(line, k) - get(seam, k) for k in (0.3, 0.7)])), 0.4
    lines = np.stack([a + t[:, None] * wide * way + (line / mm)[:, None] * down for line in (seam, top, low)])
    return out, lines


class Finder:
    """MediaPipe's 478 face points, each the mean over a few shifted and scaled copies, because a single reading trembles by a third of a millimetre."""

    few = False  # three copies instead of nine, for films

    def __init__(self) -> None:
        import mediapipe as mp

        v = mp.tasks.vision
        self.mp = mp
        self.net = v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT / ".cache" / "face_landmarker.task")), num_faces=1, min_face_detection_confidence=0.2))

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        im, out = Image.fromarray(rgb), []
        for k, dx, dy in ((1, 0, 0), (1, 3, 1), (1, -2, 3), (1, 1, -3), (1, -3, -2), (0.96, 5, 4), (1.04, -4, 2), (0.98, -5, -5), (1.02, 4, -4))[: 3 if self.few else 9]:
            a = im.transform((w, h), Image.AFFINE, (1 / k, 0, -dx / k, 0, 1 / k, -dy / k), Image.BICUBIC, fillcolor=tuple(int(c) for c in rgb[2, 2]))
            got = self.net.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.asarray(a).copy())).face_landmarks
            if got:
                out.append((np.array([(q.x * w, q.y * h) for q in got[0]]) - [dx, dy]) / k)
        if not out:
            raise SystemExit("[rest] no face found")
        return np.median(out, 0)


class Page:
    """The finished person beside the portrait, without a window."""

    def __init__(self, who: str, photo: str) -> None:
        from playwright.sync_api import sync_playwright

        exe = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)
        self.play = sync_playwright().start()
        self.browser = self.play.chromium.launch(headless=True, executable_path=str(exe) if exe else None, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--disable-background-timer-throttling"])
        self.page = self.browser.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
        self.said: list[str] = []
        self.page.on("pageerror", lambda e: self.said.append(str(e)[:300]))
        self.page.on("console", lambda m: self.said.append(m.text[:300]) if m.type == "error" else None)
        if trial := os.environ.get("TRY"):  # files to look at before they go live: a folder laid out like web/public
            here = Path(trial).resolve()
            find = lambda url: here / url.split("?")[0].split("/", 3)[-1]
            self.page.route(lambda url: find(url).is_file(), lambda route: route.fulfill(path=str(find(route.request.url))))
        self.page.goto(f"{PAGE}?c={who}&photo={photo}&light=Photograph&high={HIGH}&keep=1", wait_until="domcontentloaded")
        self.page.wait_for_function("window.beside&&document.title.endsWith('beside the photograph')", timeout=240_000)
        self.page.evaluate("()=>{beside.hold(true);beside.stage.portrait=true}")
        self.off = self.page.evaluate("()=>[...beside.features.list.values()].filter(f=>f.state!=='on').map(f=>f.topic+' '+(f.note||f.state))")

    def grab(self, which: str) -> np.ndarray:
        url = self.page.evaluate(f"()=>beside.pair({HIGH}).{which}.toDataURL('image/jpeg',.96)")
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGB"))

    def rest(self, shapes: dict[str, float], seconds: float = 0.2) -> np.ndarray:
        self.page.evaluate("([s,t])=>{beside.stage.others.expressions.rest(s);beside.settle(t)}", [halves(shapes), seconds])
        return self.grab("ours")

    def sit(self, lamp: str, turn: np.ndarray, place: np.ndarray, focal: float, size: float, box: np.ndarray, mood: str | None) -> None:
        """Hold a mood in front of the camera of its own photograph, in the light of the photograph called lamp, without the long hair."""
        x, y, half = box / size
        camera = {"position": (-turn.T @ place).tolist(), "right": turn[0].tolist(), "up": (-turn[1]).tolist(), "back": (-turn[2]).tolist(), "fov_y_deg": float(np.degrees(2 * np.arctan(size / 2 / focal))),
                  "aspect": 1.0, "window": [float(x - half), float(y - half), float(2 * half), float(2 * half)], "lens_mm": 0, "metres_away": float(place[2]), "face_mm": [0, 0]}
        self.page.evaluate(
            """async([lamp,camera,mood])=>{
              beside.book.mood={...beside.book[lamp],camera,pupils:null,bald:true};beside.stage.others.expressions.hold(mood?{[mood]:1}:null)
              await beside.show('mood');beside.hold(true)
              beside.features.list.get('hair')?.part?.long?.show?.(false);beside.settle(.1)
            }""",
            [lamp, camera, mood],
        )

    def trim(self, moods: dict[str, dict[str, float]], seconds: float = 0.2) -> np.ndarray:
        self.page.evaluate("([m,t])=>{beside.stage.others.expressions.trim(m);beside.settle(t)}", [moods, seconds])
        return self.grab("ours")

    def reach(self, names: list[str]) -> list[float]:
        """How far, in mm, the skin goes that each movement at full strength moves most."""
        return self.page.evaluate(
            """names=>{
              const x=beside.stage.others.expressions,{face}=x,all=face.space.face,at=()=>{beside.settle(.05);const out=new Float32Array(3*all.length);all.forEach((v,i)=>{const d=[0,0,0];face.at(v,d);out.set(d,3*i)});return out}
              x.rest({});const was=at()
              return names.map(set=>{x.rest(set);const now=at(),far=[];for(let i=0;i<all.length;i++)far.push(Math.hypot(now[3*i]-was[3*i],now[3*i+1]-was[3*i+1],now[3*i+2]-was[3*i+2]));far.sort((a,b)=>b-a);return 1000*far[20]})
            }""",
            [halves({n: 1.0}) for n in names],
        )

    def carries(self, sets: list[dict[str, float]]) -> np.ndarray:
        """Where chin and jaw line go with each of these mixes, in mm: (mix, 4, 3) for the tip of the chin, its front, and the jaw on her left and right."""
        return np.array(
            self.page.evaluate(
                """sets=>{
                  const x=beside.stage.others.expressions,{face}=x,all=face.space.face,R=face.rest,m=['left','right'].map(s=>face.own.about.eyes[s].centre),eye=m[0].map((v,k)=>(v+m[1][k])/2),half=Math.abs(m[0][0]-m[1][0])/2
                  // in half eye distances from the middle of the eyes: the chin lies 3.2 to 3.9 below, the jaw line beside it
                  const spots=[[],[],[],[]];let low=0;for(const v of all){const X=Math.abs(R[4*v]-eye[0])/half,Y=(R[4*v+1]-eye[1])/half,Z=(R[4*v+2]-eye[2])/half;if(X<.25&&Z>-.6)low=Math.min(low,Y)}
                  for(const v of all){const X=(R[4*v]-eye[0])/half,Y=(R[4*v+1]-eye[1])/half,Z=(R[4*v+2]-eye[2])/half;if(Z<-1.4)continue
                    if(Math.abs(X)<.35&&Y<low+.18&&Z>-.6)spots[0].push(v);else if(Math.abs(X)<.35&&Y<low+.6&&Z>-.2)spots[1].push(v);else if(Math.abs(X)>.8&&Math.abs(X)<1.7&&Y<low+.9&&Y>low-.1)spots[X>0?2:3].push(v)}
                  const at=()=>{beside.settle(.05);return spots.map(s=>{const o=[0,0,0],d=[0,0,0];for(const v of s){face.at(v,d);for(let k=0;k<3;k++)o[k]+=1000*d[k]/s.length}return o})}
                  x.rest({});const was=at()
                  return sets.map(q=>{x.rest(q);return at().map((o,i)=>o.map((v,k)=>v-was[i][k]))})
                }""",
                [halves(q) for q in sets],
            )
        )

    def middles(self) -> np.ndarray:
        """The middles of the eyeballs in the resting body, the right eye first."""
        at = np.array(self.page.evaluate("()=>beside.stage.others.eyes.forms.map(e=>e.centre)"), float)
        return at[np.argsort(at[:, 0])]

    def close(self) -> None:
        self.browser.close()
        self.play.stop()


def halves(shapes: dict[str, float]) -> dict[str, float]:
    """The same with the names the page knows: a pair as its two sides."""
    return {k: v for n, w in shapes.items() for k, v in (((f"{n}Left", w), (f"{n}Right", w)) if n in PAIRS else ((n, w),))}


def onto(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Points q laid over points p by what never moves in a face."""
    a, b = p[SKULL], q[SKULL]
    ma, mb = a.mean(0), b.mean(0)
    u, s, vt = np.linalg.svd((b - mb).T @ (a - ma))
    turn = u @ np.diag([1, np.sign(np.linalg.det(u @ vt))]) @ vt
    size = float((s * [1, np.sign(np.linalg.det(u @ vt))]).sum() / ((b - mb) ** 2).sum())
    return (q - mb) @ turn * size + ma


def nearest(J: np.ndarray, want: np.ndarray, was: np.ndarray, hold: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """The mix of movements that comes nearest. want: what is still missing with the mix was, in units. A distance that no movement reaches (a lip painted too tall,
    a nose too long) counts less the further off it stays, so that it does not bend the rest."""
    w = was
    for _ in range(8):
        say = 1 / np.sqrt(1 + ((want - J @ (w - was)) / GIVE_UP) ** 2)
        A, b = np.vstack([J * say[:, None], hold]), np.concatenate([say * (want + J @ was), np.zeros(len(hold))])
        w = lsq_linear(A, b, bounds=(low, high)).x
    return w


def cost(miss: np.ndarray, w: np.ndarray, hold: np.ndarray) -> float:
    return float((GIVE_UP**2 * np.log1p((miss / GIVE_UP) ** 2)).sum() + ((hold @ w) ** 2).sum())


def closer(see, J: np.ndarray, goal: np.ndarray, start: np.ndarray, unit: np.ndarray, hold: np.ndarray, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray | None, np.ndarray, int]:
    """The mix of movements that brings the page nearest to the photograph, by looking again after every step. see(mix) gives the distances the page then shows.
    A mix that leaves any one distance further off than it was is asked again, more firmly, and if that does not help there is none: mix or nothing, distances, the worst one."""
    u = unit.copy()
    for _ in range(5):
        w, now, best = np.zeros(J.shape[1]), start, None
        for _ in range(3):
            w = nearest(J / u[:, None], (goal - now) / u, w, hold, low, high)
            now = see(w)
            c = cost((now - goal) / u, w, hold)
            if best is not None and c > best[0] - 0.05:
                break
            best = (c, w, now)
        _, w, now = best
        worse = np.abs(now - goal) - np.abs(start - goal)
        if worse.max() <= WORSE and np.square((now - goal) / unit).mean() < np.square((start - goal) / unit).mean():
            return w, now, int(worse.argmax())
        u[worse > WORSE] /= 2
    return None, start, int(worse.argmax())


def shy(moves: list[str], even: float) -> np.ndarray:
    """What it costs to use the movements, and to use one on one side only."""
    hold = [SHY * np.eye(len(moves))]
    for k, m in enumerate(moves):
        if m.endswith("Left"):
            row = np.zeros((1, len(moves)))
            row[0, k], row[0, moves.index(m[:-4] + "Right")] = even, -even
            hold.append(row)
    return np.vstack(hold)


def moods(who: str, page: Page, finder: Finder, resting: dict[str, float], lamp: str, keep: Path | None, log=print) -> tuple[dict, dict]:
    """Lids and brows of every mood that has a photograph: {mood: {movement: how much}}, and {mood: {distance: [photograph, before, after]}} in mm."""
    file = FOLDS / f"{who}.npz"
    f = dict(np.load(file)) if file.exists() else {}
    if "turn" not in f:
        log(f"[rest] no photographs of moods for {who}")
        return {}, {}
    size, names = float(f["size"][0]), ["calm", *(str(m) for m in f["moods"])]
    page.rest(resting)
    moves = list(TRIM)
    most = np.array([TRIM[m] for m in moves]) / np.maximum(page.reach(moves), 1e-3)
    page.rest(resting)
    hold, J, out, book = shy(moves, 0.5 * EVEN), None, {}, {}
    names_of = unit = None
    rows, middles, higher = [], page.middles(), None
    for i, mood in enumerate(names):
        x, y, half = f["box"][i]
        picture = Image.open(ROOT / str(f["files"][i])).convert("RGB")
        k = picture.width / size
        photograph = np.asarray(picture.crop([round(k * v) for v in (x - half, y - half, x + half, y + half)]).resize((HIGH, HIGH), Image.LANCZOS))
        mm = 1e3 * float(f["place"][i][2]) / float(f["focal"]) * 2 * half / HIGH  # near enough: both pictures are measured with it
        p = finder(photograph) * mm
        want = lids_and_brows(p)
        names_of, unit = list(want), np.array([u for _, u in want.values()])
        goal = np.array([v for v, _ in want.values()])
        by_finder = lambda rgb: np.array([v for v, _ in lids_and_brows(onto(p, finder(rgb) * mm)).values()])
        page.trim({})
        page.sit(lamp, f["turn"][i], f["place"][i], float(f["focal"]), size, f["box"][i], None if mood == "calm" else mood)
        # The lids by their colour. How high an eye stands in the photograph of a mood is only known to a millimetre, because brows and cheeks that move tilt
        # the head that was fitted. But she looks into the lens, so the pupil says it: in every mood it stands to ours as it does in the resting face.
        zoom = HIGH / (2 * half)
        look = lambda rgb: lids(rgb, middles, f["turn"][i], f["place"][i], float(f["focal"]) * zoom, (size / 2 - np.array([x - half, y - half])) * zoom)
        (seen, high), (ours, stands) = look(photograph), look(page.trim({}, 0.6))
        by_colour = np.isfinite(seen) & np.isfinite(ours)
        off_by = high - stands
        higher = off_by if higher is None else higher
        seen = seen - np.nan_to_num(np.nanmean(off_by - higher))
        which = [(n, s, g) for s, side in enumerate(("right", "left")) for g, n in enumerate((f"upper lid {side}", f"lower lid {side}")) if by_colour[s, g]]
        for n, s, g in which:
            goal[names_of.index(n)] = seen[s, g]

        def measure(rgb):
            out, now = by_finder(rgb), look(rgb)[0]
            for n, s, g in which:
                out[names_of.index(n)] = now[s, g] if np.isfinite(now[s, g]) else seen[s, g]
            return out

        if J is None:  # what each movement does, tried on the calm face, once each way
            see = lambda extra: measure(page.rest({**resting, **{n: resting.get(n, 0) + v for n, v in extra.items()}}))
            J = np.stack([(see({m: 0.9 * most[k]}) - see({m: -0.9 * most[k]})) / 1.8 for k, m in enumerate(moves)], 1)
            J[np.abs(J) < 0.06] = 0
            page.rest(resting)
            now = measure(page.trim({}))
            book[mood] = {n: [round(float(a), 2), round(float(b), 2), round(float(b), 2)] for n, a, b in zip(names_of, goal, now)}
            continue
        before = page.trim({}, 0.6)
        now = start = measure(before)
        w, now, bad = closer(lambda w: measure(page.trim({mood: dict(zip(moves, w * most))})), J, goal, start, unit, hold, -np.ones(len(moves)), np.ones(len(moves)))
        if w is None:
            w = np.zeros(len(moves))
            log(f"[rest] {mood}: left as it is, {names_of[bad]} would get worse")
        out[mood] = {m: round(float(v), 4) for m, v, u in zip(moves, w * most, w) if abs(u) > 0.03}
        book[mood] = {n: [round(float(v), 2) for v in q] for n, *q in zip(names_of, goal, start, now)}
        off = lambda a, part: np.sqrt(np.mean([(v - g) ** 2 for n, v, g in zip(names_of, a, goal) if part in n]))
        log(f"[rest] {mood:10s} lids off by {off(start, 'lid'):.2f} mm, now {off(now, 'lid'):.2f}; brows {off(start, 'brow'):.2f}, now {off(now, 'brow'):.2f}. " + ", ".join(f"{m} {v:+.2f}" for m, v in out[mood].items()), flush=True)
        if keep:
            rows.append(np.concatenate([q[HIGH // 5 : HIGH * 11 // 20] for q in (before, photograph, page.trim({mood: out[mood]}, 0.6))], 1))
    if keep and rows:
        Image.fromarray(np.concatenate(rows, 0)).save(keep.with_name(f"{keep.stem}_moods.jpg"), quality=90)
    return out, book


def fit(who: str, photo: str, keep: Path | None = None, to: Path | None = None, log=print) -> dict:
    book = json.loads((ROOT / "web" / "public" / "actors" / who / "targets.json").read_text())
    if photo not in book:
        raise SystemExit(f"[rest] {who} has no photograph called {photo}. There are: {', '.join(book)}. Lay one out with thrum_pipeline.sculpt.joint.portrait.")
    cam, t0 = book[photo]["camera"], time.monotonic()
    mm = 2e3 * cam["metres_away"] * np.tan(np.radians(cam["fov_y_deg"] / 2)) / HIGH  # millimetres a pixel at the face
    finder, page = Finder(), Page(who, photo)
    try:
        if page.off:
            raise SystemExit(f"[rest] Nothing written. The person is not finished, and lids without lashes or lips without teeth measure differently. Not on: {'; '.join(page.off)}")
        photograph = page.grab("photo")
        p = finder(photograph) * mm
        want = distances(p) | lips(photograph, p / mm, mm)[0]
        names, unit = list(want), np.array([u for _, u in want.values()])
        goal = np.array([v for v, _ in want.values()])

        def measure(rgb):
            q = finder(rgb) * mm
            return np.array([v for v, _ in (distances(onto(p, q)) | lips(rgb, q / mm, mm)[0]).values()])

        see = lambda shapes, seconds=0.2: measure(page.rest(shapes, seconds))
        moves = list(MOVES)
        most = np.array([MOVES[m][0] for m in moves]) / np.maximum(page.reach(moves), 1e-3)
        see({}, 1.5)
        # What each does at its limit: once each way, so that whatever else changes in the picture meanwhile cancels out.
        J = np.stack([(see({m: 0.9 * most[k]}) - see({m: -0.9 * most[k]})) / 1.8 for k, m in enumerate(moves)], 1)
        start = np.mean([see({}), see({}), see({})], 0)
        J[np.abs(J) < 0.06] = 0  # less than that is the finder's own unrest
        for k, m in enumerate(moves):
            log(f"[rest] {m} at its limit ({most[k]:.2f}): " + ", ".join(f"{n} {J[i, k]:+.1f}" for i, n in enumerate(names) if abs(J[i, k]) > 0.15), flush=True)
        # Eyes and brows, then the lips: they have nothing to do with each other, and what the lips cannot reach must not bend a brow.
        eyes = np.array([m.startswith(("Lid", "Brow")) for m in moves]), np.array([n.startswith(("eye", "brow")) for n in names])
        chin = page.carries([{m: float(most[k])} for k, m in enumerate(moves)]).reshape(len(moves), -1).T  # mm at the limit of each movement
        both = np.zeros(len(moves))
        for part, (mine, seen) in {"eyes and brows": eyes, "lips": (~eyes[0], ~eyes[1])}.items():
            some = [m for m, q in zip(moves, mine) if q]
            low, high = np.where([MOVES[m][1] for m in some], -1.0, 0.0), np.ones(len(some))
            hold = np.vstack([shy(some, EVEN), chin[:, mine] / (0.5 * STILL)])
            best, now, bad = closer(lambda w: see(dict(zip(some, w * most[mine])))[seen], J[np.ix_(seen, mine)], goal[seen], start[seen], unit[seen], hold, low, high)
            off = lambda q: np.sqrt(np.square((q - goal[seen]) / unit[seen]).mean())
            if best is None:
                log(f"[rest] {part}: no mix comes nearer to the portrait without making something else worse ({[n for n, q in zip(names, seen) if q][bad]}). Left as they are.", flush=True)
                continue
            both[mine] = best
            log(f"[rest] {part}: off by {off(now):.2f} where it was {off(start[seen]):.2f}", flush=True)
        both = np.where(np.abs(both) < 0.03, 0, both)
        shapes = {m: round(float(v), 4) for m, v in zip(moves, both * most) if v}
        far = float(np.linalg.norm(page.carries([shapes])[0], axis=1).max())
        if far > STILL:  # the eyes and brows never do this
            shapes = {m: round(v * STILL / far, 4) if not m.startswith(("Lid", "Brow")) else v for m, v in shapes.items()}
        log(f"[rest] chin and jaw line go {min(far, STILL):.2f} mm at most", flush=True)
        picture = page.rest(shapes, 0.6)
        now = measure(picture)
        if keep:
            keep.parent.mkdir(parents=True, exist_ok=True)
            before = page.rest({}, 0.6)
            Image.fromarray(np.concatenate([before, photograph, picture], 1)).save(keep, quality=93)
            drawn = []
            for rgb in (before, photograph, picture):  # what was read off the lips, to look at
                q, big = finder(rgb), 4
                c, r = (q[61] + q[291]) / 2, round(42 / mm)
                x, y = np.maximum(np.rint(c - [r, 0.6 * r]).astype(int), 0)
                crop = cv2.resize(rgb[y : y + round(1.2 * r), x : x + 2 * r], None, fx=big, fy=big, interpolation=cv2.INTER_CUBIC)
                for line, colour in zip(lips(rgb, q, mm)[1], ((255, 255, 0), (0, 255, 255), (0, 255, 255))):
                    cv2.polylines(crop, [np.rint((line - [x, y] + 0.5) * big).astype(np.int32)], False, colour, 1, cv2.LINE_AA)
                drawn.append(crop)
            Image.fromarray(np.concatenate(drawn, 1)).save(keep.with_name(f"{keep.stem}_lips.jpg"), quality=93)
        calm = str(np.load(FOLDS / f"{who}.npz")["files"][0]) if (FOLDS / f"{who}.npz").exists() and "files" in np.load(FOLDS / f"{who}.npz") else ""
        trims, trims_mm = moods(who, page, finder, shapes, Path(calm).stem if Path(calm).stem in book else photo, keep, log)
        for error in dict.fromkeys(page.said):
            log(f"[rest] page: {error}")
    finally:
        page.close()
    log(f"[rest] {'':30s} portrait    ours   with its rest   still off (mm)")
    for n, g, a, b in zip(names, goal, start, now):
        log(f"[rest] {n:30s} {g:7.1f} {a:7.1f} {b:10.1f} {b - g:+14.1f}")
    log("[rest] " + ", ".join(f"{m} {v:+.2f} ({abs(v) / most[moves.index(m)]:.0%} of what is allowed)" for m, v in shapes.items()))
    out = {"photo": photo, "shapes": halves(shapes), "mm": {n: [round(float(g), 2), round(float(a), 2), round(float(b), 2)] for n, g, a, b in zip(names, goal, start, now)}, "columns": ["portrait", "before", "after"], "moods": trims, "moods_mm": trims_mm}
    to = to or LAB / who / "rest.json"
    to.parent.mkdir(parents=True, exist_ok=True)
    to.write_text(json.dumps(out, indent=1))
    log(f"[rest] {who}: written to {to} in {time.monotonic() - t0:.0f}s", flush=True)
    return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id", help="the published person")
    a.add_argument("--photo", default="head", help="which of the photographs in targets.json shows the resting face")
    a.add_argument("--keep", type=Path, help="also save before, portrait and after side by side")
    a.add_argument("--out", type=Path, help="write the result here, to look at it before it goes live")
    o = a.parse_args()
    fit(o.id, o.photo, o.keep, o.out)


if __name__ == "__main__":
    main()
