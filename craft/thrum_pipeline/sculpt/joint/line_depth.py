"""How dark the lines of a face have to be on the page so that an expression looks as deeply folded as in the person's photographs.

    python -m thrum_pipeline.sculpt.joint.line_depth ciara-v8 --pictures ciara --body ciara2/v8            all of it, about 4 minutes
        … --only photographs | pictures | compare | deeper                                                  one part of it

folds.py reads from a photograph what is darker there than on our own moved face as worked out offline. On the page the shape shows less of its own shade, because light spreads in the
skin and the mesh is coarser. So the page itself is asked: the same expression without any lines, through the photograph's own camera, in the same light. What the photograph has darker
than that beside a line is what the line has to bring; `living person` reads it from workspace/studies/living/poses/<id>_deeper.npz.

photographs   the lens and place of every expression photograph as seen from the character's resting body, and each photograph laid out as skin
pictures      the page's face through those cameras, with its lines and without. Needs the running page (npm run dev). Never without clothes
compare       our folds beside the photographs', by one and the same measure
deeper        writes the file
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import face_reader
from . import folds as F
from .detail import Fine
from .model import Skin
from .page import opened
from .portrait import scene

SHOTS = F.ROOT / "workspace/studies/expressions/tools/shots"
POSES = F.ROOT / "workspace/studies/living/poses"
Y = np.array([0.2126, 0.7152, 0.0722])
TIGHT, DOWN = 0.5, -0.1  # what the page shows of a photograph's own crop: half of it, and a tenth higher
PLACES = {
    "forehead": lambda x, y: (y > 0.75) & (np.abs(x) < 1.5),
    "between brows": lambda x, y: (np.abs(x) < 0.5) & (y > 0.1) & (y < 0.9),
    "beside eyes": lambda x, y: (np.abs(x) > 1.35) & (np.abs(y) < 0.5),
    "under eyes": lambda x, y: (np.abs(x) > 0.4) & (np.abs(x) < 1.5) & (y < -0.2) & (y > -0.8),
    "nose": lambda x, y: (np.abs(x) < 0.45) & (y < 0.1) & (y > -1.0),
    "cheek fold": lambda x, y: (np.abs(x) > 0.45) & (np.abs(x) < 1.2) & (y < -0.8) & (y > -2.2),
    "chin": lambda x, y: (np.abs(x) < 0.6) & (y < -2.6),
}


def cameras(who: str, name: str, body: Path) -> dict:
    """Every photograph's camera, carried over from the reader's head to the character's own."""
    skin = Skin()
    d = np.load(face_reader.HEAD, allow_pickle=True)
    mean, shape, face, W = (d[k].astype(float) for k in ("template_vertex_positions", "vertex_identity_basis", "expression_basis", "skinning_weights"))
    head, whole = skin.adapter.compute_head_correspondence()
    to = np.full(skin.adapter.num_vertices, -1)
    to[skin.index] = np.arange(len(skin.index))
    ok = (to[whole] >= 0) & ((W[1] + W[2] + W[3])[head] > 0.97)
    head, at = head[ok], to[whole[ok]]
    r = np.load(F.READS / f"{name}.npz")
    names = [str(n) for n in r["names"]]
    x0 = np.load(body / "detail_rest.npy")[: len(skin.index)][at]
    n = names.index(f"{name}_neutral_half")
    h = (mean + np.tensordot(r["beta"], shape, 1) + np.tensordot(r["psi"][n], face, 1))[head]
    front = x0[:, 2] > np.quantile(x0[:, 2], 0.55)
    w = front.astype(float)
    for _ in range(12):
        k, Q, t = F.similar(h, x0, w + 1e-9)
        miss = np.linalg.norm(k * h @ Q.T + t - x0, axis=1)
        w = front / (1 + (miss / 0.0025) ** 2) ** 2
    print(f"{who}: the reader's head is {k:.4f} of ours, half of the face within {1e3 * float(np.median(miss[front])):.2f} mm")
    out = {}
    for i, m in enumerate(names):
        R = r["turn"][i] @ Q.T
        T = k * r["place"][i] - R @ t
        p = r["points"][i]
        (a, b), (c, e) = p.min(0), p.max(0)
        out[m] = dict(R=np.round(R, 6).tolist(), T=np.round(T, 6).tolist(), focal=float(r["focal"]), size=[int(v) for v in r["size"]], crop=[float((a + c) / 2), float(0.52 * b + 0.48 * e), float(0.62 * max(e - b, c - a))], gaze=np.round(r["gaze"][i], 4).tolist())
    (SHOTS / f"cams_{who}.json").write_text(json.dumps(out))
    return out


def lay_out(who: str, name: str) -> None:
    """Every expression photograph laid out as skin, with the surface our own face has there."""
    skin = Skin()
    fine = Fine(skin)
    window = np.load(SHOTS.parents[1] / "folds" / f"{who}.npz")["window"].tolist()  # as the folds are laid out; the skin's own picture of the face may show more
    sheet = F.Sheet(skin, fine, window, 1024)
    r = dict(np.load(F.READS / f"{name}.npz"))
    calm = F.poses(who, [{"plain": True}])[0]
    seen = F.Seen(skin, fine, sheet, r, calm)
    look = lambda i: (-(lambda c: c[0].T @ c[1])(F.lens(r, i, seen.frame))).tolist()
    moods = json.loads((F.HOME / who / "face.json").read_text())["own"]
    key = {e: k for k, e in F.PICTURED.items()}
    index = [F.picture_of(seen.names, key[m]) for m in moods]
    X = F.poses(who, [{"plain": True, "to": look(seen.calm)}] + [{"plain": p, "moods": {m: 1}, "to": look(i)} for m, i in zip(moods, index) for p in (True, False)])
    size0 = float(r["size"][0])
    light, turned, facing = [], [], []
    for n, (m, i) in enumerate(zip(["Calm", *moods], [seen.calm, *index])):
        x = X[0] if n == 0 else X[2 * n]
        cam, _, px = seen.camera(i, X[0] if n == 0 else X[2 * n - 1], X[0], lambda *a, **k: None)
        left = np.full((len(seen.mark), 2), np.nan)
        o = np.flatnonzero(seen.mark >= 0)
        left[o] = (r["points"][i][o] - F.through(x[seen.mark[o]], cam)) / px
        spot = sheet.spread((F.through(x, cam) + seen.everywhere(left, x) * px) / size0)
        rgb = np.asarray(Image.open(F.ROOT / "workspace/studies/pictures" / name / f"{seen.names[i].removesuffix('_half')}.png").convert("RGB"))
        at = (spot * rgb.shape[1] - 0.5).astype(np.float32)
        mm = rgb.shape[1] / size0 * px  # pixels of the picture for a millimetre
        rgb = cv2.GaussianBlur(rgb, (0, 0), max(0.3, 0.10 * mm))
        light.append((scene(cv2.remap(rgb, at[..., 0], at[..., 1], cv2.INTER_LINEAR)) * sheet.on[..., None]).astype(np.float16))
        N = sheet.spread(sheet.normals(x))
        N /= np.maximum(1e-6, np.linalg.norm(N, axis=2, keepdims=True))
        away = sheet.spread(x) - (-cam[0].T @ cam[1])
        away /= np.maximum(1e-9, np.linalg.norm(away, axis=2, keepdims=True))
        turned.append(N.astype(np.float16))
        facing.append((-(N * away).sum(2) * sheet.on).astype(np.float16))
    rest = sheet.spread(calm)
    step = float(1e3 * np.median(np.linalg.norm(np.diff(rest, axis=1)[sheet.on[:, 1:] & sheet.on[:, :-1]], axis=1)))
    np.savez(SHOTS / f"laid_{who}.npz", light=np.stack(light), normal=np.stack(turned), facing=np.stack(facing), on=sheet.on, step=step, rest=rest.astype(np.float32), moods=np.array(["Calm", *moods]), lips=sheet.spread(seen.lips)[..., 0].astype(np.float16))
    print(f"{who}: {len(light)} photographs laid out as skin, {step:.3f} mm a texel")


# The face through the cameras of the person's own photographs, in their light, once for each expression. Everything at once and held still: an expression that has not quite arrived
# would lie beside the photograph's. The camera is carried along with the head.
PAGE = """
const L=window.live,T=L.T,s=()=>L.stage,part=()=>L.part,rig=L.rig,camera=s().camera
L.hold(true);s().portrait=false // `portrait` adds how this person's face rests, which the comparison knows nothing of
const go=(t,rate=30)=>{const n=Math.min(12,Math.round(t*rate));if(t*rate>n)L.advance(t-n/rate,rate);for(let i=0;i<n;i++)L.advance(1/rate,rate)}
const states=()=>[...L.features.list.values()].map(f=>f.topic+':'+f.state+(f.note?' '+f.note:'')).join(', ')
const dressed=()=>L.features.list.get('clothing')?.state==='on'||(s().uniforms.suitKept.value===0&&s().uniforms.suit.value===1&&!!s().touch.inside)
const shot=async n=>{if(!dressed())throw new Error('not dressed, so no picture');return window.picture(n)}
s().touch?.uniforms.handRest.value.forEach(v=>{if(v.lengthSq()===1&&v.w===1)v.w=0}) // nobody touches this face
L.lit('Photograph');L.show('Rest');if(s().look)s().look.on=true
const e=s().others.expressions
function lens(k){
  const {R,T:t,size:[W,H],crop:[cx,cy0,cs],focal}=k,at=(x,y,z)=>[0,1,2].map(j=>R[0][j]*(x-t[0])+R[1][j]*(y-t[1])+R[2][j]*(z-t[2]))
  const o=s().follow('Head',at(0,0,0)),z=s().follow('Head',at(0,0,1)),y=s().follow('Head',at(0,-1,0)),Z=o.clone().sub(z).normalize(),Y=y.sub(o).normalize(),X=new T.Vector3().crossVectors(Y,Z).normalize();Y.crossVectors(Z,X)
  camera.position.copy(o);camera.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(X,Y,Z))
  const h=cs*TIGHT,cy=cy0+DOWN*cs
  camera.fov=2*Math.atan(H/2/focal)*180/Math.PI;camera.near=.05;camera.far=20;camera.aspect=1;camera.setViewOffset(W,H,cx-h,cy-h,2*h,2*h);camera.updateProjectionMatrix();camera.updateMatrixWorld(true)
  return o
}
const pose=o=>{
  const {moods:m,life:l,feelings:f}=e;f.on.clear();f.muscles.clear();l.bearing.look={yaw:0,pitch:0,hold:1};m.goal=null
  for(const n of m.names)m.level[n]=[0,0,0,0,0].fill(o[n]??0);for(const n in s().set)s().set[n]=0
  e.frozen=true;l.level=0;l.extra={};l.shut=[0,0];l.shake=0;l.ha=1;Object.assign(l.head,{yaw:0,pitch:0,roll:0,forward:0});Object.assign(l.glance,{yaw:0,pitch:0})
}
let now=null;rig.step=()=>{const o=lens(now);if(s().look){s().look.on=true;s().look.target.copy(o)}}
const done=[]
for(const [m,k,cam] of CAMS){
  now=cam;pose(m==='Calm'?{}:{[m]:1});go(1);await shot(k);done.push(m)
  part().uniforms.livingDial.value.x=0;go(.1);await shot(k+'_none');part().uniforms.livingDial.value.x=1 // and without any folds
}
return done.join(' ')+' | '+states()
"""


def pictures(who: str, name: str, folder: Path, parts: str = "skin,expressions,mouth,eyes") -> None:
    cams = json.loads((SHOTS / f"cams_{who}.json").read_text())
    asked = [(m, k, cams[f"{name}_{k}_half"]) for k, m in [("neutral", "Calm"), *F.PICTURED.items()] if f"{name}_{k}_half" in cams]
    folder.mkdir(parents=True, exist_ok=True)
    with opened(f"/lab/living.html?c={who}&light=Photograph&keep=1&bare=1&lens=0&with={parts}", "window.live&&window.live.ready") as page:
        page.expose_function("picture", lambda n: bool(page.screenshot(path=str(folder / f"{n}.png"))))
        print(page.evaluate(f"async()=>{{const CAMS={json.dumps(asked)},TIGHT={TIGHT},DOWN={DOWN};{PAGE}}}"))


class Laid:
    """Photographs and our own pictures of the same expressions, laid onto the skin."""

    def __init__(self, who: str, name: str) -> None:
        key = {e: k for k, e in F.PICTURED.items()}
        cams, z = json.loads((SHOTS / f"cams_{who}.json").read_text()), np.load(SHOTS / f"laid_{who}.npz")
        skin = Skin()
        self.sheet = F.Sheet(skin, Fine(skin), np.load(SHOTS.parents[1] / "folds" / f"{who}.npz")["window"].tolist(), 1024)
        self.moods, self.step, self.on, self.facing, self.lips = [str(m) for m in z["moods"]], float(z["step"]), z["on"], z["facing"].astype(np.float32), z["lips"]
        self.stems = ["neutral" if m == "Calm" else key[m] for m in self.moods]
        self.cams = [cams[f"{name}_{s}_half"] for s in self.stems]
        self.X = F.poses(who, [{"moods": {} if m == "Calm" else {m: 1}, "to": (-(np.array(k["R"]).T @ np.array(k["T"]))).tolist()} for m, k in zip(self.moods, self.cams)])
        self.photo = np.log(np.maximum(z["light"].astype(np.float32), 0.004)) @ Y
        self.read = np.clip(-np.nan_to_num(np.load(SHOTS.parents[1] / "folds" / f"{who}.npz", allow_pickle=True)["shade"].astype(np.float32)), 0, 1)
        at = self.sheet.spread(self.X[0]) * 1e3
        eyes = json.loads((F.HOME / who / "face.json").read_text())["eyes"]
        L, R = (np.array(eyes[s]["centre"]) * 1e3 for s in ("left", "right"))
        c, half = (L + R) / 2, abs(L[0] - R[0]) / 2
        self.x, self.y = (at[..., 0] - c[0]) / half, (at[..., 1] - c[1]) / half  # the middle between the eyes is 0, an eye 1 to the side

    def ours(self, folder: Path, tail: str = "") -> np.ndarray:
        """Our pictures as the logarithm of the light in each texel."""
        out = []
        for s, k, x in zip(self.stems, self.cams, self.X):
            im = np.asarray(Image.open(folder / f"{s}{tail}.png").convert("RGB"))
            y = x @ np.array(k["R"]).T + np.array(k["T"])
            at = k["focal"] * y[:, :2] / y[:, 2:] + np.array(k["size"]) / 2
            cx, cy, h = k["crop"]
            at = self.sheet.spread((at - [cx - h * TIGHT, cy + DOWN * h - h * TIGHT]) / (2 * h * TIGHT) * im.shape[0] - 0.5).astype(np.float32)
            out.append((np.log(np.maximum(scene(cv2.remap(cv2.GaussianBlur(im, (0, 0), 0.6), at[..., 0], at[..., 1], cv2.INTER_LINEAR)), 0.004)) @ Y).astype(np.float32))
        return np.stack(out)

    def seen(self, m: int) -> np.ndarray:
        return (np.clip((np.minimum(self.facing[m], self.facing[0]) - 0.3) / 0.25, 0, 1) * self.on + 1e-4).astype(np.float32)

    def blur(self, a: np.ndarray, mm: float) -> np.ndarray:
        return cv2.GaussianBlur(a.astype(np.float32), (0, 0), mm / self.step)

    def soft(self, a: np.ndarray, w: np.ndarray, mm: float) -> np.ndarray:
        return self.blur(a * w, mm) / np.maximum(self.blur(w, mm), 1e-3)


def compare(who: str, name: str, folder: Path) -> dict:
    """Every picture is divided by the same person's resting picture, so colour and freckles fall out. All the darkness within 1.5 mm of the lines, which does not mind if ours lie half a
    millimetre beside, as a share of the photograph's, with our lines and without them; and the mean cross-section of the folds of a place. Natural logarithms."""
    z = Laid(who, name)
    ours, none = z.ours(folder), z.ours(folder, "_none")
    Y_, X_ = np.mgrid[: z.on.shape[0], : z.on.shape[1]].astype(np.float32)
    far, total, whole = np.arange(-6, 6.01, 0.5), {}, {}
    print("photograph / ours")
    for m in range(1, len(z.moods)):
        w = z.seen(m)
        P, O, N = (np.clip(q[m] - q[0], -1.2, 1.2) for q in (z.photo, ours, none))
        around = z.blur(cv2.dilate((z.read[m - 1] > 0.06).astype(np.float32), np.ones((2 * round(1.5 / z.step) + 1,) * 2)), 0.4)
        much = [np.maximum(z.soft(q, w, 7.0) - z.soft(q, w, 0.15), 0) * around for q in (P, O, N)]
        Pb, Ob = (z.soft(q, w, 0.5) - z.soft(q, w, 14) for q in (P, O))
        s = z.blur(z.read[m - 1], 0.5)
        gx, gy = cv2.Sobel(s, cv2.CV_32F, 1, 0), cv2.Sobel(s, cv2.CV_32F, 0, 1)
        a, b, d = (z.blur(v, 1.2) for v in (gx * gx, gx * gy, gy * gy))
        t = 0.5 * np.arctan2(2 * b, a - d)  # the way across the line
        nx, ny = np.cos(t), np.sin(t)
        go = lambda im, mm: cv2.remap(im, (X_ + nx * mm / z.step).astype(np.float32), (Y_ + ny * mm / z.step).astype(np.float32), cv2.INTER_LINEAR)
        top = (s > 0.10) & (w > 0.9) & (z.lips < 0.6)
        for mm in (0.4, 0.9):
            top &= (s >= go(s, mm)) & (s >= go(s, -mm))
        for place, where in PLACES.items():
            q = where(z.x, z.y)
            k, inside = top & q, q & (w > 0.9) & (z.lips < 0.6)
            if k.sum() < 90:
                continue
            v = np.array([[go(z.blur(-im, 0.3), mm)[k].mean() for mm in far] for im in (P, O)])
            v -= v[:, [0, 1, -2, -1]].mean(1, keepdims=True)
            total.setdefault(place, []).append((k.sum(), v[0, 12], v[1, 12]))
            whole.setdefault(place, []).append([q_[inside].sum() for q_ in much])
            print(f"  {place:14s}{z.moods[m]:11s} middle {v[0, 12]:.2f} / {v[1, 12]:.2f}   3 mm beside {v[0, [6, 18]].mean():+.2f} / {v[1, [6, 18]].mean():+.2f}   all around the lines {100 * much[1][inside].sum() / much[0][inside].sum():3.0f}% (without ours {100 * much[2][inside].sum() / much[0][inside].sum():.0f}%)")
    out = {}
    for place, q in total.items():
        q = np.array(q)
        a, b, n = np.sum(whole[place], 0)
        out[place] = {"middle_photo": float(np.average(q[:, 1], weights=q[:, 0])), "middle_ours": float(np.average(q[:, 2], weights=q[:, 0])), "share": float(b / a), "share_without": float(n / a)}
        print(f"{place:14s} middle {out[place]['middle_photo']:.2f} / {out[place]['middle_ours']:.2f}, all darkness around the lines {100 * b / a:.0f}% of the photographs' (without our lines {100 * n / a:.0f}%)")
    return out


def deeper(who: str, name: str, folder: Path) -> Path:
    """The two pictures may lie half a millimetre beside each other. What is compared is therefore how much darkness there is around a line, not where."""
    z = Laid(who, name)
    none, small, out = z.ours(folder, "_none"), 8, []
    for m in range(1, len(z.moods)):
        w, read = z.seen(m), z.read[m - 1]
        photo, page = (np.clip(q[m] - q[0], -1.2, 1.2) for q in (z.photo, none))
        lacking = np.maximum(-(z.soft(photo - page, w, 0.15) - z.soft(photo - page, w, 7.0)), 0) * w
        near = z.blur(cv2.dilate((read > 0.06).astype(np.float32), np.ones((2 * round(1.2 / z.step) + 1,) * 2)), 0.4) * (z.lips < 0.6)
        asked, had = z.blur(np.minimum(lacking, 1) * near, 4.0), z.blur(read * near * w, 4.0)
        out.append(cv2.resize(np.clip((asked + 0.004) / (had + 0.004), 0.35, 1.25), None, fx=1 / small, fy=1 / small, interpolation=cv2.INTER_AREA))
        lines, full = (read > 0.1) & (w > 0.9), cv2.resize(out[-1], read.shape[::-1])
        print(f"{z.moods[m]:11s} lines have to be this many times as dark as read: " + " ".join(f"{n} {np.median(full[lines & q(z.x, z.y)]):.2f}" for n, q in PLACES.items() if (lines & q(z.x, z.y)).sum() > 150))
    POSES.mkdir(parents=True, exist_ok=True)
    to = POSES / f"{who}_deeper.npz"
    np.savez_compressed(to, moods=np.array(z.moods[1:]), deeper=np.stack(out).astype(np.float16))
    return to


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id")
    a.add_argument("--pictures", required=True, help="the person's name in workspace/studies/pictures")
    a.add_argument("--body", help="<workspace>/<tag> below workspace/joint; for `photographs`")
    a.add_argument("--only", choices=("photographs", "pictures", "compare", "deeper"))
    a.add_argument("--keep", type=Path, help="folder for the page's pictures")
    o = a.parse_args()
    folder = o.keep or F.ROOT / "workspace/studies/living/lines" / o.id
    SHOTS.mkdir(parents=True, exist_ok=True)
    if o.only in (None, "photographs"):
        if not o.body:
            a.error("--body is missing")
        cameras(o.id, o.pictures, F.ROOT / "workspace/joint" / o.body)
        lay_out(o.id, o.pictures)
    if o.only in (None, "pictures"):
        pictures(o.id, o.pictures, folder)
    if o.only in (None, "deeper"):
        print(deeper(o.id, o.pictures, folder))
    if o.only == "compare":
        compare(o.id, o.pictures, folder)


if __name__ == "__main__":
    main()
