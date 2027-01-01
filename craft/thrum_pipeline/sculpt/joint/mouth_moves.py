"""How far the mouth's part of the page (teeth, jaw, lips that rest on teeth) moves the skin of a face in each of the person's own expressions, beyond what the face does by itself.

    python -m thrum_pipeline.sculpt.joint.mouth_moves ciara-v8     40 s, 4 GB, needs the running page; after the step "mouth", and then `folds build` once more

The folds of a photograph are read as what is missing between that photograph and our own face. Beside the corners our own face is not only what the head model makes of it: jaw and lips move the
skin there by up to 3 mm. Read without that, a fold beside the mouth is laid onto a cheek that the page does not have. folds.py uses this file if it is there.

Writes workspace/studies/expressions/read/<id>_mouth.npz: for each expression the shift of every moving vertex in metres (space.json, `face`, in its order), the jaw's turn included."""

from __future__ import annotations

import argparse
import base64
import json

import numpy as np

from .expressions import HOME, READS

PLACES = """async MOODS=>{
const L=window.live,s=L.stage,e=s.others.expressions,mouth=s.others.mouth,face=e.face;L.hold(true);s.portrait=false
const pose=o=>{const {moods:m,life:l,feelings:f}=e;f.on.clear();f.muscles.clear();l.bearing.look={yaw:0,pitch:0,hold:1};m.goal=null
  for(const n of m.names)m.level[n]=[0,0,0,0,0].fill(o[n]??0);for(const n in s.set)s.set[n]=0
  e.frozen=true;l.level=0;l.extra={};l.shut=[0,0];l.shake=0;l.ha=1;Object.assign(l.head,{yaw:0,pitch:0,roll:0,forward:0});Object.assign(l.glance,{yaw:0,pitch:0})}
const R=face.rest,n=R.length/4,W=512,H=n/W,out=[]
for(const m of [null,...MOODS]){
  pose(m?{[m]:1}:{});for(let i=0;i<40;i++)L.advance(1/30,30)
  const b=new Float32Array(4*W*H);s.renderer.readRenderTargetPixels(mouth?mouth.lips.target:face.move,0,0,W,H,b)
  const J=(mouth?mouth.jaw.turn:face.u.jawTurn.value).elements,t=mouth?mouth.jaw.move:face.u.jawMove.value,p=new Float32Array(3*n)
  for(let v=0;v<n;v++){const o=4*v,w=R[o+3],x=R[o]+b[o],y=R[o+1]+b[o+1],z=R[o+2]+b[o+2]
    p[3*v]=(1-w)*x+w*(J[0]*x+J[3]*y+J[6]*z+t.x);p[3*v+1]=(1-w)*y+w*(J[1]*x+J[4]*y+J[7]*z+t.y);p[3*v+2]=(1-w)*z+w*(J[2]*x+J[5]*y+J[8]*z+t.z)}
  let c='';const u=new Uint8Array(p.buffer);for(let i=0;i<u.length;i+=32768)c+=String.fromCharCode(...u.subarray(i,i+32768));out.push(btoa(c))
}
return out}"""


def read(name: str, log=print) -> dict[str, np.ndarray]:
    from .line_depth import opened

    moods = json.loads((HOME / name / "face.json").read_text())["own"]
    space = json.loads((HOME / "space.json").read_text())["arrays"]["face"]
    face = np.frombuffer((HOME / "space.bin").read_bytes(), space["type"], int(np.prod(space["shape"])), space["at"])
    there = []
    for parts in ("skin,expressions,mouth,eyes", "skin,expressions,eyes"):
        with opened(f"/lab/living.html?c={name}&light=Photograph&keep=1&bare=1&lens=0&with={parts}", "window.live&&window.live.ready") as page:
            there.append(np.stack([np.frombuffer(base64.b64decode(q), np.float32).reshape(-1, 3)[face] for q in page.evaluate(PLACES, moods)]))
    move = there[0] - there[1]
    out = {m: move[1 + k] - move[0] for k, m in enumerate(moods)}
    np.savez_compressed(READS / f"{name}_mouth.npz", **out)
    log(f"[mouth] {name}: beside its own lips the mouth moves the skin by up to (mm, 99 in 100 of the moved points) " + ", ".join(f"{m} {1e3 * np.percentile(d[d > 5e-4], 99):.1f}" for m, v in out.items() if ((d := np.linalg.norm(v, axis=1)) > 5e-4).any()))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id")
    read(ap.parse_args().id)
