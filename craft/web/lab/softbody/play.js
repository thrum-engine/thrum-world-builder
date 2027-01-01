// One frame of flesh, from plain data to plain data. A worker runs this beside the page; tests, and browsers without workers, run it on the page itself.

import {Effort} from './effort.js'
import {Solver,forBones,unpack} from './solver.js'

export const VIEWS=['Skin','Stretch','Muscle','Lag','Pressure']
// Slower machines: skin that lags less than this at three times gravity stays with its bone, the flesh moves once a frame instead of twice,
// and on phones arms and legs do not press on each other.
const LEAST=.004,RATE=[120,60]

// Which part of the body each point belongs to, by the bone that carries most of it. Parts can press on each other; within one, skin stays with its folds.
const PARTS=[/^(Hips|Spine|Spine1|Spine2|Neck|LeftShoulder|RightShoulder)$/,/^(Head|Jaw)$/,...['Left','Right'].flatMap(s=>['Arm','ForeArm','Hand.*','UpLeg','Leg','(Foot|ToeBase)'].map(k=>new RegExp(`^${s}${k}$`)))]
export function parts(head,S){
  const many=head.names.length,of=head.names.map(n=>PARTS.findIndex(p=>p.test(n))+1),out=new Uint32Array(S.count),limb=[]
  for(let i=0;i<S.limb.length;i+=20)limb.push(S.limb[i]) // rolling places are numbered after the bones, five to a limb
  for(let i=0;i<S.count;i++){
    const sum={};let best=0
    for(let k=S.bind_start[i];k<S.bind_start[i+1];k++){const j=S.bind_joint[k],p=of[j<many?j:limb[Math.floor((j-many)/5)]];sum[p]=(sum[p]??0)+S.bind_weight[k];if(!best||sum[p]>sum[best])best=p}
    out[i]=best
  }
  return out
}

// Until the clothes say it themselves, point by point (`hold`, CONTACT.md): the share of its swing that each set takes from the chest, and from seat
// and thighs. Firm sports bras take 49 to 59 in 100 from a chest, everyday bras 35, tights 4 to 20 from a thigh (sources in PLAN.md). This crop top is a light one.
const WEARS={sport:[.38,.15],dress:[0,0],none:[.28,0]} // none: whatever goes over plain underwear
export function dressed(head,S,set){
  const [chest,tights]=WEARS[set]??WEARS.none,legs=['Hips','LeftUpLeg','RightUpLeg'].map(n=>head.names.indexOf(n)),joints=head.names.length
  for(let i=0;i<S.count;i++){
    let leg=0
    if(tights)for(let k=S.bind_start[i];k<S.bind_start[i+1];k++){let j=S.bind_joint[k];if(j>=joints)j=S.limb[20*Math.floor((j-joints)/5)];if(legs.includes(j))leg+=S.bind_weight[k]}
    S.held[i]=Math.max(chest*S.hang[4*i+3],tights*leg)
  }
}

/// The board of the stool she sits on, as the solver wants it, from what a clip says about its seat. It is as large as web/lab/motion/stool.js draws it.
export function board({x,high,front,wide,deep,yaw=0}){
  const w=Math.min(wide,.44),d=Math.min(deep,.35)
  return Float32Array.of(x-d/2*Math.sin(yaw),high-.018,front-d/2*Math.cos(yaw),1,w/2,.018,d/2,.011,0,Math.sin(yaw/2),0,Math.cos(yaw/2))
}

export class Play{
  // wasm, and head and buffer of the character's file and of the shared one, both unzipped. light: for phones
  static async open({wasm,head,buffer,shared,links,light}){
    const p=new Play(),tables=unpack(head,buffer),body=unpack(shared,links)
    tables.parent=Int32Array.from(head.parent)
    const S=p.solver=await Solver.make(wasm,tables,body,light?{least:LEAST,meet:0}:{least:0})
    S.part.set(parts(head,S));S.ready();dressed(head,S)
    Object.assign(p,{head,tables,links:body,light,effort:new Effort(head),bulges:(head.shapes??[]).filter(s=>s.muscle!=null),work:1,view:0,asked:{}})
    // What the page needs to do its half, and to answer the other features.
    const near=Int32Array.from(body.near,v=>v===65535?-1:v),live=new Uint8Array(S.count),bends=new Uint8Array(S.count)
    for(let i=0;i<S.count;i++)live[i]=S.flesh[8*i+7]
    for(const i of S.bends)bends[i]=1
    // Head and face go with the skull alone: the picture can leave them to the stage.
    const skull=head.names.indexOf('Head'),hang=new Float32Array(near.length)
    for(let v=0;v<near.length;v+=4){
      let own=false
      for(let k=v;k<v+4&&near[k]>=0;k++){const i=near[k];if(bends[i]||S.bind_joint[S.bind_start[i]]!==skull)own=true}
      for(let k=v;k<v+4;k++)hang[k]=own?near[k]:-1
    }
    p.still={bones:forBones(S),shapes:S.amount.length,near,hang,live,first:body.first,soft:S.soft.slice(),sway:tables.sway??new Float32Array(S.count),muscle:S.muscle.slice(),cords:Object.fromEntries(['cord_vertex','cord_off','cord_high','cord_gap','cord_which'].map(k=>[k,tables[k]]))}
    return p
  }

  // Knobs of flesh.rs, and what has to happen for them to count. wears: a set of clothes by its name, or a share from 0 to 1 for each point
  set({knobs,work,view,settle,wears}){
    const S=this.solver
    if(wears!=null)typeof wears==='string'?dressed(this.head,S,wears):S.held.set(wears)
    if(knobs){S.set(knobs);if('keep' in knobs||'skin' in knobs||'shear' in knobs)S.ready()}
    if(work!=null)this.work=work
    if(view!=null)this.view=view
    if(settle)S.settle()
  }

  // dt; bones: turns, root and feet as `readBones` left them; load, push, grip: as in CONTACT.md, null for none, left out for the same as before;
  // hand: both fingers, or null; ease: 1 when time is short; plant: which feet stand, if the clip knows; bench: a `board`, if there is one to rest on
  frame(m){
    const S=this.solver,{effort,asked}=this,J=4*S.joints
    S.turn.set(m.bones.subarray(0,J));S.root.set(m.bones.subarray(J,J+4));S.feet.set(m.bones.subarray(J+4))
    for(const k of ['load','push','grip'])if(m[k]!==undefined&&(m[k]||asked[k])){asked[k]=!!m[k];m[k]?S[k].set(m[k]):S[k].fill(0)}
    if(m.hand)S.hand.set(m.hand);else S.hand[3]=S.hand[15]=0
    S.bench.fill(0);if(m.bench)S.bench.set(m.bench)
    S.set({rate:RATE[this.light||m.ease?1:0]})
    // Last frame's joints: a sixtieth of a second makes no difference to a muscle.
    effort.step(S.place,S.turn,m.dt,0,m.plant,S.borne)
    for(let i=0;i<S.work.length;i++)S.work[i]=effort.work[i]*this.work
    for(const s of this.bulges)S.amount[s.at]=effort.swell(s.muscle)*this.work
    S.pose();S.live(m.dt);S.finish()
  }
  // The outcome for `Bones.lay`: moves, then dents. `back` is an earlier answer that may be written over.
  tell(back){
    const S=this.solver
    S.tell()
    if(this.view)this.paint()
    const n=S.moves.length,out=back?.length===2*n?back:new Float32Array(2*n)
    out.set(S.moves);out.set(S.dents,n)
    return {out,work:this.effort.work.slice()}
  }

  // Instead of area and pressure, what the chosen view colours: 0 to 1 with rest in the middle. Area, effort, lag up to 20 mm, pressure up to 1 kPa.
  paint(){
    const S=this.solver,{feel:E,point:P,goal:G,moves:M,bends:B}=S
    const f=[null,i=>Math.log2(Math.max(E[i]*E[i+1],1e-3)),i=>E[i+3],i=>Math.hypot(P[i]-G[i],P[i+1]-G[i+1],P[i+2]-G[i+2])/.02,i=>E[i+2]][this.view]
    for(let b=0;b<B.length;b++)M[4*b+3]=.5+.5*f(4*B[b])
  }
}
