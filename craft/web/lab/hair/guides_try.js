// The guide hairs, moving as one mass (hair_try.rs): a trial, switched on with &hairmove=try. What they are given comes from guides.js; here is what differs.

import {DataUtils} from 'three'
import {Guides as Held} from './guides.js'

const RANK=17
const KNOBS={gravity:0,airy:1,pace:2,rub:3,top:4,together:5,stiff:6,body:7,calm:8,least:9,cushion:10,volume:11,part:12,grip:13,hangs:23}
const USUAL={gravity:9.81,airy:.35,pace:180,rub:.35,top:6,together:30,stiff:2,body:30,calm:.3,least:.002,cushion:900,volume:1,part:1.35,grip:4,hangs:1}
const PUSH=14,HEAD_WIND=31 // slots for how she speeds up, to her left and forward, and for the wind of her own going
const SOLVED={desk:128,phone:64} // so many hairs are worked out, the rest go with them; the guides are listed so that any first part of them is an even sample

export class Guides extends Held{
  static async load(stage,data){
    const bytes=await fetch(new URL('./hair_try.wasm',import.meta.url)).then(r=>r.arrayBuffer()),raw={...(await WebAssembly.instantiate(bytes,{})).instance.exports}
    // The solver has to know from the start which points lie on the head.
    const rank=Float32Array.from(data.arrays['guide.rank'],DataUtils.fromHalfFloat),ready=raw.ready
    raw.ready=(n,points,near)=>{new Float32Array(raw.memory.buffer,raw.room(RANK,rank.length),rank.length).set(rank);ready(SOLVED[stage.tier]??SOLVED.desk,points,near)}
    return new Guides(raw,stage,data)
  }

  // Wet hair is heavier than the air by more, clings together, lies flatter and bends more easily.
  set(){
    const k=this.view('knobs'),w=this.wet??0,u={...USUAL,...this.trying}
    u.airy*=1-.65*w;u.calm*=1+3*w;u.stiff*=1-.5*w;u.volume*=1-.6*w;u.together*=1+2*w;u.rub*=1+w
    for(const n in KNOBS)k[KNOBS[n]]=u[n]
  }

  // She stays in the middle of the stage while the ground goes by: the air goes with the ground, and setting off or stopping pushes the hair.
  breeze(){
    super.breeze()
    const k=this.view('knobs'),g=this.stage.motion?.ground??[0,0],was=this.went??g,dt=this.since||1/60
    this.went=[...g]
    for(let c=0;c<2;c++){
      const push=Math.max(-6,Math.min(6,(g[c]-was[c])/dt))
      k[PUSH+c]+=(push-k[PUSH+c])*(1-Math.exp(-dt/.08))
    }
    k[HEAD_WIND]=g[1]
  }

  step(dt){
    this.since=(this.owed??0)+(dt>0?dt:0)
    super.step(dt)
  }
}
