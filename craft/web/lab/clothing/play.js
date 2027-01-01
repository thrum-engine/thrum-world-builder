// One frame of clothes, from plain data to plain data. A worker runs this beside the page; without workers the page runs it itself.
// What comes in is a message as clothing.js writes it, what goes out is what it draws.

import {Dresser,Outfit} from './outfit.js'
import {Wind} from '../wind.js'

// wind.js needs only this much of three.js.
class Few{
  constructor(){this.x=this.y=this.z=this.w=0}
  set(x,y,z,w=0){this.x=x;this.y=y;this.z=z;this.w=w;return this}
}
const AIR=['windMean','windGone','windJet','windAim','windHit']
export const AIR_SIZE=4*(AIR.length+3)

// The state of the page's wind in one short list, and back.
export function packAir(wind,out){
  const u=wind.uniforms
  AIR.forEach((k,i)=>{const v=u[k].value;out[4*i]=v.x;out[4*i+1]=v.y;out[4*i+2]=v.z;out[4*i+3]=v.w??0})
  u.windBalls.value.forEach((v,i)=>{const o=4*(AIR.length+i);out[o]=v.x;out[o+1]=v.y;out[o+2]=v.z;out[o+3]=v.w})
  return out
}

const SOAK=.35,DRY=70,WICK=.5 // kilograms of water a square metre holds; seconds to dry; how fast it creeps along the threads
const SHOWN=.0004 // metres a dent must change before the page is told
export const HEM=[.03,.08,.04] // metres to a hem from this far under it, over this stretch, and the greatest height, as they go into eight bits
const TOLD=.012,TOLD_LESS=.045 // seconds between two reports of which skin lies under cloth; the second on phones

export class Play{
  static async open({wasm,head,buffer,hang}){
    const p=new Play()
    p.outfit=await Outfit.open(wasm,head,buffer)
    Object.assign(p,{head,hang,wind:new Wind({Vector3:Few,Vector4:Few}),on:head.garments.map(()=>true),tight:1,damp:false,turn:0,told:0,since:9})
    const s=p.outfit.solver
    p.taut=s.taut?new Float32Array(s.taut.buffer,s.taut.byteOffset,s.taut.length).slice():new Float32Array(0) // not all clothes have elastic
    p.dents=new Float32Array(p.outfit.ns)
    p.veil=new Uint8Array(p.outfit.ns)
    s.make('crease',p.outfit.n).fill(0);s.make('hems',p.outfit.ns)
    if(s.raw.version?.()>=2)p.drawn=await Dresser.open(wasm,head,p.outfit.arrays,true)
    p.shade=new Uint8Array(2*p.outfit.ns).fill(255)
    return p
  }

  // The band is cut shorter or longer: 1 is as sewn.
  pull(k){
    if(!this.taut.length)return
    const s=this.outfit.solver,T=s.taut,F=new Float32Array(T.buffer,T.byteOffset,T.length),end=this.head.garments[0].points[1]
    for(let r=0;r<T.length;r+=16)if(T[r]<end){F[r+4]=this.taut[r+4]*k;F[r+6]=this.taut[r+6]*k}
    this.tight=k
  }

  // hits: five numbers each, place, radius, millilitres. all: everything this wet at once.
  water(dt,hits,all){
    const s=this.outfit.solver,W=s.wet,n=this.outfit.n
    if(all!=null){W.fill(all);this.damp=all>0}
    if(hits?.length){
      const X=s.at,A=s.heft
      for(let h=0;h<hits.length;h+=5){
        const [x,y,z,r,ml]=hits.subarray(h,h+5),R=r+.02,near=[]
        let area=0
        for(let i=0;i<n;i++){
          const a=X[4*i]-x,b=X[4*i+1]-y,c=X[4*i+2]-z
          if(Math.abs(b)<R&&a*a+b*b+c*c<R*R){near.push(i);area+=A[i]}
        }
        for(const i of near)W[i]=Math.min(1,W[i]+ml*.001/(SOAK*Math.max(area,1e-4)))
        this.damp||=near.length>0
      }
    }
    if(!this.damp)return
    // A quarter of the points each frame: water creeps to dry neighbours, sinks a little, and dries.
    const R=s.clothRing,X=s.at,keep=Math.exp(-4*dt/DRY),creep=Math.min(.5,4*dt*WICK)
    let most=0
    for(let i=this.turn=(this.turn+1)%4;i<n;i+=4){
      let sum=0,w=0
      for(let k=8*i;k<8*i+8;k++){const j=R[k],up=X[4*j+1]>X[4*i+1]?1.3:.7;sum+=W[j]*up;w+=up}
      const mean=sum/w
      // Threads hold a little water before they pass any on.
      if(mean>W[i]&&mean>.12||mean<W[i])W[i]+=(mean-W[i])*creep*Math.min(1,W[i]+mean)
      W[i]*=keep
      if(W[i]<.004)W[i]=0
      if(W[i]>most)most=W[i]
    }
    this.still=most>0?0:(this.still??0)+1
    if(this.still>8){W.fill(0);this.damp=false;this.still=0}
  }

  // What the old flesh adds to each skin point, from its nodes.
  sway(shift){
    const {node,weight}=this.hang,M=this.outfit.solver.skinMoved
    for(let i=0;i<this.outfit.ns;i++){
      let x=0,y=0,z=0
      for(let k=4*i;k<4*i+4;k++){const w=weight[k];if(w){const j=4*node[k];x+=shift[j]*w;y+=shift[j+1]*w;z+=shift[j+2]*w}}
      M[4*i]=x;M[4*i+1]=y;M[4*i+2]=z;M[4*i+3]=0
    }
  }

  frame(m,room={}){
    const start=performance.now(),o=this.outfit,s=o.solver
    m.on?.forEach((v,k)=>{if(v!==this.on[k]){this.on[k]=v;o.wear(k,v)}})
    if(m.tight&&m.tight!==this.tight)this.pull(m.tight)
    this.water(m.dt,m.hits,m.soak)
    // Flesh that takes the pressure itself needs no dents from here.
    if(!!m.load!==!!this.loading){this.loading=!!m.load;s.skinSoft.set(this.loading?new Float32Array(o.ns):o.arrays.skinSoft)}
    if(m.moved)s.skinMoved.set(m.moved)
    else if(m.shift&&this.hang)this.sway(m.shift)
    else if(this.moving)s.skinMoved.fill(0)
    this.moving=!!(m.moved||m.shift)
    if(!!m.moved!==!!this.soft){this.soft=!!m.moved;o.was=null} // the soft body came or went, and the skin is somewhere else at once
    let wind=null
    if(m.air){
      const u=this.wind.uniforms,a=m.air
      AIR.forEach((k,i)=>u[k].value.set(a[4*i],a[4*i+1],a[4*i+2],a[4*i+3]))
      u.windBalls.value.forEach((v,i)=>{const o=4*(AIR.length+i);v.set(a[o],a[o+1],a[o+2],a[o+3])})
      wind=(p,out)=>this.wind.at(p,out)
    }
    if(m.fresh)o.was=null
    o.step(m.dt,m.joints,{wind,fine:!!m.air&&m.air[11]>0,grab:m.grab,most:m.most,meet:m.meet,push:m.push,seat:m.seat})
    const at=room.at??new Float32Array(4*o.n),face=room.face??new Float32Array(4*o.n)
    at.set(s.ownAt);face.set(s.ownFaces)
    if(m.view)for(let i=0;i<o.n;i++)at[4*i+3]=Math.min(1,s.pressed[i]/4000)
    const out={at,face}
    // How the cloth is squeezed, for the fine wrinkles that are only drawn, and where hems hang over skin and cloth, for their shade: every other frame will do.
    this.paper=room.crease??this.paper
    if((this.sinceFine=(this.sinceFine??1)+m.dt)>.025){
      // Squeezed is what matters where it is seen, so on the arms as they are drawn, which push it together in the armpits.
      const d=this.drawn?.solver
      if(m.fine){if(d){d.ownAt.set(s.ownAt);d.ownFaces.set(s.ownFaces);this.drawn.dress(m.joints);d.raw.crease(this.sinceFine)}else s.raw.crease(this.sinceFine)}
      s.raw.edges(m.fine?3:1)
      this.sinceFine=0
      if(m.fine){const c=out.crease=this.paper??new Float32Array(4*o.n),hem=s.crease;c.set((d??s).crease);if(d)for(let i=3;i<c.length;i+=4)c[i]=hem[i];this.paper=null}
      const H=s.hems,S=this.shade
      let most=0
      for(let i=0;i<S.length;i+=2){
        const a=Math.max(0,Math.min(255,(H[i]+HEM[0])/HEM[1]*255+.5))|0,b=Math.min(255,H[i+1]/HEM[2]*255+.5)|0,d=Math.abs(a-S[i])+Math.abs(b-S[i+1])
        if(d>most)most=d
        S[i]=a;S[i+1]=b
      }
      if(most>2)out.hems=S.slice()
    }
    if(m.load)(out.load=room.load??new Float32Array(4*o.ns)).set(s.skinLoad)
    else if((this.told+=m.dt)>.2){
      let most=0
      const S=s.skinAt,D=this.dents
      for(let i=0;i<o.ns;i++)most=Math.max(most,Math.abs(S[4*i+3]-D[i]))
      if(most>SHOWN){for(let i=0;i<o.ns;i++)D[i]=S[4*i+3];out.dents=D.slice();this.told=0}
    }
    // Which skin lies under cloth just now, 0 to 255.
    if((this.since+=m.dt)>=(m.most<9?TOLD_LESS:TOLD)){
      const V=s.veil,W=this.veil
      let most=0
      for(let i=0;i<o.ns;i++){const v=Math.round(255*V[i]),d=Math.abs(v-W[i]);if(d>most)most=d}
      if(most>3){for(let i=0;i<o.ns;i++)W[i]=Math.round(255*V[i]);out.veil=W.slice();this.since=0}
    }
    out.ms=performance.now()-start
    return out
  }

  // How hard the band presses, for a line of text: kilopascals in the middle of it, and the deepest dent in millimetres.
  tell(){
    const o=this.outfit,s=o.solver,seen=new Set(),band=[]
    for(let r=0;r<this.taut.length;r+=16)for(let k=0;k<3;k++){const i=s.taut[r+k];if(i<this.head.garments[0].points[1]&&!seen.has(i)){seen.add(i);band.push(s.pressed[i])}}
    band.sort((a,b)=>a-b)
    let deep=0
    for(let i=0;i<o.ns;i++)deep=Math.max(deep,s.skinAt[4*i+3])
    return {kPa:(band[band.length>>1]??0)/1000,mm:1000*deep}
  }
}
