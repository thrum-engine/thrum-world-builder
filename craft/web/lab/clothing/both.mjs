// Cloth and flesh acting on each other, without a browser: how far does the waistband sink in, and does the skin stay smooth?
//   node web/lab/clothing/both.mjs ciara poses.f4 [cloth.wasm]
// poses: skinning matrices, 16 floats a joint, first the frames of standing still, then a walk of 60. Reads the softbody study's solver and data.
// The same flesh is run twice, dressed and undressed; the difference between the two is what the clothes do.

import {readFileSync} from 'node:fs'
import {openFlesh} from './soft.mjs'
import {Play,packAir,AIR_SIZE} from './play.js'
import {loosen} from './solver.js'
import {Wind} from '../wind.js'

const here=f=>new URL(f,import.meta.url),slice=u=>{const b=readFileSync(u);return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength)},json=u=>JSON.parse(readFileSync(u)),data=f=>here('../../public/lab/'+f)
const [id,posefile,wasmfile]=process.argv.slice(2),DT=1/60
class V{constructor(x=0,y=0,z=0,w=0){this.set(x,y,z,w)}set(x,y,z,w=0){this.x=x;this.y=y;this.z=z;this.w=w;return this}copy(v){return this.set(v.x,v.y,v.z,v.w)}multiplyScalar(k){this.x*=k;this.y*=k;this.z*=k;return this}addScaledVector(v,k){this.x+=v.x*k;this.y+=v.y*k;this.z+=v.z*k;return this}}

const head=json(data(`clothing/${id}/outfit.json`)),play=await Play.open({wasm:slice(wasmfile??here('./cloth.wasm')),head,buffer:await loosen(head,readFileSync(data(`clothing/${id}/outfit.bin`)))}),A=play.outfit.arrays,S=play.outfit.solver
const pressed=await openFlesh(id),plain=await openFlesh(id),P=new Float32Array(slice(posefile)),size=16*head.joints,still=P.length/size-61,ns=head.skin
const patch=[...A.patch],collar=patch.filter(i=>A.skinRest[4*i+1]>head.measures.chest_y),waist=patch.filter(i=>A.skinRest[4*i+1]<=head.measures.chest_y)
const band=new Set();for(let r=0;r<A.taut.length;r+=16)if(A.taut[r]<head.garments[0].points[1])for(let k=0;k<3;k++)band.add(A.taut[r+k])

let load=null
function frame(f,wind){
  const J=P.slice(size*f,size*(f+1))
  pressed.step(J,DT,load,A.skinPoint);plain.step(J,DT)
  const moved=new Float32Array(4*ns)
  for(let i=0;i<ns;i++){const k=4*A.skinPoint[i];for(let d=0;d<3;d++)moved[4*i+d]=pressed.point[k+d];moved[4*i+3]=1}
  const o=play.frame({dt:DT,joints:J,moved,load:true,air:wind&&!wind.calm?packAir(wind,new Float32Array(AIR_SIZE)):null})
  load=o.load
  return o
}
// How far the skin under the band goes in, along the way the undressed skin faces, millimetres.
function sinks(){
  const N=plain.solver.normal,out=new Map()
  for(let r=0;r<S.touch.length;r+=4){
    if(!band.has(S.touch[r])||S.touch[r+2]>>>31)continue
    const i=S.touch[r+1],k=4*A.skinPoint[i]
    out.set(i,-1000*((pressed.point[k]-plain.point[k])*N[k]+(pressed.point[k+1]-plain.point[k+1])*N[k+1]+(pressed.point[k+2]-plain.point[k+2])*N[k+2]))
  }
  const l=[...out.values()].sort((a,b)=>a-b)
  return {mean:l.reduce((a,b)=>a+b,0)/l.length,least:l[Math.floor(.05*l.length)],most:l[Math.floor(.95*l.length)]}
}
// How far a point stands out from the mean of its neighbours, over what it would without clothes. A smooth dent scores low, a spike high.
const move=new Float32Array(3*ns)
function rough(list){
  for(let i=0;i<ns;i++){const k=4*A.skinPoint[i];for(let d=0;d<3;d++)move[3*i+d]=pressed.point[k+d]-plain.point[k+d]}
  const out=[]
  let deep=0
  for(const i of list){
    const m=[0,0,0]
    let c=0
    for(let k=8*i;k<8*i+8;k++){const j=A.skinRing[k];if(j!==i){c++;for(let d=0;d<3;d++)m[d]+=move[3*j+d]}}
    out.push(1000*Math.hypot(...m.map((v,d)=>v/c-move[3*i+d])))
    deep=Math.max(deep,1000*Math.hypot(move[3*i],move[3*i+1],move[3*i+2]))
  }
  out.sort((a,b)=>a-b)
  return {spike:out.at(-1),hundredth:out[Math.floor(.99*out.length)],moved:deep}
}
for(const [name,frames,f,level] of [['standing',120,i=>i%still,0],['walking',150,i=>still+i%60,0],['walking in wind',150,i=>still+i%60,.6]]){
  const wind=new Wind({Vector3:V,Vector4:V}),worst={}
  wind.level=level
  let top=0,finite=true
  const deep=[]
  for(let i=0;i<frames;i++){
    wind.step(DT,i*DT)
    frame(f(i),wind)
    if(i<40)continue
    deep.push(sinks())
    for(const [k,l] of [['collar',collar],['waist',waist]]){const r=rough(l),w=worst[k]??={spike:0,hundredth:0,moved:0};for(const q in w)w[q]=Math.max(w[q],r[q])}
    for(let k=0;k<load.length;k+=4){const v=Math.hypot(load[k],load[k+1],load[k+2]);if(v>top)top=v;if(!Number.isFinite(v))finite=false}
  }
  const mean=k=>(deep.reduce((a,d)=>a+d[k],0)/deep.length).toFixed(1),told=play.tell()
  console.log(id.padEnd(7),name.padEnd(16),`band ${told.kPa.toFixed(2)} kPa, sinks in ${mean('mean')} mm on average (${mean('least')} to ${mean('most')} round the waist)`,`| hardest anywhere ${(top/1000).toFixed(1)} kPa`,...Object.entries(worst).map(([k,w])=>`| ${k}: a point stands out by at most ${w.spike.toFixed(1)} mm, one in a hundred by ${w.hundredth.toFixed(1)}`),finite?'':'NOT FINITE')
}
