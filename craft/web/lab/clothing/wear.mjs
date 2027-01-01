// Wears a packed outfit through a movement and reports, for thrum_pipeline/sculpt/joint/clothing/check.py:
//   node wear.mjs <folder of outfit.json> job.json job.bin out.json out.bin
// `at` is what the page draws, `now` what the solver has. With `flesh` in the job the body is the soft one, and the page then draws the cloth
// of one frame on the flesh of the next.
import {readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {Dresser,Outfit} from './outfit.js'
import {openFlesh} from './soft.mjs'
import {loosen,unpack} from './solver.js'

const [folder,headFile,binFile,outHead,outBin]=process.argv.slice(2),slice=b=>b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength)
const job=JSON.parse(readFileSync(headFile)),a=unpack(job,slice(readFileSync(binFile))),head=JSON.parse(readFileSync(folder+'/outfit.json'))
const wasm=readFileSync(fileURLToPath(new URL('./cloth.wasm',import.meta.url))),o=await Outfit.open(wasm,head,await loosen(head,readFileSync(folder+'/outfit.bin')))
const flesh=job.flesh?await openFlesh(job.flesh):null,dresser=await Dresser.open(wasm,head,o.arrays),where=o.arrays.skinPoint
const size=16*head.joints,pose=f=>a.poses.subarray(f*size,(f+1)*size),keep={at:[],dent:[],pressed:[],load:[],hold:[],layer:[],faces:[],skin:[],now:[],veil:[]},ms=[]
// A gusty wind written as a plain formula, so the check needs nothing from the page.
const wind=v=>v?(t=>(p,out)=>{const g=1+.45*Math.sin(1.7*t)+.3*Math.sin(2.1*(p.x-v[0]*t)+3*p.y);return out.set(v[0]*g,v[1]*g+.2*Math.sin(5*p.x+3*t),v[2]*g)}):null
const moved=flesh?new Float32Array(4*o.ns):null,feel=()=>{for(let i=0;i<o.ns;i++){const k=4*where[i];moved[4*i]=flesh.point[k];moved[4*i+1]=flesh.point[k+1];moved[4*i+2]=flesh.point[k+2];moved[4*i+3]=1}}
if(flesh){o.solver.skinSoft.fill(0);flesh.step(pose(job.frames[0].pose),job.dt,null);feel();o.solver.skinMoved.set(moved)}
o.start(pose(job.frames[0].pose))
if(job.wet){const w=new Float32Array(o.n).fill(job.wet);o.solver.wet.set(w)}
if(job.knobs)o.solver.set(job.knobs)
if(job.nolimbs)o.solver.tag.fill(0)
for(const k of job.off??[])o.wear(k,false)
let t=0,veil=null
for(const f of job.frames){
  const blow=wind(f.wind),J=pose(f.pose),S=o.solver
  if(flesh){
    dresser.solver.ownAt.set(S.ownAt);veil=S.veil.slice()
    flesh.step(J,job.dt,S.skinLoad,where)
    feel()
    dresser.dress(J)
  }
  const s=performance.now()
  o.step(job.dt,J,{wind:blow?.(t)??null,grab:f.grab??null,moved})
  ms.push(performance.now()-s)
  t+=job.dt
  if(!flesh){dresser.solver.ownAt.set(S.ownAt);dresser.dress(J)}
  if(f.keep){
    keep.at.push(dresser.solver.at.slice());keep.now.push(S.at.slice());keep.dent.push(S.skinAt.filter((_,i)=>i%4===3));keep.pressed.push(S.pressed.slice());keep.load.push(S.skinLoad.slice())
    keep.hold.push(Float32Array.from(S.touch.filter((_,i)=>i%4===1)));keep.layer.push(Float32Array.from((S.layer??[]).filter((_,i)=>i%4===1)));keep.faces.push(S.faces.slice());keep.veil.push(flesh?veil:S.veil.slice())
    if(flesh)keep.skin.push(flesh.point.slice())
  }
}
const parts=[],arrays={}
let at=0
for(const [k,l] of Object.entries(keep)){if(!l.length)continue;const n=l[0].length,all=new Float32Array(n*l.length);l.forEach((v,i)=>all.set(v,i*n));arrays[k]={type:'f4',offset:at,count:all.length};parts.push(Buffer.from(all.buffer));at+=all.byteLength}
const sorted=[...ms].sort((x,y)=>x-y),q=p=>+sorted[Math.floor(p*(sorted.length-1))].toFixed(3)
writeFileSync(outBin,Buffer.concat(parts))
writeFileSync(outHead,JSON.stringify({arrays,ms:{best_tenth:q(.1),median:q(.5),worst_tenth:q(.9)}}))
