// Runs the solver over a list of stages, for the offline tailor: node sew.mjs job.json job.bin out.json out.bin
// A stage lasts `seconds`; each of its knobs slides from its first number to its second, and `poses` names the joint matrices it plays.
import {readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {Clear} from './clear.js'
import {Solver,unpack} from './solver.js'

const [headFile,binFile,outHead,outBin]=process.argv.slice(2)
const job=JSON.parse(readFileSync(headFile)),raw=readFileSync(binFile)
const a=unpack(job,raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength))
const s=await Solver.load(readFileSync(fileURLToPath(new URL('./cloth.wasm',import.meta.url))))
for(const k of ['skinRest','skinBone','skinWeight','skinRing','skinFace','skinMask','skinSoft','skinArea','skinBroad','skinSlim','patch','at','light','heft','weigh','tag','tri','taut','fold','far','stitch','touch','touchRing','layer','pin','web','grip','clothRing','rim','limb','legs'])if(a[k]?.length)s.make(k,a[k])
s.make('joints',16*job.joints)
const n=a.at.length/4,ns=a.skinRest.length/4
s.make('skinAt',ns);s.make('skinFaces',ns);s.make('skinLoad',ns);s.make('speed',n);s.make('faces',n);s.make('pressed',n);s.make('wet',n)
const size=16*job.joints,report=[],keep=[]
// Limbs are given in the rest pose and go with their joints.
const limbs=a.limb?.slice(),legs=a.legs?.slice()
const clear=job.arms.length?new Clear(a,job.arms):null,J=new Float32Array(size)
const load=i=>{
  J.set(a.poses.subarray(i*size,(i+1)*size))
  clear?.turn(J.slice(),J)
  s.joints.set(J)
  for(const [joints,own,to] of [[job.limbJoints,limbs,s.limb],[job.legJoints,legs,s.legs]])joints?.forEach((j,k)=>{for(const e of [0,4]){const [x,y,z,r]=own.subarray(8*k+e,8*k+e+4),m=16*j;to.set([J[m]*x+J[m+4]*y+J[m+8]*z+J[m+12],J[m+1]*x+J[m+5]*y+J[m+9]*z+J[m+13],J[m+2]*x+J[m+6]*y+J[m+10]*z+J[m+14],r],8*k+e)}})
}
load(0)
s.set({calm:1,...job.knobs})
s.ready()
if(a.near){s.dents('near').set(a.near);s.dents('wide').set(a.wide)}
let first=true
for(const stage of job.stages){
  const frames=Math.max(1,Math.round(stage.seconds*60)),t0=performance.now()
  if(stage.still)s.rest()
  for(let f=1;f<=frames;f++){
    const u=f/frames
    for(const [k,v] of Object.entries(stage.knobs??{}))s.set({[k]:Array.isArray(v)?v[0]+(v[1]-v[0])*u:v})
    const [from,to]=stage.poses??[0,0]
    load(from+Math.round((to-from)*u))
    s.pose(first);first=false
    s.walk(stage.walk??4)
    s.frame(1/60)
    if(stage.keep&&(f%stage.keep===0||f===frames))keep.push(s.at.slice())
  }
  // How fast it still moves, and how open the seams are.
  let fast=0,open=0
  for(let i=0;i<n;i++)fast=Math.max(fast,Math.hypot(...s.speed.subarray(4*i,4*i+3)))
  if(a.stitch)for(let i=0;i<a.stitch.length;i+=4){const p=4*a.stitch[i],q=4*a.stitch[i+1];open=Math.max(open,Math.hypot(s.at[p]-s.at[q],s.at[p+1]-s.at[q+1],s.at[p+2]-s.at[q+2]))}
  report.push({stage:stage.name,frames,ms_a_frame:+((performance.now()-t0)/frames).toFixed(2),fastest_m_s:+fast.toFixed(3),widest_seam_mm:+(1000*open).toFixed(2)})
}
const out={joints:J,at:s.at,speed:s.speed,touch:s.touch,layer:s.layer,skinAt:s.skinAt,skinFaces:s.skinFaces,pressed:s.pressed,skinLoad:s.skinLoad,taut:s.taut,near:s.dents('near'),wide:s.dents('wide')}
if(keep.length){const k=new Float32Array(keep.length*4*n);keep.forEach((v,i)=>k.set(v,i*4*n));out.film=k}
const head={arrays:{},report},parts=[]
let at=0
for(const [k,v] of Object.entries(out)){if(!v)continue;const b=Buffer.from(v.buffer,v.byteOffset,v.byteLength);head.arrays[k]={type:v instanceof Float32Array?'f4':'u4',offset:at,count:v.length};parts.push(Buffer.from(b));at+=b.length}
writeFileSync(outBin,Buffer.concat(parts));writeFileSync(outHead,JSON.stringify(head))
