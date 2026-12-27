// End-to-end test of the actual motor. Does not request a graphics device.
import assert from 'node:assert/strict'
import {mkdtempSync,writeFileSync,readFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {join,resolve} from 'node:path'
import {tmpdir} from 'node:os'
import {save,json,sha} from '../files.mjs'
import {reachMap} from '../reach.mjs'
const args=process.argv.slice(2)
assert(args.length===2&&args[0]==='--host','Pass --host /path/to/grove-thrum-probe')
const host=resolve(args[1])
const dir=mkdtempSync(join(tmpdir(),'grove-ground-'))
const scene={draws:[],settle:1,interval:1,shots:[{name:'Opening',eye:[-2,1.65,-2],at:[0,1.65,0],fov:58}],extent:[640,360],sun:[0,10],exposure:0,fps:30}
save(join(dir,'scene.json'),scene)
const player={radius:.24,eyeHeight:1.65,walkMps:1.78,sprintMps:5,stepHeight:.23,wadingDepth:.36}
let runs=0
async function survey(name,height,opts={}){
  const n=33,file=join(dir,name)
  const f=Buffer.alloc(4*n*n)
  for(let j=0;j<n;j++)for(let i=0;i<n;i++)f.writeFloatLE(height(-4+i/4,-4+j/4),4*(j*n+i))
  writeFileSync(join(dir,'floor.f32'),f)
  save(join(dir,'walk.json'),{player,origin:[-4,-4],size:[n,n],bounds:[-4,-4,4,4],step:.25,path:[],solids:[],sha256:sha(f),...opts})
  execFileSync(host,[join(dir,'scene.json'),file,'reach'],{env:{...process.env,GROVE_SCENE_DATA:dir}})
  await reachMap(dir,file,name)
  const m=readFileSync(join(file,'reach.u8')),q=json(join(file,'reach.json'))
  assert.equal(q.replay.blocked,0);assert(q.replay.ticks>0)
  runs++
  return {m,q}
}
const flat=()=>0
const all=await survey('clear',flat)
assert.equal(all.q.reachable,30*30)
const separated=await survey('cliff',x=>Math.min(1,Math.max(0,x))*1.25)
assert(separated.q.reachable===450&&separated.q.detachedM2===330/16)
const climb=await survey('climb',x=>Math.min(1,Math.max(0,x))*1.25,{player:{...player,maxGrade:1.3}})
assert.equal(climb.q.reachable,900)
const river=await survey('deep',x=>-.51*Math.max(0,1-Math.abs(x)*.5),{water:[0,0]})
assert(river.q.reachable<450)
const shoal=await survey('shallows',x=>-.33*Math.max(0,1-Math.abs(x)*.5),{water:[0,0]})
assert.equal(shoal.q.reachable,900)
const logs=[[-.28,-6,.43,6,.145],[2.95,.11,3.55,3,.14],[-8,2.58,-.8,2.6,.142],[-.555,-1,-.555,-1,.49],[1,1,1,1,.29]]
const {q,m}=await survey('logs',flat,{solids:logs})
assert(q.reachable<450&&q.detachedM2>10)
for(let i=0;i<1024;i++){
  const x=-3.875+i%32/4,z=-3.875+Math.floor(i/32)/4
  const enters=logs.some(([a,b,c,d,r])=>{
    const f=Math.min(1,Math.max(0,((x-a)*(c-a)+(z-b)*(d-b))/((c-a)**2+(d-b)**2||1)))
    return Math.hypot(x-a-f*(c-a),z-b-f*(d-b))<player.radius+r
  })
  assert.equal(m[i]===0,enters||Math.max(Math.abs(x),Math.abs(z))>4-player.radius)
}
console.log(JSON.stringify({dir,runs,shapeSamples:m.length,logReach:q.reachable,cliffReach:separated.q.reachable}))
