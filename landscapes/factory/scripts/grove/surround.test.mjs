import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {bankSites,surround} from './surround.mjs'
import {webDetail} from './browser-detail.mjs'

const world={seed:78,river:{enabled:true,fall:.023,datum:.19}}
const height=(x,z)=>.4-.023*z+x*.16
const pos=[[-6,0],[-6,12],[10,12],[10,0]].flatMap(([x,z])=>[x,height(x,z),z])
const ridge={pos,indices:[0,1,2,2,3,0]}
const limits=[-10,-12,10,0]
test('shoreline candidates stay on the rendered far mesh independent of triangle traversal',()=>{
  const a=bankSites(ridge,world,limits)
  const b=bankSites({pos,indices:[2,3,0,0,1,2]},world,limits)
  assert.deepEqual(a,b)
  assert.equal(new Set(a.map(p=>p.id)).size,a.length)
  assert(a.length>80)
  for(const p of a){
    assert(Math.abs(p.height-height(p.x,p.z))<1e-7)
    assert(Math.abs(p.grade-Math.hypot(.16,.023))<1e-7)
  }
  assert.throws(()=>bankSites(ridge,world,limits,{spacing:.01}))
})
test('the continuation uses existing far levels and creates its own stable instance ranges',()=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-horizon-'))
  try{
    const names=['rock-0','maple-1','willow-2','tuft-3']
    const registry=Object.fromEntries(names.map(name=>[name,{levels:[{name:name+'-2',triangles:4}]}]))
    const input={scene:{world},registry,instances:[]}
    const draws=names.map((name,i)=>({mesh:'mesh-'+name+'-2-x',tint:[.93,.84,.71,1],bank:[i,1],band:[1,.5,0,67]}))
    const path=join(dir,'plants.bin'),front=Buffer.alloc(28*4,7)
    writeFileSync(path,front)
    const stats=surround(input,ridge,null,limits,draws,dir,{reach:68,density:1.75})
    const bytes=readFileSync(path)
    assert.deepEqual(bytes.subarray(0,front.length),front)
    assert(stats.total>30&&stats.draws>=3&&stats.triangles===4*stats.total)
    assert.equal(stats.bytes,bytes.length-front.length)
    const ids=new Set()
    for(let b=front.length;b<bytes.length;b+=28){
      ids.add(bytes.readBigUInt64LE(b))
      const [x,y,z,scale]=[8,12,16,20].map(o=>bytes.readFloatLE(b+o))
      assert(y<height(x,z)&&scale>0)
    }
    assert.equal(ids.size,stats.total)
    for(const d of draws.slice(4))assert(d.bank[0]>=4&&d.shadow===false)
    const plan=webDetail(draws,bytes,'balanced')
    assert(plan.summary.sites===stats.total+4)
    assert(plan.draws.length>=4)
  }finally{rmSync(dir,{recursive:true,force:true})}
})

test('changing the geometry budget cannot reshuffle the survey palette',async()=>{
  const {fringePrototype}=await import('./surround.mjs')
  for(const triangles of [8,32,42,44,55,138]){
    const far={triangles}
    const probe=growth=>fringePrototype('rock',{},far,{tags:{growth}})
    assert(probe('water worn cobble'))
    assert(!probe('eroded jointed rock'))
    assert(fringePrototype('tuft',{},far,{parts:[{material:'sward'}]}))
    assert(!fringePrototype('tuft',{fringe:false},far,{parts:[{material:'sward'}]}))
  }
})

