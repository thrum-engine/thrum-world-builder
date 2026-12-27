import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,rmSync} from 'node:fs'
import {Vector3} from 'three'
import {fileHash,save} from './files.mjs'
import {radial,referenceFocal,coverage,projected,spread,tierIndex} from './foliage-detail.mjs'
import {cameraPath,inspectBands} from './continuity.mjs'
import {filmCounters} from './workload.mjs'
import {sightline} from './trace.mjs'

const view={eye:[0,1.5,0],at:[0,1.5,-1],fov:58}
const near={mesh:'mesh-fir-1-0-bark',band:[3,1.5,0,10],bank:[0,1]}
const leaf={...near,mesh:'mesh-fir-1-0-leaf'}
const far={mesh:'mesh-fir-1-1-bark',band:[3,1.5,10,50],bank:[0,2]}
const scene={extent:[1280,720],draws:[near,leaf,far],foliageReplay:radial}
const bytes=Buffer.alloc(56)
for(const i of [0,1]){
  bytes.writeBigUInt64LE(12345678901234567n+BigInt(i),i*28)
  bytes.writeFloatLE(-9,i*28+16)
  bytes.writeFloatLE(1,i*28+20)
}

test('one radial reference is invariant under lateral view, density and internal scale changes',()=>{
  assert.equal(referenceFocal(58),360/Math.tan(29*Math.PI/180))
  const f=referenceFocal(58)
  assert.equal(projected(f,0,0,0,1,1),Infinity)
  assert.equal(projected(f,0,4,-3,2,1),projected(f,0,0,-10,2,2))
  const shoot=(width,root)=>sightline(view,[width,width*9/16],.5,.5,radial).visible(near.band,root,1)
  assert(shoot(1280,new Vector3(0,0,-9)))
  assert(shoot(640,new Vector3(0,0,-9)))
  assert(!shoot(1280,new Vector3(6,0,-9)))
  const path=cameraPath({rows:['Native','Half','Percent85'].map((scale,i)=>
    ({...view,quality:{scale},clock:20*i,delta:20,presented:i+1}))},scene)
  assert.deepEqual(path.map(p=>p.height),[720,360,612])
  const result=inspectBands(scene.draws,bytes,path,scene.extent,{scene})
  assert.equal(result.changes,0)
  assert.equal(result.scaleOnly,0)
  assert.equal(result.byFamily.fir.switches,0)
})

test('material parts share a blend interval and reduced banks have their own upper cutoff',()=>{
  const {index,cutoffs}=tierIndex(scene,bytes)
  const px=referenceFocal(58)*3/10
  assert.equal(index.get(near),index.get(leaf))
  assert(!tierIndex({...scene,foliageReplay:undefined},bytes))
  const high={},low={}
  for(const amount of [.94,.99,1,1.045]){
    assert(coverage(index.get(near)[0],0,px*amount,cutoffs,high))
    assert(coverage(index.get(far)[0],0,px*amount,cutoffs,low))
    assert.equal(high.lo,0)
    assert.equal(high.hi,low.lo)
    assert.equal(low.hi,1)
    assert.equal(low.sink,1)
    assert(high.hi>0&&high.hi<1)
  }
  assert(!coverage(index.get(far)[1],1,px*1.03,cutoffs,low))
  assert(coverage(index.get(near)[0],0,Infinity,cutoffs,high))
  assert.equal(high.hi,1)
  assert.throws(()=>tierIndex(scene,bytes.subarray(0,28)),/Invalid plant bank/)
})

test('terminal coverage contracts at a stable distance unique to the placement',()=>{
  const {index,cutoffs}=tierIndex(scene,bytes),out={}
  const last=index.get(far)[0],at=cutoffs[0]
  assert.notEqual(cutoffs[0],cutoffs[1])
  assert(Math.abs(at/(referenceFocal(58)*3/50)-1-spread(bytes.readBigUInt64LE()))<1e-6)
  assert(!coverage(last,0,at*.69,cutoffs,out))
  assert(coverage(last,0,at*.85,cutoffs,out))
  assert(Math.abs(out.sink-.5)<1/65535)
  assert(coverage(last,0,at,cutoffs,out))
  assert.equal(out.sink,1)
})

test('a film recovers frame counters only from its own camera submissions',t=>{
  const root=mkdtempSync(join(tmpdir(),'grove film counters '))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const sample={...view,draw:{trianglesFoliage:231},submission:12}
  const path=join(root,'thrum.json')
  save(path,{shots:[sample]})
  const trip={source:fileHash(path),pose:[{...view,submission:12}]}
  assert.deepEqual(filmCounters(root,{},trip),[sample])
  assert.throws(()=>filmCounters(root,{}, {...trip,pose:[{...view,submission:14}]}),/submission/)
  save(path,{shots:[]})
  assert.throws(()=>filmCounters(root,{},trip),/do not match/)
  const receipt={package:'browser',images:[{status:{...sample,presented:12}}]}
  const web=join(root,'receipt.json')
  save(web,receipt)
  assert.equal(filmCounters(root,receipt,{...trip,source:fileHash(web)})[0].draw.trianglesFoliage,231)
})
