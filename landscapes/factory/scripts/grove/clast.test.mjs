import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,writeFileSync,rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {Box3,Ray,Vector3,Matrix4} from 'three'
import {sha} from './files.mjs'
import {pebbleChart,pebble,grainSite} from './clast.mjs'
import {nearbyGravel,gravelHits} from './gravel-pick.mjs'
import {solidContact,solidAngles} from './solid-view.mjs'

const chart=pebbleChart(),b=Buffer.alloc(28)
b.writeFloatLE(.025,12)
b.writeInt16LE(32767,16)
b.set([136,192,1,71],24)
const hash=sha(b),site=grainSite(b,0)

test('a stream record and the retained chart reproduce the picked stone at both resolutions',()=>{
  const shape=pebble(chart,site)
  const middle=pebble(chart,site,1)
  assert.equal(shape.faces.length,112*3)
  assert.equal(middle.faces.length,28*3)
  assert.equal(pebble(chart,site,6.1).faces.length,0)
  assert.deepEqual(shape,pebble(JSON.parse(JSON.stringify(chart)),grainSite(b,0)))
  assert.deepEqual(shape.t,middle.t)
  for(const [i,x] of pebble(chart,site,site.radius*27-1e-5).p.entries())assert(Math.abs(x-middle.p[i])<1e-8)
  const clip=solidContact(shape.p,shape.faces,new Matrix4(),()=>0)
  const {samples,fit}=solidAngles({eye:[0,.4,.7]},{
    kind:'gravel',location:[0,.01,0],root:site.root},clip,()=>0)
  assert(fit.edgeSamples>6)
  assert(samples[4].fov<25)
  assert(samples[2].eye[1]<.08&&samples[3].eye[1]>.15)
  for(const s of samples.slice(1))assert(new Vector3(...s.eye).distanceTo(new Vector3(...s.at))>.15)
})

test('only resident gravel in front of the current selection may claim the pixel',t=>{
  const folder=mkdtempSync(join(tmpdir(),'grove-gravel-'))
  t.after(()=>rmSync(folder,{recursive:true,force:true}))
  const cells=[[2,-3]],layer={pages:[{hash,i:2,j:-3,counts:[1,0,0]}],chart,mineral:'basalt'}
  const ray=new Ray(new Vector3(0,.3,0),new Vector3(0,-1,0))
  const ground={distance:.3}
  function pick(pages,limit=ground){
    const hits=[limit]
    gravelHits({folder,layer,cells:pages},[ray],[.1],hits)
    return hits[0]
  }
  assert.equal(pick([[2,3]]),ground)
  const file=join(folder,hash+'.bin')
  writeFileSync(file,b)
  const hit=pick(cells)
  const box=new Box3(new Vector3(-1,-1,-1),new Vector3(1,1,1))
  assert.equal(nearbyGravel({folder,layer,cells},box,hit.record),null)
  assert(nearbyGravel({folder,layer,cells},box).cast(ray,.1,1)<.3)
  assert.equal(hit.record.row,0)
  assert.deepEqual(hit.record.site,site)
  assert.deepEqual(hit.record.page,[2,-3])
  assert(hit.distance>.27&&hit.distance<ground.distance)
  assert(hit.uv.every(x=>x>=0&&x<=1))
  assert.equal(hit.key,pick(cells).key)
  const twig={distance:.25}
  assert.equal(pick(cells,twig),twig)
  writeFileSync(file,Buffer.alloc(28))
  assert.throws(()=>pick(cells),/Corrupt/)
})
