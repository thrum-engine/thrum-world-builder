import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs'
import sharp from 'sharp'
import {save,fileHash} from './files.mjs'
import {thrumFloor,visitTrack,mapVisit} from './visit-map.mjs'

function directory(t){
  const dir=mkdtempSync(join(tmpdir(),'grove-visit-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  return dir
}

// A return across a raised walkway, with two stops at the same end.
const steps=[[0,0,0],[1,.1,0],[2,.2,0],[1,.1,0],[0,0,0]]
const report={ticks:4,knots:3,leg:2,travelM:4,foot:[...steps.at(-1)],checkpoints:[
  {knot:0,target:[0,0],tolerance:.5,arrival:{tick:0,at:[0,0],offset:0}},
  {knot:1,target:[2,.2],tolerance:.5,arrival:{tick:2,at:[2,0],offset:.2}},
  {knot:1,target:[2,0],tolerance:.5,arrival:{tick:2,at:[2,0],offset:0}},
  {knot:2,target:[0,0],tolerance:.5,arrival:{tick:4,at:[0,0],offset:0}}
]}

test('map verifies the measured return to spawn and the overlapping arrivals against individual ticks',()=>{
  const {trace}=visitTrack(steps,report)
  assert.deepEqual(trace,[[0,0],[1,0],[2,0],[1,0],[0,0]])
  assert.throws(()=>visitTrack(steps.slice(1),report),/Missing fixed/)
  for(const [alter,expected] of [
    [(s,r)=>r.foot[2]=1,/Final foot/],[(s,r)=>r.leg--,/Incomplete/],
    [s=>s[2][0]+=.001,/fixed step/],[s=>s[1][1]=NaN,/Invalid movement/],
    [s=>s[1][2]=30,/length/],[(s,r)=>r.checkpoints[3].arrival=null,/Skipped/]
  ]){
    const copy=structuredClone({steps,report})
    alter(copy.steps,copy.report)
    assert.throws(()=>visitTrack(copy.steps,copy.report),expected)
  }
})

test('Thrum relief follows the supplied triangle split and refuses changed heights',t=>{
  const dir=directory(t),file=join(dir,'floor.f32')
  writeFileSync(file,Float32Array.of(0,1,1,0))
  save(join(dir,'walk.json'),{origin:[-4,-3],step:8,size:[2,2],bounds:[-3,-2,3,4],sha256:fileHash(file)})
  const {bounds,height}=thrumFloor(dir)
  assert.deepEqual(bounds,[-3,-2,3,4])
  assert.equal(height(0,1),0)
  assert.equal(height(2,1),.25)
  writeFileSync(file,Float32Array.of(0,0,0,0))
  assert.throws(()=>thrumFloor(dir),/Visit floor changed/)
})

test('a visit map paginates repeated stops and preserves the same hashes until the measured profile changes',async t=>{
  const dir=directory(t),file=join(dir,'steps.json')
  const ground={bounds:[0,-1,6,9],height:(x,z)=>Math.sin(x+z),water:[.2,.01]}
  const options={title:'Pine & <Ash>',walk:true,engine:'Thrum'}
  const many={...report,checkpoints:[...report.checkpoints,...Array(9).fill(report.checkpoints.at(-1))]}
  save(file,steps)
  const draw=()=>mapVisit(dir,many,ground,options)
  const proof=await draw()
  assert.equal(proof.stepsHash,fileHash(file))
  assert.equal(proof.map,'visit.png')
  assert.deepEqual(proof.sheets.map(r=>r.file),['visit.png','visit-2.png'])
  for(const {file,hash} of proof.sheets){
    assert.equal(fileHash(join(dir,file)),hash)
    const {format,width,height}=await sharp(join(dir,file)).metadata()
    assert.deepEqual([format,width,height],['png',1392,1080])
  }
  assert.notEqual(proof.sheets[0].hash,proof.sheets[1].hash)
  assert.deepEqual(await draw(),proof)
  save(file,steps.map(([x,y,z])=>[x,0,z]))
  const level=await draw()
  assert.notEqual(level.stepsHash,proof.stepsHash)
  assert.notEqual(level.sheets[0].hash,proof.sheets[0].hash)
  await assert.rejects(mapVisit(dir,report,{...ground,bounds:[10,10,20,20]},options),/outside the terrain/)
})
