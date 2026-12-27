import test from 'node:test'
import assert from 'node:assert/strict'
import {Surface} from './mesh.mjs'
import {point} from './math.mjs'
import {growStem,junctionStats} from './shoot-junction.mjs'

test('the first open ring fits inside every wall of the parent, including low-sided shafts',()=>{
  for(const sides of [3,4,7])for(const detail of [false,true]){
    const wood=new Surface('cane')
    const report=junctionStats()
    const base=point(0,0,0),tip=point(0,1,0)
    const parent=growStem(wood,[base,tip],[.047,.047],sides,{cap:'both'},{support:true})
    const fork=point(0,.64,0),end=point(.32,.68,0),path=[fork,point(.179,.654,0),end]
    const axis=path[1].clone().sub(fork).normalize()
    const {room,exit,inside}=parent(fork,axis)
    assert(inside&&exit>=room)
    assert(Math.abs(room-.047*Math.cos(Math.PI/sides))<1e-8)
    const start=wood.count
    growStem(wood,path,[.05,.018,.006],5,
      {wind:t=>[t,0,0,.4],flute:()=>1.19,taperUV:true},
      {parent,report,detail})
    assert.equal(report.shoots,1)
    assert.equal(report.oldOverhangs,1)
    assert.equal(report.unverified,0)
    assert.equal(report.collars,Number(detail))
    for(let i=0;i<6;i++){
      const d=point().fromArray(wood.p,3*(start+i)).distanceTo(fork)
      assert(d<room&&d+report.smallestInset<=room+1e-9)
      assert.deepEqual(wood.wind.slice(4*(start+i),4*(start+i+1)),[0,0,0,102])
    }
    const p=wood.count-6
    assert.deepEqual(wood.wind.slice(4*p,4*p+4),[255,0,0,102])
    assert(Math.abs(end.distanceTo(point().fromArray(wood.p,3*p))-.006*1.19)<1e-8)
  }
})

test('an outside start cannot be certified just because its tangent crosses the wood',()=>{
  const part=new Surface('cane'),report=junctionStats()
  const parent=growStem(part,[point(),point(0,1,0)],[.05,.03],7,{cap:'both'},{support:true})
  const path=[point(-.139,.45,0),point(.17,.5,0)]
  growStem(part,path,[.021,.003],5,{},{parent,report,detail:true})
  assert.equal(report.unverified,1)
  assert.equal(report.smallestInset,null)
  assert.equal(report.collars,0)
})

