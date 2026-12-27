import test from 'node:test'
import assert from 'node:assert/strict'
import {seatedTier} from './surface-tier.mjs'
import {joinMeshes,ridgeLoss} from './integration/root-clearance.mjs'
import {sameBoundary} from './integration/terrain-seam.mjs'
import {lowEdges} from './integration/plant-contact.mjs'
import {issues} from './contacts.mjs'
import {prototypeRanges} from './banks.mjs'

test('reducing an assembly restores only the roots crossing a hollow or ridge',()=>{
  const spec={size:[3,3],step:1,origin:[0,0],bounds:[0,0,2,2],solids:[],player:{radius:.24,stepHeight:.23}}
  for(const sign of [1,-1]){
    const heights=[0,sign,0,0,sign,0,0,sign,0]
    const g=.05*sign
    const points=[0,g,0,1,sign+g,0,2,g,0,1,sign+g,.5, 0,g,1,.1,g+.1*sign,1,.2,g+.2*sign,1,0,g,2]
    const original=[0,1,3,1,2,3,4,5,7,5,6,7],reduced=[0,2,3,4,6,7]
    const count=f=>{
      const check=ridgeLoss(spec,heights)
      check.check(points,f)
      return check.report.under+check.report.over
    }
    assert.equal(count(original),0)
    assert.equal(count(reduced),1)
    const result=seatedTier(points,original,reduced,{spec,heights})
    assert.equal(result.retained,1)
    assert.equal(count(result.indices),0)
    assert.equal(result.indices.length,9)
    assert.deepEqual(result.indices.slice(0,3),[4,6,7])
    const again=seatedTier(points,original,result.indices,{spec,heights})
    assert.equal(again.retained,0)
    assert.equal(again.indices,result.indices)
  }
})

test('only registered levels of the requested joint family enter the triangle totals',()=>{
  const row={mesh:'joint-0--1-fibre',alternatives:{levels:[['joint-0--1-other',.02]]}}
  assert.deepEqual(joinMeshes([row,{mesh:'plant-0'},row,{mesh:'joint-2'}],'joint-'),
    [['joint-0--1-fibre.glb','joint-2.glb'],['joint-0--1-other.glb']])
  assert.throws(()=>joinMeshes([{mesh:'joint-../../else'}],'joint-'))
  assert.throws(()=>joinMeshes([row,{mesh:'joint-0--1-other'}],'joint-'))
})

test('a tile can change detail alone only when directed edges still cover the same heights',()=>{
  const a={j:3,a:0,c:1,h:-2,y:1},b={j:3,a:1,c:2,h:1,y:3}
  assert(sameBoundary([a,b],[b,a]))
  for(const pair of [[a],[b,b],[a,{...b,h:1.00001}],[a,{...b,j:1}],[a,{j:3,a:2,c:1,h:3,y:1}]]){
    assert(!sameBoundary([a,b],pair))
  }
})

test('a reduced tuft can mix a wide foot and a stem planted on just one point',()=>{
  const p=[0,-.01,0,1,-.01,0,1,1,0,2,-.01,0,2,1,0]
  const faces=[0,1,2,2,3,4]
  assert.equal(lowEdges(p,faces).length,1)
  const checked=lowEdges(p,faces,false,true)
  assert.equal(checked.length,2)
  assert.deepEqual(checked[1],[[2,-.01,0],[2,-.01,0]])
  assert.throws(()=>lowEdges(p,[],false,true),/No edges/)
})

test('unmeasured cover is explicit and a distant failure is never hidden by a good close mesh',()=>{
  const base={plants:{},seating:{},roots:{},tillers:null,seam:null,needles:null}
  assert.deepEqual(issues(base),[])
  const bad={...base,roots:{roots:{exceeded:0,alternates:{crests:{over:1}}}},tillers:{uncovered:1},
    plants:{fern:{uncertain:2}},seam:{valid:false},needles:{actual:{above2mm:1}}}
  assert.deepEqual(issues(bad),['plants/fern','joins/roots/alternates','needle litter','tillers','survey rim'])
})

test('plant switch distances stay in prototype metres, independent of neighbouring sizes',()=>{
  const ranges=[2.5,6,15]
  assert.deepEqual(prototypeRanges('sorrel-2',ranges),ranges)
  assert.deepEqual(prototypeRanges('rock-3',ranges),[10,36,64])
  assert.deepEqual(prototypeRanges('rock-8',ranges),[8,23,55])
})

test('a short root chord stays below the step limit outside the game player’s collision radius',()=>{
  const heights=[0,-.02,0,0,-.02,0,0,-.02,0]
  const points=[0,.212,0,1,.192,0,2,.212,0,1,.192,.5]
  const original=[0,1,3,1,2,3],reduced=[0,2,3]
  const spec={size:[3,3],step:1,origin:[0,0],bounds:[0,0,2,2],solids:[],player:{radius:.27,stepHeight:.23}}
  const check=ridgeLoss(spec,heights)
  check.check(points,reduced)
  assert.equal(check.report.over+check.report.under,0)
  const keep=()=>seatedTier(points,original,reduced,{spec,heights})
  assert.deepEqual(keep(),{indices:original,retained:1})
  spec.player.stepHeight=.24
  assert.deepEqual(keep(),{indices:reduced,retained:0})
  spec.player.stepHeight=.23
  spec.solids=[[1,0,1,0,.2]]
  assert.deepEqual(keep(),{indices:reduced,retained:0})
})
