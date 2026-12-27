import test from 'node:test'
import assert from 'node:assert/strict'
import {pairViews} from './match.mjs'
import {retainWalk,cameraAgreement} from './film-control.mjs'

const shot={name:'face',pose:[1,2,3,4,5,6,40],extent:[1280,720],time:4,scale:'75%',tier:null,adaptive:false}
const run={world:'forest',revision:'a',renderer:'Thrum',domain:{profile:'RGBA8'},atmosphere:{sun:[201,6]},shots:[shot]}
const compare=change=>pairViews(run,{...run,shots:[{...shot,...change}]})
test('actual render scale can differ at the same canvas size',()=>{
  const result=compare({adaptive:true,scale:'Half',tier:2})
  assert.equal(result.matched,0)
  assert.deepEqual(result.counts,{adaptive:1,scale:1,tier:1})
  const adaptive={...run,shots:[{...shot,scale:'Native',tier:0,adaptive:true}]}
  assert.deepEqual(pairViews(adaptive,adaptive).counts,{adaptive:1})
  assert.equal(compare({scale:null}).matched,0)
})
test('hold camera, time and light while allowing a new engine build',()=>{
  assert.equal(compare({}).matched,1)
  assert.deepEqual(compare({pose:[1,2.1,3,4,5,6,40],time:4.03}).counts,{camera:1,clock:1})
  assert.deepEqual(compare({pose:[1,2,3,4,5,6,42]}).counts,{camera:1})
  assert.deepEqual(pairViews(run,{...run,atmosphere:{sun:[201,7]}}).counts,{lighting:1})
  assert.deepEqual(pairViews(run,{...run,domain:{profile:'ASTC'}}).counts,{device:1})
  const report=pairViews(run,{...run,revision:'b'})
  assert.equal(report.matched,1)
  assert.equal(report.sameEngine,false)
  assert.throws(()=>pairViews(run,{...run,world:'basin'}))
})
test('an archived walk retains the history before a crossing and exposes any deviation',()=>{
  const scene={fps:30,interval:1,shots:Array.from({length:450},(_,i)=>({name:'test',follow:i>=120}))}
  const receipt={mode:'film',summary:{frames:450}}
  assert.throws(()=>retainWalk(structuredClone(scene),receipt,{duration:4}),/walk/)
  assert.throws(()=>retainWalk(structuredClone(scene),receipt,{duration:16}),/duration/)
  retainWalk(scene,receipt,{duration:8})
  assert.equal(scene.shots.length,240)
  assert.equal(scene.shots[119].follow,false)
  assert.equal(scene.shots[120].follow,true)
  const pose=scene.shots.map((_,i)=>({eye:[1,2,i],at:[1,2,i+1],fov:48,simulationUs:33333*i}))
  const short=structuredClone(pose.slice(0,200))
  assert.equal(cameraAgreement(pose,short).matched,true)
  short[175].eye[1]+=.0002
  assert.equal(cameraAgreement(pose,short).firstChanged,175)
  short[74].simulationUs+=2
  assert.equal(cameraAgreement(pose,short).firstChanged,74)
})

test('camera parity and projected mineral parity are independent observations',()=>{
  const marked={...run,formation:{pieces:63,transforms:'stone',scarp:'cliff'}}
  assert(pairViews(marked,marked).sameFormation)
  assert.equal(pairViews(run,marked).sameFormation,undefined)
  const changed=pairViews(marked,{...marked,formation:{...marked.formation,scarp:'weathered'}})
  assert.equal(changed.sameFormation,false)
  assert.equal(changed.matched,1)
})


test('equal browser times can compare different temporal samples after an upload change',()=>{
  const take=(submission)=>({...run,shots:[{...shot,submission}]})
  assert.deepEqual(pairViews(take(81),take(82)).counts,{sample:1})
  assert.equal(pairViews(take(105),take(105)).matched,1)
})
