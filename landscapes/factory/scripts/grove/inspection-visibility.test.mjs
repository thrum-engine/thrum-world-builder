import test from 'node:test'
import assert from 'node:assert/strict'
import {Box3,Ray,Vector3 as V} from 'three'
import {clearViews,connection,viewTest,inspectSections,sectionCandidates} from './inspection-visibility.mjs'

const floor=()=>0
const shot={eye:[0,1.8,5],at:[0,.8,0],fov:50}
const hidden={eye:[0,1,1.3],at:[0,1,0],fov:58}

test('inspection sees a close obstruction and keeps the original query for regression',()=>{
  const slab={box:new Box3(new V(-1,0,-1),new V(1,2,1)),cast:(o,d,t)=>Math.min(t,.89)}
  const neighbour={box:new Box3(new V(-1,0,1.05),new V(1,2,1.29)),
    cast:(o,d,t)=>Math.abs(o.x)<.22?.055:t}
  const look=viewTest(slab,[neighbour],floor)
  const {samples,audit:[a]}=clearViews([shot,hidden],look,floor)
  assert.equal(samples[0],shot)
  assert.equal(a.before.centre,'clipped')
  assert.equal(a.before.visible,0)
  assert.equal(a.after.centre,'subject')
  assert.equal(a.after.visible,25)
  assert.deepEqual(samples[1].at,hidden.at)
  assert.equal(samples[1].fov,hidden.fov)
  assert.equal(samples[a.original],hidden)
})

test('a clear view stays put even when the subject is below the original eye',()=>{
  const obj={cast:(o,d,t)=>t*.55}
  const look=viewTest(obj,[],floor)
  const {samples,audit}=clearViews([shot,hidden],look,floor)
  assert.deepEqual(samples,[shot,hidden])
  assert.equal(audit[0].original,undefined)
  assert.equal(audit[0].after.clipped,0)
})

test('an intervening rise counts as a blocker',()=>{
  const obj={cast:(o,d,t)=>t*.8}
  const look=viewTest(obj,[],(x,z)=>z>.5&&z<.7?1.6:0)
  assert.equal(look(hidden).centre,'obscured')
})


test('an uphill bank cannot silently turn the low plant inspection into a second overhead shot',()=>{
  const upward={eye:[0,1.8,1],at:[0,1,0],fov:51}
  const camera={...shot,at:[0,.9,0]}
  const plant=()=>({front:1,covered:0,clipped:0})
  const hill=(x,z)=>Math.max(0,1.9*z-.16)
  const model={cast:(o,d,r)=>r*.64}
  const target=viewTest(model,[],hill)
  const original=[camera,...Array(6).fill(hidden),upward,{...upward,purpose:'stress'}]
  const {samples,audit}=clearViews(original,target,hill,{plant})
  const q=audit.find(a=>a.view===7)
  assert(q.before.elevation>25)
  assert(q.after.elevation< -10)
  assert(q.after.clearance>.15)
  assert.deepEqual(samples[7].at,upward.at)
  assert.deepEqual(samples[q.original],upward)
  assert.deepEqual(samples[8],original[8])
})


test('a macro camera backs up to clear the near plane and keeps its scale at the join',async()=>{
  const {macroView}=await import('./inspection-visibility.mjs')
  const compact={eye:[0,1.2,.15],at:[0,1.2,0],fov:48}
  const specimen={center:[0,1.2,-.01],half:.113}
  const fixed=macroView(compact,specimen)
  const width=p=>p.eye[2]*Math.tan(p.fov*Math.PI/360)
  assert(fixed.eye[2]+.01-specimen.half>.11)
  assert.deepEqual(fixed.at,compact.at)
  assert(Math.abs(width(fixed)-width(compact))<.00001)
  assert.equal(macroView(shot,specimen),shot)
  assert.equal(macroView(compact,{...specimen,half:2}),compact)
})


function block(role,min,max){
  const box=new Box3(new V(...min),new V(...max)),ray=new Ray(),point=new V()
  return {box,role,cast(o,d,t){
    ray.set(o,d)
    return ray.intersectBox(box,point)?Math.min(t,o.distanceTo(point)):t
  }}
}
test('stem inspection seeks adjacent samples of host and plant, not just nearby silhouettes',()=>{
  const shoot=block('stem',[-.012,0,-.013],[.012,.21,.013])
  const base=block('host',[-1,-1,-1],[1,0,1])
  const {best,attempts}=connection(shoot,[base],floor,{root:[0,0,0]})
  assert(attempts>0)
  assert(best?.pairs>0&&best.host>0&&best.stem>0)
  assert.equal(best.clipped,0)
  assert(best.shot.eye[1]>0)
  const floating=block('stem',[-.012,.25,-.013],[.012,.46,.013])
  assert.equal(connection(floating,[base],floor,{root:[0,.25,0]}).best,null)
  const cover=block('neighbour',[-.073,0,-.073],[.073,.093,.073])
  assert.equal(connection(shoot,[base,cover],floor,{root:[0,0,0]}).best,null)
})


test('looking out through a closed host cannot confirm a plant attachment',()=>{
  const shoot=block('stem',[-.012,0,-.013],[.012,.21,.013])
  const base=block('host',[-1,-1,-1],[1,0,1])
  const exit={...base,cast(o,d,t,face){
    if(face)face.back=true
    return base.cast(o,d,t)
  }}
  const report=connection(shoot,[exit],floor,{root:[0,0,0]})
  assert(report.interior>0)
  assert.equal(report.best,null)
})


test('a gill viewed from below keeps its authored scale and the original pivot failure',()=>{
  const s={eye:[0,7,1],at:[0,9,0],fov:48,purpose:'lamella'}
  const pivot=new V(0,3.8,0)
  const pool=sectionCandidates(s,pivot,floor)
  const dir=c=>new V(...c.at).sub(new V(...c.eye)).normalize()
  const span=c=>new V(...c.at).distanceTo(new V(...c.eye))*Math.tan(c.fov*Math.PI/360)
  function study(c){return {front:pivot.clone().sub(new V(...c.eye)).dot(dir(c))}}
  const test=()=>({visible:21,centre:'subject',clipped:0,blocked:0})
  assert(study(s).front<0)
  const {samples,audit}=inspectSections([pool],test,floor,study)
  const [pose]=samples
  assert.deepEqual(pool[0],s)
  assert.deepEqual(audit[0].issues,['pivot'])
  assert(study(pose).front>.1)
  assert(Math.abs(span(pose)-span(s))<1e-5)
  assert(dir(s).dot(dir(pose))>.99999)
  assert.deepEqual(pose.at,s.at)
  assert(pose.fov<s.fov)
  assert.equal(pose.cost,undefined)
  const blocked=c=>({...test(),centre:Math.abs(c.eye[0])<.15?'obscured':'subject'})
  const next=inspectSections([pool],blocked,floor,study)
  assert(next.audit[0].alternative.turn>0)
  assert(Math.abs(next.samples[0].eye[0])>=.15)
  assert(next.samples[0].eye[1]<s.at[1])
  study.closest=()=>false
  const refused=inspectSections([pool],test,floor,study)
  assert.equal(refused.audit[0].unresolved,true)
  assert.deepEqual(refused.samples,[s])
})
test('a clear section has no replacement. An impossible one remains in evidence',()=>{
  const s={...shot,purpose:'section'}
  const test=()=>({visible:12,centre:'subject',clipped:0,blocked:0})
  const study=()=>({front:1})
  const pool=sectionCandidates(s,new V(0,1,0),floor)
  const {samples,audit}=inspectSections([pool],test,floor,study)
  assert.equal(samples[0],s)
  assert.equal(audit[0].alternative,undefined)
  const hidden=inspectSections([pool],()=>({...test(),visible:0}),floor,study)
  assert(hidden.audit[0].unresolved)
  assert.equal(hidden.samples[0],s)
})


test('a joint glimpsed past a much closer branch of its own plant needs a retake',()=>{
  const joint={eye:[0,.48,.46],at:[0,.60,0],fov:33,purpose:'basal-fork'}
  const pool=sectionCandidates(joint,new V(0,.35,0),floor)
  const focus={visible:16,clipped:2,blocked:0,centre:'subject',focus:.97}
  const camera=c=>Math.abs(c.eye[0])<.4
  const self=c=>camera(c)?{front:.4,covered:1.69,clipped:2}:{front:.4,covered:.14,clipped:0}
  const {samples:[retake],audit:[row]}=inspectSections([pool],()=>focus,floor,self)
  assert.deepEqual(row.issues,['foreground'])
  assert.deepEqual(pool[0],joint)
  assert.equal(row.alternative.clipped,0)
  assert(retake.eye[1]<joint.at[1])
  assert(!camera(retake))
  assert.deepEqual(retake.at,joint.at)
  const span=s=>new V(...s.eye).distanceTo(new V(...s.at))*Math.tan(s.fov*Math.PI/360)
  assert(Math.abs(span(joint)-span(retake))<.00001)
  for(const [rest,detail] of [
    [{focus:.29},{}],[{clipped:3},{}],[{},{clipped:1}],[{},{covered:1.43}]
  ]){
    const fixed=inspectSections([pool],()=>({...focus,...rest}),floor,()=>({front:1,...detail}))
    assert.equal(fixed.audit[0].unresolved,true)
    assert.deepEqual(fixed.audit[0].issues,['foreground'])
  }
})


test('camera pressure from a streamed grass patch is separate from the mesh pick',async()=>{
  const {grassRisk}=await import('./inspection-cover.mjs')
  const s={eye:[0,.16,.47],at:[0,.24,0],fov:33,purpose:'basal-fork'}
  const clumps=[[.01,0,.37,.31,.76,.41],[.06,0,.35,.32,.6,.51]]
  const detail=pose=>grassRisk(pose,clumps)
  assert(detail(s)>1)
  assert.equal(detail({...s,eye:[0,.6,.47]}),0)
  assert.equal(detail({...s,at:[0,.16,2]}),0)
  const target={cast:(o,d,r)=>r*.74}
  const look=viewTest(target,[],floor,detail)
  const pool=sectionCandidates(s,new V(0,.15,0),floor)
  const {audit:[a],samples}=inspectSections([pool],look,floor,()=>({front:1}))
  assert.equal(a.rest.centre,'subject')
  assert.deepEqual(a.issues,['grass near lens'])
  assert(a.alternative.rest.grassRisk<=.47)
  assert.equal(samples[0].at,s.at)
})


test('a clear centre is insufficient when the near plane clips the bank at the edge',()=>{
  const slab={cast:(o,d,t)=>t*.6}
  const look=viewTest(slab,[],(x,z)=>Math.max(0,.27*x))
  const low={eye:[0,.055,.23],at:[0,.03,0],fov:43}
  const {samples,audit:[a]}=clearViews([shot,low],look,floor,{clearance:.034})
  assert.equal(a.before.centre,'subject')
  assert(a.before.floorGap<0&&a.after.floorGap>=.003)
  assert.deepEqual(samples[1].at,low.at)
  assert.equal(samples[a.original],low)
})
