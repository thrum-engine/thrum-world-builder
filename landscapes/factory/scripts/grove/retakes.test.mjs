import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,rmSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {json,save} from './files.mjs'
import {inspectionSet} from './retakes.mjs'
import {reviewThrum} from './views.mjs'

const world='rim',target=i=>({at:[0,1,0],eye:[0,i+1,2],fov:51})
function trace(t,solid=false){
  const dir=mkdtempSync(join(tmpdir(),'grove-inspect-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const put=(name,data)=>save(join(dir,name+'.json'),data)
  const visibility=[{view:1,original:2,after:{visible:12,clipped:0}}]
  put('trace',{world,frame:2,selected:{mesh:'mesh-column-1',key:'123'}})
  put('inspection',{world,samples:[target(0),target(1),target(2),{...target(3),purpose:'whole crown'}]})
  if(solid){put('contact',{visibility});return dir}
  put('visibility',visibility)
  put('sections',{world,samples:[target(4),target(5)]})
  put('sightlines',[{frame:0,unresolved:true,issues:['pivot']},{frame:1,alternative:{turn:15}}])
  put('focus-sections',{world,samples:[target(4),target(6)]})
  put('primary',{world,motion:'inspection.json',frames:[0,1,3]})
  put('stress',{world,motion:'inspection.json',frames:[2]})
  return dir
}
test('a stress view in the middle stays separate. Both Thrum targets can replay an identical, short selection',t=>{
  const dir=trace(t),solid=trace(t,true)
  const {out,review,stress,attention}=inspectionSet(dir,[dir,solid])
  assert.equal(review.count,7)
  assert.equal(stress.count,4)
  assert.equal(attention,1)
  assert.deepEqual(json(join(out,'review-cameras.json')).samples.map(v=>v.eye[1]),[1,2,4,7,1,2,4])
  assert.deepEqual(json(join(out,'stress-cameras.json')).samples.map(v=>v.eye[1]),[3,5,6,3])
  const file=join(out,review.files[0]),scene=()=>({shots:[{fov:57}]})
  const a=reviewThrum(scene(),file,world),b=reviewThrum(scene(),file,world,true)
  assert.deepEqual(a.shots,b.shots.slice(1))
  assert.equal(inspectionSet(dir,[dir,solid]).out,out)
  save(join(dir,'primary.json'),{world,motion:'inspection.json',frames:[0,1,2]})
  assert.throws(()=>inspectionSet(dir,[dir]),/assignment/)
})
test('the replay limit applies to each file and a rejected camera cannot be reassigned to the review',t=>{
  const dir=trace(t),dirs=Array(17).fill(dir)
  const {out,review}=inspectionSet(dir,dirs)
  assert.deepEqual(review.files.map(f=>json(join(out,f)).frames.length),[60,8])
  save(join(dir,'primary.json'),{world,motion:'inspection.json',frames:[0,1,2]})
  save(join(dir,'stress.json'),{world,motion:'inspection.json',frames:[3]})
  assert.throws(()=>inspectionSet(dir,[dir]),/Rejected/)
})


test('old terrain traces stay replayable without granting visibility to an unaudited camera',t=>{
  const dir=trace(t,true)
  rmSync(join(dir,'contact.json'))
  assert.throws(()=>inspectionSet(dir,[dir]),/visibility/)
  save(join(dir,'trace.json'),{world,selected:{kind:'surface',mesh:'bed-8-floor'}})
  const {out,review,stress,attention}=inspectionSet(dir,[dir])
  assert.equal(attention,4)
  assert.equal(review.count,4)
  assert.equal(stress.count,0)
  assert.deepEqual(json(join(out,'review-cameras.json')).samples[3].flags,['unverified surface visibility'])
})
