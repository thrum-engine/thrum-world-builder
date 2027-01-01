import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {standingFrame} from '../web/lab/presence/stance.js'
import {standingGesture} from '../web/lab/motion/blend.js'
import {Body} from '../web/lab/presence/body.js'
import {fingerClearance} from '../web/lab/presence/fingers.js'

const V=(...x)=>new T.Vector3(...x)
const Q=()=>new T.Quaternion()
const close=(a,b)=>assert.ok(a.distanceTo(b)<1e-8,a.toArray()+' vs '+b.toArray())
test('a change of stance origin or compass direction preserves weight and footprints',()=>{
  const rest=[{x:.11,z:-.05,yaw:6},{x:-.11,z:.05,yaw:-6}]
  for(const angle of [0,32,89,-135,179.6,-179.8]){
    const q=Q().setFromAxisAngle(V(0,1,0),angle*Math.PI/180),p=V(.28,0,-.415)
    const feet=rest.map(f=>{
      const v=V(f.x,0,f.z).applyQuaternion(q).add(p)
      return {x:v.x,z:v.z,yaw:((f.yaw+angle+540)%360)-180}
    })
    const frame=standingFrame(T,feet),hip=V(.041,.91,-.01)
    close(frame.local(hip.clone().applyQuaternion(q).add(p)),hip)
    for(const [i,f] of frame.stance.entries()){
      close(V(f.x,0,f.z),V(rest[i].x,0,rest[i].z))
      assert.ok(Math.abs(f.yaw-rest[i].yaw)<1e-7)
      close(V(f.x,0,f.z).applyQuaternion(frame.spin).add(frame.origin),V(feet[i].x,0,feet[i].z))
    }
  }
})
test('only an uninterrupted standing gesture can use both current footprints',()=>{
  const contacts=['LeftHeel','LeftBall','RightHeel','RightBall'].map(part=>({part,start:0,end:1}))
  const row={contacts,samples:61,fps:60}
  assert.equal(standingGesture(row),true)
  for(const extra of [{ball:{}},{pace:true},{speed:1},{seat:{}},{contacts:contacts.slice(1)},{contacts:[]}])
    assert.equal(standingGesture({...row,...extra}),false)
  contacts[1].start=.02
  assert.equal(standingGesture(row),false)
})

function hand(height=0,measure=true){
  // The thumb crosses an extended finger midway between the two joints.
  // Local flexion stays the same when the thumb rotates out of contact.
  const at={},index={},position=[],skinIndex=[],skinWeight=[],q={}
  const add=(name,base,step)=>{
    const J=Array.from({length:4},(_,j)=>name+j)
    for(let i=0;i<4;i++){
      const n=J[i];index[n]=Object.keys(index).length
      at[n]=base.clone().addScaledVector(step,i);q[n]=Q()
      if(i===3||!measure)continue
      for(const s of [-1,1]){
        const v=at[n].clone().addScaledVector(step,.5)
        v.z+=.003*s
        position.push(...v.toArray());skinWeight.push(1,0,0,0);skinIndex.push(index[n],0,0,0)
      }
    }
    return {J,spread:V(0,0,1),across:V(0,1,0),close:V(0,0,1)}
  }
  const fingers=[add('Thumb',V(-.045,.015,height),V(.03,0,0))]
  for(let i=0;i<4;i++)fingers.push(add('Finger'+i,V(.04*i,0,0),V(0,.03,0)))
  return {q,clear: fingerClearance({T,at,index,arms:[{fingers}]},{position,skinWeight,skinIndex})}
}
test('crossed thumb is freed at the base without straightening the fingers',()=>{
  const {q,clear}=hand(.003)
  assert.ok(clear(0,q,false)>.003)
  assert.equal(q.Thumb0.angleTo(Q()),0)
  clear(0,q)
  assert.ok(clear(0,q,false)<1e-5)
  assert.ok(q.Thumb0.angleTo(Q())>0)
  for(const [name,v] of Object.entries(q))if(name!=='Thumb0')assert.equal(v.angleTo(Q()),0)
})

test('two clear hand poses can still cross halfway through the blend',()=>{
  const {q,clear}=hand(.003)
  const posed={...q,Thumb0:Q().setFromAxisAngle(V(0,1,0),-.35)}
  q.Thumb0.setFromAxisAngle(V(0,1,0),.35)
  const bones=Object.fromEntries(Object.entries(q).map(([k,v])=>[k,{quaternion:v.clone()}]))
  assert.ok(clear(0,posed,false)<1e-6)
  assert.ok(clear(0,q,false)<1e-6)
  const live=Object.fromEntries(Object.entries(bones).map(([k,b])=>[k,b.quaternion]))
  const apply=mix=>{
    for(const n in bones)bones[n].quaternion.copy(q[n])
    const body={bones,local:posed,applied:live,separate:(i,r)=>{if(!i)clear(i,r)}}
    Body.prototype.overlay.call(body,mix)
    if(mix===.5)assert.ok(clear(0,live,false)>.003)
    Body.prototype.settleFingers.call(body)
  }
  apply(0)
  assert.ok(live.Thumb0.angleTo(q.Thumb0)<1e-7)
  apply(.5)
  assert.ok(clear(0,live,false)<1e-5)
  apply(1)
  assert.ok(live.Thumb0.angleTo(posed.Thumb0)<1e-7)
  assert.ok(posed.Thumb0.angleTo(q.Thumb0)>.69)
})

test('unmeasured or clear fingers keep their incoming pose',()=>{
  for(const {q,clear} of [hand(.022),hand(0,false)]){
    clear(0,q)
    for(const v of Object.values(q))assert.equal(v.angleTo(Q()),0)
  }
})
