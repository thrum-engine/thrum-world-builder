import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {Skull,addSkull} from '../web/lab/presence/skull.js'

const V=(...x)=>new T.Vector3(...x)
const chain=['Spine','Spine1','Spine2','Neck','Head']
function example(size=1,heading=0){
  const at={},w={},offset={}
  const yaw=new T.Quaternion().setFromAxisAngle(V(0,1,0),heading)
  const points=[[0,.94,0],[0,1.10,-.01],[0,1.29,-.02],[0,1.45,-.01],[0,1.56,0]]
  for(const [i,n] of chain.entries()){
    at[n]=V(...points[i]).multiplyScalar(size)
    w[n]={p:at[n].clone().applyQuaternion(yaw),q:yaw.clone(),up:chain[i-1]}
    if(i)offset[n]=at[n].clone().sub(at[chain[i-1]])
  }
  return {w,rig:{at},offset,place(n){
    const u=w[w[n].up]
    w[n].p.copy(offset[n]).applyQuaternion(u.q).add(u.p)
  }}
}
function exposure(rig,delta,angle=[0,0,0]){
  const arm=V(.002,.044,.112)
  return {anchor:rig.at.Head.clone().add(arm).toArray(),first:angle,
          rows:[[0,0,0,0],[.5,...delta]]}
}
function check(body){
  for(const n of chain.slice(1)){
    const b=body.w[n],a=body.w[b.up]
    assert.ok(Math.abs(b.p.distanceTo(a.p)-body.offset[n].length())<1e-12,n)
    assert.ok(Math.abs(b.q.length()-1)<1e-12)
  }
}

test('the first and last positions hold and a cut mixes both tracks in metres',()=>{
  const {rig}=example(), buf=new Float64Array(10)
  addSkull(exposure(rig,[.03,0,0]),-1,.2,buf)
  addSkull(exposure(rig,[.04,0,0]),.25,.3,buf)
  addSkull(exposure(rig,[.02,0,0]),4,.5,buf)
  addSkull(null,.4,1,buf)
  assert.equal(buf[0],1)
  assert.ok(Math.abs(buf[1]-.016)<1e-10)
  assert.deepEqual(Array.from(buf.slice(2,4)),[0,0])
  assert.ok(V().fromArray(buf,4).distanceTo(V(.002,1.604,.112))<1e-12)
})

test('fixed joint lengths, actor-relative motion, live release and no moving feet',()=>{
  for(const size of [.74,1,1.4])for(const heading of [0,.87,-1.7]){
    const body=example(size,heading), {w}=body
    const base=w.Spine.p.clone(), pivot=w.Head.p.clone(), rotation=w.Head.q.clone()
    const offset=V(.01,0,-.013).multiplyScalar(size)
    const track=exposure(body.rig,offset.toArray())
    const sample=new Float64Array(10),drive=new Skull(T)
    addSkull(track,.5,1,sample)
    drive.follow(body,sample,1,heading)
    const err=pivot.add(offset.applyQuaternion(rotation)).distanceTo(w.Head.p)
    assert.ok(err<.0009*size,err)
    assert.ok(w.Spine.p.distanceTo(base)===0)
    assert.ok(rotation.angleTo(w.Head.q)<1e-7)
    check(body)
    const prev=w.Head.p.clone()
    drive.follow(body,null,0,heading)
    assert.deepEqual(w.Head.p,prev)
    assert.equal(drive.held,false)
  }
})

test('a nod seen at the bridge of the nose is already on the skull',()=>{
  const body=example(),{w}=body, drive=new Skull(T)
  const point=V(.002,.044,.112),start=w.Head.p.clone(),buffer=new Float64Array(10)
  const next=point.clone().applyQuaternion(w.Head.q.setFromAxisAngle(V(1,0,0),.32))
  addSkull(exposure(body.rig,next.sub(point).toArray()),.5,1,buffer)
  drive.follow(body,buffer,1,0)
  assert.ok(w.Head.p.distanceTo(start)<1e-10)
  check(body)
})

test('the recorded collar has priority and a failed target cannot stretch the neck',()=>{
  const body=example(),{w}=body, drive=new Skull(T)
  const prev=w.Neck.p.clone(),buffer=new Float64Array(10)
  addSkull(exposure(body.rig,[1,4,.07]),.5,1,buffer)
  drive.follow(body,buffer,1,0,1)
  assert.ok(w.Neck.p.distanceTo(prev)<1e-12)
  assert.ok(w.Neck.q.angleTo(w.Head.q)<=.105)
  check(body)
})
