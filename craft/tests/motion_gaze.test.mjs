import test from 'node:test'
import assert from 'node:assert/strict'
import {Vector3,Quaternion} from 'three'
import {Gaze,inReach,directionTo} from '../web/lab/presence/gaze.js'
const up=new Vector3(0,1,0), rad=d=>d*Math.PI/180
const q=d=>new Quaternion().setFromAxisAngle(up,rad(d))
test('a forward gaze remains exact within the reach of the eyes',()=>{
  const gaze=new Gaze(()=>.5)
  for(const delta of [-30,-5,0,20,30]){
    const [pan,tilt]=gaze.eyes(new Vector3(),q(-delta))
    assert.ok(Math.abs(pan+delta)<1e-8)
    assert.equal(tilt,0)
    assert.equal(inReach(rad(delta)),1)
  }
})
test('no change of sign behind the head pulls it or the eyes from one side to the other',()=>{
  const gaze=new Gaze(()=>.5)
  let last,previous
  for(let degree=0;degree<=360;degree++){
    const actor=q(degree),aim=q(0)
    actor.slerp(aim,.25*inReach(actor.angleTo(aim)))
    const [eye]=gaze.eyes(new Vector3(),actor.clone().invert())
    if(last){
      assert.ok(actor.angleTo(last)<rad(2))
      assert.ok(Math.abs(eye-previous)<1.5)
    }
    if(degree>=100&&degree<=260){
      assert.ok(actor.angleTo(q(degree))<1e-6)
      assert.ok(Math.abs(eye)<1e-6)
    }
    last=actor
    previous=eye
  }
})

test('a change of floor expresses visitor, prop and gaze in the new forward direction',()=>{
  const gaze=new Gaze(()=>.5),eye=new Vector3(.1,1.55,-.04),v=new Vector3()
  for(const heading of [89,-88,173,-179,240,-301]){
    const target=new Vector3(0,0,1).applyQuaternion(q(heading+15)).add(eye)
    const [pan,tilt]=directionTo(eye,target,rad(heading))
    assert.ok(Math.abs(pan-15)<1e-8)
    assert.equal(tilt,0)
    gaze.heading=rad(heading)
    gaze.g=[pan,tilt]
    const [side,up]=gaze.eyes(v,q(-heading-3))
    assert.ok(Math.abs(side-12)<1e-8)
    assert.ok(Math.abs(up)<1e-8)
  }
})

