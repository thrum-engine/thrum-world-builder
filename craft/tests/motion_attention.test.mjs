import test from 'node:test'
import assert from 'node:assert/strict'
import {Vector3} from 'three'
import {Mind} from '../web/lab/presence/mind.js'
import {followsProp} from '../web/lab/motion/course.js'

test('the approach through contact guides gaze, the completed set-down releases it',()=>{
  const take={ball:{reach:2.08}}
  assert.equal(followsProp({},0,false),false)
  assert.equal(followsProp(take,.65,false),true)
  assert.equal(followsProp(take,2.1,true),true)
  assert.equal(followsProp(take,2.08,true),true)
  assert.equal(followsProp(take,2.04,true),false)
  assert.equal(followsProp(take,.65,true),false)
})

function released(heading){
  let target
  const mock={viewer:Mind.prototype.viewer,look:(kind,ctx,how)=>{target={kind,...how}}}
  const ctx={heading,eye:new Vector3(0,1.56,0),viewer:new Vector3(0,1.56,2),
             right:new Vector3(1,0,0),upward:new Vector3(0,1,0)}
  Mind.prototype.leaveHand.call(mock,ctx)
  return target
}

test('returning a prop can lead back to a visible listener',()=>{
  assert.equal(released(0).kind,'eyes')
})

test('after a turn leave the prop by looking ahead if the listener is now behind',()=>{
  for(const heading of [Math.PI/2,-Math.PI/2,Math.PI,-Math.PI]){
    const target=released(heading)
    assert.equal(target.kind,'thing')
    assert.deepEqual(target.dir,[0,0])
  }
})
