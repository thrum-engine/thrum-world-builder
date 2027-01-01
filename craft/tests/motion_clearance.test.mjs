import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {armClearance} from '../web/lab/motion/tools/clearance.mjs'

function pose(){
  const names=['Spine','LeftArm','LeftForeArm','LeftHand','RightArm','RightForeArm','RightHand']
  const rows=[[-1,-1,0],[1,-1,0],[0,2,0],[0,.3,.003],[0,0,.006],[0,-.2,.007],
              [.1,.4,.004],[.1,0,.005],[.1,-.2,.008]]
  const skeleton={bones:names.map(name=>({name})),boneInverses:names.map((_,i)=>new T.Matrix4().makeTranslation(0,i===1||i===4?-1:0,0))}
  const position=new Float32Array(rows.flat()),p=position.slice()
  const surface={count:rows.length,p,position,index:[0,1,2],pose:i=>3*i,
    skinIndex:[0,0,0,1,2,3,4,5,6].flatMap(k=>[k,0,0,0]),skinWeight:rows.flatMap(()=>[1,0,0,0])}
  return {surface,skeleton}
}

test('clearances use posed triangles across both arms and both hands in millimetres',()=>{
  const stage=pose(),sample=armClearance(stage,T)
  assert.deepEqual(sample(),[3,6,7,4,5,8])
  for(let i=0;i<3;i++)stage.surface.p[i*3+2]=.005
  assert.deepEqual(sample(),[-2,1,2,-1,0,3])
  stage.surface.p[3*3+2]=.07
  assert.equal(sample()[0],35)
})

test('upper-arm origin is measured on the rest skeleton, not a cut through the armpit',()=>{
  const stage=pose()
  stage.surface.position[3*3+1]=.9
  assert.throws(()=>armClearance(stage,T),/Missing/)
  assert.throws(()=>armClearance(pose(),T,NaN),/distance/)
})

test('incomplete or nonfinite measurements cannot masquerade as clear frames',()=>{
  const stage=pose(),sample=armClearance(stage,T)
  stage.surface.p[3*3]=NaN
  assert.throws(sample,/finite/)
  stage.surface.index=[]
  assert.throws(()=>armClearance(stage,T),/Missing/)
})
