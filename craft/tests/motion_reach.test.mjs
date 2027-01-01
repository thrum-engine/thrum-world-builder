import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {Hands} from '../web/lab/motion/hands.js'

function reach(side,yaw,bend,dy,grounded,axis=1){
  const bone=(parent,name,x,y)=>{
    const b=new T.Bone()
    b.name=side+name
    b.position.set(x,y,0)
    parent.add(b)
    return b
  }
  const up=new T.Object3D()
  up.position.set(-.3,1,.41);up.rotation.y=yaw
  const shoulder=bone(up,'Shoulder',0,0),arm=bone(shoulder,'Arm',(side==='Left'?1:-1)*.142*axis,0)
  const fore=bone(arm,'ForeArm',0,-.273),hand=bone(fore,'Hand',0,-.232)
  fore.rotation.x=bend
  hand.rotation.y=.35
  const before=hand.getWorldQuaternion(new T.Quaternion())
  const off=new T.Vector3(0,dy,0),goal=hand.getWorldPosition(new T.Vector3()).add(off)
  const hands=new Hands(T,{bones:[]})
  hands.carry({s:side,arm,fore,hand,off,tilt:new T.Vector3()},grounded)
  const gap=hand.getWorldPosition(new T.Vector3()).distanceTo(goal)
  assert.ok(Math.abs(arm.position.length()-.142*axis)<1e-10)
  assert.equal(fore.position.length(),.273)
  assert.equal(hand.position.length(),.232)
  assert.ok(hand.getWorldQuaternion(new T.Quaternion()).angleTo(before)<1e-6)
  return [gap,shoulder.quaternion.angleTo(new T.Quaternion())]
}

test('the clavicle can finish a grounded reach after foot placement changes the height',()=>{
  for(const s of ['Left','Right'])for(const yaw of [0,.5,-Math.PI/2,Math.PI])
    for(const elbow of [0,.05,.18]){
      const [gap,turn]=reach(s,yaw,elbow,-.003,true)
      assert.ok(gap<1e-7,'missed the recorded grip by '+gap+' m')
      assert.ok(turn>0&&turn<.03)
    }
})

test('reaching an accessible point and settling on clothes leave the clavicle alone',()=>{
  const [gap,turn]=reach('Left',-.3,.63,.009,true)
  assert.ok(gap<1e-7)
  assert.equal(turn,0)
  assert.equal(reach('Right',.2,.05,-.003,false)[1],0)
})

test('a zero length clavicle has no leverage and stays finite',()=>{
  const [gap,turn]=reach('Left',.12,.01,-.003,true,0)
  assert.ok(gap>0&&gap<.004)
  assert.equal(turn,0)
})
