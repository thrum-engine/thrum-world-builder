import test from 'node:test'
import assert from 'node:assert/strict'
import {studyShots} from './views.mjs'

test('orbit revisits a single joint from genuinely different elevations at the same range',()=>{
  const take={fps:30,pose:[{eye:[0,1.65,5],at:[0,1.65,2]}]}
  const shots=studyShots(take,[0,{frame:0,turn:40,tilt:-45,focus:2.1,fov:32},{second:0,turn:-32,tilt:31,focus:2.1}],59)
  assert(shots[1].eye[1]>2.7&&shots[2].eye[1]<.8)
  for(const s of shots){
    const target=s.eye.map((v,i)=>v+2.1*(s.at[i]-v))
    assert(Math.hypot(target[0],target[1]-1.65,target[2]-2.9)<1e-10)
  }
  assert.equal(shots[1].fov,32)
  assert.equal(shots[0].fov,59)
})
test('browser seconds start at the first travel interval and choose rendered callbacks only',()=>{
  const row=(t,p)=>({clock:t+1150,delta:16,eye:[0,1.65,5],at:[1,1.65,4],fov:51,presented:p})
  const m={rows:[row(0,7),row(16,7),row(47,8),row(90,8),row(115,9)]}
  const [a,b]=studyShots(m,[{second:.033},{second:.095,forward:.3,turn:45}],65)
  assert.equal(a.sourceFrame,0)
  assert.equal(a.fov,51)
  assert.equal(b.sourceFrame,2)
  assert(Math.abs(b.eye[0]-.3*Math.SQRT1_2)<1e-8)
  assert(Math.abs(b.eye[2]-b.at[2])<1e-7)
  for(const q of [-1,7,{second:1},{frame:1,fov:300},{frame:0,tilt:-107}]){
    assert.throws(()=>studyShots(m,[q],60))
  }
})
test('Godot recorded poses turn in the same compass direction in Thrum',()=>{
  const [s]=studyShots({pose:[[0,1,1,-Math.PI/2,0,.33]],fps:30},[0],67)
  assert.deepEqual(s.eye,[0,1,1])
  assert(Math.abs(s.at[0]-1)<1e-7&&Math.abs(s.at[2]-1)<1e-7)
})


test('Godot can inspect the same target, undercut and lens as a live Thrum callback',async()=>{
  const {poses}=await import('./views.mjs')
  const rows=[{clock:581,delta:31,eye:[0,1.21,3.8],at:[0,1.21,1],presented:7}]
  const picks=[{second:.03,turn:40,tilt:38,focus:1.55,forward:.04,fov:29}]
  const [godot]=poses({rows},picks)
  const [thrum]=studyShots({rows},picks,55)
  assert.deepEqual(godot.pose.slice(0,3),thrum.eye)
  assert.equal(godot.pose[5],.031)
  assert.equal(godot.fov,thrum.fov)
  const fromGodot=studyShots({pose:[godot.pose]},[0],godot.fov)
  assert.deepEqual(fromGodot[0].at,thrum.at)
  const manual={pose:[{eye:[0,.3,0],at:[0,0,-.7]}]}
  assert.equal(poses(manual,[0])[0].pose[5],0)
  assert.equal(poses(manual,[{frame:0,second:5}])[0].pose[5],5)
})
