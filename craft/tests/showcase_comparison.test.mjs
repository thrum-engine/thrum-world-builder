import test from 'node:test'
import assert from 'node:assert/strict'
import {closest,exposure,framing,performances,playback,syncRate,validTrack} from '../web/lab/showcase/reference.js'

const views=[0,45,90].map((yaw,i)=>({yaw,panel:[i*500,0,500,700]}))
const base={file:'movie.mp4',voice:'first',size:[1500,700],clock:[[0,0],[.75,1],[2,2]],views}

test('retimed readings keep their own film when one was recorded',()=>{
  const row={...base,alternates:[{voice:'other',clock:[[0,0],[4,2]]},{...base,voice:'fresh',file:'again.mp4'}]}
  const group=performances({hi:row}).get('hi')
  assert.equal(group.get('first').file,'movie.mp4')
  assert.equal(group.get('other').file,'movie.mp4')
  assert.equal(group.get('fresh').file,'again.mp4')
  assert.equal(playback(group.get('other').clock,2).rate,.5)
  assert.equal(playback(base.clock,-.02).rate,0)
  assert.equal(playback(base.clock,2).rate,0)
  assert.equal(exposure(base.clock,.47),1)
  assert.equal(exposure(base.clock,1.08),1)
  assert.equal(exposure(base.clock,2.1),2)
})

test('a late movie catches the expression without losing its nonuniform clock',()=>{
  let t=0,movie=0
  for(const step of [.04,.16,.08,.08,.04,.05,.07,.08,.03,.04,.04,.04,.22,.07,.08,.08,.1,.07,.08,.05,.12,.1,.05,.03]){
    const {target,rate}=playback(base.clock,t)
    if(!rate)break
    const speed=syncRate(rate,target-movie)
    assert.ok(speed>=.35&&speed<=3)
    // The movie starts late and one play tick is blocked for 220ms.
    if(t>=.2)movie+=step*speed
    t+=step
  }
  assert.ok(Math.abs(movie-playback(base.clock,t).target)<1/24)
  assert.equal(syncRate(1,0),1)
  assert.equal(syncRate(.5,0),.5)
  assert.equal(syncRate(1,-2),.35)
  assert.equal(syncRate(1,2),3)
})

test('camera rectangles come from the capture, angles wrap and never mirror it',()=>{
  assert.equal(validTrack(base),true)
  for(const bad of [{views:[views[1]]},{views:[]},{size:[480,700]},{views:[views[0],{...views[0],yaw:45}]},
    {views:[views[0],{yaw:45,panel:[500,0,0,5]}]},{views:[...views,views[1]]}]){
    assert.equal(validTrack({...base,...bad}),false)
  }
  for(const [angle,i] of [[5,0],[44,1],[449,2],[-43,0],[93,2]])assert.equal(closest(views,angle*Math.PI/180),views[i])
})

test('a panel can fill a closeup without leaking the adjacent camera',()=>{
  const panel=views[1].panel
  const mini=framing(panel,300,140)
  assert.deepEqual(mini,{left:100,top:0,width:100,height:140,x:-100,y:-0,scale:.2})
  const face=framing(panel,600,700,970,[.5,.28],335)
  assert.equal(face.top+face.height*.28,335)
  const close=framing(panel,450,700,2450,[.4,.74])
  assert.equal(close.top+close.height*.74,350)
  assert.equal(close.left+close.width*.4,225)
  assert.equal(close.x,-close.width)
  const edge=framing(panel,450,700,2450,[1,1])
  assert.equal(edge.top+edge.height,700)
  assert.equal(edge.left+edge.width,450)
})
