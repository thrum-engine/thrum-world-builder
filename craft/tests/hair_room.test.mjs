import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {turnedRoom} from '../web/lab/hair/light.js'
import {Light} from '../web/lab/light.js'

const seen=(r,{x,y,z})=>r[0].x+r[1].x*y+r[2].x*z+r[3].x*x+r[4].x*x*y+r[5].x*y*z+r[6].x*(3*z*z-1)+r[7].x*x*z+r[8].x*(x*x-y*y)

test('a room turned about the upright shows the same light from so much further round',()=>{
  const room=[.9,.3,-.4,.25,.11,-.17,.08,.21,-.13].map(v=>new T.Vector3(v,2*v,-v)),angle=.83,turned=turnedRoom(room,angle)
  for(const [a,b] of [[0,0],[.4,1.1],[-1.2,2.7],[1.3,-2],[.1,-.6]]){
    const way=new T.Vector3(Math.cos(a)*Math.sin(b),Math.sin(a),Math.cos(a)*Math.cos(b)),there=way.clone().applyAxisAngle(new T.Vector3(0,1,0),angle)
    assert.ok(Math.abs(seen(turned,there)-seen(room,way))<1e-9,`${seen(turned,there)} against ${seen(room,way)}`)
  }
  turnedRoom(room,0).forEach((v,k)=>assert.ok(v.distanceTo(room[k])<1e-12))
})

test('lamp and surroundings go round together, and nothing is painted for it',()=>{
  const key=new T.DirectionalLight(),rim=new T.DirectionalLight(),scene={environmentRotation:new T.Euler(),backgroundRotation:new T.Euler()}
  const light=Object.assign(Object.create(Light.prototype),{scene,key,rim,at:new T.Vector3(),now:{key:{az:10}},angle:10,height:0,drawn:10,by:0,turned:0,mirrored:.2,mirrorTurn:.2,stale:0,paint(){assert.fail('painted')}})
  light.turn(100)
  assert.ok(Math.abs(Math.atan2(key.position.x,key.position.z)*180/Math.PI-100)<1e-6)
  assert.ok(Math.abs(scene.environmentRotation.y-Math.PI/2)<1e-9);assert.ok(Math.abs(light.mirrorTurn-.2-Math.PI/2)<1e-9)
  light.turn(101);assert.ok(Math.abs(scene.environmentRotation.y-Math.PI/2)<1e-9,'a degree more waits until the lamp rests')
  light.turned-=100;light.round();assert.ok(Math.abs(scene.environmentRotation.y-91*Math.PI/180)<1e-9)
  light.turn(-175);light.turned-=100;light.round();assert.ok(Math.abs(Math.sin(scene.environmentRotation.y)-Math.sin(-185*Math.PI/180))<1e-9,'the short way round')
})
