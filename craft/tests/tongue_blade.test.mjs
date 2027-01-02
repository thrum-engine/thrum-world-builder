import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {Tongue} from '../web/lab/mouth/tongue.js'

const make=(r=1,angle=0)=>{
  const s=r*.001
  const rest=Array.from({length:12},(_,i)=>new T.Vector2((i===11?-2:6)*s,(i-5)*s*5))
  const now=rest.map(p=>p.clone())
  const turn=new T.Matrix3().setFromMatrix4(new T.Matrix4().makeRotationX(angle))
  return Object.assign(Object.create(Tongue.prototype),{
    rest,now,axis:[0,0],level:{TongueUp:0,TongueTeeth:0,TongueBack:0,TongueFront:0,TongueLow:0},
    uniforms:{tongueFree:{value:1}},jaw:{turn,move:new T.Vector3(0,-12*s,-1*s),open:12},
    places:{low_edge:0,edge:[0,35*s],ridge:[10*s,28*s]},roof:()=>18*s
  })
}

test('a low front blade meets the incisor plane without lifting the tip or lowering the back',()=>{
  for(const s of [.78,1,1.22])for(const a of [0,.16,.28]){
    const q=make(s,a),ref=make(s,a)
    const goals={TongueFront:.3,TongueBack:.75}
    q.step({...goals,TongueLow:1},1)
    ref.step(goals,1)
    for(let i=0;i<6;i++)assert.ok(q.now[i].distanceTo(ref.now[i])<1e-10)
    for(let i=8;i<12;i++){
      assert.ok(q.now[i].x<=1e-10,'crest by the lower incisors')
      assert.ok(q.now[i].x>=q.rest.at(-1).x-1e-10)
      assert.ok(Math.abs(q.now[i].y-q.rest[i].y)<1e-10)
    }
    for(let i=1;i<12;i++)assert.ok(q.now[i].y>q.now[i-1].y)
  }
})
test('the measured low tip settles against the tooth wall allowing for its clearance',()=>{
  for(const s of [.78,1,1.22]){
    const q=make(s,.22)
    const plane=q.rest.at(-1), reach=4*s*.001
    q.seat=plane.y+reach
    q.step({TongueLow:1},1)
    assert.ok(Math.abs(q.now.at(-1).y-q.seat)<1e-10)
    assert.ok(Math.abs(q.now.at(-1).x-plane.x)<1e-10)
    for(let i=8;i<12;i++){
      const a=q.now[i],b=q.now[i-1]
      assert.ok(a.x>=plane.x-1e-10 && a.x<0)
      assert.ok(a.y>b.y)
    }
  }
})
test('unmeasured speech releases a previous camera observation',()=>{
  const q=make(),ref=make()
  q.step({TongueLow:1},1)
  q.step({TongueUp:1},1)
  ref.step({TongueUp:1},1)
  q.now.forEach((v,i)=>assert.ok(v.distanceTo(ref.now[i])<1e-10))
})

test('camera height is a fraction of the projected gap, independent of jaw angle and scale',()=>{
  for(const s of [.78,1,1.22])for(const a of [0,.16,.28])for(const pitch of [-.08,.12]){
    const q=make(s,a)
    const forward=new T.Vector3(0,-Math.cos(pitch),Math.sin(pitch))
    const project=p=>forward.dot(new T.Vector3(0,p.x,p.y).applyMatrix3(q.jaw.turn).add(q.jaw.move))
    const tip=q.rest.at(-1)
    q.seat=tip.y+.002*s
    const base=project(new T.Vector2(q.places.low_edge,q.seat))
    const top=forward.dot(new T.Vector3(0,...q.places.edge))
    const blade=.4
    q.step({TongueLow:1,measured:[0,...forward.toArray()],blade},1)
    for(const k of [9,10])assert.ok(Math.abs((base-project(q.now[k]))/(base-top)-blade)<1e-8)
    assert.ok(Math.abs(q.now.at(-1).y-q.seat)<1e-10)
    assert.ok(q.now.at(-1).x<=q.places.low_edge)
    for(let i=1;i<q.now.length;i++)assert.ok(q.now[i].y>q.now[i-1].y)
  }
})

test('invisible or implausible blade estimates retain the low contact constraint',()=>{
  const q=make(),ref=make()
  ref.step({TongueLow:1},1)
  for(const blade of [0,-.2,1.2,NaN,null]){
    q.step({TongueLow:1,measured:[0,0,-1,0],blade},1)
    q.now.forEach((v,i)=>assert.ok(v.distanceTo(ref.now[i])<1e-10))
  }
})
