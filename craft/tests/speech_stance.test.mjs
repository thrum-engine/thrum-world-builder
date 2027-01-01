import test from 'node:test'
import assert from 'node:assert/strict'
import * as T from 'three'
import {Stance} from '../web/lab/presence/stance.js'

const V=(...x)=>new T.Vector3(...x)
const dt=1/60

function speaking(size=1){
  const rig={T,X:V(1,0,0),legs:[1,-1].map(s=>({
    s,long:.78*size,toe:V(0,-.07,.15).multiplyScalar(size),
    hip:V(.083*s,0,0).multiplyScalar(size),ankle:V(.098*s,.07,0).multiplyScalar(size)
  })),leg(i,hip,ankle,front,o){
    assert.ok(hip.distanceTo(ankle)<.79*size)
    return 0
  }}
  const s=new Stance(rig,()=>.57,{feet:.08*size})
  s.step(0)
  s.shift(-.63,{T:1.55,step:false})
  for(let i=0;i<5;i++)s.step(dt)
  return s
}

test('speech owns the ongoing idle transfer and its centre of mass controller',()=>{
  for(const size of [.83,1,1.2]){
    const s=speaking(size)
    for(let i=1;i<=27;i++)s.step(dt,{lock:i/27})
    const t=s.w.t,drop=s.drop,fix={...s.fix},p=s.out.hips.clone()
    // The displaced mass would otherwise keep pulling the hips out
    // from under a stationary actor for the duration of a close-up.
    const mass=V(.07,.9,-.08)
    for(let i=0;i<240;i++)s.step(dt,{lock:1,mass,breath:.5+.5*Math.sin(i/30)})
    assert.equal(s.w.t,t)
    assert.equal(s.drop,drop)
    assert.deepEqual(s.fix,fix)
    assert.equal(s.out.hips.x,p.x)
    assert.equal(s.out.hips.z,p.z)
    for(let i=0;i<=24;i++)s.step(dt,{lock:1-i/24,mass})
    assert.ok(s.w.t>t)
    assert.notEqual(s.fix.x,fix.x)
  }
})

test('an airborne foot lands before a filmed hold, and both feet stay supported',()=>{
  const s=speaking()
  s.place(0,{T:.5,ahead:.07})
  const target=s.feet[0].to.slice()
  for(let i=0;i<90;i++)s.step(dt,{lock:1})
  const foot=s.feet[0]
  assert.equal(foot.to,null)
  assert.equal(foot.lift,0)
  assert.deepEqual([foot.x,foot.z,foot.yaw],target)
  const t=s.w.t
  for(let i=0;i<60;i++)s.step(dt,{lock:1})
  assert.equal(s.w.t,t)
})

test('shoulder displacement still reaches the support frame and releases without hidden correction',()=>{
  const s=speaking()
  const recorded={source:{},mix:1,x:0,z:0,roll:0,yaw:0}
  const x=s.step(dt,{recorded}).hips.x
  recorded.x=.012
  for(let i=0;i<48;i++)s.step(dt,{recorded,mass:V(.05,.9,0)})
  assert.ok(Math.abs(s.out.hips.x-x-.012)<1.e-8)
  assert.equal(s.fix.x,0)
  recorded.mix=0
  assert.ok(Math.abs(s.step(dt,{recorded}).hips.x-x)<.004)
})

test('a live stance keeps exactly the same clock when no performance is present',()=>{
  const a=speaking(),b=speaking()
  for(let i=1;i<75;i++){
    const mass=V(Math.sin(i/20)*.012,.9,0)
    a.step(dt,{mass})
    b.step(dt,{mass,lock:0})
    assert.ok(a.out.hips.distanceTo(b.out.hips)<1.e-10)
    assert.equal(a.w.t,b.w.t)
  }
})
