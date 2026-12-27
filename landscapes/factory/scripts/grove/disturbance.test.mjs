import test from 'node:test'
import assert from 'node:assert/strict'
import {disturbance} from './disturbance.mjs'
import {artDirection} from './zones.mjs'

const seed=108,inputs={radius:7.3,spacing:27,bearing:11,recovery:.23}
const points=Array.from({length:940},(_,i)=>[-111.27+(i%47)*3.9,-49.1+Math.floor(i/47)*6.12])
test('forest history is stable across page boundaries, visit order, crops and negative coordinates',()=>{
  const a=disturbance(seed,inputs),b=disturbance(seed,inputs)
  const expected=points.map(([x,z])=>a(x,z))
  assert.deepEqual(points.slice().reverse().map(([x,z])=>b(x,z)).reverse(),expected)
  const active=expected.filter(Boolean)
  assert(active.length>100&&active.length<points.length*.78)
  for(const [x,z] of points){
    const sample=a(x,z)
    if(!sample)continue
    for(const n of [sample.wood,sample.opening])assert(n>=0&&n<=1)
    assert(sample.density>0&&sample.pioneer>=1)
  }
  assert.notDeepEqual(expected,points.map(p=>disturbance(seed+1,inputs)(...p)))
  const pinned=disturbance(0,{...inputs,seed})
  assert.deepEqual(expected,points.map(p=>pinned(...p)))
})
test('recovery opens the forest to younger forms before tending back to the original stand',()=>{
  const survey=recovery=>{
    const f=disturbance(seed,{...inputs,recovery})
    return points.map(p=>f(...p)).filter(Boolean)
  }
  const fresh=survey(0),regrowing=survey(.34),mature=survey(.86)
  assert(fresh.length===regrowing.length&&mature.length===fresh.length)
  for(let i=0;i<fresh.length;i++){
    const a=fresh[i],b=regrowing[i],c=mature[i]
    assert(a.opening>=b.opening&&b.opening>=c.opening)
    assert(a.density<b.density&&b.ageMultiplier<c.ageMultiplier)
    assert(a.wood>b.wood&&b.wood>c.wood&&c.wood<.06)
    assert(b.pioneer>a.pioneer&&b.pioneer>=c.pioneer)
  }
  assert.equal(disturbance(seed,undefined),undefined)
  assert.equal(disturbance(seed,{...inputs,recovery:1}),undefined)
})
test('an authored age or clearing retains priority in a disturbed stand',()=>{
  const f=disturbance(seed,inputs)
  const p=points.find(p=>f(...p)?.wood>.4)
  assert(p)
  const art=artDirection([{id:'keep-age',center:p,radius:7,maturity:.97,density:{fir:0}}])
  const s=f(...p)
  assert.equal(art.density('fir',...p)*s.density,0)
  assert(Math.abs(art.maturity(Math.max(.64*s.ageMultiplier,0),...p)-.97)<1e-10)
  for(const bad of [{seed:NaN},{recovery:-.1},{spacing:12,radius:8},{radius:0},{bearing:null},{age:0}]){
    assert.throws(()=>disturbance(seed,{...inputs,...bad}))
  }
})

