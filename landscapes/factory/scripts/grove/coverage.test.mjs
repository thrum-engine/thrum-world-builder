import test from 'node:test'
import assert from 'node:assert/strict'
import {coverageGrid,distanceOffTrail,propose,worstTurn} from './coverage.mjs'

const grid=(w,h,condition=()=>2,margin=null)=>{
  const mask=Uint8Array.from({length:w*h},(_,i)=>condition(i%w,Math.floor(i/w)))
  return coverageGrid({size:[w,h],bounds:[0,0,w,h],cell:[1,1],reachable:mask.filter(v=>v>=2).length},mask,margin)
}
function linear({eye:[x,,z]},goals){
  const points=[[x,z]]
  let metres=0
  for(const [a,b] of goals){
    const d=Math.hypot(a-x,b-z),n=Math.ceil(2*d)
    for(let i=1;i<=n;i++)points.push([x+(a-x)*i/n,z+(b-z)*i/n])
    metres+=d;x=a;z=b
  }
  return {points,metres}
}
test('coverage samples nearby reachable ground once, even on a return walk',()=>{
  const data=grid(10,8,(x,z)=>z===1?1:x===1?0:z===0?3:2)
  const hit=new Uint8Array(80)
  data.visit(hit,[[.5,.5],[.5,.5]],2)
  assert.deepEqual(data.area(hit),{cells:3,m2:3,percent:4.762})
  assert(hit[0]&&hit[2]&&hit[20])
  assert.equal(hit[10],0)
  assert.throws(()=>data.visit(hit,[[10,1]]),/outside/)
  assert.throws(()=>data.visit(hit,[[0,NaN]]),/outside/)
})
test('walking away from a trail measures lateral clearance and skips missing trails',()=>{
  const q=[[0,0],[12,0],[12,3]]
  const stats=distanceOffTrail(q,x=>x-1)
  assert.equal(stats.sampledM,15)
  assert(Math.abs(stats.offTrailM-11)<.08)
  assert.equal(stats.furthestM,11)
  assert.equal(distanceOffTrail(q).offTrailM,null)
})
test('a proposed walk seeks new terrain, counts no predicted views as observations and is deterministic',()=>{
  const data=grid(60,50,(x,z)=>z<12?1:2)
  const hit=new Uint8Array(data.mask.length)
  data.visit(hit,[[23,23]],17)
  const before=hit.slice()
  const plan=()=>propose(data,hit,[30,2,25],36,linear)
  const a=plan()
  assert.deepEqual(a,plan())
  assert.deepEqual(hit,before)
  assert(a.path.metres>25&&a.path.metres<=36.1)
  assert(a.stops[0][0]>35)
  assert(data.area(a.hit).m2>data.area(hit).m2+50)
  assert(a.stops.every(([x,z])=>data.mask[data.index(x,z)]>=2))
})
test('navigation failures are distinguished from a broken player',()=>{
  const data=grid(50,50),args=[data,new Uint8Array(data.mask.length),[22,1,25],22]
  const failed=propose(...args,()=>{throw Error('No traversable route near 4, 9')})
  assert.deepEqual(failed.stops,[])
  assert.throws(()=>propose(...args,()=>{throw Error('Unsafe starting point')}),/Unsafe/)
})

test('a controller mask with no unexplored ground asks for no further replay',()=>{
  const data=grid(30,40)
  const hit=new Uint8Array(1200).fill(1)
  const next=propose(data,hit,[22,2,20],55,()=>assert.fail('complete'))
  assert.deepEqual(next.stops,[])
  assert.deepEqual(next.hit,hit)
})


test('a route into a dead end can reverse direction between two valid stops',()=>{
  assert.equal(worstTurn([[0,0],[1,1],[2,2],[3,3]]),0)
  assert.equal(worstTurn([[0,0],[0,2],[2,2]]),90)
  assert.equal(worstTurn([[0,0],[2,0],[1.9,0],[0,0]],0),180)
})

