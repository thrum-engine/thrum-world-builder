import test from 'node:test'
import assert from 'node:assert/strict'
import {through} from './ramble.mjs'
import {checkArrivals,constrainStop,visitStops} from './visit.mjs'
import {diagnostic} from './problems.mjs'
import {webTiming} from './browser-timing.mjs'

const field={clearance:()=>12,free:()=>true}
const route=(stops,test=field,start=[0,0])=>through(test,()=>0,[-10,-10,10,10],.24,start,stops)

test('smoothing a circuit preserves each radius, stop order and the actual opening',()=>{
  const stops=[[4,0,.4],[4,5,.4],[0,5,.4],[0,0,.4]].map(row=>Object.freeze(row))
  const {points,metres,checkpoints}=route(Object.freeze(stops))
  assert(metres>16&&metres<18)
  assert.deepEqual(points[0],points.at(-1))
  assert.equal(checkpoints.length,4)
  for(const [i,s] of checkpoints.entries()){
    const [x,z,r]=stops[i],p=points[s.knot]
    assert.equal(s.tolerance,r)
    assert.equal(Math.hypot(p[0]-x,p[1]-z),s.offset)
    assert(s.offset<=r-.049)
    assert(!i||s.knot>checkpoints[i-1].knot&&s.metres>checkpoints[i-1].metres)
  }
  assert.equal(checkpoints.at(-1).metres,metres)
  assert.deepEqual(route(stops).points,points)
})

test('coincident, overlapping and repeated destinations stay in order after the turn',()=>{
  const stops=[[0,0],[4,0,.5],[3.3,0,.4],[3.4,.15,.4],[4,6,.5],[4,0,.5]]
  const {checkpoints:s,points}=route(stops)
  assert.equal(s[0].knot,0)
  assert.equal(s[0].tolerance,1.5)
  assert.equal(s[1].knot,s[2].knot)
  assert.equal(s[2].knot,s[3].knot)
  assert(s.at(-1).knot>s[4].knot&&s[4].knot>s[3].knot)
  for(const {knot,target:[x,z],tolerance} of s)assert(Math.hypot(points[knot][0]-x,points[knot][1]-z)<=tolerance)
  assert.equal(constrainStop([2,0],[{target:[0,0],tolerance:.5},{target:[1,0],tolerance:.5}]),null)
})

test('a visit retains the only safe grid corner when smoothing would clip a wall',()=>{
  const free=(a,b)=>a[1]===0&&b[1]===0||a[0]===4&&b[0]===4
  const {points,checkpoints:[first]}=route([[4,0,.36],[4,4,.36]],{...field,free})
  assert.deepEqual(points[first.knot],[4,0])
  assert(points.every((p,i)=>!i||free(points[i-1],p)))
})

test('a passage between grid lines retries a smaller step without relaxing contact or moving the stop',()=>{
  for(const pitch of [.25,.125]){
    const throat=([x,z])=>x<1||x>2||Math.abs(z-pitch)<.08
    const free=(a,b)=>throat(a)&&throat(b)&&throat([(a[0]+b[0])/2,(a[1]+b[1])/2])
    const {points,checkpoints:[first,next]}=route([[3,0,.4],[5,0,.4]],{...field,free})
    assert.equal(first.refinedStep,pitch)
    assert.equal(next.refinedStep,undefined)
    assert(points.every((p,i)=>!i||free(points[i-1],p)))
    assert(first.offset<=.4&&next.offset<=.4)
  }
})

test('invalid directed walks distinguish bad coordinates, grid precision, unsafe openings and unreachable legs',()=>{
  function fail(fn,code,path){
    let result
    assert.throws(fn,error=>{
      result=diagnostic(error)
      return result.code===code&&result.path===path&&!!result.suggestion
    })
    return result
  }
  for(const input of [[],null,{},new Array(129).fill([0,5])])fail(()=>route(input),'VISIT_COUNT','visit')
  for(const row of [[],null,'1,2',[1],[1,'2'],[5,3,1,1],[NaN,2]])fail(()=>route([row]),'VISIT_STOP','visit/0')
  const small=fail(()=>route([[3,2],[6,-4,.32]]),'VISIT_RADIUS','visit/1/2')
  assert.deepEqual([small.actual,small.limit,small.unit,small.step,small.at],[.32,.36,'m',.5,[6,-4]])
  const outside=fail(()=>route([[9.7,0]]),'VISIT_BOUNDS','visit/0')
  assert.deepEqual(outside.actual,[9.7,0])
  assert.deepEqual(outside.limit,[-9.65,-9.65,9.65,9.65])
  fail(()=>route([[0,0]],field,[10,5]),'VISIT_BOUNDS','opening')
  fail(()=>route([[0,3]],{...field,clearance:()=>.1}),'VISIT_CLEARANCE','opening')
  fail(()=>route([[0,0]]),'VISIT_LENGTH','visit')
  const wall={...field,free:(a,b)=>b[0]<=2}
  const blocked=fail(()=>route([[1,0,.5],[5,0,.5]],wall),'VISIT_UNREACHABLE','visit/1')
  assert.equal(blocked.actual,3)
  assert.deepEqual(blocked.closest,[2,0])
  assert.equal(blocked.limit,.5)
  assert.deepEqual(visitStops([[0,0,.36]],[-1,-1,1,1],.5)[0].target,[0,0])
})

test('native arrivals must meet the planned discs and browser receipts must match the measured foot between submissions',()=>{
  const physics=Array.from({length:5},(_,i)=>({ticks:i,metres:i,foot:[0,0,i],eye:[0,1.6,i],at:[0,1.6,i+1],
    grounded:true,blocked:0,fov:58}))
  const checkpoints=[1,3].map((i,j)=>({knot:j+1,target:[0,i+.1],tolerance:.4,arrival:{tick:i,at:[0,i],offset:.1}}))
  const end={...physics.at(-1),travelM:4,knots:3,leg:2}
  const planned=structuredClone(checkpoints)
  assert.deepEqual(checkArrivals(checkpoints,end,{planned}),{reached:2,total:2})
  assert.throws(()=>checkArrivals(checkpoints.slice(1),end,{planned}),/Incomplete/)
  const run={checkpoints,physics,final:{player:end},rows:physics.filter(t=>!(t.ticks%2)).map((t,i)=>({
    ...t,clock:30*i,delta:30,presented:i+1,ready:true,cpuMs:3,quality:{tier:0,scale:'Full'},capacity:1024}))}
  assert.deepEqual(webTiming(run).physics.stops,{reached:2,total:2})
  const partial=structuredClone(checkpoints)
  partial[1].arrival=null
  assert.deepEqual(checkArrivals(partial,end,{physics}),{reached:1,total:2})
  assert.throws(()=>checkArrivals(partial,end,{planned}),/Skipped/)
  for(const [change,match] of [
    [v=>v[0].arrival.at[0]=.01,/fixed step/],[v=>v[1].arrival.tick=0,/sequence/],
    [v=>v[1].arrival.offset=.001,/outside/],[v=>v[0].tolerance=.05,/outside/],
    [v=>v[0].arrival=null,/Skipped/],[v=>v[1].knot=0,/knot/]
  ]){
    const changed=structuredClone(checkpoints)
    change(changed)
    assert.throws(()=>webTiming({...run,checkpoints:changed}),match)
  }
})
