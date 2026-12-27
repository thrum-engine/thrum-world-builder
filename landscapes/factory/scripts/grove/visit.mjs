// Ordered destinations in the game's horizontal coordinates. Validate the
// complete list before searching even the first leg of a long visit.
import {requireValue} from './problems.mjs'
import assert from 'node:assert/strict'

export function visitStops(stops,inside,step){
  requireValue(Array.isArray(stops)&&stops.length>0&&stops.length<=128,
    'A visit needs 1 to 128 stops','VISIT_COUNT','visit',Array.isArray(stops)?stops.length:null,[1,128],
    'Supply an ordered list of [x, z] or [x, z, radius] points.',{unit:'count'})
  const [left,top,right,bottom]=inside
  const minimum=step*.72
  return stops.map((row,i)=>{
    const path='visit/'+i
    requireValue(Array.isArray(row)&&(row.length===2||row.length===3)&&row.slice(0,2).every(Number.isFinite),
      'Invalid visit stop','VISIT_STOP',path,Array.isArray(row)?row.slice(0,4):null,'[x,z,radius?]',
      'Use finite horizontal coordinates and an optional arrival radius in metres.')
    const [x,z,tolerance=1.5]=row,target=[x,z]
    requireValue(x>=left&&x<=right&&z>=top&&z<=bottom,'Stop outside play bounds',
      'VISIT_BOUNDS',path,target,inside,'Move the stop inside the playable rectangle after player clearance.',{unit:'m'})
    requireValue(Number.isFinite(tolerance)&&tolerance>=minimum,'Stop radius is too small for the search grid',
      'VISIT_RADIUS',path+'/2',tolerance,minimum,'Increase the radius to at least '+minimum+' m or omit it to use 1.5 m.',
      {at:target,unit:'m',step})
    return {target,tolerance}
  })
}

// Keep the corner free to slide within its destination. Reserve 5 cm
// when possible for the controller's 46 mm turn threshold. Overlapping
// stops may share a knot. Keep the prior safe point if a slide would
// violate any other stop, step or obstacle constraint.
export function constrainStop(q,stops){
  if(!stops)return q
  const distance=([x,z])=>Math.hypot(q[0]-x,q[1]-z)
  for(const {target,tolerance} of stops){
    const d=distance(target),limit=Math.max(0,tolerance-.05)
    if(d>limit)q=target.map((v,i)=>v+(q[i]-v)*(limit/d))
  }
  return stops.every(s=>distance(s.target)<=s.tolerance)?q:null
}

// The measured tour may end midway through a leg. Only a suffix of the
// checkpoints may still be pending. Browser observations can skip ticks,
// so compare the foot with the fixed update, never the closest frame.
export function checkArrivals(rows,end,{physics,planned,partial=!planned}={}){
  assert(Array.isArray(rows)&&rows.length<=128,'Invalid arrival list')
  if(planned)assert.equal(rows.length,planned.length,'Incomplete arrival list')
  let knot=0,tick=0,pending=false,reached=0
  for(const [i,row] of rows.entries()){
    const {target,tolerance,arrival}=row
    assert(Number.isSafeInteger(row.knot)&&row.knot>=knot&&row.knot<end.knots,'Invalid visit knot')
    knot=row.knot
    assert(Array.isArray(target)&&target.length===2&&target.every(Number.isFinite)&&
      Number.isFinite(tolerance)&&tolerance>0,'Invalid visit target')
    if(planned){
      const expected=planned[i]
      assert(knot===expected.knot&&Math.abs(tolerance-expected.tolerance)<1e-8&&
        target.every((n,i)=>Math.abs(n-expected.target[i])<1e-8),'Visit target changed')
    }
    if(arrival===null){
      assert(partial&&knot>=end.leg,'Skipped a required stop')
      pending=true
      continue
    }
    assert(!pending&&knot<=end.leg&&Number.isSafeInteger(arrival.tick)&&
      arrival.tick>=tick&&arrival.tick<=end.ticks,'Arrival out of sequence')
    tick=arrival.tick
    const {at,offset}=arrival
    assert(Array.isArray(at)&&at.length===2&&at.every(Number.isFinite),'Invalid arrival position')
    if(physics){
      const {foot}=physics[tick]
      assert.deepEqual(at,[foot[0],foot[2]],'Arrival does not match the fixed step')
    }
    assert(Number.isFinite(offset)&&Math.abs(Math.hypot(at[0]-target[0],at[1]-target[1])-offset)<1e-7&&
      offset<=tolerance+.0001,'Arrival outside the required radius')
    reached++
  }
  return {reached,total:rows.length}
}
