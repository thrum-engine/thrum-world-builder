import test from 'node:test'
import assert from 'node:assert/strict'
import {establishment,floodHistory,floodProfiles,strandBanks,viableForm} from './flood-ecology.mjs'

const world={grid:{step:1,origin:[0,0],width:2,length:2}}
const fill=k=>new Float32Array(9).fill(k)
function survey(sill) {
  const fields={wet_fraction:fill(.35),flood_threshold:fill(sill),high_water:fill(.625),
    surge_water:fill(1.5),drift:fill(.8),scour:fill(.1),accretion:fill(.02)}
  return floodHistory(world,{fields,h:fill(.125),nx:3,nz:3})
}

test('a species tolerates exposure and scour separately from its growing point height',()=>{
  const profile={period:[.1,.9],clearance:[.24,.5],scour:.4}
  const place=survey(.125).at(.75,.25)
  assert.equal(establishment(place,profile),1)
  assert.equal(establishment({...place,frequency:.01},profile),0)
  assert.equal(establishment({...place,scour:.4},profile),0)
  assert.equal(viableForm([1.5,2.4,4],0,place,profile,k=>k),4)
  assert.equal(viableForm([1.5,2.4],0,place,profile,k=>k),null)
  assert.equal(viableForm([1.5,2.4],1,null,profile,k=>k),2.4)
  assert.equal(establishment(null,profile),1)
  assert.equal(floodHistory(world,{h:fill(0)}),null)
})

test('a high bar protects a pocket behind the shore from entry and wrack',()=>{
  const high=survey(1.75), breach=survey(.75)
  const ground=()=>.125,bank=()=>({y:.125})
  assert.equal(high.at(1,1).surgeDepth,0)
  assert.equal(breach.at(1,1).highDepth,0)
  assert.equal(breach.at(1,1).surgeDepth,1.375)
  const dry=strandBanks(high,ground,bank),wet=strandBanks(breach,ground,bank)
  assert.deepEqual(dry.map(row=>row.bank(1,1).shore),[Infinity,Infinity])
  assert.deepEqual(wet.map(row=>row.bank(1,1).shore),[Infinity,0])
  assert.equal(wet[1].bank(1,1).dy,wet[1].level(1)(1))
  assert.equal(strandBanks(null,ground,bank),null)
})

test('refuse impossible hydroperiods, clearance ratios and unknown profile keys',()=>{
  const valid={period:[0,.9],clearance:[.3,.46],scour:.6}
  assert.deepEqual(floodProfiles({oak:valid}),{oak:valid})
  for(const opt of [{period:[1,0]},{period:[0,1.1]},{period:[.6,.6]},{clearance:[.8,.2]},
    {clearance:[0,.2]},{scour:0},{surge:.5}])
    assert.throws(()=>floodProfiles({ash:{...valid,...opt}}),/ash/)
})
