import assert from 'node:assert/strict'
import test from 'node:test'
import {fitFoundation,rangeSurvey} from './fit-foundation.mjs'
import {json,repo} from './files.mjs'
import {join} from 'node:path'

const site={
  footprint:[[-2,-3],[-2,3],[2,3],[2,-3]],
  tide:{piles_xz_m:[[-1,-2],[-1,2],[1,2],[1,-2]],gauge:[1,0,3.2],embed_m:.4}
}
const river=json(join(repo,'examples/foundations/river.json'))

test('a range reserves the highest and lowest bed, translating river stages by the datum',()=>{
  const {report,tide,pier_depth}=fitFoundation(site,rangeSurvey(river))
  assert.deepEqual(report.at,[0,6.7,0])
  assert.equal(pier_depth,3.8)
  assert.equal(report.toe_m,2.9)
  assert.equal(report.minimum_embed_m,.4)
  assert.deepEqual(report.visible_m,[2.7,3.4])
  assert.deepEqual(tide.profile.bed_m,[-3.4,-2.7])
  assert.equal(tide.surge_m,-.5)
  assert.equal(tide.low_m,-2.6)
})

test('a sloping channel gauges the actual staff and stains each accessible pile at its own level',()=>{
  const survey=rangeSurvey(river)
  const probe=([x,z])=>({
    low:2+z/10,mean:3+z/10,high:4+z/10,surge:5+z/10,
    ground:1.75+z/10,flood_threshold:x<0?6:1.75+z/10,connected:x>=0
  })
  const {report,tide,pier_depth}=fitFoundation(site,{...survey,probe,bed_m:undefined})
  assert.equal(report.at[1],5.8,'highest footprint point controls the floor')
  assert.equal(tide.surge_m,-.48,'gauge stands beyond the perimeter')
  assert.equal(pier_depth,4.65)
  assert.equal(report.wet,2)
  assert.deepEqual(tide.profile.bearings.map(b=>b.high_m),[-2,-1.6,-1.6,-2])
  assert.deepEqual(tide.profile.bearings.map(b=>b.connected),[false,false,true,true])
})

test('the whole wetting history can lie below the bank or below the pile toe',()=>{
  const water={low:-1,mean:0,high:0,surge:2,freeboard:.4}
  const survey=rangeSurvey({bed_m:[.65,.8],hydrology:water})
  const {report,tide,pier_depth}=fitFoundation(site,survey,{embed:.454})
  assert.equal(pier_depth,2.21)
  assert.equal(report.wet,0)
  assert.deepEqual(report.gauge,['surge'])
  assert(tide.low_m< -pier_depth)
  assert.equal(report.minimum_embed_m,.46)
})

test('reject out-of-range bed, seating and freeboard before rendering',()=>{
  assert.throws(()=>rangeSurvey({...river,datum_m:undefined}),/datum/)
  assert.throws(()=>rangeSurvey({...river,bed_m:[1,0]}),/bed_m/)
  assert.throws(()=>rangeSurvey({bed_m:[0,1],hydrology:{},datum_m:12}),/absolute/)
  assert.throws(()=>fitFoundation(site,rangeSurvey({...river,bed_m:[3,6]})),/clearance/)
  assert.throws(()=>fitFoundation(site,rangeSurvey({...river,bed_m:[0,1]})),/5 m/)
  assert.throws(()=>fitFoundation(site,rangeSurvey(river),{embed:-1}),/embedment/)
  assert.throws(()=>fitFoundation(site,rangeSurvey(river),{clearance:0}),/braced/)
  const high=rangeSurvey({bed_m:[0,1],hydrology:{freeboard:.2}})
  assert.throws(()=>fitFoundation(site,high),/freeboard/)
})
