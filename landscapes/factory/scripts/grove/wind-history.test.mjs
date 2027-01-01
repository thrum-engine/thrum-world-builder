import test from 'node:test'
import assert from 'node:assert/strict'
import {windHistory,weatherScars} from './wind-history.mjs'
import {surveyQuery} from './survey-query.mjs'
import {gamePlan} from './game.mjs'
import {landscape} from './build.mjs'
import {repo} from './files.mjs'
import {join} from 'node:path'

function study(n=29) {
  const world={grid:{step:1,origin:[0,0],width:n-1,length:n-1}}
  const h=new Float32Array(n*n)
  const data={nx:n,nz:n,h,fields:{}}
  const index=(i,j=14)=>j*n+i
  function pond(){
    data.fields.high_water=h.map(()=>.4)
    data.fields.surge_water=h.map(()=>1)
    data.fields.flood_threshold=h.map((_,p)=>p%n<15?0:1.55)
  }
  return {world,data,index,pond}
}

test('the lee changes sides with the gust and a roof can shelter a street before a mesh exists',()=>{
  const {world,data,index:p}=study()
  const lot={center:[12,14],size:[4,6],yaw:0,elevation:0}
  const sample=(x,config={})=>windHistory(world,data,{gust:[x,0],lee:3,roof:4,...config},[lot])
  const east=sample(24),west=sample(-24)
  assert.equal(east.report.plannedRoofs,1)
  assert.equal(east.fields.wind_exposure[p(8)],1)
  assert.equal(west.fields.wind_exposure[p(17)],1)
  assert(west.fields.wind_exposure[p(8)]<.4)
  assert(east.fields.wind_exposure[p(17)]<.4)
  assert.equal(east.fields.wind_exposure[p(27)],1)
  assert.equal(east.fields.wind_exposure[p(12)],0)
  assert.equal(east.fields.wind_exposure[p(17,21)],1)
  assert.deepEqual(east.report.hashes,sample(24).report.hashes)
  assert.equal(sample(24,{roof:0}).fields.wind_exposure[p(17)],1)
  assert(east.fields.storm_damage[p(8)]>east.fields.storm_damage[p(17)])
})

test('only connected water supplies fetch and spray; inland transport stops at a ridge',()=>{
  const {world,data,index:p,pond}=study()
  pond()
  data.h[p(19)]=6
  const {fields:f}=windHistory(world,data,{gust:[22,0]})
  assert.equal(f.fetch[p(14)],14)
  assert.equal(f.fetch[p(15)],0)
  assert(f.spray[p(14)]>f.spray[p(16)]&&f.spray[p(16)]>0)
  assert(f.spray[p(19)]>f.spray[p(20)])
  assert(f.wind_exposure[p(21)]<.3)
  data.fields.flood_threshold[p(9)]=.9
  assert.equal(windHistory(world,data,{stage:'high',gust:[22,0]}).fields.fetch[p(14)],4)
  assert.equal(windHistory(world,data,{stage:'surge',gust:[22,0]}).fields.fetch[p(14)],14)
  const reverse=windHistory(world,data,{gust:[-22,0]})
  assert.equal(reverse.fields.spray[p(15)],0)
  assert.equal(reverse.fields.fetch[p(0)],14)
})

test('a diagonal gale uses metres in either direction and no stale water at the boundary',()=>{
  const {world,data,index:p,pond}=study()
  pond()
  for(const [x,z] of [[16,16],[16,-16],[-16,16],[-16,-16]]) {
    const {fields:f}=windHistory(world,data,{gust:[x,z]})
    assert(Math.abs(f.fetch[p(7)]-7*Math.SQRT2)<1e-5)
    assert.equal(f.fetch[p(7,z>0?0:28)],0)
  }
})

test('full recovery returns to the original selector and ground; a recent event changes attainable growth',()=>{
  const {world,data}=study()
  const original=data.h.slice()
  const once=years=>{
    const {fields,report}=windHistory(world,data,{gust:[26,0],years,recover:6})
    return weatherScars(world,{...data,fields,weatherReport:report})
  }
  assert(once(0)(1,1).wood>once(2)(1,1).wood)
  assert(once(0)(1,1).density<once(3)(1,1).density)
  assert(once(2)(1,1).ageMultiplier<1)
  assert.equal(once(6),undefined)
  assert.deepEqual(data.h,original)
  for(const bad of [{gust:[0,0]},{gust:[-2,2],years:-1},{gust:[2,8],breaks:[{}]},{gust:[5,9],brakes:[]}]){
    assert.throws(()=>windHistory(world,data,bad))
  }
})

test('the same climate layers reach a gorge survey, why and seek without a game runtime',()=>{
  const root=join(repo,'factory/examples/flood'),plan=gamePlan(root,'gorge')[0]
  const land=landscape(plan.file,{...plan,surveyDraft:{weatherHistory:{gust:[17,-4]}}})
  const {why,seek}=surveyQuery(land)
  const here=why(0,0)
  for (const field of ['wind_exposure','storm_damage','fetch','spray'])assert(Number.isFinite(here[field]),field)
  assert(land.spec.weatherReport.shelteredSamples>0)
  assert(land.spec.weatherReport.openSamples>0)
  assert(land.spec.weatherReport.maximumFetch>0)
  const r=seek(0,0,20,{wind_exposure:[0,1]})
  assert(r)
})
