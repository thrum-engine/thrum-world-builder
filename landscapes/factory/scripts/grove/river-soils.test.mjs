import test from 'node:test'
import assert from 'node:assert/strict'
import {bankCover,paintBanks} from './sdk/river-soils.mjs'
import {strandSites,strandWood} from './stranded-wood.mjs'

test('the connected water history governs soil, not an absolute height',()=>{
  const shape={bed:2.05,sill:2.05,high:2.1,surge:2.8,frequency:.41,drift:.89,scour:.023,deposit:.05}
  const at=x=>bankCover({...shape,...x})
  const normal=at({})
  assert.equal(normal.wetland,1)
  assert.equal(normal.drift,.89)
  assert.deepEqual(normal,at({bed:5.05,sill:5.05,high:5.1,surge:5.8}))
  assert(at({sill:2.11}).wetland>0&&at({sill:2.11}).wetland<.5)
  assert.equal(at({sill:2.81}).wetland,0)
  assert.equal(at({sill:2.81}).drift,0)
  assert(at({deposit:.08}).alluvium>normal.alluvium)
  assert(at({scour:.05}).scour>normal.scour)
  assert.deepEqual(at({scour:0,deposit:0,frequency:0,sill:3}),{wetland:0,drift:0,alluvium:0,scour:0})
  assert.throws(()=>paintBanks(null,{},null,{wetland:Buffer.alloc(10)}),/hydrology/)
  assert.equal(paintBanks(null,{},null,{road:Buffer.alloc(10)}),undefined)
})

const bounds=[-70,-50,70,50]
const profile=(x,z)=>Math.abs(x)*.04-z*.03
const high=(x,z)=>1.2-z*.03,surge=(x,z)=>2.4-z*.03
const flood={high,surge,threshold:profile,drift:()=>.9}

test('driftwood follows both banks of a falling river, reaches distant flats and avoids disconnected depressions',()=>{
  const sites=h=>[...strandSites(h,profile,127,bounds)]
  const rows=sites(flood)
  assert(rows.length>60)
  assert.deepEqual(rows,sites(flood))
  assert.equal(new Set(rows.map(s=>s.id)).size,rows.length)
  assert(rows.some(s=>s.level===0&&s.x>21))
  assert(rows.some(s=>s.level===1&&s.x< -53))
  for(const {x,z,stage,bearing} of rows){
    const clearance=stage(x,z)-profile(x,z)
    assert(clearance>=.025-1e-8&&clearance<=.19+1e-8)
    assert(Math.abs(Math.cos(bearing))<1e-8)
  }
  assert.equal(sites({...flood,threshold:()=>5}).length,0)
  const coast={high:()=>1,surge:()=>2,threshold:(x,z)=>z*.05}
  assert([...strandSites(coast,coast.threshold,81,bounds)].some(p=>p.z>35))
})

test('the full length of washed timber respects blockers on either side of its middle',()=>{
  const bake=allowed=>{
    const placed=[]
    strandWood({history:flood,seed:865,ground:profile,
      bank:(x,z)=>({y:profile(x,z),slope:.05,clearance:10}),nearest:()=>20,allowed,
      assets:[{asset:'log',bole:{radius:.14,length:4}}],density:()=>1,put:p=>placed.push(p),bounds})
    return placed
  }
  const whole=bake(()=>true)
  assert(whole.length>50)
  const limited=bake((x,z)=>Math.abs(z)>.3)
  assert(limited.length<whole.length)
  for(const {z,v} of limited)assert(Math.abs(z)-Math.abs(v)>.299)
})
