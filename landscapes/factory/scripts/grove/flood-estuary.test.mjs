import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,readFileSync,rmSync} from 'node:fs'
import {dirname,join,resolve} from 'node:path'
import {tmpdir} from 'node:os'
import Ajv from 'ajv'
import sharp from 'sharp'
import {gamePlan} from './game.mjs'
import {tools,verify,fileHash,json} from './files.mjs'
import {floodSchema} from './input-schema.mjs'
import {compareFloods} from './flood.mjs'
import {inflow,seasonalWater} from './flood-estuary.mjs'

const close=(a,b,tol=1e-5)=>assert(Math.abs(a-b)<tol,'Expected '+a+' ≈ '+b)
function trench(extra=()=>5){
  const grid={step:1,origin:[-20,-18],width:40,length:36}
  const world={grid,seed:2003,river:{width:5,depth:1.5,datum:0,fall:0}}
  const h=Float32Array.from({length:41*37},(_,p)=>{
    const x=p%41-20,z=Math.floor(p/41)-18
    return Math.abs(x)<=2?-1.5:extra(x,z)
  })
  const data={h,nx:41,nz:37,hydrologyReport:{controls:{low:-.75,kind:'coast'}},
    rows:Array.from({length:37},()=>({center:0,stage:0}))}
  const at=(x,z)=>(18+z)*41+x+20
  return {at,world,data,run:(sea,flow)=>seasonalWater(data,world,{sea,flow})}
}

test('rain volume, base flow and explicit discharge are exclusive and bounded',()=>{
  const valid=new Ajv({strict:true}).compile(floodSchema)
  const check=estuary=>valid({schema:1,cases:[{id:'one'},{id:'two',estuary}]})
  const catchment={areaKm2:32,rainMm:45,hours:12,runoff:.55,baseM3s:2}
  const rain={sea:.5,catchment}
  assert(check(rain))
  assert(check({sea:-1,flow:0}))
  for(const trial of [{flow:12},{sea:5},{...rain,flow:0},{...rain,roughness:0},{sea:2,flow:-1},
    {sea:2,flow:5001},{sea:2,catchment:{...catchment,runoff:1.1}},{sea:2,catchment:{...catchment,hours:0}}])
    assert.equal(check(trial),false)
  const result=inflow(rain)
  close(result.runoffM3,792000)
  close((result.flowM3s-2)*12*3600,result.runoffM3)
  assert.throws(()=>inflow({catchment:{...catchment,areaKm2:5000,rainMm:110}}),/smaller catchment/)
  const {world,run}=trench()
  world.river.enabled=false
  assert.throws(()=>run(0,0),/surveyed/)
})

test('steady wide channel solves the Manning friction relation at every section and respects the tide',()=>{
  const {run}=trench()
  const low=run(-.75,5),high=run(.5,5)
  assert.equal(low.summary.wetM2,5*36)
  close(low.profile.at(-1).level,-.75)
  close(high.profile.at(-1).level,.5)
  close(high.summary.backwaterM,36)
  close(high.summary.backwaterM2,high.summary.wetM2)
  assert(high.profile[0].level>low.profile[0].level)
  assert(high.fields.backwater[20]<high.fields.backwater.at(-21))
  for(let i=0;i<36;i++){
    const p=low.profile[i],slope=p.level-low.profile[i+1].level
    assert(slope>0)
    close(5*(p.level-p.bed)**(5/3)*Math.sqrt(slope)/.04,5,.0002)
    const probe=low.point([.5,i-17.5])
    close(probe.stage,(p.level+low.profile[i+1].level)/2)
    close(probe.depth,probe.stage+1.5)
  }
  for(const {summary:s} of [low,high]){
    assert(!s.limited)
    assert.equal(s.openRows,0)
    close(s.deliveredM3s,5)
    assert(s.maxErrorM3s<1e-6)
  }
})

test('a sea alone cannot climb a sill, and impounded side channels store water without through-flow',()=>{
  const {data,at,run}=trench((x,z)=>x>2&&x<10&&Math.abs(z)<6?x===5?.5:-1.5:5)
  for(let x=-2;x<=2;x++)data.h[at(x,-8)]=.5
  const calm=run(.25,0)
  assert.equal(calm.point([0,-12]).depth,0)
  assert.equal(calm.point([7,0]).depth,0)
  close(calm.point([0,8]).depth,1.75)
  assert(calm.fields.flowX.every(v=>v===0)&&calm.fields.flowZ.every(v=>v===0))
  const high=run(.75,2)
  assert(high.point([0,-12]).depth>0)
  assert(high.point([7,0]).depth>0)
  assert(high.point([0,12]).speed>0)
  // Narrow the inlet to one row. The pocket has no separate path to
  // the source or mouth and therefore no share in adjacent sections.
  for(let z=-5;z<=5;z++)if(z!==0)data.h[at(5,z)]=5
  const pocket=run(.75,2)
  assert(pocket.point([7,2]).depth>0)
  close(pocket.point([7,2]).speed,0)
  close(pocket.summary.maxErrorM3s,0)
})

test('critical outlet and velocity bound retain the same discharge through every row',()=>{
  const {run}=trench()
  const {profile,summary:s,fields:f}=run(-.75,50)
  const h=Math.cbrt((50/5)**2/9.81)
  close(profile.at(-1).level,h-1.5)
  close(s.deliveredM3s,5*h*2.5)
  close(s.deliveredM3s+s.unassignedM3s,50)
  close(s.peakDownstreamMs,2.5)
  assert(s.limited)
  for(let j=0;j<37;j++){
    let q=0
    for(let i=41*j;i<41*(j+1);i++)q+=f.depth[i]*f.flowZ[i]
    close(q,s.deliveredM3s)
  }
  assert.equal(run(-.75,500).summary.openRows,37)
})

test('the portable gorge study measures sea influence, preserves source and publishes reproducible stage and current maps',async t=>{
  const root=resolve(tools,'../../examples/flood'),plan=gamePlan(root,'gorge')[0]
  const source=fileHash(plan.file),out=mkdtempSync(join(tmpdir(),'grove-estuary-'))
  t.after(()=>rmSync(out,{recursive:true,force:true}))
  const input=json(join(root,'gorge-estuary.json'))
  const run=await compareFloods(out,plan,input)
  const dir=dirname(run.report),report=json(run.report),[low,high,rain,surge]=report.cases.map(o=>o.estuary)
  assert(report.estuaryAssumptions.length>=5)
  assert.equal(new Set(report.cases.map(o=>o.hydrology.result)).size,1)
  assert.equal(low.backwaterM,0)
  assert(high.backwaterM>100&&high.backwaterM<high.profile[0].fromMouth)
  assert(high.backwaterM>rain.backwaterM)
  assert(rain.wetM2>high.wetM2&&high.wetM2>low.wetM2)
  assert(low.stranded.some(o=>o.id==='landing'&&o.clearanceM<0))
  assert(low.recommendations.some(o=>o.action==='review-mooring'))
  assert.deepEqual(surge.stranded,[])
  assert(surge.dryFailures.some(o=>o.id==='store'&&o.depth>0))
  assert(surge.blocked.some(o=>o.id==='haul-road'&&o.depth>report.wadingDepth))
  for(const item of surge.recommendations){
    assert.equal(item.action,'inspect-deck-or-lift')
    close(item.liftM,item.depth+report.cases[3].hydrology.controls.freeboard)
    assert(item.targetY>=2.1)
  }
  const {nx,nz}=report.grid
  for(const {estuary:e} of report.cases){
    for(const f of Object.values(e.raw))assert.equal(readFileSync(join(dir,f)).length,nx*nz*4)
    assert(e.maxErrorM3s<1e-4)
    assert(e.peakDownstreamMs<=2.5)
    assert.equal(e.profile.length,nz)
    assert.equal(e.openRows,0)
  }
  for(const file of [run.estuaryMap,...run.cases.map(o=>o.estuary.map)]){
    const {width,height}=await sharp(file).metadata()
    assert(width>=1500&&height>=960)
  }
  verify(dir)
  assert.deepEqual(run,await compareFloods(out,plan,input))
  assert.equal(fileHash(plan.file),source)
})
