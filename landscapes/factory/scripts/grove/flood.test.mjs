import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {mkdtempSync,readFileSync,readdirSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {dirname,join,resolve} from 'node:path'
import sharp from 'sharp'
import {fileHash,json,tools,verify} from './files.mjs'
import {gamePlan} from './game.mjs'
import {compareFloods} from './flood.mjs'
import {landscape} from './build.mjs'

const root=resolve(tools,'../../examples/flood'),plan=gamePlan(root,'gorge')[0]
const input=join(root,'river-cases.json'),scenario=json(input)
const temp=t=>{
  const dir=mkdtempSync(join(tmpdir(),'grove-flood-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  return dir
}
const sourceFingerprint=()=>readdirSync(root,{recursive:true,withFileTypes:true})
  .filter(e=>e.isFile()).map(e=>[e.name,fileHash(join(e.parentPath,e.name))]).sort()
const close=(a,b,tol=1e-5)=>assert(Math.abs(a-b)<tol,'Expected '+a+' ≈ '+b)

test('flash flood retains earlier bank history, marks dry access and can test reclamation without editing a game',async t=>{
  const before=sourceFingerprint(),out=temp(t)
  const run=JSON.parse(execFileSync(process.execPath,[join(tools,'cli.mjs'),'--game',root,
    'flood','gorge',input,'--out',out]))
  const folder=dirname(run.report),report=json(run.report)
  const [survey,spring,flash,raised]=report.cases,{nx,nz,origin:[x0,z0]}=report.grid
  assert.deepEqual(run.grid,report.grid)
  assert.deepEqual(run.cases.map(c=>c.events),[0,3,4,4])
  // The actual SDK recipe represents the freshet branch.
  assert.equal(spring.hydrology.result,landscape(plan.file,plan).spec.hydrologyReport.result)
  assert.equal(survey.hydrology.result,fileHash(join(folder,report.heights)))
  assert.equal(spring.hydrology.parent,survey.hydrology.shaped)
  assert.equal(flash.hydrology.parent,spring.hydrology.shaped)
  assert.equal(raised.hydrology.shaped,flash.hydrology.shaped)
  assert.deepEqual(flash.cumulative,raised.cumulative)
  assert(flash.cumulative.scourM3>spring.cumulative.scourM3&&spring.cumulative.accretionM3>0)
  assert(flash.hydrology.surgeWetM2>spring.hydrology.surgeWetM2)
  assert(raised.hydrology.surgeWetM2<flash.hydrology.surgeWetM2)
  close(flash.cumulative.netM3,-flash.cumulative.exportedM3,.004)
  const site=(row,id)=>row.sites.find(s=>s.id===id)
  const upstream=site(flash,'upstream'),downstream=site(flash,'downstream')
  close(upstream.surge_water-downstream.surge_water,(65+68)*.027)
  assert(flash.dryFailures.some(i=>i.id==='store'&&i.stage==='surge'&&i.depth>1))
  assert(flash.blocked.some(i=>i.id==='haul-road'&&i.depth>report.wadingDepth))
  assert.deepEqual(raised.dryFailures,[])
  assert.deepEqual(raised.blocked,[])
  assert(raised.hydrology.earthwork.fillM3>0)
  assert(raised.access.every(i=>i.needed<1e-6))
  assert(flash.changes.scour.value>0&&flash.changes.accretion.value>0)
  assert(flash.changes.wrack.length&&flash.changes.wrack.every(p=>site(flash,p.nearest.id)))
  const landing=site(flash,'landing')
  assert.deepEqual(flash.stranded[0].stranded,['low'])
  close(landing.berth.clearance.low,landing.depths.low-.45-.14)
  const raw=name=>{
    const bytes=readFileSync(join(folder,name))
    assert.equal(bytes.length,nx*nz*4)
    return i=>bytes.readFloatLE(i*4)
  }
  const base=raw(report.heights),zero=raw(survey.raw.delta),initial=raw(spring.raw.delta)
  const prior=raw(flash.raw.delta),event=raw(flash.raw.step),works=raw(raised.raw.step),ground=raw(raised.raw.delta)
  for(let i=0;i<nx*nz;i++){
    assert.equal(zero(i),0)
    close(initial(i)+event(i),prior(i))
    close(prior(i)+works(i),ground(i))
  }
  for(const s of raised.sites.filter(q=>['point','berth','pad'].includes(q.kind))){
    const i=s.at[0]-x0+(s.at[1]-z0)*nx
    close(s.height,base(i)+ground(i))
    close(s.deltaM,ground(i))
    close(s.stepM,works(i))
    close(s.flood_threshold,raw(raised.raw.threshold)(i))
  }
  for(const row of report.cases){
    for(const k of ['scour','accretion'])assert.equal(fileHash(join(folder,row.raw[k])),row.hydrology.hashes[k])
    assert.equal(fileHash(join(folder,row.raw.threshold)),row.hydrology.hashes.flood_threshold)
    const {width,height}=await sharp(join(folder,row.map)).metadata()
    assert(width>=1400&&height>=1000)
  }
  verify(folder)
  const repeat=await compareFloods(out,plan,scenario)
  assert.deepEqual(repeat,run)
  assert.deepEqual(sourceFingerprint(),before)
  writeFileSync(join(folder,raised.raw.delta),'corrupt')
  assert.throws(()=>verify(folder),/Changed product/)
})

test('independent terrain keeps the common grid, branches retain the correct ungraded parent',async t=>{
  const cases=[{id:'base',hydrology:{events:0}},{id:'wet',after:'base',hydrology:{events:2}},
    {id:'slot',terrain:{river:{depth:2.6}},hydrology:{events:2}},
    {id:'storm',after:'base',hydrology:{events:1,surge:3.1}},
    {id:'next',after:'slot',hydrology:{events:1}}]
  const run=await compareFloods(temp(t),plan,{schema:1,cases})
  const [base,wet,slot,storm,next]=json(run.report).cases
  assert.notEqual(slot.original,base.original)
  assert.equal(slot.original,next.original)
  assert.equal(wet.original,storm.original)
  assert.equal(storm.hydrology.parent,base.hydrology.shaped)
  assert.equal(next.hydrology.parent,slot.hydrology.shaped)
  assert(next.changes.cut.value<-.5)
  assert.deepEqual(run.cases.map(c=>c.events),[0,2,2,1,3])
})

test('invalid scenarios cannot mutate files or silently compare unrelated water histories',async t=>{
  const out=temp(t),start={id:'land'},end={id:'flood',after:'land'}
  const bad=[
    {cases:[start]}, {cases:[start,start]}, {cases:[end,start]},
    {cases:[start,{...end,terrain:{river:{depth:1}}}]}, {cases:[start,{...end,erosion:{passes:2}}]},
    {cases:[start,{...end,hydrology:{kind:'coast'}}]}, {cases:[start,{id:'../test'}]},
    {points:{west:[-80,0]}}, {points:{store:[0,0]}}, {berths:{moor:{at:[0,0],draft:0}}},
    {cases:[start,{id:'shift',terrain:{grid:{step:2}}}]}
  ]
  for(const item of bad){
    await assert.rejects(compareFloods(out,plan,{schema:1,cases:[start,end],...item}),
      e=>e.diagnostic?.code==='FLOOD_STUDY')
  }
  assert.deepEqual(readdirSync(join(out,'floods')),[])
})
