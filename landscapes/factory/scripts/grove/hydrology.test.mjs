import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {dirname,join} from 'node:path'
import Ajv from 'ajv'
import sharp from 'sharp'
import {json,save,tools,fileHash} from './files.mjs'
import {survey,publishSurvey} from './survey.mjs'
import {hydrologyControls,shapeHydrology,measureHydrology,waterHistory} from './hydrology.mjs'
import {surveyQuery} from './survey-query.mjs'
import {blueprint} from './blueprint.mjs'
import {blueprintSchema} from './blueprint-schema.mjs'
import {init} from './project.mjs'
import {gamePlan} from './game.mjs'
import {landscape} from './build.mjs'
import {gradeLayout} from './layout.mjs'
import {raiseDry,accessSurvey} from './dry-access.mjs'
import {pathProfiles} from './path-profile.mjs'

const coast={kind:'coast',low:-.5,mean:0,high:.625,surge:1.55,period:240,freeboard:.38}
function fixture(level,fall=0){
  const world={grid:{step:1,origin:[-20,-18],width:40,length:36},seed:693,
    river:{course:[[-18,0],[18,0]],width:9,depth:1.5,datum:0,fall},
    trail:{enabled:false,width:1,side:1,offset:200}}
  const h=Float32Array.from({length:41*37},(_,p)=>level(p%41-20,Math.floor(p/41)-18))
  const at=(x,z)=>(z+18)*41+(x+20)
  return {world,h,at}
}
function scratch(t){
  const dir=mkdtempSync(join(tmpdir(),'grove-stages-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  return dir
}
function solve({world,h},options,params){
  const data=survey(world,{h})
  const beds=shapeHydrology(world,data,options,params)
  const source={h:beds.h,...measureHydrology(world,beds,beds)}
  const post=survey(world,source)
  return {beds,source,post,at:(x,z)=>waterHistory(post,world,x,z)}
}

test('a basin floods only after a breach, and never through a missing grid diagonal',()=>{
  const land=fixture((x,z)=>Math.max(Math.abs(x),Math.abs(z))===6?2:-1)
  const {world,h,at}=land
  const {beds,source,at:sample}=solve(land,coast)
  assert.equal(sample(0,0).flood_threshold,2)
  assert.equal(sample(0,0).connected,0)
  assert.equal(sample(0,0).surgeDepth,0)
  assert.equal(sample(0,0).wet_fraction,0)
  assert.equal(sample(0,0).drift,0)
  assert.equal(sample(0,0).scour,0)
  assert.equal(source.hydrologyReport.isolatedM2,121)
  const graded=beds.h.slice()
  graded[at(0,-6)]=.5
  const reopened=measureHydrology(world,{h:graded},beds)
  assert.equal(reopened.fields.flood_threshold[at(0,0)],.5)
  assert.equal(reopened.fields.connected[at(0,0)],1)
  assert.equal(reopened.hydrologyReport.isolatedM2,0)
  assert.equal(beds.h[at(0,-6)],2)
  h.fill(2)
  for(let z=-18;z<0;z++)h[at(-z,z)]=-.5
  h[at(0,0)]=-.5
  assert.equal(solve(land,{...coast,events:0}).at(0,0).connected,0)
  for(let z=-18;z<0;z++)h[at(z,z)]=-.5
  assert.equal(solve(land,{...coast,events:0}).at(0,0).connected,1)
})

test('a tidal strand is wet half the cycle at mean and collects debris at both crests',()=>{
  const land=fixture(x=>x/8)
  const {world,at:k}=land
  const {at,source}=solve(land,{...coast,events:0})
  assert.equal(at(-4,0).wet_fraction,1)
  assert.equal(at(0,0).wet_fraction,.5)
  assert.equal(at(5,0).wet_fraction,0)
  assert.equal(at(5,0).drift,1)
  assert(at(12,0).drift>.7)
  assert.equal(at(13,0).drift,0)
  assert.equal(at(-1.5,5).meanDepth,.1875)
  assert.equal(at(0,0).flooded,false)
  assert.equal(source.fields.connected[k(20,0)],0)
  assert.deepEqual(waterHistory(source,world,-2.5,-1),at(-2.5,-1))
  assert.equal(waterHistory({},world,0,0),null)
  const {why,seek}=surveyQuery({world,source,spec:{}})
  assert.equal(why(5,0).highDepth,0)
  assert.deepEqual(seek(4,0,8,{drift:[.95,1],connected:[1,1],limit:1}).matches[0].at,[5,0])
})

test('flash floods follow a descending channel, transfer sediment and honour dry-route and tree masks',()=>{
  const land=fixture((x,z)=>Math.abs(x)*.25-1-z/8,.125)
  const {world,at:k,h}=land
  world.paths=[{id:'bank',width:1.6,points:[[6,-12],[6,12]]}]
  const controls={...coast,kind:'river',events:0}
  const {at}=solve(land,controls)
  assert.equal(at(0,-12).high_water,2.125)
  assert.equal(at(0,12).high_water,-.875)
  assert(Math.abs(at(0,-12).surgeDepth-at(0,12).surgeDepth)<1e-6)
  assert.equal(at(4,-10).wet_fraction,at(4,10).wet_fraction)
  assert(at(4,0).wet_fraction<.25&&at(4,0).wet_fraction>.16)
  const args=[land,{...controls,events:4},{decisions:[{action:'keep',x:-6,z:0}]}]
  const a=solve(...args),b=solve(...args)
  const r=a.source.hydrologyReport
  assert.deepEqual(r,b.source.hydrologyReport)
  assert(r.changed>100&&r.scourM3>1&&r.accretionM3>1&&r.exportedM3>0)
  assert(Math.abs(r.scourM3-r.accretionM3-r.exportedM3)<.0001)
  assert(Math.abs(r.roundoffM3)<.0001)
  assert.equal(a.source.h[k(-6,0)],h[k(-6,0)])
  assert.equal(a.source.h[k(6,0)],h[k(6,0)])
  assert.equal(a.source.h[k(16,0)],h[k(16,0)])
  assert.notEqual(a.source.h[k(-6,11)],h[k(-6,11)])
  assert(r.lowWetM2<r.meanWetM2&&r.meanWetM2<r.highWetM2&&r.highWetM2<r.surgeWetM2)
})

test('water controls reject inverted stages, absent rivers and out-of-grid source lines',()=>{
  const land=fixture(()=>0)
  const {world,h}=land
  for(const request of [null,1,[],{kind:'ocean'},{low:1},{high:3},{surge:-1},{period:0},
    {events:.5},{events:25},{strength:3},{freeboard:-1},{level:0},{surge:Infinity}]){
    assert.throws(()=>hydrologyControls(world,request),e=>e.diagnostic?.code==='HYDROLOGY')
  }
  world.river.course=[[-18,24],[18,24]]
  assert.throws(()=>shapeHydrology(world,survey(world,{h}),{kind:'river'}),/centreline/)
  world.river.enabled=false
  assert.throws(()=>hydrologyControls(world,{kind:'river'}),e=>e.diagnostic?.code==='HYDROLOGY')
})

test('raised paths hold freeboard where a ford joins, pads reclaim low land and flood fields follow final grade',()=>{
  const land=fixture((x,z)=>-.12+.012*x+.001*z)
  const {world,h,at:k}=land
  world.features=[{kind:'pad',id:'shelter',center:[5,-7],size:[6,5],yaw:18,elevation:.32}]
  world.paths=[{id:'bank',points:[[5,13],[5,0],[5,-7]],width:2},
    {id:'ford',points:[[5,2],[-12,2]],width:1.55,crossing:'ford'}]
  const controls=hydrologyControls(world,{...coast,raise:{pads:['shelter'],paths:['bank']}})
  const data=survey(world,{h})
  const beds=shapeHydrology(world,data,controls)
  const fill=raiseDry(world,{...data,h:beds.h},controls)
  assert.equal(world.features[0].elevation,.32)
  assert.equal(fill.world.features[0].elevation,coast.surge+coast.freeboard)
  assert(fill.report.fillM3>120)
  const graded=gradeLayout(fill.world,{...data,h:fill.h},undefined,fill.minima)
  const post=survey(fill.world,{h:graded,...measureHydrology(fill.world,{h:graded},beds)})
  const access=accessSurvey(post,fill.world,pathProfiles(fill.world,post))
  for(const id of ['shelter','bank']){
    const item=access.find(p=>p.id===id)
    assert.equal(item.surgeDepth,0)
    assert.equal(item.needed,0)
  }
  assert(access.find(p=>p.id==='ford').surgeDepth>1)
  assert.equal(post.fields.connected[k(5,-7)],0)
  assert.equal(post.fields.connected[k(-12,2)],1)
  for(const raise of [{pads:[]},{to:'wrong'},{paths:['bank','bank']},{paths:5}]){
    assert.throws(()=>hydrologyControls(world,{raise}),e=>e.diagnostic?.code==='DRY_ACCESS')
  }
  assert.throws(()=>raiseDry(world,data,hydrologyControls(world,{raise:{paths:['ford']}})),/boardwalk/)
  assert.throws(()=>shapeHydrology(world,data,controls,{surface:{detail:false}}),/surface.detail/)
})

test('partial triangles use the first reachable corner and a dry low point stays sheltered',()=>{
  const land=fixture(()=>4)
  const {at:k,h}=land
  for(let z=-18;z<=0;z++)h[k(0,z)]=-1
  // The berm ends at the far corner of this triangle. Its sheltered
  // basin is below mean water though its saddle stands at 0.45 m.
  h[k(1,0)]=.45
  h[k(2,0)]=-1
  h[k(2,1)]=-1
  const {at}=solve(land,{...coast,events:0})
  assert.equal(at(2,0).flooded,false)
  assert.equal(at(0,0).flooded,true)
  assert(Math.abs(at(1.7,.3).flood_threshold-.45)<1e-5)
  assert(at(.3,.1).flooded)
})

test('a locked DEM keeps its exact elevations and exports registered signed flood plates with the blueprint',async t=>{
  const root=scratch(t)
  init(root,'preview','both')
  const plan=gamePlan(root,'river-bend')[0],spec=json(plan.file),base=dirname(plan.file)
  const {world,h}=fixture((x,z)=>Math.abs(x)*.28-1-z/8,.125)
  save(join(base,spec.terrain),{...world,views:[{name:'Hill',x:0,z:0,height:1.65,pitch:0,yaw:12}]})
  writeFileSync(join(base,'survey.f32'),Buffer.from(h.buffer))
  spec.surface={file:'survey.f32'}
  spec.hydrology={kind:'river',events:7,surge:2}
  delete spec.strata
  delete spec.shoals
  save(plan.file,spec)
  const land=landscape(plan.file,plan)
  const r=land.spec.hydrologyReport
  assert.equal(r.controls.events,0)
  assert.equal(r.locked,true)
  assert.equal(r.result,fileHash(join(base,'survey.f32')))
  const {dir}=await publishSurvey(join(root,'out'),land.world,land.source)
  const fields=json(join(dir,'fields.json'))
  assert.equal(fields.diagonal,'00-11')
  assert.deepEqual(fields.origin,world.grid.origin)
  assert.equal(Object.keys(fields.maps).length,16)
  for(const [name,hash] of Object.entries(r.hashes)){
    const info=fields.maps[name]
    assert.equal(info.sha256F32,hash)
    const data=readFileSync(join(dir,info.file))
    assert.equal(data[24],16)
    const p=await sharp(data).toColourspace('grey16').raw({depth:'ushort'}).toBuffer()
    assert.equal(p.byteLength,fields.nx*fields.nz*2)
    if(['high_water','surge_water','flood_threshold'].includes(name)){
      assert(info.range[0]<0)
      const [a,b]=info.range
      for(let k=0;k<land.source.h.length;k+=7){
        const v=land.source.fields[name][k]
        assert(Math.abs((v-a)/(b-a)*65535-p.readUInt16LE(k*2))<.501)
      }
    }
  }
  const chart=blueprint(land,{radius:.26,wadingDepth:.4,maxGrade:1})
  const validate=new Ajv().compile(blueprintSchema)
  assert(validate(chart.summary),JSON.stringify(validate.errors))
  assert.equal(chart.summary.hydrology.surgeWetM2,r.surgeWetM2)
  const why=JSON.parse(execFileSync(process.execPath,[join(tools,'cli.mjs'),'--game',root,'why','river-bend','0','12','--survey']))
  assert.equal(why.high_water,-.75)
  assert.equal(why.meanDepth,1)
})
