import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {dirname,join} from 'node:path'
import sharp from 'sharp'
import {json,save,tools,fileHash} from './files.mjs'
import {survey,publishSurvey} from './survey.mjs'
import {erode,measureErosion,erosionControls} from './erosion.mjs'
import {surveyQuery} from './survey-query.mjs'
import {init} from './project.mjs'
import {gamePlan} from './game.mjs'
import {landscape} from './build.mjs'

function basin(wet=true,level=(x,z)=>Math.abs(x)*.09-.36-z*.005){
  const world={grid:{step:1,origin:[-48,-40],width:96,length:80},seed:334,
    river:{enabled:wet,course:[[-40,0],[40,0]],width:8,depth:.42,datum:wet?0:-100,fall:wet?.005:0},
    trail:{enabled:false,width:1,side:1,offset:200}}
  const h=Float32Array.from({length:97*81},(_,i)=>level(i%97-48,Math.floor(i/97)-40))
  const at=(x,z)=>(z+40)*97+(x+48)
  return {world,h,at}
}

function temp(t){
  const dir=mkdtempSync(join(tmpdir(),'grove-hydrology-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  return dir
}

test('rain, abrasion, deposition and talus share a closed budget and leave the boundary fixed',()=>{
  const {world,h,at}=basin()
  h[at(17,11)]+=13
  const data=survey(world,{h}),config={passes:6,rain:2,coast:.8,repose:29}
  const a=erode(world,data,config),b=erode(world,data,config)
  const {report:r}=a
  assert.deepEqual(r,b.report)
  assert.deepEqual(a.h,b.h)
  assert(r.erodedM3>0&&r.slumpedM3>0&&r.depositedM3>0&&r.abrasionM3>0)
  assert(Math.abs(r.roundoffM3)<.001,'mass discrepancy '+r.roundoffM3)
  assert(Math.abs(r.erodedM3-r.depositedM3-r.suspendedM3-r.exportedM3)<.001)
  for(let i=0;i<h.length;i++)if(i<97||i>=80*97||i%97===0||i%97===96)assert.equal(a.h[i],h[i])
  const {fields}=measureErosion(world,a,a)
  for(const [name,plane] of Object.entries(fields)){
    assert(plane.every(x=>Number.isFinite(x)&&x>=0))
    if(['bedrock_exposure','insolation','wetness'].includes(name))assert(plane.every(x=>x<=1))
  }
  assert(fields.flow.some(x=>x>200))
  assert.equal(fields.wetness[at(0,0)],1)
  const k=fields.sediment_depth.findIndex(x=>x>0)
  assert(k>=0)
  const cut=a.h.slice()
  cut[k]-=.5
  const measured=measureErosion(world,{h:cut},a)
  assert.equal(measured.fields.sediment_depth[k],0)
  assert(a.sediment_depth[k]>0,'measuring the cut must preserve the earlier survey')
})

test('a marsh diverts wet side channels away from dry pads, paths, edits and held trees',()=>{
  const {world,h,at}=basin()
  world.paths=[{id:'bank',width:1.6,points:[[15,-30],[15,31]]}]
  world.features=[{id:'pier',kind:'pad',center:[13,-15],size:[6,5]}]
  world.edits=[{x:13,z:7,radius:2}]
  const options={decisions:[{action:'keep',x:18,z:9}]}
  const a=erode(world,survey(world,{h}),{floodplain:{width:28,braids:2,armWidth:4},passes:2},options)
  const {erosionReport:r}=measureErosion(world,a,a)
  assert.equal(r.arms.length,2)
  assert(r.arms.every(x=>x.wet&&x.minDepth>.08))
  for(const [x,z] of [[13,-15],[10,-13],[13,7],[18,9],[15,20]])assert.equal(a.h[at(x,z)],h[at(x,z)])
})

test('ice and dry wind work on a dry wash and fail early on incompatible water controls',()=>{
  const {world,h,at}=basin(false,(x,z)=>.4*Math.abs(x)+.3*Math.sin(z))
  const source=survey(world,{h})
  const a=erode(world,source,{glacier:{width:40,depth:4},wind:2,rain:0,bearing:75,passes:4})
  assert(a.h[at(0,12)]<h[at(0,12)]-3)
  assert(a.report.saltationM3>100)
  assert(Math.abs(a.report.netM3)<.001)
  assert.equal(a.report.erodedM3,0)
  for(const input of [{coast:.4},{floodplain:{}},{passes:.4},{repose:-12},{snow:4}])
    assert.throws(()=>erosionControls(world,input),e=>e.diagnostic?.code==='EROSION')
})

test('field plates carry 16-bit samples, invertible transfer curves, and the delivered height hash',async t=>{
  const {world,h}=basin()
  const a=erode(world,survey(world,{h}),{coast:.6,passes:3})
  const source={h:a.h,...measureErosion(world,a,a)}
  const {dir,report}=await publishSurvey(temp(t),world,source)
  const {maps,nx,nz}=json(join(dir,'fields.json'))
  assert.equal(report.heights,source.erosionReport.result)
  assert.equal(maps.height.sha256F32,report.heights)
  assert.equal(Object.keys(maps).length,8)
  for(const [name,m] of Object.entries(maps)){
    const file=join(dir,m.file),data=readFileSync(file)
    assert.equal(fileHash(file),report.files[m.file])
    assert.equal(data[24],16)
    assert.equal(data[25],0)
    const pix=await sharp(data).toColourspace('grey16').raw({depth:'ushort'}).toBuffer()
    assert.equal(pix.byteLength,nx*nz*2)
    const layer=name==='height'?source.h:source.fields[name]
    const [lo,hi]=m.range
    const transfer={linear:v=>v,log1p:Math.log1p,sqrt:Math.sqrt}[m.encoding]
    for(let i=0;i<layer.length;i+=7){
      const expected=65535*transfer(layer[i]-lo)/(transfer(hi-lo)||1)
      assert(Math.abs(pix.readUInt16LE(i*2)-expected)<=.501,name+' sample '+i)
    }
  }
})

test('terrain queries use exact triangle heights and stable nearest-first spacing on imported land',()=>{
  const {world,h}=basin(false,(x,z)=>2+x/8-z/4)
  const {source,why,seek}=surveyQuery({world,source:{h},spec:{}})
  assert.deepEqual(source.h,h)
  assert.equal(why(.25,.5).height,1.90625)
  assert.equal(why(0,0).shore,null)
  assert(Math.abs(why(0,0).slope-Math.hypot(.125,.25))<1e-6)
  const search=seek(0,0,26,{slope:[.27,.28],spacing:5,limit:4})
  assert.deepEqual(search.matches.map(m=>m.distance),[0,5,5,5])
  assert(search.visited<300)
  for(const bad of [{shore:[0,1]},{flow:[2,1]},{spacing:2},{x:1}])
    assert.throws(()=>seek(0,0,10,bad),e=>e.diagnostic?.code==='SURVEY_QUERY')
})

test('the offline CLI answers field, why and seek before a population build and honours a locked DEM',t=>{
  const root=temp(t)
  init(root,'preview','both')
  const plan=gamePlan(root,'river-bend')[0],spec=json(plan.file),base=dirname(plan.file)
  const {world,h}=basin(false,(x,z)=>3+x/8-z/8)
  save(join(base,spec.terrain),{...world,views:[{name:'Hill',x:0,z:0,height:1.65,pitch:0,yaw:12}]})
  writeFileSync(join(base,'survey.f32'),Buffer.from(h.buffer))
  spec.surface={file:'survey.f32'}
  delete spec.strata
  delete spec.shoals
  save(plan.file,spec)
  const run=(cmd,...args)=>JSON.parse(execFileSync(process.execPath,[join(tools,'cli.mjs'),'--game',root,cmd,
    'river-bend',...args,'--survey'],{encoding:'utf8'}))
  const point=run('why','0','0'),atlas=run('field')
  assert.equal(point.height,3)
  assert.equal(point.heights,atlas.heights)
  const result=run('seek','0','0','8','{"height":[3,4],"limit":1}')
  assert.deepEqual(result.matches[0].at,[0,0])
  assert.equal(json(atlas.fields).maps.height.sha256F32,fileHash(join(base,'survey.f32')))
  spec.erosion={passes:2}
  save(plan.file,spec)
  assert.throws(()=>landscape(plan.file,plan),/surface.detail/)
})
