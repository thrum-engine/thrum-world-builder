import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs'
import {windAbove,windHistory} from './wind-history.mjs'
import {loadPrebuiltSpecies,publishSpeciesAsset} from './thrum-assets.mjs'
import {Document} from './gltf.mjs'
import {library as readKit} from './read.mjs'
import {stock} from './sdk/stock.mjs'
import {plantWind} from './sdk/plant-wind.mjs'
import {selection} from './sdk/inspect.mjs'
import {publishGame} from './sdk/managed.mjs'
import {growPatches} from './sdk/patches.mjs'
import {adapter,compileScene} from './sdk/compile.mjs'
import {validateProduction} from './sdk/validate.mjs'

const world={seed:47,grid:{origin:[-16,-16],width:32,length:32,step:1},
  river:{enabled:false,datum:0,course:[[-16,0],[16,0]],width:6,fall:0},trail:{enabled:false,side:1,offset:1}}
const history={gust:[22,0],breaks:[{at:[-5,0],size:[2,12],top:6}],years:30}
function bank(weatherHistory=history){
  const h=new Float32Array(33**2).fill(1),fields={slope:new Float32Array(h.length)}
  const wind=windHistory(world,{h,nx:33,nz:33,fields},weatherHistory)
  Object.assign(fields,wind.fields)
  const physical={world,spec:{seed:11,weatherHistory,weatherReport:wind.report},source:{h,fields}}
  return {id:'bank',ground:()=>1,detail:{cover:()=>[0,0,0]},physical,instances:[],registry:{},
    scene:{solids:[],protected:[],world,game:{delivery:{terrainSamplesPerMetre:2},player:{stepHeight:.36}}}}
}

test('a tree can reach past a windbreak sheltering ferns planted at its foot',()=>{
  assert.equal(windAbove(0,20),0)
  assert.equal(windAbove(1,.5),1)
  assert.equal(windAbove(.25,-1),.25)
  assert.equal(windAbove(.25,5),1)
  const {physical,ground}=bank()
  const wind=plantWind(physical,ground)
  const row={x:0,y:1,z:0,scale:[1,1,1]}
  const sites=[row,{...row,x:-8},{...row,scale:[12,12,12]}]
  assert.equal(wind(sites,1,false),undefined)
  const {bytes,report}=wind(sites,1,true)
  assert(bytes[0]>0&&bytes[0]<120)
  assert.equal(bytes[1],255)
  assert.equal(bytes[2],255)
  assert.equal(report.protectedCount,1)
  assert.equal(wind(sites,12,true).report.bytes,0)
  assert.throws(()=>wind([{...row,windExposure:-.1}],1,false),/wind_exposure/)
  assert.throws(()=>plantWind(null,ground)(sites,1,true),/weatherHistory/)
})

test('a surveyed patch shares a model, transform page and picking order with unsheltered neighbours',async t=>{
  const root=mkdtempSync(join(tmpdir(),'grove-shelter-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  await publishSpeciesAsset('ladyfern',root,{panelSize:256})
  const rule={id:'lee',kit:'ladyfern',members:['v1'],bounds:[-3,-4,4,4],spacing:1.2,
    bendAway:true,gust:22,shelter:true}
  const design={soils:{base:'mud',layers:[]},patches:[rule,{...rule,id:'open',bounds:[-13,-4,-7,4],shelter:false}]}
  validateProduction({schema:1,worlds:{bank:design}})
  async function build(source,recipe=design){
    const outputs=new Map(),library=stock(outputs,{},root)
    writeFileSync(join(root,'inputs.json'),JSON.stringify({world,spec:source.physical.spec}))
    const scene=await compileScene({...source,site:root},recipe,outputs,library)
    const {report}=scene,code=adapter([scene])
    assert.equal(report.groups.length,1)
    const [group]=report.groups
    const page='assets/world/bank/'+group.asset+'-p0'
    const poses=outputs.get(page+'.data.bin'),shares=outputs.get(page+'-wind.data.bin')
    return {outputs,library,report,code,group,poses,shares}
  }
  const source=bank()
  const {outputs,library,code,report,group,poses,shares}=await build(source)
  const plain=await build(source,{...design,patches:design.patches.map(p=>({...p,shelter:false}))})
  assert.deepEqual(poses,plain.poses)
  assert.equal(report.wood.models,1)
  const withLod=lod=>({...design,patches:design.patches.map(p=>({...p,lod}))})
  validateProduction({schema:1,worlds:{bank:withLod('auto')}})
  const pinned=await build(source,withLod(1))
  assert.deepEqual(poses,pinned.poses)
  assert.deepEqual(shares,pinned.shares)
  assert.doesNotMatch(pinned.code,/\.distant\(/)
  assert.equal(pinned.report.wood.meshFiles,1)
  assert.equal(report.wood.meshFiles,2)
  assert.equal(report.wood.viewBytes,pinned.report.wood.viewBytes)
  assert.equal(report.wood.placementBytes,pinned.report.wood.placementBytes)
  assert.equal(group.level,1)
  const [far]=group.distant
  assert.equal(far.level,2)
  assert(far.triangles<group.triangles)
  assert(far.blendPixels720[0]>group.cost.blendPixels720[1])
  assert(code.includes('.distant(['+far.model+'])'))
  assert.equal(report.wood.glbBytes,pinned.report.wood.glbBytes+far.glb)
  assert.equal(report.wood.allMeshTriangles,report.placements*(group.triangles+far.triangles))
  await assert.rejects(build(source,{...design,plantBudget:{glbMiB:pinned.report.wood.glbBytes/1024**2}}),/glbMiB/)
  assert.equal(group.wind.protectedCount,report.patches[0].placed)
  assert.equal(shares.length,report.placements)
  assert(report.patches.every(p=>p.placed>5))
  assert.equal(report.wood.placementBytes,plain.report.wood.placementBytes+report.placements)
  assert.match(code,/\.bend_away\(.+?\)\.at_with_wind\(GUST, super::wind_sites\(/)
  assert.equal(plain.shares,undefined)
  assert.doesNotMatch(plain.code,/wind_sites|at_with_wind/)
  const game=join(root,'game')
  const planted=growPatches(design.patches,{source,kept:[],stock:library,clear:[],ground:source.ground})
  publishGame(game,outputs,{worlds:[report]})
  const [model]=planted.models.values()
  for(const [i,p] of planted.instances.entries()){
    const expected=p.windExposure===undefined?255:Math.round(255*windAbove(p.windExposure,p.y-1+model.height*p.scale[1]*.65))
    assert.equal(shares[i],expected)
    if(i===0||i===shares.length-1){
      const selected=selection(game,'bank',p.id)
      assert.equal(selected.index,i)
      assert.deepEqual(selected.levels,[1,2])
      assert.deepEqual(selected.wind,{along:history.gust,exposure:expected/255})
    }
  }
  const open=await build(bank({...history,breaks:[]}))
  assert.equal(open.group.wind.bytes,0)
  assert.equal(open.shares,undefined)
  assert.equal(open.code,plain.code)
  const missing=bank()
  delete missing.physical.source.fields.wind_exposure
  await assert.rejects(build(missing),/wind_exposure/)

  await t.test('a generated stand keeps its close model and can use both lighter files',async ()=>{
    const kit=join(root,'local')
    const {byVariant}=loadPrebuiltSpecies('ladyfern',[1],kit,{assetsRoot:root,buffersOnly:true})
    const doc=new Document({wind:true})
    const levels=byVariant.get(1).map(m=>({name:m.name,...doc.add(m)}))
    doc.write(kit,'library')
    const asset='ladyfern-1'
    const local={...bank(),kit,models:readKit(kit,'library'),
      registry:{[asset]:{levels,species:'ladyfern'}},
      instances:[{asset,id:'fern',x:0,y:1,z:0,yaw:0,scale:[1,1,1],tilt:[0,0]}]}
    const compile=lod=>build(local,{soils:design.soils,plants:{ladyfern:{lod,bendAway:true}}})
    const auto=await compile('auto'),fixed=await compile(0)
    assert.deepEqual(auto.poses,fixed.poses)
    assert.equal(auto.group.level,0)
    assert.deepEqual(auto.group.distant.map(m=>m.level),[1,2])
    assert.equal(auto.report.wood.meshFiles,3)
    assert.equal(auto.report.wood.viewBytes,fixed.report.wood.viewBytes)
    assert.equal(fixed.report.wood.meshFiles,1)
    assert.match(auto.code,/\.distant\(\[art::LADYFERN_1_LOD_1, art::LADYFERN_1_LOD_2\]\)\.bend_away/)
    local.models[levels[2].name].tags.variant=0
    await assert.rejects(compile('auto'),/same plant/)
  })
})
