import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {save,json} from './files.mjs'
import {survey,section} from './survey.mjs'
import {transects} from './transects.mjs'
import {landscape,geography} from './build.mjs'
import {assembly} from './recipe.mjs'
import {material} from './materials.mjs'
import {validateLayer} from './layers.mjs'
import {worldData} from './game-data.mjs'
import {record} from './project.mjs'

const grid={origin:[-16,-8],width:32,length:16,step:1}
const line=knots=>({z:0,knots})
const flat=()=>({profiles:[line([[-12,6],[12,6]])]})
const dry=()=>({grid,seed:147,transects:flat(),trail:{side:1,width:1,offset:126,enabled:false},
  views:[{name:'Opening',x:0,z:0,pitch:0,yaw:0,height:1.6}]})
const stream=()=>({...dry(),river:{width:8,depth:.9,datum:14,fall:.04,course:[[-8,1],[8,1]]},
  transects:{profiles:[line([[-12,12],[0,0],[12,6]])]}})
const at=(field,x,z)=>field.h[(z+8)*33+x+16]
const near=(a,b)=>assert(Math.abs(a-b)<.00001,a+' != '+b)
function project(t){
  const root=mkdtempSync(join(tmpdir(),'grove-profile-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  return root
}

test('survey knots and endpoints are exact with a dry meander and two different cross sections',()=>{
  const world=dry()
  world.river={enabled:false,course:[[-8,-2],[8,2]]}
  world.transects.profiles=[
    {z:-4,knots:[[-8,14],[-1,0],[5,3],[8,12]]},
    {z:4,knots:[[-9,24],[-1,4],[5,9],[7,10]]}]
  const source=transects(world)
  assert.equal(world.river.datum,-2.5)
  assert.equal(world.river.width,0)
  assert.equal(at(source,-3,-8),0)
  assert.equal(at(source,-16,-4),14)
  assert.equal(at(source,4,-4),3)
  assert.equal(at(source,-1,0),2)
  assert.equal(at(source,5,0),6)
  assert.equal(at(source,16,8),10)
  const data=survey(world,source)
  assert(data.rows.every(row=>row.stage===-2.5))
  assert(data.h.every(y=>y>world.river.datum))
})

test('wet sections start at the actual edges, preserve fall and keep bars and spurs off the thalweg',()=>{
  const world=stream()
  const source=transects(world)
  for(const z of [-8,-3,0,4,8]){
    const {stage,half,center}=section(world,z)
    near(at(source,center,z),stage-.9)
    near(at(source,center+8,z),stage+(8-half)*.5)
    near(at(source,center-8,z),stage+8-half)
  }
  world.bars=[{z:0,length:3,side:1,width:2}]
  world.transects.spurs=[{points:[[-1,-1],[1,1]],radius:4,rise:12}]
  world.edits=[{x:1,z:0,radius:5,raise:7}]
  const after=transects(world)
  near(at(after,1,0),at(source,1,0))
  near(at(after,-6,0),at(source,-6,0))
  near(at(after,8,0),at(source,8,0)+1)
  world.edits[0].unlock=true
  near(at(transects(world),1,0),at(source,1,0)+7)
})

test('spurs have a flat crest, signed relief and a continuous shoulder. Strike runs along the beds',()=>{
  const world=dry()
  world.transects.spurs=[{points:[[-10,0],[0,0],[0,5]],radius:4,rise:3,crest:.5},
    {points:[[9,-5],[9,4]],radius:2,rise:-5}]
  const data=transects(world)
  for(const [x,z,height] of [[-5,0,9],[-6,2,9],[-6,3,7.5],[1,6,9],[3,-4,6],[9,0,1]])near(at(data,x,z),height)
  const w=dry()
  w.transects.beds={interval:5,strength:1,strike:0,dip:45}
  const a=transects(w)
  near(at(a,0,0),5)
  near(at(a,5,0),5)
  near(at(a,0,-1),6)
  w.transects.beds.strike=90
  const b=transects(w)
  near(at(b,0,-1),5)
  near(at(b,1,0),6)
})

test('profile seeds replay. The legacy trail and its edits keep their protection',()=>{
  const w=dry()
  w.transects={warp:2,scale:15,grain:1.7,profiles:[line([[-16,4],[16,8]])]}
  w.trail={width:3,side:1,offset:6}
  const a=transects(structuredClone(w))
  assert.deepEqual(transects(structuredClone(w)),a)
  assert.notDeepEqual(transects({...w,seed:w.seed+1}),a)
  const copy=structuredClone(w)
  transects(copy)
  const {path}=section(copy,0),centre=Math.round(path)
  near(at(a,centre,0),6+path/8)
  const b=transects({...w,edits:[{x:centre,z:0,radius:3,raise:4}]})
  near(at(b,centre,0),at(a,centre,0))
})

test('a malformed profile reports its control and rejects impossible water or terrain',()=>{
  for(const [path,change] of [
    ['transects/profiles',w=>w.transects.profiles=[]],
    ['transects/profiles/0/knots',w=>w.transects.profiles[0].knots.reverse()],
    ['transects/profiles/0/knots',w=>w.transects.profiles[0].knots[1][1]=.1],
    ['transects/profiles/1/z',w=>w.transects.profiles.push(w.transects.profiles[0])],
    ['transects/spurs/0/points/1',w=>w.transects.spurs=[{points:[[1,1],[1,1]],radius:4,rise:3}]],
    ['transects/beds',w=>w.transects.beds={strength:.5,interval:0}],
    ['transects/warp',w=>w.transects.warp=-1],
    ['transects/grain',w=>w.transects.grain=NaN],
    ['river/course',w=>w.river.course[0][0]=-6],
    ['river',w=>w.river.depth=0],
    ['river/datum',w=>{w.river.enabled=false;w.river.datum=40}],
    ['trail',w=>w.trail={width:.5,side:0,offset:2}],
    ['bars',w=>w.bars=[{z:0,width:1,side:1,length:0}]],
    ['edits',w=>w.edits=[{x:1,z:2,radius:0}]]
  ]){
    const w=stream();change(w)
    assert.throws(()=>transects(w),e=>e.diagnostic?.code==='TERRAIN_PROFILE'&&e.diagnostic.path===path)
  }
})

test('profile terrain composes before grading and strata and stays separate from a raw import',t=>{
  const root=project(t),file=join(root,'recipe.json'),terrain=join(root,'terrain.json')
  const spec={id:'gorge',terrain:'terrain.json',seed:123,forest:{},ground:{},canopy:null,understory:{rock:[0]}}
  const w={...dry(),trail:false,features:[{id:'tent',kind:'pad',center:[4,0],size:[4,4],elevation:7}]}
  save(file,spec);save(terrain,w)
  const built=landscape(file,{root})
  assert.equal(at(built.source,4,0),7)
  assert(built.spec.grading.earthwork.fillM3>0)
  assert.deepEqual(json(terrain),w)
  const inputs=({spec,world,study})=>geography(spec,world,study,{registry:{}})
  save(file,{...spec,materials:{layers:{gneiss:{source:'gneiss',tint:[1,.8,.6]}}}})
  assert.deepEqual(inputs(built),inputs(landscape(file,{root})))
  save(terrain,{...w,transects:{...flat(),grain:.5}})
  assert.notDeepEqual(inputs(built),inputs(landscape(file,{root})))
  save(file,{...spec,strata:{above:3}})
  assert(landscape(file,{root}).spec.geology.result)
  save(file,{...spec,surface:{file:'survey.f32'}})
  writeFileSync(join(root,'survey.f32'),Buffer.alloc(33*17*4))
  assert.throws(()=>landscape(file,{root}),/imported survey/)
})

test('a biome can omit the canopy explicitly while a missing or misspelled family still fails',t=>{
  const root=project(t)
  record(root,'world/biomes/gorge.json',{canopy:null,understory:{rock:[0]},density:{rock:2}})
  const local=worldData(root,{biome:'gorge'})
  assert.equal(local.canopy,null)
  const kit=assembly(local)
  assert.deepEqual(kit.selected,[])
  assert.deepEqual(kit.includes,['duff','moss','gravel','gneiss'])
  assert.throws(()=>assembly({...local,canopy:undefined}),/Unsupported canopy/)
  assert.throws(()=>assembly({...local,canopy:'missing'}),/Unsupported canopy/)
  assert.throws(()=>assembly({...local,variants:[1]}),/Invalid form/)
  record(root,'world/biomes/forest.json',{canopy:'fir'})
  assert.equal(worldData(root,{biome:'forest',canopy:null}).canopy,null)
})

test('a per-channel albedo grade preserves roughness, normals, occlusion and seams',async()=>{
  for(const tint of [[],[1,2],[1,0,1],[1,3.01,2],['1',1,1]])
    assert.throws(()=>validateLayer('gneiss',{source:'gneiss',tint}),/colour gains/)
  const cook=async overrides=>{
    let maps
    const report=await material(null,'gneiss',32,data=>maps=data,{source:'gneiss',gain:1,...overrides})
    return {...maps,report}
  }
  const tint=[.5,1,1.3],a=await cook({}),b=await cook({tint})
  assert.deepEqual(b.report.tint,tint)
  assert.deepEqual(b.normal,a.normal)
  assert.deepEqual(b.orm,a.orm)
  assert.deepEqual(b.report.seamToInterior,a.report.seamToInterior)
  for(let i=0;i<a.rgb.length;i++)assert.equal(b.rgb[i],Math.min(255,Math.round(a.rgb[i]*tint[i%3])))
})
