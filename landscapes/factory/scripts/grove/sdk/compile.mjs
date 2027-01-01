// The portable game owns the rules. This module compiles the physical world and
// the names a picked pixel returns without importing any engine-private crate.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {json} from '../files.mjs'
import {exposure} from './adaptation.mjs'
import {paving} from './paving.mjs'
import {channel} from './channel.mjs'
import {bankFields,paintBanks} from './river-soils.mjs'
import {horizon} from './horizon.mjs'
import {delivered,seat} from './seat.mjs'
import {activities} from './cast.mjs'
import {furnish,prune} from './staging.mjs'
import {growPatches} from './patches.mjs'
import {woodBudget,woodCost} from './wood-budget.mjs'
import {fitsPlant,meshBands,plantReach,plantShape,usefulMesh} from '../plant-lod.mjs'
import {crownDraw,plantGlb} from './plant-maps.mjs'
import {plantWind} from './plant-wind.mjs'
import {symbol as rustName, decimal} from './syntax.mjs'
export {symbol as rustName, decimal} from './syntax.mjs'
import sharp from 'sharp'
import {Document} from '../gltf.mjs'
import {asModel} from '../read.mjs'
import {local} from '../project.mjs'

const MAX_GROUP = 20_000
const MAPS = ['path','scree','litter','paving','road','yard',...bankFields]
import {SOILS} from './schema.mjs'

// Never emit arbitrary recipe text as code. Produce the same soil syntax the
// developer would use for a small scene, with values from measured field maps.
function soil(id,stock) {
  if(!SOILS.includes(id)) return stock.kit(id).soil()
  return 'SoilAsset::'+id.toUpperCase()
}
function surfaces(stock,{base='grass', layers=[{soil:'mud',below:[0.5,0.12]},{soil:'gravel',map:'path'},{soil:'rock',steep:[28,43]}]}={}) {
  const values = ['.material('+soil(base,stock)+')']
  for (const layer of layers) {
    let call = 'Soil::new('+soil(layer.soil,stock)+')'
    for (const [key,value] of Object.entries(layer)) {
      if (key === 'soil') continue
      if (key === 'map') {
        assert(MAPS.includes(value),'Unknown field '+value)
        call += '.painted(art::'+value.toUpperCase()+'_MAP)'
      } else {
        const arity = {below:2,above:2,steep:2,patchy:2,repeats:1,grass:1,thick:1,dry:1}
        const params = Array.isArray(value) ? value : [value]
        assert.equal(arity[key],params.length,'Invalid soil instruction '+key)
        call += '.'+key+'('+params.map(decimal).join(', ')+')'
      }
    }
    values.push('.soil('+call+')')
  }
  return values.join('\n            ')
}

export function gridFor(grid, samples) {
  const [x0,z0] = grid.origin
  const side = Math.max(grid.width,grid.length)
  assert(Number.isFinite(side) && side > 0 && samples > 0,'Invalid terrain grid')
  const cells = Math.min(2048, Math.ceil(side*samples/64)*64)
  return {x:x0+grid.width/2,z:z0+grid.length/2,cell:side/cells,width:cells+1,side,
    bounds:[x0,z0,x0+grid.width,z0+grid.length]}
}

async function landscape(source, grid, design, emit, extra) {
  const {width:n,cell,side,bounds:[x0,z0,x1,z1]} = grid
  const heights = Buffer.alloc(4*n*n)
  const fields = {}
  for (const {map} of design?.layers ?? [{map:'path'}]) if (map) {
    assert(MAPS.includes(map),'Unknown field '+map)
    assert(extra || !['paving','road','yard'].includes(map),'Add paving settings to create the '+map+' field')
    fields[map] = extra?.fields[map]??Buffer.alloc(n*n)
  }
  let minimum = Infinity, maximum = -Infinity
  for (let j=0; j<n; j++) for (let i=0; i<n; i++) {
    // Smaller rectangular worlds extend the edge value into the square skirt.
    const x = Math.max(x0,Math.min(x1,grid.x-side/2+i*cell))
    const z = Math.max(z0,Math.min(z1,grid.z-side/2+j*cell))
    const k = j*n+i
    const h = source.ground(x,z)
    assert(Number.isFinite(h),'No ground at '+[x,z])
    minimum = Math.min(h,minimum)
    maximum = Math.max(h,maximum)
    heights.writeInt32LE(Math.round(h*10000),4*k)
    const color = source.detail.cover(x,z)
    if (fields.scree) fields.scree[k] = color[0]
    if (fields.path) fields.path[k] = color[1]
    if (fields.litter) fields.litter[k] = color[2]
  }
  const banks=paintBanks(source.physical,grid,heights,fields)
  emit('heights.data.bin',heights)
  for (const [key,data] of Object.entries(fields)) {
    const png = await sharp(data,{raw:{width:n,height:n,channels:1}}).toColourspace('b-w').png().toBuffer()
    emit(key+'.map.png',png)
  }
  return {minimum,maximum,grid,fields:Object.keys(fields),banks}
}

export function pack(rows,grid) {
  const payload = [Buffer.from('TPL1')]
  const seen = new Set()
  for (const {id,x,y,z,yaw,scale} of rows) {
    const name = Buffer.from(id)
    assert(name.length > 0 && name.length <= 192 && !/[\x00-\x1f\x7f]/.test(id), 'Invalid instance name '+id)
    assert(!seen.has(id),'Duplicate instance name '+id)
    seen.add(id)
    const data = Buffer.alloc(21)
    const values = [x-grid.x,y,z-grid.z,yaw*180/Math.PI,scale[1]]
    assert(values.every(v=>Number.isFinite(Math.fround(v))) && scale[1]>0,'Invalid transform '+id)
    values.forEach((v,i)=>data.writeInt32LE(Math.round(v*10000),i*4))
    data[20] = name.length
    payload.push(data,name)
  }
  return Buffer.concat(payload)
}

function treeModel(source, level, maps) {
  const model = source.models[level.name]
  assert(model,'Missing mesh '+level.name)
  const doc = new Document({wind:true})
  doc.add(asModel(model))
  doc.place(level.name)
  return plantGlb(doc,uri=>readFileSync(local(source.kit,uri)),maps)
}

// A species can have several generated meshes. Props in the same registry
// keep their own rules. A numeric LOD always asks for just that source.
async function lighterModels(source,asset,model,level,index,options,specimen,maps,emit,primary) {
  const distant=[]
  function add(level,model,triangles,glb){
    const drawTriangles=!distant.length&&crownDraw(primary,glb)
    distant.push({level,model,triangles,glb:glb.length,...(drawTriangles?{drawTriangles}:{})})
  }
  if(specimen) {
    for(const entry of specimen.distant??[]){
      const name=await entry.model(maps)
      add(entry.level,name,entry.triangles,await entry.glb(maps))
    }
  } else if(model.species&&(!Object.hasOwn(options,'lod')||options.lod==='auto')){
    let before=level.triangles
    for(let i=index+1;i<model.levels.length&&distant.length<2;i++) {
      const next=model.levels[i]
      if(!usefulMesh(before,next.triangles)||!fitsPlant(plantShape(level.bounds),plantShape(next.bounds)))continue
      const first=source.models[level.name].tags,last=source.models[next.name]?.tags
      assert(first?.species===model.species&&last?.species===first.species&&last.variant===first.variant&&last.lod===i,
        'Expected another level of the same plant for '+asset)
      const file=asset+'-lod-'+i,glb=await treeModel(source,next,maps)
      emit(file+'.glb',glb)
      add(i,'art::'+rustName(file).toUpperCase(),next.triangles,glb)
      before=next.triangles
    }
  }
  if(!distant.length)return distant
  let spread=1
  if(specimen?.crown)spread=1.6*specimen.crown/(specimen.height-(specimen.low??0))
  if(!specimen){
    spread=1.6*plantReach(source.models[level.name].parts)/(level.bounds[1][1]-level.bounds[0][1])
  }
  const bands=meshBands(level.triangles,distant.map(m=>m.triangles),spread)
  return distant.map((entry,i)=>({...entry,blendPixels720:bands[i].map(x=>+x.toFixed(2))}))
}

async function population(source,grid,design,emit,lines,ground,specimens) {
  const {registry,instances,scene} = source
  const solid = new Set(scene.solids.map(p=>p.asset))
  const report = []
  const byModel = Object.groupBy(instances,p=>p.asset)
  const wind=plantWind(source.physical,ground)
  const names = new Set()
  const held=new Set(scene.protected)
  const maps=new Map()
  for (const asset of Object.keys(byModel).sort()) {
    const rows = byModel[asset]
    for (const p of rows) {
      assert(!names.has(p.id),'Two placements share '+p.id)
      names.add(p.id)
    }
    const specimen=specimens.get(asset)
    const model = registry[asset]
    const options = design?.[asset] ?? design?.[asset.replace(/-\d+$/,'')] ?? {}
    const pinned=options.lod==='auto'?undefined:options.lod
    const levelIndex = specimen?.level ?? pinned ?? (model.levels.length>1&&model.levels[0].triangles*rows.length > 1_800_000 ? 1 : 0)
    const level = specimen??model.levels[levelIndex]
    assert(level,'Missing LOD '+levelIndex+' for '+asset)
    const feet=specimen?specimen.feet:source.models[level.name].tags?.supports
    const contact=feet?.length?seat(rows,feet,ground,grid,held):undefined
    const glb = specimen?await specimen.glb(maps):await treeModel(source,level,maps)
    const name = specimen?await specimen.model(maps):'art::'+rustName(asset).toUpperCase()
    const length=glb.length
    if(!specimen)emit(asset+'.glb',glb)
    const distant=await lighterModels(source,asset,model,level,levelIndex,options,specimen,maps,emit,glb)
    const detailCall=distant.length?'.distant(['+distant.map(m=>m.model).join(', ')+'])':''
    const radius = specimen?specimen.radius:options.radius ?? (solid.has(asset) ? model.radius : 0)
    const brush=specimen?specimen.brush:options.bendAway?source.models[level.name].tags?.animation?.touchRadius:0
    assert(specimen||!options.bendAway||Number.isFinite(brush)&&brush>0,'Missing brush reach for '+asset)
    const brushCall=brush?'.bend_away('+decimal(brush)+')':''
    const solidCall = radius ? '.solid('+decimal(radius)+', trunks)' : ''
    const survey=wind(rows,specimen?.height??level.bounds?.[1]?.[1],!specimen&&options.shelter)
    let bytes = 0
    for (let start=0; start<rows.length; start+=MAX_GROUP) {
      const file = asset+'-p'+(start/MAX_GROUP)
      const group = pack(rows.slice(start,start+MAX_GROUP),grid)
      emit(file+'.data.bin', group)
      bytes += group.length
      const page='art::'+rustName(file).toUpperCase()
      const places='places('+page+'_DATA)'
      let call='.at('+places+')'
      if(survey?.report.bytes){
        const shares=survey.bytes.subarray(start,start+MAX_GROUP)
        emit(file+'-wind.data.bin',shares)
        bytes+=shares.length
        call='.at_with_wind(GUST, super::wind_sites('+places+', '+page+'_WIND_DATA))'
      }
      lines.push('level.plant(Plants::of(Model::new('+name+'))'+detailCall+solidCall+brushCall+call+');')
    }
    report.push({asset,model:name,cost:woodCost(level.triangles),contact,...(brush?{brush}:{}),level:levelIndex, triangles:level.triangles, count:rows.length, radius:radius||0, glb:length, bytes,
      ...(distant.length?{distant}:{}),
      ...(specimen?{kit:specimen.kit,member:specimen.member}:{}),...(survey?{wind:survey.report}:{}),
      upright:rows.filter(p=>p.tilt.some(v=>Math.abs(v)>0.001)).length,
      uniform:rows.filter(p=>p.scale.some(v=>Math.abs(v-p.scale[1])>0.001)).length})
  }
  return report
}

function installCycle(tide,berths) {
  const values=['low','mean','high','surge','period']
  return [
    '    pub fn tides<S: thrum::SceneType>(scene: &mut Scene<S>) {',
    '        scene.resource(Tide { height: num('+decimal(tide.mean)+') });',
    '        scene.resource(super::WaterCycle {',
    '            stage: super::Stage::Natural,',
    '            river: '+(tide.kind==='river')+',',
    ...values.map(k=>'            '+k+': num('+decimal(tide[k])+'),'),
    '            residual: Num::ZERO,',
    '        });',
    '        scene.rules(super::water_cycle);',
    ...(berths?['        scene.rules(super::moored);']:[]),
    '    }',
    ''
  ]
}

export async function compileScene(source,design,outputs,stock,cast) {
  const {id,scene} = source
  const name = rustName(id)
  const grid = gridFor(scene.world.grid,scene.game.delivery.terrainSamplesPerMetre)
  const emit = (file,bytes) => {
    const path = 'assets/world/'+id+'/'+file
    assert(!outputs.has(path),'Repeated SDK output '+path)
    outputs.set(path,bytes)
  }
  const lines = []
  const shade=design.paving&&design.decks?.length?{
    decks:design.decks.map(exposure(source).resolveDeck),height:source.ground
  }:null
  const paved=design.paving?paving(grid,json(join(source.site,'inputs.json')),design.paving,shade):null
  const hydrology=source.physical?.spec?.hydrology
  const gust=source.physical?.spec?.weatherHistory?.gust??[16,-6]
  const soils=design.soils??(hydrology?{base:'grass',layers:[
    {soil:'mud',map:'wetland'},{soil:'sand',map:'alluvium'},{soil:'gravel',map:'scour'},
    {soil:'rock',steep:[28,43]},{soil:'gravel',map:'path'}]}:undefined)
  const terrain = await landscape(source,grid,soils,emit,paved)
  const tide=hydrology??null
  const river=tide?.kind==='river'
  const waters=design.water??(tide&&!river?[{kind:'sea',height:tide.mean}]:[])
  if(river){
    assert(!waters.length,'A surveyed river already owns the water in '+id)
    lines.push(channel(source.physical.world,grid,tide,design.horizon))
  } else if(tide)assert(waters.length===1&&waters[0].kind==='sea'&&waters[0].height===tide.mean,
    'Use a single sea at the mean survey height for '+id)
  for (const water of waters) {
    if (water.kind === 'sea') {
      lines.push(tide?'level.pour(Water::tidal('+[tide.low,tide.mean,tide.surge].map(decimal).join(', ')+'));':
        'level.pour(Water::sea('+decimal(water.height)+'));')
      continue
    }
    const {at:[x,z],height} = water
    assert(source.ground(x,z)<height,'Water seed is on dry ground at '+[x,z])
    lines.push('level.pour(Water::lake(('+decimal(x-grid.x)+', '+decimal(z-grid.z)+')).height('+decimal(height)+'));')
  }
  const heights=outputs.get('assets/world/'+id+'/heights.data.bin')
  if(design.horizon){
    const fringe=await horizon(source,grid,heights,design)
    emit('horizon.glb',fringe.bytes)
    terrain.horizon=fringe.report
    lines.push('level.place(Model::new(art::HORIZON), Transform3d::ORIGIN);')
  }
  const ground=delivered(grid,heights)
  const decor = await furnish(source,grid,design,stock,emit,cast,{ground,outputs})
  const {kept,removed} = prune(source,decor.clear,paved)
  const patches = growPatches(design.patches,{source,kept,stock,clear:decor.clear,paved,ground,grid})
  const instances=kept.concat(patches.instances)
  const groups = await population({...source,instances},grid,design.plants,emit,lines,ground,patches.models)
  const wood=woodBudget(groups,design.plantBudget,id)
  const argument=(body,id)=>body.some(line=>new RegExp('\\b'+id+'\\b').test(line))?id:'_'+id
  const sceneArgs=Object.entries({level:'&mut LevelMut3d',entities:'&mut Entities',ground:'Layer',
    ...(cast?.length?{trunks:'Layer'}:{})}).map(([id,type])=>argument(decor.lines,id)+': '+type)
  const code = [
    'pub mod '+name+' {',
    groups.length?'    use super::{heights, places};':'    use super::heights;',
    '    use crate::art::world::'+name+' as art;',
    '    use thrum::prelude::*;',
    '',
    '    pub const GUST: Vec3 = Vec3::lit('+decimal(gust[0])+', 0.0, '+decimal(gust[1])+');','',
    '    pub const SHORE_SOUND: bool = '+decor.report.sounds.some(s=>s.response==='water')+';','',
    ...(tide?installCycle(tide,decor.report.moorings.length):[]),
    '    pub fn terrain() -> Terrain {',
    '        heights(art::HEIGHTS_DATA, '+grid.width+', num('+decimal(grid.cell)+'))',
    '            '+surfaces(stock,soils),
    '    }',
    '',
    '    pub fn install('+argument(lines,'level')+': &mut LevelMut3d, '+argument(lines,'trunks')+': Layer) {',
    ...lines.map(line=>'        '+line),
    '    }',
    '',
    '    pub fn furnish('+sceneArgs.join(', ')+') {',
    ...decor.lines.map(line=>'        '+line),
    '    }',
    '}'
  ].join('\n')
  const rows=code.split('\n'),first=rows.findIndex(line=>line.startsWith('    pub fn furnish('))+1
  const owners=new Map()
  for(const [i,owner] of decor.owners) {
    assert.equal(rows[first+i]?.trim(),decor.lines[i].trim(),'Unmapped SDK statement '+owner.id)
    owners.set(first+i,owner)
  }
  return {code,tide,owners,report:{id,source:source.descriptor,terrain,groups,wood,staging:decor.report,removed,
    hydrology:source.physical?.spec?.hydrologyReport,weather:source.physical?.spec?.weatherReport,patches:patches.report,placements:instances.length}}
}

export function adapter(scenes,origins={}) {
  const reader = readFileSync(new URL('./read.rs.in',import.meta.url),'utf8')
  const parts=[scenes.some(s=>s.report.groups.length)?reader:reader.split('// Signed 1/10000')[0].trimEnd()]
  if(scenes.some(s=>s.report.groups.some(g=>g.wind?.bytes)))parts.push(readFileSync(new URL('./wind.rs.in',import.meta.url),'utf8'))
  if(scenes.some(s=>s.tide))parts.push(readFileSync(new URL('./tide.rs.in',import.meta.url),'utf8'))
  if(scenes.some(s=>s.report.staging.moorings.length))parts.push(readFileSync(new URL('./mooring.rs.in',import.meta.url),'utf8'))
  if(scenes.some(s=>s.report.staging.actors.length))parts.push(activities())
  // Pixel identifies the exact spawn statement, even for two copies of
  // the same mesh. Map it during assembly, never by guessing a nearby prop.
  const prelude=parts.join('\n')
  let start=prelude.split('\n').length+1
  for(const scene of scenes){
    for(const [i,owner] of scene.owners??[])origins[start+i]=owner
    start+=scene.code.split('\n').length+1
  }
  return prelude+'\n'+scenes.map(scene=>scene.code).join('\n\n')+'\n'
}
