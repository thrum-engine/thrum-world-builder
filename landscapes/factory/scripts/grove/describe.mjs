// Discovery never imports a game's JavaScript, runs an executable, writes
// a build, or needs a working game profile. All results are JSON values.
import {loadPrebuiltStamps} from './stamp-cache.mjs'
import {stampKinds,stampRanges} from './stamp-source.mjs'
import assert from 'node:assert/strict'
import {existsSync} from 'node:fs'
import {join} from 'node:path'
import {fileHash,inputChecks,json} from './files.mjs'
import {extensions,familyPaths,local,toolchain} from './project.mjs'
import {search} from './recipe.mjs'
import {extensionName,biomeData} from './game-data.mjs'
import {listBiomes,listSpecies,SPECIES} from './species-registry.mjs'
import {inputSchemas} from './input-schema.mjs'
import {defaultAssetsRoot,loadPrebuiltSpecies} from './thrum-assets.mjs'
import {kitFiles,supportedIndex,supportedKit} from './kit-library.mjs'
import {propList,trailProps} from './props/index.mjs'
import {loadPrebuiltProp} from './prop-kit.mjs'

const edition='0123456789abcdef0123'
const examples={
  kits:[[],['{"low_tide_m":1.2}'],['{"sockets":["lamp","vendor"]}']],
  brief:[[],['gorge']],visit:[['walk'],['walk','--target','chrome-webgpu'],['walk','--feedback','walk.notes.json']],sdk:[[],['--dry-run'],['--force']],doctor:[[]],describe:[['schema','world'],['command','blueprint'],['assets']],
  bootstrap:[[],['--dry-run']],init:[['thrum','gorge'],['preview','both'],['thrum','canyon'],['godot','alpine'],['thrum','all']],list:[['rock']],reference:[['art/reference.png']],
  craft:[['family','rock'],['species','cedar'],['prop','shelter'],['material','rust','gravel'],['leaves','summer','art/study.png']],
  material:[['gravel','art/bed.png','--as','rust']],asset:[['fir'],['alder','--motion'],['ladyfern','--wind-loop','12']],adopt:[['brief.json']],
  prop:[['waylamp'],['waylamp','--as','beacon']],stamp:[['rock'],['windthrow','2']],
  review:[['rock','rock-6']],outlines:[['fir']],blueprint:[['all'],['river-bend','--bounds=-40,-60,40,40'],['river-bend','--perspective']],
  embed:[['all']],terrain:[['all']],build:[['river-bend']],check:[['river-bend']],deliver:[['all']],
  flood:[['river-bend','flood-study.json']],
  drywalk:[['river-bend','evacuation.json']],
  edit:[['river-bend','show'],['river-bend','carve','camp','35','15','5','--dry-run','--map'],
    ['river-bend','link','spur','2','25','18','32','14'],['cinder','embed','refuge','../props/shelter.glb','36','10','6','5'],
    ['cinder','thin','view','32','14','7','.4'],['cinder','apply','changes.json','--dry-run'],['cinder','remove','view','--dry-run']],
  why:[['river-bend','26','16'],['river-bend','26','16','--survey']],pick:[['river-bend','26','16','3']],zone:[['river-bend','glade.json']],
  place:[['river-bend','visits.json','--map']],field:[['river-bend'],['alpine','--survey']],
  seek:[['river-bend','26','16','5','tree'],['alpine','-9','-19','18','{"slope":[0,0.12]}','--survey']],
  keep:[['river-bend','fir/-6/-8']],move:[['river-bend','fir/-6/-8','-25','-36']],
  omit:[['river-bend','fir/-6/-8']],release:[['river-bend','fir/-6/-8']],
  native:[['alpine','physics','--settings','world/alpine.godot.json','--walk','--map']],
  stage:[['all']],editions:[['river-bend']],attach:[['all','--dry-run']],
  revisions:[['before','after','rock-6']],circuit:[['race-demo']],example:[['ridge-demo','preview']],
  route:[['delta']],footing:[['river-bend']],preview:[['cinder']],evidence:[['cinder','--video','30']],
  surfaces:[['all']],appearance:[['all']],portable:[['river-bend']],contacts:[['cinder',edition]],
  changes:[['cinder',edition]],activate:[['cinder',edition,'--dry-run']],diff:[['cinder','area-'+edition]],
  workload:[['take','24']],retakes:[['trace-a','trace-b']],trace:[['take','12.35s','.45','.7']],
  lens:[['take']],sway:[['wind','control']],ripples:[['river','control']],explore:[['reach','walk']],
  continuity:[['take','--pixels'],['take','--pixels','--frames','120-167','--site','9869124302949784516']],
  response:[['near','far']],streaming:[['take']],playback:[['take']],
  match:[['before','after']],compare:[['before','after']]
}
// These switches describe possible side effects, including optional forms.
// Creating reports and disposable build products is separate from changing
// a game's inputs or activating an edition.
const writes=new Set(['bootstrap','sdk','init','adopt','reference','material','prop','example','circuit','keep','move','omit','release','zone','edit','attach','deliver','activate'])
const code=new Set(['sdk','asset','review','outlines','adopt','craft','move','build','check',
  'deliver','attach','stage','portable','preview','evidence','surfaces','appearance'])
const project=new Set(('brief bootstrap sdk visit route blueprint flood edit embed terrain build why seek place footing field check keep move omit release '+
  'preview evidence surfaces appearance portable stage editions contacts changes activate attach zone pick diff deliver native').split(' '))
const noOutput=new Set('brief bootstrap kits sdk doctor describe init reference adopt list circuit example compare zone'.split(' '))
project.add('drywalk')
const world=new Set('route blueprint embed terrain build check preview evidence surfaces appearance portable stage attach deliver native'.split(' '))
const generation=new Set('build check preview evidence surfaces appearance portable stage attach deliver'.split(' '))
const playback='settings light views duration benchmark record walk against still-air no-flow-bands'
const switches={
  bootstrap:'dry-run',sdk:'dry-run force',visit:'target feedback',asset:'motion wind-loop',
  edit:'dry-run expect map bounds perspective settings',
  material:'crop as tileable flip-y',prop:'as',craft:'size',review:'world',outlines:'world',blueprint:'bounds perspective settings',place:'bounds map',
  footing:'settings',field:'bounds history survey',seek:'survey',why:'survey',preview:'port',evidence:'video duration benchmark roam',
  surfaces:'against',appearance:'against',activate:'dry-run',attach:'dry-run force',stage:'dry-run force',deliver:'dry-run force',workload:'against edition',
  trace:'candidate',continuity:'pixels frames site against edition',native:playback+' map'
}
function flags(name,options){
  const keys=['game']
  if(!noOutput.has(name))keys.push('out')
  if(world.has(name))keys.push('trial','wild')
  if(generation.has(name))keys.push('reverse')
  if(switches[name])keys.push(...switches[name].split(' '))
  return Object.fromEntries(keys.map(k=>[k,options[k].type]))
}
const related={
  brief:['worldBrief','kitSearch'],kits:['kitSearch'],
  bootstrap:['game','world','production','visits'],sdk:['game','world','terrain','production','cast','settle'],visit:['visits'],
  flood:['flood','hydrology','erosion','terrain'],
  drywalk:['drywalk','hydrology','production'],
  init:['game','world','terrain','trial','layout','biome'],blueprint:['world','terrain','layout','path','feature','erosion','hydrology','settlement','blueprint'],
  edit:['layout','path','feature','zone','choices','error'],
  native:['visit'],
  terrain:['world','terrain','erosion','hydrology','settlement'],field:['erosion','hydrology'],why:['erosion','hydrology'],seek:['surveyRanges','hydrology'],
  embed:['feature','prop'],prop:['prop','feature'],craft:['brief','prop','material'],material:['material'],
  asset:['brief'],adopt:['brief'],zone:['zone'],build:['game','world','terrain','biome','species','atlasGroups'],
  check:['game','world'],deliver:['game','world'],keep:['choices'],move:['choices'],omit:['choices'],release:['choices']
}

// Keep terminal help and the machine-readable command list in lockstep.
// Several forms of one verb, e.g. craft, belong in a single entry.
export function commands(help,options){
  const rows=new Map()
  for(const line of help.split('\n')){
    if(!/^  [a-z]/.test(line))continue
    const [usage,...description]=line.trim().split(/ {2,}/)
    const name=usage.split(' ')[0]
    assert(description.length,'Missing command description for '+usage)
    if(!rows.has(name))rows.set(name,{name,game:project.has(name),forms:[],flags:flags(name,options),schemas:related[name]??[],
      writesProject:writes.has(name),mayImportSpecies:code.has(name),examples:(examples[name]??[]).map(args=>[name,...args])})
    rows.get(name).forms.push({usage,description:description.join(' ')})
  }
  return [...rows.values()]
}

function library(term){
  const root=defaultAssetsRoot()
  if(!root)return {available:false,assets:[]}
  let items
  try{
    const index=json(local(root,'index.json'))
    assert(supportedIndex(index))
    items=index.assets
  }catch{return {available:false,assets:[],issue:'Missing or invalid MIT library index'}}
  const assets=[],checks=inputChecks()
  for(const row of items){
    const {id,biome,kind='species'}=row??{}
    if(!extensionName(id)||!extensionName(biome)||!extensionName(kind))continue
    if(term&&id!==term)continue
    const prefix='assets/'+biome+'/'+id,asset={id,biome,kind,path:prefix}
    try{
      const dir=local(root,prefix),m=json(local(dir,'manifest.json'))
      assert(supportedKit(m)&&m.id===id&&m.biome===biome&&
        (m.kind??'species')===kind&&m.fingerprint===row.fingerprint&&m.files?.['preview.png'])
      if(row.manifestSHA256)assert.equal(row.manifestSHA256,fileHash(local(dir,'manifest.json')))
      assert.deepEqual(kitFiles(dir),m.files)
      const known=Object.hasOwn(SPECIES,id)&&SPECIES[id].biome===biome
      let cache='standalone'
      if(kind==='species')cache=!known?'unresolved':loadPrebuiltSpecies(id,SPECIES[id].variants,null,{assetsRoot:root,buffersOnly:true,checks})?'hit':'fallback'
      if(kind==='prop'&&biome==='props'&&Object.hasOwn(trailProps,id))cache=loadPrebuiltProp(id,root)?'hit':'fallback'
      if(kind==='family'&&biome==='families'&&stampKinds.includes(id))cache=loadPrebuiltStamps(id,root)?'hit':'fallback'
      assets.push({...asset,label:m.label,license:m.license,fingerprint:m.fingerprint,
        schema:m.schema,version:m.version,entry:m.entry?prefix+'/'+m.entry:undefined,manifest:prefix+'/manifest.json',
        semantics:m.semantics,
        preview:prefix+'/preview.png',gltf:m.files[id+'.gltf']?prefix+'/'+id+'.gltf':undefined,
        verified:true,cache})
    }catch{assets.push({...asset,verified:false,cache:'fallback',issue:'Check the index, manifest and file hashes'})}
  }
  return {available:true,assets}
}

function profile(root){
  const path=join(root,'grove.json')
  if(!existsSync(path))return {configured:false,worlds:[]}
  try{
    const data=json(local(root,'grove.json'))
    const worlds=Object.keys(data.worlds)
    assert(worlds.length&&data.schema===1&&typeof data.game==='string'&&data.game.trim()&&!Array.isArray(data.worlds))
    for(const k of worlds)assert(extensionName(k)&&typeof data.worlds[k]==='string')
    return {configured:true,engine:data.engine,worlds}
  }catch{return {configured:false,worlds:[],issue:'Repair grove.json using describe schema game'}}
}

export function describeGrove(root,args,help,options){
  assert(args.length<=2,'Use describe [topic] [name]')
  const [topic,name]=args
  const catalog=commands(help,options)
  const direct=catalog.some(c=>c.name===topic)
  if(!topic)return {schema:1,game:profile(root),units:{distance:'metres',up:'+Y',north:'-Z',angle:'degrees',heldYaw:'radians',
    map:['x','z'],riverCourse:['z','x']},commands:catalog,schemas:Object.keys(inputSchemas()),
    topics:['command','schema','tools','biomes','species','assets'],tools:toolchain()}
  if(topic==='command'||direct){
    assert(!direct||!name,'Use describe command <name> or describe <name>')
    const key=direct?topic:name
    if(!key)return catalog
    const command=catalog.find(c=>c.name===key)
    assert(command,'Unknown command '+key+'. Run describe command.')
    return command
  }
  if(topic==='schema'){
    const schemas=inputSchemas()
    if(!name)return schemas
    assert(Object.hasOwn(schemas,name),'Unknown schema '+name+'. Choose '+Object.keys(schemas).join(', '))
    return schemas[name]
  }
  if(topic==='tools'&&!name)return toolchain()
  const selected=row=>!name||row.id===name
  const files=extensions(root).filter(selected)
  if(topic==='species'){
    const stock=listSpecies().filter(selected).map(s=>{
      const {id,label,scientific,biome,archetype,layer,variants,ranges,atlas,niche,estMeshKiB}=s
      return {id,label,scientific,biome,archetype,layer,variants,ranges,atlas,niche,estMeshKiB}
    })
    return {stock,game:files.filter(e=>e.kind==='species')}
  }
  if(topic==='biomes')return {stock:listBiomes().filter(selected),game:files.filter(e=>e.kind==='biome').map(row=>{
    try{return {...row,defaults:biomeData(root,row.id)}}catch(error){return {...row,issue:error.message}}
  })}
  if(topic==='assets')return {families:search().filter(q=>!name||q.kind===name),
    stamps:search().filter(q=>stampKinds.includes(q.kind)&&(!name||q.kind===name))
      .map(({kind:id,label,forms:variants})=>({id,label,variants,ranges:stampRanges[id]})),
    props:propList().filter(selected),game:[...files,...familyPaths(root).filter(selected)],library:library(name)}
  assert.fail('Unknown describe topic. Choose command, schema, tools, biomes, species or assets.')
}
