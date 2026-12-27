// Discovery never imports a game's JavaScript, runs an executable, writes
// a build, or needs a working game profile. All results are JSON values.
import {loadPrebuiltStamps} from './stamp-cache.mjs'
import {stampKinds,stampRanges} from './stamp-source.mjs'
import assert from 'node:assert/strict'
import {existsSync} from 'node:fs'
import {join} from 'node:path'
import {json} from './files.mjs'
import {extensions,familyPaths,local,toolchain} from './project.mjs'
import {search} from './recipe.mjs'
import {extensionName,biomeData} from './game-data.mjs'
import {listBiomes,listSpecies,SPECIES} from './species-registry.mjs'
import {inputSchemas} from './input-schema.mjs'
import {defaultAssetsRoot,loadPrebuiltSpecies} from './thrum-assets.mjs'
import {kitFiles} from './kit-library.mjs'
import {propList,trailProps} from './props/index.mjs'
import {loadPrebuiltProp} from './prop-kit.mjs'

const edition='0123456789abcdef0123'
const examples={
  doctor:[[]],describe:[['schema','world'],['command','blueprint'],['assets']],
  init:[['preview','both'],['thrum','canyon'],['godot','alpine'],['thrum','all']],list:[['rock']],reference:[['art/reference.png']],
  craft:[['family','rock'],['species','cedar'],['prop','shelter'],['material','rust','gravel'],['leaves','summer','art/study.png']],
  material:[['gravel','art/bed.png','--as','rust']],asset:[['fir']],adopt:[['brief.json']],
  prop:[['waylamp'],['waylamp','--as','beacon']],stamp:[['rock'],['windthrow','2']],
  review:[['rock','rock-6']],outlines:[['fir']],blueprint:[['all'],['river-bend','--bounds=-40,-60,40,40'],['river-bend','--perspective']],
  embed:[['all']],terrain:[['all']],build:[['river-bend']],check:[['river-bend']],deliver:[['all']],
  edit:[['river-bend','show'],['river-bend','carve','camp','35','15','5','--dry-run','--map'],
    ['river-bend','link','spur','2','25','18','32','14'],['cinder','embed','refuge','../props/shelter.glb','36','10','6','5'],
    ['cinder','thin','view','32','14','7','.4'],['cinder','apply','changes.json','--dry-run'],['cinder','remove','view','--dry-run']],
  why:[['river-bend','26','16']],pick:[['river-bend','26','16','3']],zone:[['river-bend','glade.json']],
  place:[['river-bend','visits.json','--map']],field:[['river-bend']],seek:[['river-bend','26','16','5','tree']],
  keep:[['river-bend','fir/-6/-8']],move:[['river-bend','fir/-6/-8','-25','-36']],
  omit:[['river-bend','fir/-6/-8']],release:[['river-bend','fir/-6/-8']],
  native:[['river-bend','stills','--light','golden','--extent','3840x2160'],['alpine','physics','--settings','world/alpine.godot.json','--walk','--map']],
  browser:[['river-bend','inspect']],
  stage:[['river-bend']],editions:[['river-bend']],attach:[['river-bend','--dry-run']],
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
const writes=new Set(['init','adopt','reference','material','prop','example','circuit','keep','move','omit','release','zone','edit','attach','deliver','activate'])
const code=new Set(['asset','review','outlines','adopt','craft','move','build','check',
  'deliver','attach','stage','portable','preview','evidence','surfaces','appearance'])
const project=new Set(('route blueprint edit embed terrain build why seek place footing field check keep move omit release '+
  'preview evidence surfaces appearance portable stage editions contacts changes activate attach zone pick diff deliver browser native').split(' '))
const noOutput=new Set('doctor describe init reference adopt list circuit example compare zone'.split(' '))
const world=new Set('route blueprint embed terrain build check preview evidence surfaces appearance portable stage attach deliver browser native'.split(' '))
const generation=new Set('build check preview evidence surfaces appearance portable stage attach deliver'.split(' '))
const playback='settings light views duration benchmark record walk against still-air no-flow-bands'
const switches={
  edit:'dry-run expect map bounds perspective settings',
  material:'crop as tileable flip-y',prop:'as',craft:'size',review:'world',outlines:'world',blueprint:'bounds perspective settings',place:'bounds map',
  footing:'settings',field:'bounds history',preview:'port',evidence:'video duration benchmark roam',
  surfaces:'against',appearance:'against',activate:'dry-run',attach:'dry-run',deliver:'final',workload:'against edition',
  trace:'candidate',continuity:'pixels frames site against edition',browser:playback+' port cases fallback',native:playback+' diagnose no-timing map extent'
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
  init:['game','world','terrain','trial','layout','biome'],blueprint:['world','terrain','layout','path','feature','blueprint'],
  edit:['layout','path','feature','zone','choices','error'],
  native:['visit'],browser:['visit'],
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
    assert(index.schema===1&&index.license==='MIT'&&Array.isArray(index.assets))
    items=index.assets
  }catch{return {available:false,assets:[],issue:'Missing or invalid MIT library index'}}
  const assets=[]
  for(const row of items){
    const {id,biome,kind='species'}=row??{}
    if(!extensionName(id)||!extensionName(biome)||!extensionName(kind))continue
    if(term&&id!==term)continue
    const prefix='assets/'+biome+'/'+id,asset={id,biome,kind,path:prefix}
    try{
      const dir=local(root,prefix),m=json(local(dir,'manifest.json'))
      assert(m.schema===1&&m.license==='MIT'&&m.id===id&&m.biome===biome&&
        (m.kind??'species')===kind&&m.fingerprint===row.fingerprint&&m.files?.['preview.png'])
      assert.deepEqual(kitFiles(dir),m.files)
      const known=Object.hasOwn(SPECIES,id)&&SPECIES[id].biome===biome
      let cache='standalone'
      if(kind==='species')cache=!known?'unresolved':loadPrebuiltSpecies(id,SPECIES[id].variants,null,{assetsRoot:root})?'hit':'fallback'
      if(kind==='prop'&&biome==='props'&&Object.hasOwn(trailProps,id))cache=loadPrebuiltProp(id,root)?'hit':'fallback'
      if(kind==='family'&&biome==='families'&&stampKinds.includes(id))cache=loadPrebuiltStamps(id,root)?'hit':'fallback'
      assets.push({...asset,label:m.label,license:m.license,fingerprint:m.fingerprint,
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
