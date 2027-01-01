#!/usr/bin/env node
// A read-only catalogue query. Return enough information to pin and inspect
// a short list without transmitting every candidate manifest to the harness.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseArgs} from 'node:util'
import Ajv from 'ajv'
import {fileHash,json} from './files.mjs'
import {resolveKit,supportedIndex} from './kit-library.mjs'
import {kitParts} from './kit-parts.mjs'
import {local} from './project.mjs'
import {choice,count,id,list,maybe,natural,nonnegative,object,sample,text,tuple} from './schema-types.mjs'

const name={...text,pattern:'^[a-zA-Z0-9._-]+$',maxLength:96}
const span=(n,description)=>({...tuple(n,maybe(nonnegative)),contains:nonnegative,description})
export const kitSearchSchema=sample('Search verified asset members',object({
  id,biome:id,kind:id,member:name,pivot:name,zone:name,rig_family:name,surface:name,growth:id,
  terms:{...text,maxLength:96,description:'Match every word in the kit label, biome, type, member, growth form, surface or socket names.'},
  scope:{...choice('assembly','part','all'),description:'Placeable assemblies by default. Parts include detached wheels, doors and rotors.'},
  access:choice('enterable','sealed'),
  foundation:choice('pad','piles'),
  sockets:{...list(name,1),uniqueItems:true,maxItems:64,description:'Require all socket names on the same member, case sensitive.'},
  min_size_m:span(3,'Minimum [width,height,depth] in metres. Use null to skip an axis.'),
  max_size_m:span(3,'Maximum [width,height,depth] of the full rest-pose box, including overhangs.'),
  max_footprint_m:span(2,'Maximum declared support or lot [width,depth] in metres.'),
  min_opening_m:span(2,'Minimum proven clear opening [width,height] in metres.'),
  low_tide_m:{...nonnegative,description:'Available connected depth at low water. Requires a declared minimum clear depth.'},
  max_triangles:natural,offset:natural,limit:{...count,maximum:100}
}),{sockets:['vendor','lamp'],max_size_m:[3,null,1.5]},
{kind:'building',access:'enterable',max_footprint_m:[6.4,5.6]},
{low_tide_m:1.2},{surface:'mud'})

const valid=new Ajv({strict:true,ownProperties:true}).compile(kitSearchSchema)
const between=(actual,min,max)=>!(min||max)||Array.isArray(actual)&&
  (!min||min.every((v,i)=>v===null||Number.isFinite(actual[i])&&actual[i]>=v))&&
  (!max||max.every((v,i)=>v===null||Number.isFinite(actual[i])&&actual[i]<=v))
const matches=(item,filter,keys)=>keys.every(k=>filter[k]===undefined||item[k]===filter[k])
const compare=(a,b)=>a<b?-1:a>b?1:0

export function describeKitSearch(){
  return {schema:1,criteria:kitSearchSchema,defaults:{scope:'assembly',offset:0,limit:12},
    order:['biome','id','member'],units:'metres, +Y up, unscaled local axes',
    result:'{schema,total,offset,results}. Each result names a kit, member, payload and release pin. Paths are relative to the library except model, which is relative to manifest.',
    limits:'Unknown measurements never pass a requested bound. Static bounds include socket-mounted parts in their rest pose. Recheck animated clearances and the actual low-water berth in the game.'}
}

export function searchKits(root,criteria={},cache=new Map()){
  if(!valid(criteria))throw new Error('Invalid kit search '+valid.errors[0].instancePath+' '+valid.errors[0].message)
  const {min_size_m:min,max_size_m:max,offset=0,limit=12}=criteria
  if(min&&max)assert(min.every((v,i)=>v===null||max[i]===null||v<=max[i]),'Reversed size bounds')
  assert(root,'Supply a kit library')
  root=resolve(root)
  const index=json(local(root,'index.json'))
  assert(supportedIndex(index)&&index.count===index.assets.length,'Invalid kit index')
  const hits=[]
  for(const row of index.assets){
    if(!matches(row,criteria,['id','biome','kind']))continue
    // Verify every selected release before consulting its declared dimensions,
    // companions, or scene. No path supplied by a query is opened.
    const key=join(root,row.id)
    if(!cache.has(key))cache.set(key,resolveKit(root,row.id,row))
    const kit=cache.get(key)
    const dir='assets/'+kit.manifest.biome+'/'+row.id,manifest=dir+'/manifest.json'
    const manifestSHA256=row.manifestSHA256??fileHash(local(root,manifest))
    hits.push(...matchingParts(kit,criteria,{manifest,manifestSHA256,preview:dir+'/preview.png'}))
  }
  hits.sort((a,b)=>compare(a.biome,b.biome)||compare(a.id,b.id)||compare(a.member,b.member))
  return {schema:1,total:hits.length,offset,results:JSON.parse(JSON.stringify(hits.slice(offset,offset+limit)))}
}

export function matchingParts(kit,criteria={},extra={}) {
    const {min_size_m:min,max_size_m:max,scope='assembly'}=criteria
    const {id,biome,kind='species',label,version,license,fingerprint}=kit.manifest
    if(!matches({id,biome,kind},criteria,['id','biome','kind']))return []
    const hits=[]
    const words=criteria.terms?.toLowerCase().match(/[\p{L}\p{N}]+/gu)
    if(criteria.terms)assert(words?.length,'Enter words for terms')
    for(const {facts,tags,measure} of kitParts(kit)){
      if(scope!=='all'&&scope!==facts.scope)continue
      if(!matches(facts,criteria,['member','pivot','zone','rig_family','access','foundation','growth']))continue
      if(words){
        const haystack=[id,label,kind,biome,facts.member,facts.growth,facts.zone,...tags,...facts.sockets??[]].join(' ').toLowerCase()
        if(!words.every(w=>haystack.includes(w)))continue
      }
      if(criteria.surface!==undefined&&!tags.includes(criteria.surface))continue
      if(criteria.sockets&&!criteria.sockets.every(name=>facts.sockets?.includes(name)))continue
      if(criteria.low_tide_m!==undefined&&!(Number.isFinite(facts.clear_depth_m)&&facts.clear_depth_m<=criteria.low_tide_m))continue
      if(!between(facts.footprint_m,null,criteria.max_footprint_m)||!between(facts.opening_m,criteria.min_opening_m))continue
      const measured=measure()
      if(!between(measured.size_m,min,max))continue
      if(criteria.max_triangles!==undefined&&!(Number.isInteger(measured.triangles)&&measured.triangles<=criteria.max_triangles))continue
      hits.push({id,kind,biome,label,...facts,...measured,version,license,fingerprint,...extra})
    }
    return hits
}

export async function kitSearchCommand(args){
  const {values,positionals}=parseArgs({args,allowPositionals:true,options:{assets:{type:'string'},json:{type:'string'}}})
  const [cmd]=positionals
  assert(positionals.length===1&&['search','describe'].includes(cmd),'Use kit-search.mjs describe | search [--assets LIBRARY] [--json JSON]')
  if(cmd==='describe'){
    assert(!Object.keys(values).length,'Describe accepts no flags')
    return describeKitSearch()
  }
  const root=values.assets??(await import('./thrum-assets.mjs')).defaultAssetsRoot()
  let criteria
  try{criteria=JSON.parse(values.json??'{}')}
  catch{throw new Error('Use a JSON object for --json')}
  return searchKits(root,criteria)
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  try{console.log(JSON.stringify(await kitSearchCommand(process.argv.slice(2))))}
  catch(error){
    console.error(JSON.stringify({ok:false,code:'KIT_SEARCH',reason:error.message}))
    process.exitCode=1
  }
}
