// A world asks for an acoustic setting. Craft owns synthesis and checks PCM.
// Grove chooses sites, places loops and hands the public SDK its local mix.
import assert from 'node:assert/strict'
import {execFile} from 'node:child_process'
import {existsSync,mkdtempSync,readFileSync,readdirSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join,resolve} from 'node:path'
import {promisify} from 'node:util'
import {fileHash,json,repo,sha} from '../files.mjs'
import {local} from '../project.mjs'
import {waterHistory} from '../hydrology.mjs'
import {bool,choice,id,list,map,meters,number,object,oneOf,range,text,tuple} from '../schema-types.mjs'
import {decimal,pose,symbol} from './syntax.mjs'

const run=promisify(execFile)
const craft=()=>resolve(process.env.THRUM_CRAFT??join(repo,'../craft'))
const lowwater='examples/foley/lowwater.json'
const prefix='assets/world/ambience/'
const presets={
  mangrove:{layers:['water','wind','rain'],sources:['insects','frogs','waterbirds']},
  harbour:{layers:['harbour-wash','wind','rain'],sources:['port-activity','waterbirds']},
  river:{layers:['water','wind','rain'],sources:['insects','waterbirds']},
  forest:{layers:['wind','rain'],sources:['insects']}
}
// Only the names in this table depend on the Lowwater palette. A response
// describes acoustic behaviour, independent of the sample or the biome.
const stock={
  water:['mangrove_water',.34,'water'],
  wind:['palm_wind',.26,'wind'],
  rain:['rain',.78,'rain'],
  insects:['insects',.24,'quiet',44],
  frogs:['frogs',.37,'active',40],
  waterbirds:['waterbirds',.31,'quiet',68],
  'harbour-wash':['harbour_wash',.30,'water'],
  'port-activity':['port_activity',.54,'quiet',53],
  skiff:['skiff',.35,'steady',28],
  cart:['cart',.36,'steady',22]
}
const name={...id,pattern:'^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$',maxLength:40}
const v3=tuple(3)
const at=oneOf(meters,v3,object({anchor:id,offset:v3,ground:bool},['anchor']))
const voice=object({voice:{...text,pattern:'^[a-z][a-z0-9_]{0,62}$'},
  params:map(oneOf(bool,range(0,1),choice('mud','wood','stone','water'))),
  gain:range(.001,4)},['voice'])
const channel={cue:name,gain:range(0,1),response:choice('steady','wind','rain','water','quiet','active')}
const mix=object({seconds:range(1,32),level:range(-42,-12),layers:{...list(voice,1),maxItems:8}},['layers'])
export const soundscapeSchema={
  ...object({
    preset:choice(...Object.keys(presets)),
    layers:{...list(oneOf(name,object(channel,['cue']))),maxItems:8},
    sources:{...list(object({...channel,at,radius:range(1,500),lift:number,pitch:range(.65,1.55)},['cue','at'])),maxItems:24},
    cues:{...map(mix,name),maxProperties:24},
    seed:{...text,maxLength:96}
  }),
  minProperties:1,
  description:'Layer Craft loops and place spatial sources. A preset works alone. A named source replaces that preset emitter. Layers replace the preset background.'
}

// Source edits must invalidate both the SDK fast path and any retained
// recordings. A tool-only install can still build worlds with no audio.
export function soundscapeRevision() {
  const root=craft(),folder=join(root,'thrum_pipeline/foley')
  if(!existsSync(folder)||!existsSync(join(root,lowwater)))return null
  const files=readdirSync(folder).filter(n=>n.endsWith('.py')).sort().map(n=>'thrum_pipeline/foley/'+n)
  return sha(JSON.stringify([...files,lowwater].map(name=>[name,fileHash(join(root,name))])))
}

export function soundscapeScreen() {
  return readFileSync(new URL('./soundscape.rs.in',import.meta.url),'utf8').trimEnd()
}

// Rank a small set of listening positions near the arrival. Wet fractions
// and actual flood connections keep frogs on a bank and waders over water.
function habitat({source,stage,grid},cue) {
  const market=stage.anchors.get('market')
  if(cue==='port-activity'&&market)return {at:[market.at[0],market.at[1]+1.5,market.at[2]],site:'market'}
  const start=stage.anchors.get('start')?.at??[grid.x,0,grid.z]
  const [west,north,east,south]=grid.bounds
  const {world,source:data}=source.physical??{}
  const [reach,angle,wet,lift]={
    insects:[6,-.41,.2,1.3],frogs:[9,-1.45,.58,.32],waterbirds:[19,1.22,1,1.9],
    'port-activity':[9,-1,0,1.6]
  }[cue]
  const distance=Math.min(reach,(east-west)/3,(south-north)/3)
  let best
  for(const ring of [1,.62,1.42])for(let i=0;i<16;i++){
    const a=angle+i*Math.PI/8
    const x=start[0]+Math.sin(a)*distance*ring,z=start[2]-Math.cos(a)*distance*ring
    if(x<west||x>east||z<north||z>south)continue
    const survey=data&&waterHistory(data,world,x,z)
    const score=Math.abs(ring-1)*.23+(1-Math.cos(a-angle))*.12+
      (survey?Math.abs(survey.wet_fraction-wet)+(wet>.5&&!survey.connected?1:0):0)
    if(best&&score>=best.score)continue
    const at=[x,source.ground(x,z)+(survey?.meanDepth??0)+lift,z]
    best={score,at,site:survey?'survey':'arrival'}
  }
  assert(best,'No habitat near start. Supply an explicit source for '+cue)
  return {at:best.at,site:best.site}
}

export function acousticPlan(context,design) {
  const profile=design.preset?presets[design.preset]:{}
  const ambient=(design.layers??profile.layers??[]).map(v=>typeof v==='string'?{cue:v}:v)
  const supplied=design.sources??[]
  const custom=design.cues??{}
  const placed=[]
  const explicit=new Set(supplied.map(s=>s.cue))
  for(const cue of profile.sources??[])if(!explicit.has(cue))placed.push({cue,...habitat(context,cue)})
  for(const s of supplied){
    const {at}=context.stage.locate({...s,id:s.cue})
    placed.push({...s,at,site:s.at.anchor??'point'})
  }
  const names=new Set()
  for(const row of ambient){
    assert(!names.has(row.cue),'Repeated background sound '+row.cue)
    names.add(row.cue)
  }
  const rows=ambient.concat(placed)
  assert(rows.length>0&&rows.length<=32,'Use 1 to 32 sound layers per scene')
  for(const key of Object.keys(custom)){
    assert(!Object.hasOwn(stock,key),'Choose a custom cue name other than '+key)
    assert(rows.some(s=>s.cue===key),'Unused sound cue '+key)
  }
  let groundRain=false
  const instances=new Map()
  return rows.map(({cue,at,site,radius,gain,response,pitch})=>{
    const standard=Object.hasOwn(stock,cue)?stock[cue]:null
    assert(standard||Object.hasOwn(custom,cue),'Unknown sound cue '+cue)
    const [record,volume,kind,reach]=standard??[cue.replaceAll('-','_'),.3,'steady',36]
    const action=response??kind
    if(action==='rain'){
      assert(!at&&!groundRain,'Rain uses a single background cue for SDK weather')
      groundRain=true
    }
    const result={cue,record,gain:gain??volume,response:action}
    if(at){
      // Reusing a loop saves memory. Vary local playback slightly per
      // emitter so two colonies don't keep calling in unison.
      const count=instances.get(cue)??0
      instances.set(cue,count+1)
      const take=sha(JSON.stringify([context.source.id,cue,count]))
      const speed=.92+parseInt(take.slice(0,4),16)/65535*.16
      Object.assign(result,{at,radius:radius??reach??36,site,pitch:pitch??+speed.toFixed(5)})
    }
    return result
  })
}

// Bake only missing PCM in one offline Craft invocation. A gain or placement
// edit reuses the already checked delivery. Scratch is outside the game tree.
async function bake(recipe) {
  const root=craft(),python=join(root,'.venv/bin/python')
  assert(existsSync(python),'Install the studio Craft environment or set THRUM_CRAFT')
  const temp=mkdtempSync(join(tmpdir(),'grove-foley-'))
  try {
    const plan=join(temp,'bank.json')
    writeFileSync(plan,JSON.stringify(recipe))
    await run(python,['-m','thrum_pipeline.foley',plan,'--out',temp],{
      cwd:root,env:{...process.env,PYTHONPATH:root,THRUM_OFFLINE:'1'}
    }).catch(error=>{throw new Error('Craft foley rejected the sounds. '+(error.stderr||error.message).trim().split('\n').at(-1))})
    const meta=json(join(temp,'manifest.json'))
    assert(meta.generator==='thrum_pipeline.foley'&&meta.license==='MIT'&&meta.sample_rate===48000&&meta.bits===16,
      'Expected an original Craft PCM bank')
    return recipe.cues.map(({id})=>{
      const bytes=readFileSync(join(temp,'sounds',id+'.wav'))
      const info=meta.cues[id]
      assert(info.loop&&info.sha256===sha(bytes),'Unexpected audio bytes for '+id)
      return bytes
    })
  }finally{
    rmSync(temp,{recursive:true,force:true})
  }
}

async function recordings({source,outputs},design,rows) {
  const revision=soundscapeRevision()
  assert(revision,'Install Craft with examples/foley/lowwater.json or set THRUM_CRAFT')
  const bank=json(join(craft(),lowwater))
  const seed=design.seed??bank.seed
  const files=new Map(),pending=[]
  for(const {cue,record} of rows){
    if(files.has(cue))continue
    const custom=design.cues?.[cue]
    const entry=custom?{id:'scene_'+record,loop:true,seconds:custom.seconds??12.3,level:custom.level??-25,
      volume:.3,layers:custom.layers}:bank.cues.find(c=>c.id===record)
    assert(entry?.loop&&!entry.takes,'Expected one original loop for '+cue)
    const key=sha(JSON.stringify([seed,entry,revision]))
    const name=cue+'-s'+key.slice(0,16)
    const path=prefix+name+'.wav'
    files.set(cue,{name,path,frames:Math.round(entry.seconds*48000)})
    if(outputs.has(path))continue
    const cache=source.audioCache
    if(cache?.files[path]){
      const file=local(cache.root,path)
      if(existsSync(file)){
        const bytes=readFileSync(file)
        assert.equal(sha(bytes),cache.files[path],'Changed local sound '+path)
        outputs.set(path,bytes)
        continue
      }
    }
    pending.push({entry,path})
  }
  if(pending.length){
    const sounds=await bake({format:1,id:'ambience',seed,cues:pending.map(p=>p.entry)})
    for(const [i,{path}] of pending.entries())outputs.set(path,sounds[i])
  }
  return files
}

// Only numeric controls cross the scene boundary. Rust sees no recipes,
// filenames, custom voice implementations, paths or interpreter calls.
export async function soundscape(context,design) {
  if(!design)return []
  const {lines,outputs}=context
  const rows=acousticPlan(context,design)
  const files=await recordings(context,design,rows)
  return rows.map(({record,...row})=>{
    const {at,radius,gain,response,pitch=1}=row
    const {name,path,frames}=files.get(row.cue)
    const asset='crate::art::world::ambience::'+symbol(name).toUpperCase()
    const amount='num('+decimal(gain)+')'
    if(response==='rain'){
      lines.push('entities.spawn((super::GroundRain { sound: '+asset+', gain: '+amount+' },));')
    }else{
      const placed=at?pose(context.local(at))+', ':''
      const sound='Sound::looping('+asset+').volume('+decimal(gain)+')'+(at?'.radius('+decimal(radius)+')':'.everywhere()')
      const gust=response==='wind'?1:response==='water'?0.22:0
      const rain=response==='quiet'?-0.67:response==='active'?0.28:0
      lines.push('entities.spawn(('+placed+sound+', super::SoundLayer { gain: '+amount+
        ', pitch: num('+decimal(pitch)+'), gust: num('+decimal(gust)+'), rain: num('+decimal(rain)+'), shore: '+(response==='water')+
        ', spatial: '+!!at+' }));')
    }
    return {...row,asset:path,sha256:sha(outputs.get(path)),frames}
  })
}

