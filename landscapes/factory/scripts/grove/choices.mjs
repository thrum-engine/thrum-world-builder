// A game owns its decisions. Capture the selected tree in map coordinates,
// independent of the current review camera or player. On rebuild its base
// follows the new ground and its children and collision are regenerated.
import assert from 'node:assert/strict'
import {join,dirname} from 'node:path'
import {existsSync,renameSync,readFileSync} from 'node:fs'
import {json,save} from './files.mjs'
import {rounded} from './math.mjs'
import {decode} from './stream.mjs'
import {cellAt,cellKey} from './pages.mjs'
import {instanceKey} from './probe.mjs'

const byID=(a,b)=>a.id<b.id?-1:a.id>b.id?1:0
const fileOf=(file,id)=>join(dirname(file),id+'.choices.json')
export function choices(file,id){
  const path=fileOf(file,id)
  const data=existsSync(path)?json(path):{schema:1,id,trees:[]}
  assert(data.id===id&&data.schema===1&&Array.isArray(data.trees),'Invalid game choices')
  const ids=new Set()
  for(const entry of data.trees){
    assert(typeof entry.id==='string'&&!ids.has(entry.id)&&['keep','omit'].includes(entry.action),'Invalid or duplicate decision')
    assert.equal(entry.key,instanceKey(entry.id),'Selection identity changed')
    if(entry.action==='keep'){
      assert(entry.scale?.length===3&&entry.scale.every(s=>s>0&&s<16),'Invalid held scale')
      assert([entry.x,entry.z,entry.yaw,entry.tone,entry.range,...entry.scale].every(Number.isFinite),'Invalid held transform')
    }
    ids.add(entry.id)
  }
  return data
}
export function lookup(out,id){
  const descriptor=json(join(out,id+'.json'))
  assert.equal(descriptor.id,id)
  const scene=json(join(out,descriptor.site,'scene.json'))
  const area=join(out,descriptor.area)
  assert.equal(scene.region,descriptor.area,'Selection changed during review')
  const names=json(join(area,'placement-ids.json'))
  const b=readFileSync(join(area,'placements.bin'))
  const list=decode(b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),scene.stream.names)
  const labels=json(join(out,descriptor.kit,'registry.json'))
  const trees=new Map()
  assert.equal(names.length,list.length)
  for(const [i,p] of list.entries()){
    if(!labels[p.asset]?.canopy&&!p.asset.startsWith('maple-'))continue
    const name=names[i]
    if(!name.startsWith(p.asset.split('-')[0]+'/'))continue
    assert.equal(instanceKey(name),p.key)
    trees.set(name,{id:name,...p})
  }
  return {trees,site:descriptor.site,game:scene.game?.name,world:scene.world,registry:labels}
}
export function applyChoice(plan,out,action,ids,move){
  if(move)assert(action==='keep'&&ids.length===1&&typeof move.validate==='function')
  const {file,id,profile}=plan
  assert(!plan.trial&&!plan.wild,'Choose the main revision of your game')
  assert(['keep','omit','release'].includes(action)&&ids.length,'Give one or more tree IDs')
  const data=choices(file,id)
  const index=new Map(data.trees.map(d=>[d.id,d]))
  const current=action==='release'?null:lookup(out,id)
  if(current)assert.equal(current.game,profile.name,'The output came from a different game')
  for(const name of ids){
    if(action==='release'){
      assert(index.delete(name),'No saved choice for '+name)
      continue
    }
    // A second nudge before rebuilding should retain the earlier yaw.
    const saved=index.get(name)
    const p=move&&saved?.action==='keep'?saved:current.trees.get(name)
    if(!p&&index.get(name)?.action===action)continue
    assert(p&&name.startsWith(p.asset.split('-')[0]+'/'),'Choose a generated tree or canopy from this build: '+name)
    if(!move&&index.get(name)?.action===action)continue
    const entry={id:name,action,key:p.key}
    if(action==='keep'){
      const {x,z,scale,yaw,range,tone,asset}=p
      Object.assign(entry,{asset,x,z,scale,yaw,range,tone})
      if(move){
        assert([move.x,move.z,move.degrees??0].every(Number.isFinite),'Give X Z in metres and optional yaw in degrees')
        const packed=(v,n)=>Math.fround(rounded(v,n))||0
        entry.x=packed(move.x,4);entry.z=packed(move.z,4)
        if(move.degrees!==undefined)entry.yaw=packed((move.degrees%360)*Math.PI/180,5)
      }
    }
    index.set(name,entry)
  }
  data.trees=[...index.values()].sort(byID)
  if(move)move.validate(data.trees,current.registry)
  const path=fileOf(file,id),tmp=path+'.'+process.pid+'.tmp'
  save(tmp,data)
  renameSync(tmp,path)
  return {path,count:index.size,...(move?{moved:index.get(ids[0])}:{})}
}

export function verifyChoices(source,decisions=[]){
  const kept=[],omitted=[]
  const {instances,detail,scene}=source
  for(const entry of decisions){
    const p=instances.find(q=>q.id===entry.id)
    if(entry.action==='omit'){
      assert(!p,'Omitted canopy returned '+entry.id)
      omitted.push(entry.id)
    }else{
      assert(p?.asset===entry.asset&&scene.protected.includes(entry.id),'Selection changed '+entry.id)
      const where=cellKey(...cellAt(scene.layout,p.x,p.z))
      const body=detail.page(where).meta.solids.find(s=>s.id===entry.id)
      assert(body&&body.radius>0&&Math.hypot(body.x-p.x,body.z-p.z)<.0001,'Held tree has no matching collision')
      for(const field of ['key','x','z','yaw','scale','tone','range'])assert.deepEqual(p[field],entry[field],'Held transform changed '+field)
      kept.push({id:p.id,key:p.key,asset:p.asset,radius:body.radius})
    }
  }
  return {kept,omitted}
}
