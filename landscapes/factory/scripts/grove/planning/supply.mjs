// Resolve the actual production graph before opening a modelling tool.
// A gallery is a local review aid. Runtime includes only selected files.
import assert from 'node:assert/strict'
import {existsSync,readdirSync} from 'node:fs'
import {join} from 'node:path'
import {fileHash,json} from '../files.mjs'
import {local} from '../project.mjs'
import {families} from '../recipe.mjs'
import {SPECIES} from '../species-registry.mjs'
import {speciesFingerprint} from '../thrum-assets.mjs'
import {resolveKit} from '../kit-library.mjs'
import {conceptKit} from '../sdk/concepts.mjs'
import {SOILS} from '../sdk/schema.mjs'

function studyImage(root,id,pin) {
  const parent=local(root,'build/grove/studies/'+id+'/review')
  if(!existsSync(parent))return
  for(const name of readdirSync(parent).sort()){
    if(!/^[a-f0-9]{24}$/.test(name))continue
    const receipt=local(parent,join(name,'stage.json'))
    if(!existsSync(receipt))continue
    const stage=json(receipt)
    if(stage.inputs?.kit!==pin)continue
    const path=local(parent,join(name,'preview.png'))
    if(existsSync(path)&&fileHash(path)===stage.files?.['preview.png'])return path
  }
}

// Each requirement keeps the requesting recipe IDs. Do not query just the
// title of a biome. Override kits, socket contents and actor dressings count.
export function needs(scene,cast,stand,biome) {
  const entries=new Map()
  function add(kit,role,where,member,localOnly=false) {
    if(!kit)return
    if(!entries.has(kit))entries.set(kit,{id:kit,usage:new Set(),places:new Set(),members:new Set(),localOnly})
    const row=entries.get(kit)
    row.usage.add(role)
    row.localOnly&&=localOnly
    if(where)row.places.add(where)
    if(member)row.members.add(member)
  }
  function prop(p,kit=p.kit,name=p.id,role='prop'){
    for(const member of p.row?.members??[p.member])add(kit,role,name,member)
    for(const child of Object.values(p.attach??{}))prop(child,child.kit??kit,name,'attachment')
  }
  for(const {kit,id} of scene.buildings?.places??[])add(kit,'building',id)
  for(const s of stand.settlement?.streets??[])for(const kit of s.lots?.kit??[])add(kit,'building',s.id)
  for(const [id,p] of Object.entries(scene.buildings?.district?.overrides??{}))add(p.kit,'building',id)
  for(const p of scene.props??[])prop(p)
  for(const p of scene.settle?.items??[])prop(p,p.kit,p.id,'freight')
  for(const d of scene.decks??[]){
    for(const id of d.boards)add(id,'deck',d.id)
    for(const id of [d.support?.kit,d.guard?.kit,d.guard?.rail?.kit])add(id,'structure',d.id)
  }
  for(const {id,machine} of scene.marks??[])add(machine?.kit,'machine',id)
  for(const p of cast??[])add(p.kit,'cast',p.id)
  for(const soil of [scene.soils?.base,...(scene.soils?.layers??[]).map(l=>l.soil)]) {
    if(soil&&!SOILS.includes(soil))add(soil,'ground')
  }
  for(const p of scene.patches??[])for(const member of p.members??[null])add(p.kit,'patch',p.id,member)
  const {understory,canopy}=biome
  const plants=new Set([canopy,...Object.keys(understory??{})])
  for(const id of plants)if(id)add(id,'landscape',biome.id,null,true)
  return [...entries.values()].map(({id,usage,places,members,localOnly})=>({
    id,usage:[...usage],places:[...places],members:[...members],localOnly
  }))
}

export function warehouse(root,assets,production){
  const index=new Map(json(join(assets,'index.json')).assets.map(k=>[k.id,k]))
  const cache=new Map()
  return function survey(row) {
    const {id,members,localOnly}=row
    const concept=production.concepts?.[id]
    const entry=index.get(id)
    const generated=!!families[id]&&localOnly
    if(generated&&(!SPECIES[id]||!entry||entry.fingerprint!==speciesFingerprint(id))){
      return {...row,label:families[id].label,source:'generator'}
    }
    if(!cache.has(id)){
      if(!(concept||entry))return {...row,source:'missing',reason:'No installed kit'}
      const kit=concept?conceptKit(root,id,concept):resolveKit(assets,id,production.pins?.[id])
      const {manifest:m,assetDir}=kit
      const image=concept?studyImage(root,id,concept):entry.preview&&local(assets,entry.preview)
      cache.set(id,{kit,info:{label:m.label,kind:m.kind,image,license:m.license,
        source:concept?'private':'catalogue',fingerprint:m.fingerprint,concept}})
    }
    const {kit,info}=cache.get(id)
    const {kind,semantics:s}=kit.manifest
    if(kind==='family'&&s?.members&&!Array.isArray(s.members)){
      const missing=members.filter(key=>!Object.hasOwn(s.members,key))
      if(missing.length)return {...row,...info,source:'missing',reason:'Unknown members '+missing.join(', ')}
    }
    assert(!(localOnly&&concept),'Use a named patch for private plant '+id)
    return {...row,...info}
  }
}
