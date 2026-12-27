import {join} from 'node:path'
import {family,json} from './files.mjs'
import assert from 'node:assert/strict'
import {validateLayer} from './layers.mjs'
import {SPECIES,ATLAS_GROUPS} from './species-registry.mjs'

const root=join(family,'recipes')
const baseFamilies=json(join(root,'families.json'))

function familyEntry(id){
  const base=Object.hasOwn(baseFamilies,id)?baseFamilies[id]:null
  const s=Object.hasOwn(SPECIES,id)?SPECIES[id]:null
  if(!base&&!s)return undefined
  if(!s)return base
  const sources=[...new Set([
    ...(s.sources??[]),
    ...(s.atlas??[]).flatMap(a=>ATLAS_GROUPS[a]?.sources??[])
  ])]
  return {
    label:base?.label??s.label,
    types:base?.types??`${s.scientific} ${s.archetype} ${s.layer} ${s.biome}`,
    assets:base?.assets??[],
    sources,
    variants:s.variants
  }
}

export const families=new Proxy({},{
  get(_,prop){
    if(typeof prop!=='string')return undefined
    return familyEntry(prop)
  },
  has(_,prop){
    return typeof prop==='string'&&(Object.hasOwn(baseFamilies,prop)||Object.hasOwn(SPECIES,prop))
  },
  ownKeys(){
    return [...new Set([...Object.keys(SPECIES),...Object.keys(baseFamilies)])]
  },
  getOwnPropertyDescriptor(_,prop){
    if(typeof prop!=='string')return undefined
    const value=familyEntry(prop)
    if(!value)return undefined
    return {value,writable:true,enumerable:true,configurable:true}
  }
})
const trees=kind=>json(join(root,kind+'.json'))
export function search(terms=''){
  const tokens=terms.toLowerCase().split(/[\s,]+/).filter(Boolean)
  const results=[]
  for(const [kind,{label,types,variants,canopy}] of Object.entries(families)){
    if(tokens.every(term=>(kind+' '+label+' '+types).toLowerCase().includes(term))){
      results.push({kind,label,forms:canopy?trees(kind).forms.map(f=>f.role):variants})
    }
  }
  return results
}
export function assembly(spec){
  const {canopy,understory={},scope='world',growth={}}=spec
  const world=scope==='world'
  assert(world||scope==='family','Unknown scope')
  if(canopy||world&&canopy!==null)assert(families[canopy]?.canopy,'Unsupported canopy '+canopy)
  const profile=canopy?trees(canopy):{forms:[]}
  if(growth.seed!==undefined){
    assert(canopy&&Number.isSafeInteger(growth.seed),'A canopy seed is an integer')
    profile.seed=growth.seed
  }
  for(const [role,values] of Object.entries(growth.forms||{})){
    const index=profile.forms.findIndex(f=>f.role===role)
    assert(index>=0,'Unknown form '+role)
    const form=profile.forms[index]
    for(const [key,v] of Object.entries(values)){
      assert(Object.hasOwn(form,key)&&typeof form[key]==='number'&&Number.isFinite(v),'Unsupported trait '+key)
      if(key==='rings')assert(Number.isInteger(v)&&v>=1&&v<=80,'Bad growth rings')
      else if(['crown','gaps','sun'].includes(key))assert(v>=0&&v<=(key==='crown'?.98:1))
      else if(key==='lean')assert(Math.abs(v)<1)
      else assert(v>.01&&v<=120,'Trait out of range '+key)
      form[key]=v
    }
    assert(form.height>form.radius*4&&form.height>form.reach*.5,'Invalid canopy proportions')
  }
  const layers=spec.materials?.layers??{}
  assert(layers&&!Array.isArray(layers)&&typeof layers==='object'&&(world||!Object.keys(layers).length),'Terrain layers require a world')
  for(const [role,layer] of Object.entries(layers))validateLayer(role,layer)
  const include=new Set(world?['duff','moss','gravel','gneiss']:[])
  const speciesSources=new Set()
  function add(name){
    for(const file of families[name].assets)include.add(file)
    for(const src of families[name].sources??[])speciesSources.add(src)
  }
  if(canopy)add(canopy)
  if(world&&canopy==='fir'&&spec.materials?.needles!==false)include.add('needles')
  if(canopy==='fir'&&(world||profile.forms.some(f=>f.role==='snag')))include.add('heartwood')
  for(const [id,variants] of Object.entries(understory)){
    assert(families[id]?.variants&&Array.isArray(variants)&&variants.length>0&&new Set(variants).size===variants.length,'Invalid family '+id)
    assert(variants.every(i=>families[id].variants.includes(i)),'Invalid variants '+id)
    add(id)
    if(id==='fern'&&variants.some(v=>v>=2))include.add('swordpair')
    if(id==='litter'&&variants.some(v=>v===1||v>=3&&v<=8&&v!==5))include.add('bark')
    if(id==='litter'&&variants.includes(2))include.add('patina')
    if(id==='litter'&&variants.some(v=>v>=9))include.add('maple')
    if(id==='rock'&&variants.some(v=>v>=6))include.add('riverstone')
    if(id==='windthrow')for(const v of variants)if(v>=4){
      include.add('drift')
      include.add('windthrow-'+v+'-union')
    }
  }
  const forms=profile.forms.map((_,i)=>i)
  const selected=spec.variants??forms
  assert(selected.length+Object.keys(understory).length>0&&new Set(selected).size===selected.length&&selected.every(i=>forms.includes(i)),'Invalid form selection')
  for(const role of Object.keys(layers))assert(include.has(role),'Unused layer '+role)
  const sources=[...speciesSources]
  const inputs=[...new Set([...[...include].map(key=>layers[key]?.source??key).filter(v=>typeof v==='string'),...sources])]
  return {profile,selected,includes:[...include],sources,inputs,understory,canopy,scope,layers}
}
export function familySpec({kind,variants,growth}){
  assert(Object.hasOwn(families,kind),'Unknown family '+kind)
  const group=families[kind]
  if(group.canopy){
    const base=trees(kind)
    return {scope:'family',canopy:kind,growth,variants:variants?.map(i=>typeof i==='string'?base.forms.findIndex(f=>f.role===i):i)}
  }
  assert(!growth,'Growth profiles are available for the canopies')
  return {scope:'family',understory:{[kind]:variants??group.variants}}
}
