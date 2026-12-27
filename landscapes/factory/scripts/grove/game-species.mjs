// Only an explicit build of a selected family loads its game module.
// Inventory, survey and replay work from paths or delivered data alone.
import assert from 'node:assert/strict'
import {existsSync,readFileSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import sharp from 'sharp'
import {sha,json} from './files.mjs'
import {local} from './project.mjs'
import {extensionName,worldData} from './game-data.mjs'
import {families} from './recipe.mjs'
import {localLayer,validateLayer} from './layers.mjs'
import {scoped} from './registry-scope.mjs'
import {SPECIES,ATLAS_GROUPS,registerSpecies,registerAtlasGroup} from './species-registry.mjs'
import {describe,findMaterial} from './gltf.mjs'

const isObject=v=>v&&typeof v==='object'&&!Array.isArray(v)
const positive=v=>Number.isFinite(v)&&v>0
const text=v=>typeof v==='string'&&v.trim().length>0
const channels=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite)

// Keep a local atlas immutable between planning and compilation, including
// when both the kit and the component are cache hits.
async function atlas(root,id,definition){
  assert(extensionName(id)&&isObject(definition)&&!Object.hasOwn(ATLAS_GROUPS,id),'Invalid or duplicate atlas '+id)
  const {source,material=id,windGrid,traceGrid,transmission,cutout=true,side}=definition
  for(const name of Object.keys(definition))
    assert(['source','material','windGrid','traceGrid','transmission','cutout','side'].includes(name),'Unexpected '+id+'.'+name)
  assert(extensionName(material)&&isObject(source)&&Object.keys(source).length===2,'Pin a PNG for '+id)
  assert(typeof cutout==='boolean','Choose true or false for cutout')
  assert(cutout||traceGrid===undefined,'Only cutouts support traceGrid')
  validateLayer('duff',{source})
  local(root,source.file)
  const {base}=localLayer(root,source)
  const image=sharp(base,{limitInputPixels:4096**2})
  const {width:input,height:rows,hasAlpha,format,pages}=await image.metadata()
  assert(format==='png'&&input===rows&&input>=16&&input<=4096&&(!pages||pages===1),
    id+' needs a single square PNG with sides from 16 to 4096')
  if(cutout)assert(hasAlpha,id+' needs a square RGBA PNG for a cutout')
  else assert(!hasAlpha||(await image.stats()).isOpaque,id+' has transparent pixels in a solid atlas')
  const width=side??input,height=width
  assert(side!==null&&Number.isInteger(width)&&width>=16&&width<=input&&!(width&(width-1)),
    id+' needs a power-of-two side from 16 up to the source width')
  for(const cells of [windGrid,traceGrid])if(cells!==undefined)
    assert(Number.isSafeInteger(cells)&&cells>0&&cells<=16&&width%cells===0,id+' atlas grid must divide the image')
  if(transmission!==undefined)assert(channels(transmission,4),id+' needs four transmission values')
  const file=material+(cutout?'.cutout.png':'.png')
  assert(!Object.values(ATLAS_GROUPS).some(g=>g.file===file||g.material===material),'Atlas name already used '+material)
  assert(!findMaterial(material),'Material name already used '+material)
  let rgba8Mips=0,blockMips=0
  for(let n=width;n>=1;n/=2){
    rgba8Mips+=n*n*4
    blockMips+=Math.ceil(n/4)**2*16
  }
  const info={file,material,width,height,cutout,windGrid,traceGrid,transmission,rgba8Mips,blockMips,source}
  registerAtlasGroup(id,{...info,compile:async dir=>{
    if(width===input)writeFileSync(join(dir,file),base)
    else await image.clone().resize(width,width).png().toFile(join(dir,file))
    return {width,height}
  }})
  assert.equal(describe(material).base,file,'Material name already used '+material)
  return info
}

function validate(s){
  const {id,niche,variants,forms,ranges,layer}=s
  assert(text(s.label)&&text(s.scientific)&&extensionName(s.biome),id+' needs label, scientific name and biome')
  assert(['tree','shrub','ground','epiphyte'].includes(layer),id+' needs a vegetation layer')
  assert(positive(s.estMeshKiB)&&positive(s.pitch)&&positive(s.crownRadius),id+' needs estMeshKiB, pitch and crownRadius')
  assert(Number.isFinite(s.stemRadius)&&s.stemRadius>=0&&(layer!=='tree'||s.stemRadius>0)&&
    Number.isFinite(s.soilDepth)&&s.soilDepth>=0,id+' needs stemRadius and soilDepth in metres')
  assert(Array.isArray(variants)&&Array.isArray(forms)&&new Set(variants).size===variants.length&&
    variants.every(i=>Number.isSafeInteger(i)&&i>=0&&isObject(forms[i])),id+' needs a form per variant index')
  assert(channels(ranges,3)&&ranges.every((n,i)=>n>(ranges[i-1]??0)),id+' needs three increasing LOD distances')
  assert(Array.isArray(s.atlas)&&s.atlas.length&&new Set(s.atlas).size===s.atlas.length&&text(s.foliageMat),
    id+' needs a foliage material and atlas IDs')
  for(const k of ['dy','slope','sun','shade','moisture']){
    const span=niche?.[k]
    assert(channels(span,2)&&span[0]<span[1],id+' needs an increasing niche.'+k+' range')
  }
  assert(Number.isFinite(niche.trail)&&niche.trail>=0,id+' needs niche.trail clearance in metres')
  if(s.transmission!=null)assert(channels(s.transmission,4),id+' needs four transmission values')
}

async function load(root,id,file){
  const path='world/species/'+id+'.mjs'
  assert(/^[a-z][a-z0-9]{1,62}$/.test(id),path+' needs a lowercase alphanumeric species ID')
  assert(!Object.hasOwn(families,id),'Game species cannot replace '+id+'. Choose an independent ID.')
  const bytes=readFileSync(file)
  // Execute exactly the bytes whose hash the kit records. Modules use the
  // generator helpers supplied below instead of importing an install path.
  const url='data:text/javascript;base64,'+Buffer.concat([bytes,Buffer.from('\n//# sourceURL='+path+'\n')]).toString('base64')
  let mod
  try{mod=await import(url)}catch(e){throw Error(path+': '+e.message)}
  const {spec,atlasGroups={},grow}=mod
  assert(isObject(spec)&&spec.id===id,path+' must export spec with id '+id)
  assert(grow===undefined||typeof grow==='function',path+' must export grow as a function')
  assert(isObject(atlasGroups),path+' needs an object of atlas groups')
  const {template,...overrides}=spec
  const parent=template&&SPECIES[template]
  if(template!==undefined)assert(extensionName(template)&&parent&&!parent.gameModule,'Unknown stock template '+template)
  const {grow:stockGrow,...defaults}=parent||{}
  const data=structuredClone({...defaults,...overrides})
  if(defaults.niche&&overrides.niche)data.niche={...defaults.niche,...overrides.niche}
  validate(data)
  const groups={}
  for(const [key,value] of Object.entries(atlasGroups)){
    assert(data.atlas.includes(key),'Unused atlas '+key+' in '+path)
    groups[key]=await atlas(root,key,value)
  }
  const gameModule={path,sha256:sha(bytes),template,spec:data,groups}
  let generator=stockGrow
  if(grow){
    const [{Model},math]=await Promise.all([import('./mesh.mjs'),import('./math.mjs')])
    generator=(s,variant,lod,env,helpers)=>grow(s,variant,lod,env,{...helpers,Model,math})
  }
  const entry=registerSpecies({...data,gameModule,grow:generator})
  for(const name of [entry.foliageMat,entry.accentMat,entry.woodMat].filter(Boolean)){
    const {base}=describe(name)
    assert(base&&entry.atlas.some(k=>ATLAS_GROUPS[k].file===base),path+' has no atlas for '+name)
  }
}

export async function withGameSpecies(root,kinds,work){
  if(!root||!existsSync(join(root,'world/species')))return work()
  const selected=[]
  for(const id of new Set(kinds)){
    if(!extensionName(id))continue
    const file=local(root,'world/species/'+id+'.mjs')
    if(existsSync(file))selected.push([id,file])
  }
  if(!selected.length)return work()
  return scoped(async()=>{
    for(const [id,file] of selected)await load(root,id,file)
    return work()
  })
}

export function withWorldSpecies(root,file,work){
  if(!root||!existsSync(join(root,'world/species')))return work()
  const spec=worldData(root,json(file))
  return withGameSpecies(root,Object.keys(spec.understory??{}),work)
}

// A replay belongs to a delivered kit. Never execute a newer (possibly
// unfinished) recipe just to recover the original material or wind rules.
export function withDeliveredSpecies(products,id,work){
  const current=join(products,id+'.json')
  if(!existsSync(current))return work()
  const {kit}=json(current)
  assert(/^kit-[a-f0-9]{20}$/.test(kit),'Invalid game kit')
  const path=join(products,kit,'inputs.json')
  const modules=existsSync(path)&&json(path).modules
  if(!modules?.length)return work()
  return scoped(()=>{
    for(const gameModule of modules){
      for(const [key,data] of Object.entries(gameModule.groups))registerAtlasGroup(key,data)
      registerSpecies({...gameModule.spec,gameModule})
    }
    return work()
  })
}
