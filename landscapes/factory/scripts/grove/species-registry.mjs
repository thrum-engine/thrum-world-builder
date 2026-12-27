// Declarative botanical species registry and map-creation budget planner.
// A map chooses which species to populate within its device mesh, texture,
// and draw budgets; the registry drives ecology, placement, archetypes,
// wind animation profiles, backlit transmission, and Thrum/Godot materials.
import assert from 'node:assert/strict'
import {clamp,ramp,mix} from './math.mjs'
import {SPECIES_MODULES} from './species/index.mjs'
import {registry} from './registry-scope.mjs'

// Shared procedural/packed atlas budgets (RGBA8 + mips estimates for Chrome,
// ASTC4x4/BC7 ~1/4 of RGBA8 for Metal). New biome packs or species modules
// declare atlasGroups or call registerAtlasGroup().
export const ATLAS_GROUPS=registry({
  'pnw-leaves':{file:'pnw-leaves.cutout.png',sources:['moss'],width:1024,height:1024,rgba8Mips:5592405,blockMips:1398101,cutout:true},
  'pnw-forbs':{file:'pnw-forbs.cutout.png',sources:['moss','bark'],width:1024,height:1024,rgba8Mips:5592405,blockMips:1398101,cutout:true},
  'pnw-bark':{file:'pnw-bark.jpg',sources:['bark','drift','moss'],width:1024,height:1024,rgba8Mips:Math.round(5592405*1.625),blockMips:Math.round(1398101*1.625),cutout:false}
})
for(const mod of SPECIES_MODULES){
  if(mod.atlasGroups)Object.assign(ATLAS_GROUPS,mod.atlasGroups)
}

// Universal morphological archetypes supported by archetypes.mjs.
// Together these cover temperate, boreal, alpine, arid, tropical, wetland,
// savanna, chaparral, and volcanic/alien biomes without pipeline edits.
export const ARCHETYPES=[
  'conifer','broadleaf-tree','palm-rosette-tree','shrub',
  'fern','forb','graminoid','succulent','fungi','bryophyte'
]

// Declarative world biome profiles with climate defaults and target archetypes.
export const BIOMES=registry({
  temperate:{
    id:'temperate',label:'Temperate Rainforest / River Valley',
    climate:{moisture:.68,temperature:.52,sun:.48,canopyCover:.82},
    archetypes:['conifer','broadleaf-tree','shrub','fern','forb','graminoid','fungi','bryophyte']
  },
  boreal:{
    id:'boreal',label:'Boreal Taiga',
    climate:{moisture:.55,temperature:.24,sun:.45,canopyCover:.72},
    archetypes:['conifer','broadleaf-tree','shrub','fern','graminoid','fungi','bryophyte']
  },
  alpine:{
    id:'alpine',label:'Alpine Meadow & Krummholz',
    climate:{moisture:.48,temperature:.18,sun:.84,canopyCover:.18},
    archetypes:['conifer','shrub','forb','graminoid','bryophyte']
  },
  arid:{
    id:'arid',label:'Arid Desert & Canyon',
    climate:{moisture:.12,temperature:.84,sun:.96,canopyCover:.08},
    archetypes:['succulent','shrub','graminoid','broadleaf-tree','palm-rosette-tree']
  },
  tropical:{
    id:'tropical',label:'Tropical Rainforest',
    climate:{moisture:.92,temperature:.90,sun:.62,canopyCover:.94},
    archetypes:['broadleaf-tree','palm-rosette-tree','fern','shrub','forb','fungi','bryophyte']
  },
  wetland:{
    id:'wetland',label:'Wetland Marsh & Riparian',
    climate:{moisture:.96,temperature:.55,sun:.76,canopyCover:.34},
    archetypes:['broadleaf-tree','shrub','graminoid','fern','forb','bryophyte']
  },
  savanna:{
    id:'savanna',label:'Savanna & Open Grassland',
    climate:{moisture:.28,temperature:.78,sun:.90,canopyCover:.22},
    archetypes:['broadleaf-tree','shrub','graminoid','succulent']
  },
  chaparral:{
    id:'chaparral',label:'Mediterranean Scrub & Chaparral',
    climate:{moisture:.26,temperature:.72,sun:.88,canopyCover:.30},
    archetypes:['broadleaf-tree','shrub','forb','graminoid','succulent']
  },
  volcanic:{
    id:'volcanic',label:'Volcanic / Alien Geothermal',
    climate:{moisture:.44,temperature:.68,sun:.64,canopyCover:.46},
    archetypes:['fungi','succulent','graminoid','bryophyte']
  }
})

// Species loaded from per-species modules under ./species/<id>.mjs so each
// species can be crafted, upgraded, and reviewed independently without merge
// conflicts. Additional biome species can register via registerSpecies().
export const SPECIES=registry(Object.fromEntries(SPECIES_MODULES.map(mod=>[
  mod.spec.id,
  {...mod.spec,...(typeof mod.grow==='function'?{grow:mod.grow}:{})}
])))

export function registerAtlasGroup(id,meta){
  assert(typeof id==='string'&&id.length>0,'Atlas group id required')
  assert(meta&&meta.file&&meta.width>0&&meta.height>0,'Atlas group requires file, width, height')
  ATLAS_GROUPS[id]={...meta}
  return ATLAS_GROUPS[id]
}

export function registerBiome(id,cfg){
  assert(typeof id==='string'&&id.length>0,'Biome id required')
  BIOMES[id]={id,...cfg}
  return BIOMES[id]
}

export function registerSpecies(spec){
  assert(spec&&typeof spec.id==='string'&&spec.id.length>0,'Species id required')
  assert(ARCHETYPES.includes(spec.archetype),'Unsupported archetype '+spec.archetype)
  assert(Array.isArray(spec.variants)&&spec.variants.length>0,'Species requires variants')
  assert(Array.isArray(spec.forms)&&spec.forms.length>=spec.variants.length,'Species requires forms')
  assert(Array.isArray(spec.ranges)&&spec.ranges.length===3,'Species requires 3 LOD ranges')
  for(const a of spec.atlas??[])assert(Object.hasOwn(ATLAS_GROUPS,a),'Unregistered atlas group '+a)
  SPECIES[spec.id]=spec
  return spec
}

export function listBiomes(){
  return Object.values(BIOMES)
}

export function listSpecies(filter={}){
  return Object.values(SPECIES).filter(s=>{
    if(filter.biome&&s.biome!==filter.biome&&!(Array.isArray(s.biomes)&&s.biomes.includes(filter.biome)))return false
    if(filter.archetype&&s.archetype!==filter.archetype)return false
    if(filter.layer&&s.layer!==filter.layer)return false
    return true
  })
}

export function getSpecies(id){
  return SPECIES[id]??null
}

// Find a botanical surface the same way for export and wind. Game
// modules can supply solid charts as well as silhouette cutouts. The
// built-in bark maps are separate PBR materials with their own bindings.
export function botanicalSurface(material){
  const species=Object.values(SPECIES).find(s=>s.foliageMat===material||s.accentMat===material)
  const matches=(id,g)=>g?.source?g.material===material:g?.cutout&&
    (g.material===material||g.file.replace(/\.cutout\.png$/,'')===material||id===material)
  const keys=species?.atlas??[]
  for(const key of keys){
    const group=ATLAS_GROUPS[key]
    if(matches(key,group))return {species,group}
  }
  for(const [key,group] of Object.entries(ATLAS_GROUPS))if(matches(key,group))return {species,group}
  const primary=ATLAS_GROUPS[keys[0]]
  if(primary?.cutout&&!primary.source)return {species,group:primary}
}

// Compute ecological suitability [0..1] for any declarative species at a site.
export function suitability(species,env){
  const {niche}=species
  if(!niche)return 0
  if(env.dy<niche.dy[0]||env.dy>niche.dy[1])return 0
  if(env.slope<niche.slope[0]||env.slope>niche.slope[1])return 0
  if(env.clearance<niche.trail)return 0
  const dyScore=ramp(niche.dy[0],niche.dy[0]+Math.min(.6,(niche.dy[1]-niche.dy[0])*.25),env.dy)
    *(1-ramp(niche.dy[1]-Math.min(1.5,(niche.dy[1]-niche.dy[0])*.25),niche.dy[1],env.dy))
  const wet=ramp(niche.moisture[0]-.12,niche.moisture[0]+.18,env.moisture)
    *(1-ramp(niche.moisture[1]-.05,niche.moisture[1]+.15,env.moisture))
  const light=ramp(niche.sun[0]-.1,niche.sun[0]+.18,env.sun)
    *(1-ramp(niche.sun[1]-.08,niche.sun[1]+.14,env.sun))
  const shelter=ramp(niche.shade[0]-.1,niche.shade[0]+.18,env.shade)
    *(1-ramp(niche.shade[1]-.08,niche.shade[1]+.14,env.shade))
  const grade=1-ramp(Math.max(niche.slope[0],niche.slope[1]*.62),niche.slope[1],env.slope)
  return clamp(dyScore*wet*mix(.35,1,light)*mix(.35,1,shelter)*mix(.4,1,grade))
}

// Map-creation budget planner: given a desired set of extended species and the
// game's remaining device texture/mesh headroom, picks the richest subset that
// fits strictly inside the target budget (Metal ASTC/BC7 and Chrome RGBA8).
export function planPalette(requestedIds,{
  remainingMeshMiB=16,
  remainingMetalTextureMiB=8,
  remainingChromeTextureMiB=28,
  maxNewDraws=96
}={}){
  assert(Array.isArray(requestedIds),'Expected an array of species IDs')
  const items=requestedIds.map(id=>{
    const s=SPECIES[id]
    assert(s,'Unknown botanical species '+id)
    return s
  })
  const meshBudgetBytes=Math.floor(remainingMeshMiB*1048576)
  const metalTexBudget=Math.floor(remainingMetalTextureMiB*1048576)
  const chromeTexBudget=Math.floor(remainingChromeTextureMiB*1048576)

  const admitted=[],dropped=[],usedAtlases=new Set()
  let meshBytes=0,metalTex=0,chromeTex=0,draws=0

  for(const s of items){
    const newAtlases=s.atlas.filter(a=>!usedAtlases.has(a))
    const addMetal=newAtlases.reduce((n,a)=>n+ATLAS_GROUPS[a].blockMips,0)
    const addChrome=newAtlases.reduce((n,a)=>n+ATLAS_GROUPS[a].rgba8Mips,0)
    const addMesh=s.estMeshKiB*1024
    const addDraws=s.variants.length*(s.ranges.length)*(s.accentMat?3:s.woodMat&&s.archetype!=='fern'?2:1)
    const fitsMesh=meshBytes+addMesh<=meshBudgetBytes
    const fitsMetal=metalTex+addMetal<=metalTexBudget
    const fitsChrome=chromeTex+addChrome<=chromeTexBudget
    const fitsDraws=draws+addDraws<=maxNewDraws
    if(fitsMesh&&fitsMetal&&fitsChrome&&fitsDraws){
      admitted.push(s.id)
      for(const a of newAtlases)usedAtlases.add(a)
      meshBytes+=addMesh;metalTex+=addMetal;chromeTex+=addChrome;draws+=addDraws
    }else{
      const reasons=[]
      if(!fitsMesh)reasons.push('mesh')
      if(!fitsMetal)reasons.push('metal-texture')
      if(!fitsChrome)reasons.push('chrome-texture')
      if(!fitsDraws)reasons.push('draws')
      const required={remainingMeshMiB:(meshBytes+addMesh)/1048576,
        remainingMetalTextureMiB:(metalTex+addMetal)/1048576,
        remainingChromeTextureMiB:(chromeTex+addChrome)/1048576,maxNewDraws:draws+addDraws}
      dropped.push({id:s.id,reasons,required})
    }
  }
  return {
    admitted,dropped,
    atlases:[...usedAtlases],
    estimated:{
      meshMiB:+(meshBytes/1048576).toFixed(2),
      metalTextureMiB:+(metalTex/1048576).toFixed(2),
      chromeTextureMiB:+(chromeTex/1048576).toFixed(2),
      draws
    },
    withinBudget:dropped.length===0
  }
}
