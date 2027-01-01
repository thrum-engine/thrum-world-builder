// Pre-built ready-to-use asset publishing and cache-first / procedural-fallback
// loading for thrum-assets.
//
// Architectural boundary:
//   - thrum-environments owns procedural generators AND local MIT raw source
//     ingredients (Git LFS), so it can always grow any species offline.
//   - thrum-assets holds ONLY finished, game-ready assets (quantized glTF 2.0 +
//     shared lossless PBR textures + manifest.json + preview.png). When present
//     and matching the species fingerprint, thrum-environments reuses it as a
//     fast pre-built cache; otherwise it falls back to procedural generation.
import assert from 'node:assert/strict'
import {copyFileSync,existsSync,lstatSync,mkdirSync,readFileSync,writeFileSync} from 'node:fs'
import {join,resolve} from 'node:path'
import sharp from 'sharp'
import {SPECIES} from './species-registry.mjs'
import {Model} from './mesh.mjs'
import {readLibrary} from './read.mjs'
import {catalogFiles,speciesRegistration} from './components.mjs'
import {dependencyHash} from './deps.mjs'
import {fileHash,json,repo,sha,sourceIndex,tools} from './files.mjs'
export {rebuildAssetsIndex} from './kit-library.mjs'
import {supportedKit} from './kit-library.mjs'
import {families} from './recipe.mjs'

export function defaultAssetsRoot(){
  if(process.env.THRUM_ASSETS){
    const p=resolve(process.env.THRUM_ASSETS)
    return existsSync(p)?p:null
  }
  for(const rel of ['../../assets','../../thrum-assets','../thrum-assets']){
    const candidate=resolve(repo,rel)
    if(existsSync(join(candidate,'index.json')))return candidate
  }
  return null
}

export function speciesFingerprint(id,{digest=fileHash,sources:lookup=sourceIndex}={}){
  const sp=SPECIES[id]
  assert(sp,'Unknown botanical species '+id)
  const files=catalogFiles([id])
  const entries=Object.fromEntries(files.map(f=>[f,digest(join(tools,f))]))
  const sources=lookup(families[id].sources)
  // Delivered game modules retain the hashes and resolved spec, but never
  // import the author's growth function at runtime. Both paths use that pin.
  return sha(JSON.stringify({id,registration:sp.gameModule??speciesRegistration(id),sources,
    files:entries,dependencies:dependencyHash})).slice(0,24)
}

export async function optimizeLosslessPng(file){
  const orig=readFileSync(file)
  const origRaw=await sharp(orig).raw().toBuffer()
  const opt=await sharp(orig).png({compressionLevel:9,adaptiveFiltering:true}).toBuffer()
  const optRaw=await sharp(opt).raw().toBuffer()
  assert(origRaw.equals(optRaw),'Lossless PNG verification failed on '+file)
  if(opt.length<orig.length)writeFileSync(file,opt)
}

// Reconstruct Model instances from a verified glTF kit in thrum-assets so
// catalog.mjs can consume pre-built assets identically to procedurally grown ones.
export function modelFromRead(entry){
  const model=new Model(entry.name)
  model.tags=entry.tags??{}
  for(const part of entry.parts){
    const surf=model.part(part.material)
    const {POSITION:p,NORMAL:n,TEXCOORD_0:uv,COLOR_0:c,_WIND:w}=part.attributes
    const count=p.length/3
    assert(!surf.count&&n.length===p.length&&uv.length===2*count,'Invalid surface in '+entry.name)
    // library() exposes the stored accessor bytes. glTF's normalized flag
    // applies at draw time. Multiplying an existing byte by 255 wraps it.
    function bytes(attr,initial){
      if(!attr)return new Array(count*4).fill(initial)
      assert.equal(attr.length,count*4)
      if(attr instanceof Uint8Array)return Array.from(attr)
      const factor=attr instanceof Uint16Array?255/65535:255
      return Array.from(attr,v=>Math.round(Math.max(0,Math.min(255,v*factor))))
    }
    surf.p=Array.from(p);surf.n=Array.from(n);surf.uv=Array.from(uv)
    surf.c=bytes(c,255);surf.wind=bytes(w,0)
    surf.i=Array.from(part.indices)
  }
  return model
}

// The catalog and inventory need only the interchange and foot positions.
// Keep typed views into the verified payload. Expanding every scalar into
// a JS array only to rebuild the identical buffers also recomputes tangents.
// Editing and inspection callers retain mutable Model instances by default.
function storedModel({name,tags,parts}){
  const views=parts.map(part=>{
    const {POSITION:p,NORMAL:n,TEXCOORD_0:uv,COLOR_0:c,_WIND:w}=part.attributes
    const count=p.length/3
    assert(n.length===p.length&&uv.length===2*count&&w instanceof Uint8Array&&
      c instanceof Uint8Array&&w.length===4*count&&c.length===4*count,'Invalid surface in '+name)
    return {material:part.material,p,buffers:()=>part}
  })
  assert(views.length&&new Set(views.map(v=>v.material)).size===views.length,'Invalid parts in '+name)
  return {name,tags,parts:()=>views}
}

// Cache-first lookup: returns verified pre-built Models and copies required PBR
// textures into targetDir when thrum-assets has a matching species kit.
// Returns null (triggering seamless procedural fallback) if absent or stale.
export function loadPrebuiltSpecies(id,variantIds,targetDir,{assetsRoot=defaultAssetsRoot(),allowStale=false,buffersOnly=false,checks}={}){
  if(!assetsRoot)return null
  const sp=SPECIES[id]
  if(!sp)return null
  const assetDir=join(assetsRoot,'assets',sp.biome,id)
  const manifestPath=join(assetDir,'manifest.json')
  if(!existsSync(manifestPath))return null
  let manifest
  try{manifest=json(manifestPath)}catch{return null}
  if(!supportedKit(manifest)||manifest.id!==id||manifest.biome!==sp.biome||manifest.license!=='MIT'||
    (manifest.kind??'species')!=='species'||!Array.isArray(manifest.variants)||!manifest.files)return null
  if(!allowStale&&manifest.fingerprint!==speciesFingerprint(id,checks))return null
  for(const v of variantIds)if(!manifest.variants.includes(v))return null
  // Reject partial packs too. A missing manifest entry would otherwise
  // skip verification and leave a broken kit in the content-addressed cache.
  const byVariant=new Map()
  const textures=[]
  try{
    let blob,doc
    const files=manifest.files,required=[id+'.gltf',id+'.bin','preview.png']
    if(manifest.kind)required.push('LICENSE')
    if(!required.every(k=>Object.hasOwn(files,k)))return null
    for(const [rel,expected] of Object.entries(files)){
      if(!required.includes(rel)){
        if(!/^textures\/[\w.-]+\.(?:png|jpe?g)$/.test(rel))return null
        textures.push(rel)
      }
      const full=join(assetDir,rel)
      if(!lstatSync(full).isFile())return null
      const data=readFileSync(full)
      if(sha(data)!==expected)return null
      if(rel===id+'.bin')blob=data
      if(rel===id+'.gltf')doc=JSON.parse(data.toString('utf8'))
    }
    if(textures.length&&!lstatSync(join(assetDir,'textures')).isDirectory())return null
    if(doc.buffers?.length!==1||doc.buffers[0].byteLength!==blob.length||doc.buffers[0].uri!==id+'.bin'||
      !doc.images?.every(image=>textures.includes(image.uri))||
      textures.some(name=>!doc.images.some(image=>image.uri===name)))return null
    const lib=readLibrary(doc,blob)
    for(const v of variantIds){
      const levels=[]
      for(const lod of [0,1,2]){
        const entry=lib[`${id}-${v}-${lod}`]
        if(!entry)return null
        levels.push(buffersOnly?storedModel(entry):modelFromRead(entry))
      }
      byVariant.set(v,levels)
    }
  }catch{return null}
  // Copy referenced textures into targetDir if not already present
  if(targetDir){
    mkdirSync(targetDir,{recursive:true})
    for(const rel of textures){
      const dst=join(targetDir,rel.slice('textures/'.length))
      if(!existsSync(dst))copyFileSync(join(assetDir,rel),dst)
    }
  }
  return {byVariant,manifest,assetDir}
}

// Preserve the original programmatic entry for stock species. All release
// paths now run the same gates and stage a complete kit before the swap.
export async function publishSpeciesAsset(id,assetsRoot,options={}){
  const {publishAsset}=await import('./release-asset.mjs')
  return publishAsset('species',id,assetsRoot,options)
}
