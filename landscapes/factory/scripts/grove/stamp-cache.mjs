// Match only complete, unmodified stock releases. Decode the verified
// bytes before writing anything into a game product. A different stone
// selection has its own unwrap. Fallen logs can be selected individually.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import sharp from 'sharp'
import {fileHash,json,sha,sources} from './files.mjs'
import {local} from './project.mjs'
import {kitFiles,kitFingerprint,supportedIndex,supportedKit} from './kit-library.mjs'
import {families} from './recipe.mjs'
import {checkStampCoverage,stampKinds,stampRanges,stampSource} from './stamp-source.mjs'
import {defaultAssetsRoot} from './thrum-assets.mjs'
import {readLibrary} from './read.mjs'
import {propLevel} from './prop-level.mjs'
import {tileSizes} from './materials.mjs'

function open(root,id){
  const prefix='assets/families/'+id,dir=local(root,prefix)
  const index=json(local(root,'index.json'))
  assert(supportedIndex(index))
  const rows=index.assets.filter(r=>r.path===prefix)
  assert.equal(rows.length,1)
  const [row]=rows,m=json(local(dir,'manifest.json'))
  const {kind,biome,family,variants,ranges,registry,rights,files,generator,tiles,continuity}=m
  assert(supportedKit(m)&&m.license==='MIT'&&kind==='family'&&biome==='families'&&m.id===id&&
    family===id&&m.label===families[id].label&&m.units==='metres'&&m.up==='+Y')
  assert(row.license===m.license&&row.kind===kind&&row.biome===biome&&row.id===id&&
    row.gltf===prefix+'/'+id+'.gltf'&&row.preview===prefix+'/preview.png'&&row.fingerprint===m.fingerprint)
  assert.deepEqual(variants,families[id].variants)
  assert.deepEqual(ranges,stampRanges[id])
  const source=stampSource(id,variants)
  assert.equal(generator,source.generator)
  assert.deepEqual(rights,{stock:source.stock})
  const mesh={biome,family,variants,ranges,registry,generator,tiles,continuity}
  assert.equal(m.fingerprint,kitFingerprint(kind,id,rights,mesh,files))
  if(index.schema===2)assert.equal(row.manifestSHA256,fileHash(local(dir,'manifest.json')))
  assert.deepEqual(kitFiles(dir),files)
  assert.equal(files.LICENSE,fileHash(join(sources,'LICENSE')))
  assert(files['preview.png'])
  checkStampCoverage(m)
  function read(path){
    assert(Object.hasOwn(files,path))
    const data=readFileSync(local(dir,path))
    assert.equal(sha(data),files[path])
    return data
  }
  const doc=JSON.parse(read(id+'.gltf')),bin=read(id+'.bin')
  assert.deepEqual(doc.buffers,[{uri:id+'.bin',byteLength:bin.length}])
  assert.deepEqual(doc.extensionsRequired,['KHR_mesh_quantization'])
  assert.deepEqual(Object.keys(registry),variants.map(i=>id+'-'+i))
  const maps=new Map()
  for(const {uri} of doc.images){
    assert(/^textures\/[a-z]+(\.(normal|orm))?\.png$/.test(uri)&&!maps.has(uri))
    maps.set(uri,read(uri))
  }
  assert.equal(maps.size,id==='rock'?3:12)
  assert.equal(Object.keys(files).length,maps.size+4)
  assert.deepEqual(Object.keys(tiles).sort(),id==='rock'?[]:['bark','drift','heartwood'])
  const models=readLibrary(doc,bin)
  let scene=0
  for(const [key,asset] of Object.entries(registry)){
    assert.deepEqual(asset.ranges,ranges)
    assert.equal(asset.levels.length,ranges.length)
    for(const [i,lod] of asset.levels.entries()){
      const {name,parts}=lod
      assert.equal(name,key+'-'+i)
      assert(lod.mesh===scene&&lod.scene===scene&&doc.nodes[scene].mesh===scene&&
        doc.scenes[scene].name===name&&doc.meshes[scene].name===name&&doc.nodes[scene].name===name)
      assert.equal(models[name].parts.length,parts.length)
      for(const [j,p] of models[name].parts.entries()){
        const {POSITION:x,NORMAL:n,TANGENT:t,COLOR_0:c,TEXCOORD_0:uv,_WIND:w}=p.attributes
        const {vertices:v,triangles,material,layout}=parts[j]
        assert(p.material===material&&layout.vertices===v&&p.indices.length===3*triangles&&x.length===3*v&&
          n.length===3*v&&t.length===4*v&&c.length===4*v&&w.length===4*v&&uv.length===2*v)
        p.layout=layout
      }
      scene++
    }
  }
  assert.equal(scene,doc.scenes.length)
  function level(lod){
    const data=propLevel(doc,bin,lod,uri=>maps.get(uri))
    assert.equal(sha(data),lod.sha256)
    return data
  }
  return {manifest:m,models,maps,level,read}
}

export function loadPrebuiltStamps(id,root=defaultAssetsRoot()){
  if(!root||!stampKinds.includes(id))return null
  try{return open(root,id)}catch{return null}
}

export async function cachedStamps(request,root){
  if(!request)return null
  const {kind,variants}=request
  if(kind==='rock'&&variants.length!==families.rock.variants.length)return null
  const cache=loadPrebuiltStamps(kind,root)
  if(!cache)return null
  try{
    async function raw(id,suffix=''){
      const size=tileSizes[id]??2048
      const png=cache.maps.get('textures/'+id+suffix+'.png')
      const {info,data}=await sharp(png,{limitInputPixels:size*size}).raw().toBuffer({resolveWithObject:true})
      assert(info.width===size&&info.height===size&&info.channels===3)
      return data
    }
    const maps={}
    if(kind==='rock'){
      maps.alluvium={size:2048,albedo:await raw('alluvium'),normal:await raw('alluvium','.normal'),orm:await raw('alluvium','.orm')}
    }else for(const id of Object.keys(cache.manifest.tiles)){
      if(id==='drift'&&!variants.some(i=>i>=4))continue
      maps[id]={size:tileSizes[id],rgb:await raw(id),normal:await raw(id,'.normal'),orm:await raw(id,'.orm')}
    }
    return {maps,registry:cache.manifest.registry,models:cache.models,tiles:cache.manifest.tiles}
  }catch{return null}
}

export function appendStamps(doc,registry,hit,kind,ids){
  for(const i of ids){
    const key=kind+'-'+i,asset=hit.registry[key]
    const levels=asset.levels.map(({name})=>{
      const entry=hit.models[name]
      const stats=doc.add({name,tags:entry.tags,parts:()=>entry.parts.map(p=>({buffers:()=>p}))})
      doc.place(name)
      return {name,...stats}
    })
    registry[key]={...asset,levels}
  }
}
