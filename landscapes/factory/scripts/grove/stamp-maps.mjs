// The studio and released stamps share the actual pigment, relief and
// occlusion values. The JPEGs made for game delivery are never inputs.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import sharp from 'sharp'
import {material,rawImage,tileSizes} from './materials.mjs'
import {stoneCharts} from './alluvium.mjs'

export async function sourceTile(id){
  let tile
  await material(null,id,tileSizes[id],data=>{tile=data})
  return tile
}

export async function stampMaps(dir,kind,ids,images){
  const files=new Map()
  for(const image of images){
    assert(/^[a-z]+(\.(normal|orm))?\.jpg$/.test(image.uri),'Unknown chart '+image.uri)
    const name=image.uri.replace(/\.jpg$/,'.png')
    image.uri='textures/'+name
    files.set(name,join(dir,image.uri))
  }
  async function write(id,{rgb,normal,orm,size}){
    for(const [suffix,bytes] of [['',rgb],['.normal',normal],['.orm',orm]]){
      const name=id+suffix+'.png',file=files.get(name)
      assert(file&&bytes.length===size*size*3,'Invalid raw pixels for '+name)
      await rawImage(bytes,size).png({compressionLevel:9,adaptiveFiltering:true}).toFile(file)
      const pixels=await sharp(file).raw().toBuffer()
      assert(pixels.equals(bytes),'Pixels changed in '+name)
      files.delete(name)
    }
  }
  if(kind==='rock'){
    const inputs={}
    if(ids.some(i=>i<6))inputs.gneiss=await sourceTile('gneiss')
    if(ids.some(i=>i>=6))inputs.riverstone=await sourceTile('riverstone')
    const {atlas}=await stoneCharts(null,ids,inputs)
    await write('alluvium',{...atlas,rgb:atlas.albedo})
  }else{
    assert.equal(kind,'windthrow')
    for(const id of ['bark','heartwood','moss','drift'])if(files.has(id+'.png'))await write(id,await sourceTile(id))
  }
  assert.equal(files.size,0,'Unexpected stamp maps')
}

// Read the surfaces from the packaged interchange. A change to a texture
// reference, source encoding or material multiplier must show up here too.
export async function stampStudio(dir,doc){
  const textures={},paints=new Map(),sided=new Set()
  for(const {uri} of doc.images){
    const {data,info:{width:w,height:h}}=await sharp(join(dir,uri)).ensureAlpha().raw().toBuffer({resolveWithObject:true})
    textures[uri]={data,w,h}
  }
  const file=ref=>doc.images[doc.textures[ref.index].source].uri
  for(const m of doc.materials){
    const p=m.pbrMetallicRoughness,orm=file(p.metallicRoughnessTexture)
    assert.equal(orm,file(m.occlusionTexture))
    if(m.doubleSided)sided.add(m.name)
    paints.set(m.name,{color:file(p.baseColorTexture),tint:p.baseColorFactor??[1,1,1,1],
      normal:file(m.normalTexture),relief:[1,m.normalTexture.scale??1],orm,occlusion:m.occlusionTexture.strength??1,
      metal:p.metallicFactor??1,rough:p.roughnessFactor??1})
  }
  return {paints,sided,textures}
}
