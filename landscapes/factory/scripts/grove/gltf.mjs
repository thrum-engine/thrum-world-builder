import {join} from 'node:path'
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {save} from './files.mjs'
import {Vector3,Box3} from 'three'
import {botanicalSurface} from './species-registry.mjs'

const surfaces={fork:'fork',basalt:'basalt',riverstone:'alluvium',drift:'drift',heartwood:'heartwood',wax:'wax',stipe:'stipe',lamella:'lamella',pileus:'pileus',bark:'bark',pnwbark:'pnw-bark',stone:'gneiss',windbreak:'windbreak',loam:'duff',moss:'moss',gravel:'gravel'}
const cutouts={underleaf:'underleaf',sward:'sward',maple:'maple',maplefall:'maplefall',willow:'willow',willowfall:'willowfall',salal:'salal',fir:'fir',fern:'sword',verge:'verge',vista:'vista',pnwleaves:'pnw-leaves',pnwforbs:'pnw-forbs'}
export function findMaterial(material){
  const id=surfaces[material]
  if(id)return {base:id+'.jpg',normal:id+'.normal.jpg',orm:id+'.orm.jpg',sides:material==='bark',rough:1}
  if(cutouts[material])return {base:cutouts[material]+'.cutout.png',sides:true,mask:true,rough:.84}
  if(material==='snag')return {base:'snag.jpg',rough:.87}
  if(material==='cone'||material==='straw')return {base:'cone.png',rough:.864}
  if(material==='culm')return {base:'culm.png',sides:true,rough:.827}
  if(material==='cane')return {base:'cane.png',sides:true,rough:.85}
  if(material==='silt')return {base:'silt.png',rough:.82}
  if(material==='lumen')return {sides:true,rough:.65,emission:[.65,.17,.035]}
  if(material==='blade')return {sides:true,rough:.88}
  if(material==='sorrel')return {base:'oxalis.png',sides:true,rough:.73}
  if(material==='petal')return {base:'florets.png',sides:true,rough:.68}
  const dynamic=botanicalSurface(material)
  if(!dynamic)return
  const {species:sp,group}=dynamic
  const rough=(material===sp?.accentMat?(sp.roughness?.accent??sp.roughness?.foliage):sp?.roughness?.foliage)??group.rough??.84
  return {base:group.file,sides:true,mask:group.cutout,rough}
}
export function describe(material){
  const info=findMaterial(material)
  if(!info)throw Error('Missing material '+material)
  return info
}
const dim={POSITION:3,NORMAL:3,TEXCOORD_0:2,COLOR_0:4,TANGENT:4,_WIND:4,indices:1}
const ctype={Float32Array:5126,Uint32Array:5125,Uint16Array:5123,Uint8Array:5121}
function padded(count){return (count+3)&~3}
export class Document{
  constructor({wind=true,processPart=p=>p}={}){
    this.processPart=processPart;this.tangentFallbacks=0
    this.wind=wind
    this.g={asset:{version:'2.0',generator:'Thrum Environments'},scene:0,scenes:[{nodes:[]}],
      nodes:[],meshes:[],materials:[],images:[],textures:[],bufferViews:[],buffers:[],accessors:[]}
    this.materials=new Map();this.meshes=new Map();this.textures=new Map()
    this.chunks=[];this.size=0
  }
  bytes(array,target){
    const data=Buffer.from(array.buffer,array.byteOffset,array.byteLength)
    const view={buffer:0,byteOffset:this.size,byteLength:data.length,target}
    this.chunks.push(data,Buffer.alloc(padded(data.length)-data.length));this.size+=padded(data.length)
    this.g.bufferViews.push(view)
    return this.g.bufferViews.length-1
  }
  // A level extracted from a kit still references the shared input bin.
  // Edit only tightly packed float coordinates, in a private copy.
  localUV(index){
    const a=this.g.accessors[index],v=this.g.bufferViews[a.bufferView]
    if(a.type!=='VEC2'||a.componentType!==5126||a.byteOffset||a.normalized||
      a.min||a.max||v.byteStride||v.byteLength!==a.count*8)return null
    const slot=a.bufferView*2,data=this.chunks[slot]
    assert.equal(data.byteLength,v.byteLength)
    const copy=new Float32Array(2*a.count)
    this.chunks[slot]=Buffer.from(copy.buffer)
    this.chunks[slot].set(data)
    return copy
  }
  attribute(name,a){
    const d=name==='_WIND'&&a instanceof Float32Array?2:dim[name],count=a.length/d
    assert(count>0&&Number.isInteger(count)&&ctype[a.constructor.name],name)
    const acc={bufferView:this.bytes(a,name==='indices'?34963:34962),componentType:ctype[a.constructor.name],
      count,type:d===1?'SCALAR':'VEC'+d}
    if(a instanceof Uint8Array)acc.normalized=true
    if(name==='POSITION'){
      const box=new Box3().setFromArray(a)
      acc.min=box.min.toArray();acc.max=box.max.toArray()
      assert(acc.min.every(Number.isFinite)&&acc.max.every(Number.isFinite),'Non-finite '+name)
    }else if(a instanceof Float32Array){
      for(let i=0;i<a.length;i++)if(!Number.isFinite(a[i]))assert.fail('Non-finite '+name)
    }
    return this.g.accessors.push(acc)-1
  }
  texture(id){
    if(!this.textures.has(id)){
      const source=this.g.images.push({uri:id})-1
      this.textures.set(id,this.g.textures.push({source})-1)
    }
    return {index:this.textures.get(id)}
  }
  material(id){
    if(this.materials.has(id))return this.materials.get(id)
    const desc=describe(id)
    const pbr={metallicFactor:0,roughnessFactor:desc.rough}
    const m={name:id,pbrMetallicRoughness:pbr,doubleSided:!!desc.sides}
    if(desc.mask){m.alphaMode='MASK';m.alphaCutoff=.5}
    if(desc.base)pbr.baseColorTexture=this.texture(desc.base)
    if(desc.normal)m.normalTexture={...this.texture(desc.normal),scale:id==='windbreak'?1:.72}
    if(desc.orm){pbr.metallicRoughnessTexture=this.texture(desc.orm);m.occlusionTexture={...this.texture(desc.orm),strength:.68}}
    if(desc.emission)m.emissiveFactor=desc.emission
    if(id==='fir'){
      // A folded spray stands in for many differently oriented needles.
      // A continuous grazing highlight otherwise exposes the whole sheet.
      const k='KHR_materials_specular'
      m.extensions={[k]:{specularFactor:.18}}
      this.g.extensionsUsed??=[]
      if(!this.g.extensionsUsed.includes(k))this.g.extensionsUsed.push(k)
    }
    const index=this.g.materials.push(m)-1
    this.materials.set(id,index)
    return index
  }
  add(model){
    assert(!this.meshes.has(model.name),'Duplicate model '+model.name)
    const primitives=[],stats=[]
    let tri=0,bytes=this.size,box=new Box3()
    for(const surface of model.parts()){
      const {material,attributes,indices,fallbacks=0,layout}=this.processPart(surface.buffers())
      this.tangentFallbacks+=fallbacks
      const count=attributes.POSITION.length/3
      const prim={material:this.material(material),attributes:{},indices:this.attribute('indices',indices)}
      for(const [name,data] of Object.entries(attributes)){
        if(name==='_WIND'&&!this.wind)continue
        assert.equal(data.length/(name==='_WIND'&&data instanceof Float32Array?2:dim[name]),count,name)
        prim.attributes[name]=this.attribute(name,data)
      }
      // Reuse the accessor extrema, including for packed documents
      // which override attribute() to quantise the tangent frame.
      const position=this.g.accessors[prim.attributes.POSITION]
      box.expandByPoint(new Vector3().fromArray(position.min))
      box.expandByPoint(new Vector3().fromArray(position.max))
      assert.equal(indices.length%3,0)
      for(let i=0;i<indices.length;i++)if(!(indices[i]<count))assert.fail('Invalid index in '+model.name)
      primitives.push(prim);tri+=indices.length/3
      stats.push({material,vertices:count,triangles:indices.length/3,...(layout?{layout}:{})})
    }
    assert(primitives.length,'Empty model '+model.name)
    const mesh=this.g.meshes.push({name:model.name,primitives,extras:model.tags})-1
    this.meshes.set(model.name,mesh)
    return {mesh,triangles:tri,bytes:this.size-bytes,parts:stats,bounds:[box.min.toArray(),box.max.toArray()]}
  }
  place(name,{id=name,x=0,y=0,z=0,yaw=0,scale=[1,1,1],rotation,extras={}}={}){
    const mesh=this.meshes.get(name)
    assert(mesh!=null,'Missing model '+name)
    const node={mesh,name:id,translation:[x,y,z],rotation:rotation??[0,Math.sin(yaw/2),0,Math.cos(yaw/2)],scale,extras}
    this.g.scenes[0].nodes.push(this.g.nodes.push(node)-1)
  }
  write(dir,name){
    for(const field of ['images','textures'])if(!this.g[field].length)delete this.g[field]
    this.g.buffers=[{uri:name+'.bin',byteLength:this.size}]
    save(join(dir,name+'.gltf'),this.g)
    writeFileSync(join(dir,name+'.bin'),Buffer.concat(this.chunks))
  }
  // With textureDir, embed textures in a self-contained glb. Without it, external
  // URIs remain beside the mesh for authoring/cooking as independent products.
  glb(file,textureDir){
    writeFileSync(file,this.binary(textureDir?name=>readFileSync(join(textureDir,name)):null))
  }
  binary(imageBytes){
    if(imageBytes)for(const image of this.g.images){
      image.mimeType=image.uri.endsWith('.png')?'image/png':'image/jpeg'
      image.bufferView=this.bytes(imageBytes(image.uri))
      delete image.uri
    }
    for(const field of ['images','textures'])if(!this.g[field].length)delete this.g[field]
    this.g.buffers=[{byteLength:this.size}]
    const doc=Buffer.from(JSON.stringify(this.g)),header=Buffer.alloc(20),bin=Buffer.alloc(8)
    const total=20+padded(doc.length)+8+this.size
    header.write('glTF');header.writeUInt32LE(2,4);header.writeUInt32LE(total,8)
    header.writeUInt32LE(padded(doc.length),12);header.write('JSON',16)
    bin.writeUInt32LE(this.size);bin.write('BIN\0',4)
    return Buffer.concat([header,doc,Buffer.alloc(padded(doc.length)-doc.length,32),bin,...this.chunks])
  }
}

