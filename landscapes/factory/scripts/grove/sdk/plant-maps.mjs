// A standalone model does not need the bark of every other tree. Extract
// whole quarter-width charts at source resolution, including their gutters.
// The shared authoring atlas and all other plants keep their original UVs.
import {basename} from 'node:path'
import sharp from 'sharp'
import {sha} from '../files.mjs'
import {withCrown} from '../plant-lod.mjs'

const charts={
  pnwbark:['pnw-bark.jpg','pnw-bark.normal.jpg','pnw-bark.orm.jpg'],
  pnwforbs:['pnw-forbs.cutout.png']
}

async function extract(bytes,first,span,png){
  const image=sharp(bytes)
  const {width,height}=await image.metadata()
  if(!(width>=512&&width%4===0))return null
  image.extract({left:first*width/4,top:0,width:span*width/4,height})
  // Preserve the cutout byte for byte. Keep all chroma samples on normal
  // and surface maps. Never shrink a map to reach a size target.
  return (png?image.png():image.jpeg({quality:98,chromaSubsampling:'4:4:4'})).toBuffer()
}

function textures(g,m){
  const p=m.pbrMetallicRoughness
  return new Set([p?.baseColorTexture,m.normalTexture,p?.metallicRoughnessTexture,
    m.occlusionTexture,m.emissiveTexture].filter(Boolean).map(r=>g.textures[r.index].source))
}

// Inspect the actual packed tiles, which may have been cropped differently.
// Only two-part painted plants with the same leaf map can share a crown.
// The file size and triangle count stay separate from the cost of drawing it.
function crown(bytes){
  if(!Buffer.isBuffer(bytes)||bytes.length<20||bytes.readUInt32LE(0)!==0x46546c67)return
  const end=20+bytes.readUInt32LE(12)
  const g=JSON.parse(bytes.subarray(20,end))
  if(g.meshes?.length!==1)return
  const parts=g.meshes[0].primitives
  if(parts.length!==2||!parts.every(p=>Number.isInteger(p.attributes._WIND)&&Number.isInteger(p.indices)))return
  let low=Infinity,top=-Infinity,total=0,leaves=0,map
  for(const p of parts){
    const n=g.accessors[p.indices].count/3,m=g.materials?.[p.material]
    const a=g.accessors[p.attributes.POSITION]
    low=Math.min(low,a.min?.[1])
    top=Math.max(top,a.max?.[1])
    total+=n
    if(!m?.alphaMode||m.alphaMode==='OPAQUE')continue
    if(leaves||m.alphaMode!=='MASK'||!m.doubleSided||(m.alphaCutoff??.5)!==.5)return
    const t=g.textures?.[m.pbrMetallicRoughness?.baseColorTexture?.index]
    const v=g.bufferViews?.[g.images?.[t?.source]?.bufferView]
    if(!v?.byteLength||v.buffer!==0)return
    const start=end+8+(v.byteOffset??0)
    if(start+v.byteLength>bytes.length)return
    map=bytes.subarray(start,start+v.byteLength)
    leaves=n
  }
  if(leaves&&top>low)return {low,top,total,leaves,map}
}

export function crownDraw(first,next){
  const a=crown(first)
  if(!a||4*a.leaves>a.total)return
  const b=crown(next)
  if(b&&Math.abs(a.top-b.top)<=.002*(a.top-a.low)&&a.map.equals(b.map))
    return withCrown(a.total,a.leaves,b.total,b.leaves)
}

export async function plantGlb(doc,read,cache=new Map()){
  const g=doc.g
  const used=g.materials.map(m=>textures(g,m)),maps=new Map()
  for(const [index,m] of g.materials.entries()){
    const files=Object.hasOwn(charts,m.name)&&charts[m.name]
    if(!files||used[index].size!==files.length||m.extensions)continue
    const images=[...used[index]]
    // Unknown and shared uses are left alone. All maps sampled with a UV
    // must use exactly the same horizontal transform.
    if(images.some(i=>used.some((s,j)=>j!==index&&s.has(i))))continue
    const names=images.map(i=>g.images[i].uri)
    if(!files.every(file=>names.some(uri=>basename(uri)===file)))continue
    const primitives=g.meshes.flatMap(mesh=>mesh.primitives)
    const uv=new Set(primitives.filter(p=>p.material===index).map(p=>p.attributes.TEXCOORD_0))
    if(uv.has(undefined)||primitives.some(p=>p.material!==index&&uv.has(p.attributes.TEXCOORD_0)))continue
    const arrays=[...uv].map(i=>doc.localUV(i))
    if(!arrays.length||arrays.some(a=>!a))continue
    let lo=Infinity,hi=-Infinity
    for(const a of arrays)for(let i=0;i<a.length;i+=2){
      lo=Math.min(lo,a[i])
      hi=Math.max(hi,a[i])
    }
    // Keep at least four texels on the smallest standard map. Leave a
    // spanning chart untouched when it needs more than half the atlas.
    const first=Math.floor((lo-4/512)*4),end=Math.ceil((hi+4/512)*4)
    const span=end-first
    if(!(first>=0&&end<=4&&(span===1||span===2)))continue
    const region=await Promise.all(names.map(async name=>{
      const src=read(name)
      const key=sha(src)+'/'+first+'/'+span
      if(!cache.has(key))cache.set(key,extract(src,first,span,name.endsWith('.png')))
      const bytes=await cache.get(key)
      return {name,bytes,original:src.length}
    }))
    if(region.some(r=>!r.bytes)||region.reduce((n,r)=>n+r.original-r.bytes.length,0)<=0)continue
    for(const {name,bytes} of region)maps.set(name,bytes)
    for(const a of arrays)for(let i=0;i<a.length;i+=2)a[i]=(4*a[i]-first)/span
  }
  return doc.binary(name=>maps.get(name)??read(name))
}
