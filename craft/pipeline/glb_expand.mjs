// Expand EXT_meshopt_compression in memory for offline tools that cannot read
// the fallback-free asset (including some DCC importers and mesh libraries).
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js'
import { readFile, writeFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const extension='EXT_meshopt_compression'
const align=n=>Math.ceil(n/4)*4
export async function expandGlb(bytes) {
  const b=Buffer.from(bytes)
  if (b.length<28||b.readUInt32LE(0)!==0x46546c67||b.readUInt32LE(4)!==2||
        b.readUInt32LE(8)!==b.length||b.readUInt32LE(16)!==0x4e4f534a) throw Error('Expected binary glTF version 2')
  const off=b.readUInt32LE(12)+20
  const doc=JSON.parse(b.subarray(20,off).toString())
  if (!doc.extensionsUsed?.includes(extension)) return b
  if (doc.buffers[0].uri||b.readUInt32LE(off+4)!==0x004e4942||b.readUInt32LE(off)+off+8!==b.length) throw Error('Expected one embedded binary chunk')
  const bin=b.subarray(off+8)
  const slice=v=>{
    const start=v.byteOffset??0
    const end=start+v.byteLength
    if(v.buffer!==0||!Number.isSafeInteger(start)||start<0||!Number.isSafeInteger(end)||end<=start||end>bin.length)throw Error('Missing or invalid buffer range')
    return bin.subarray(start,end)
  }
  await MeshoptDecoder.ready
  const chunks=[]
  let total=0
  for (const view of doc.bufferViews){
    const c=view.extensions?.[extension]
    let data
    if (c){
      if (c.count*c.byteStride!==view.byteLength||c.count<1||c.byteStride<1||c.byteStride>256||view.byteLength>512*1024*1024)throw Error('Invalid meshopt dimensions')
      const input=slice(c)
      data=Buffer.alloc(view.byteLength)
      MeshoptDecoder.decodeGltfBuffer(data,c.count,c.byteStride,input,c.mode,c.filter??'NONE')
      delete view.extensions[extension]
      if (!Object.keys(view.extensions).length) delete view.extensions
    } else data=slice(view)
    view.buffer=0
    view.byteOffset=total
    chunks.push(data,Buffer.alloc(align(data.length)-data.length))
    total+=align(data.length)
  }
  doc.buffers=[{byteLength:total}]
  for (const field of ['extensionsRequired','extensionsUsed']){
    if(doc[field]) doc[field]=doc[field].filter(x=>x!==extension)
    if(!doc[field]?.length)delete doc[field]
  }
  const header=Buffer.from(JSON.stringify(doc))
  const len=align(header.length)
  const h=Buffer.alloc(20+len+8,32)
  b.copy(h,0,0,20)
  h.writeUInt32LE(h.length+total,8)
  h.writeUInt32LE(len,12)
  header.copy(h,20)
  h.writeUInt32LE(total,20+len)
  h.writeUInt32LE(0x004e4942,24+len)
  return Buffer.concat([h,...chunks])
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const [src,dest]=process.argv.slice(2)
  if(!src||!dest||resolve(src)===resolve(dest))throw Error('Supply an input GLB and a separate output GLB')
  await writeFile(dest,await expandGlb(await readFile(src)))
}
