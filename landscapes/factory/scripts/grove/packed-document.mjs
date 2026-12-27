// Keep exact positions for bearings, steps and joints. KHR_mesh_quantization
// permits signed normalised direction vectors on four-byte boundaries.
import assert from 'node:assert/strict'
import {Document} from './gltf.mjs'

export function snorm16(value){
  assert(Number.isFinite(value)&&Math.abs(value)<1.001,'Invalid direction component')
  return Math.max(-32767,Math.min(32767,Math.round(value*32767)))
}

// The runtime batch uses floats. Match the exact directions a reader
// sees on unpack, with identical bits on a library hit and a cold build.
export function roundDirections(part){
  for(const field of ['NORMAL','TANGENT']){
    const data=part.attributes[field]
    if(data)for(let i=0;i<data.length;i++)data[i]=(snorm16(data[i])||0)/32767
  }
  return part
}

export class PackedDocument extends Document{
  constructor(options){
    super(options)
    this.g.extensionsRequired=['KHR_mesh_quantization']
    this.g.extensionsUsed=['KHR_mesh_quantization']
  }
  attribute(name,a){
    if(!['NORMAL','TANGENT'].includes(name))return super.attribute(name,a)
    const width=name==='NORMAL'?3:4,count=a.length/width
    const q=new Int16Array(count*4)
    for(let i=0;i<count;i++)for(let k=0;k<width;k++)q[i*4+k]=snorm16(a[i*width+k])
    const view=this.bytes(q,34962)
    this.g.bufferViews[view].byteStride=8
    return this.g.accessors.push({bufferView:view,componentType:5122,normalized:true,type:'VEC'+width,count})-1
  }
}
