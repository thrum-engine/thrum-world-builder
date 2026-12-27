// Final assembly for all generators. Authoring still owns form, relief and
// density. This pass only changes how identical corners and faces are stored.
import assert from 'node:assert/strict'
import {MeshoptEncoder} from 'meshoptimizer'
await MeshoptEncoder.ready

// Include every attribute bit, including the handedness of a tangent and
// the phase of a wind weight. Keep first-use ties in the author's vertex order
// because some root and twig fitters deliberately sample those rings.
function pack(part){
  const {indices,attributes}=part,n=attributes.POSITION.length/3
  const fields=Object.entries(attributes).map(([name,a])=>{
    const row=a.byteLength/n
    assert(Number.isInteger(row)&&row>=1&&Number.isInteger(a.length/n),name+' has an invalid stride')
    return {name,a,row,bytes:Buffer.from(a.buffer,a.byteOffset,a.byteLength)}
  })
  const live=new Uint8Array(n),remap=new Uint32Array(n)
  assert(indices.length>0&&indices.length%3===0,'Expected triangles')
  for(const i of indices){
    assert(i<n,'Index outside vertex stream')
    live[i]=1
  }
  const slots=new Map(),vertices=[]
  // Latin-1 is one code unit per byte, including negative zero and zero bytes.
  // Fixed strides make concatenation unambiguous. No approximate welding.
  for(let i=0;i<n;i++)if(live[i]){
    let key=''
    for(const {bytes,row} of fields)key+=bytes.toString('latin1',i*row,(i+1)*row)
    let id=slots.get(key)
    if(id===undefined){
      id=vertices.length
      slots.set(key,id)
      vertices.push(i)
    }
    remap[i]=id
  }
  const I=vertices.length>65535?Uint32Array:Uint16Array
  if(vertices.length===n&&indices instanceof I)return part
  const result={}
  for(const {a,name} of fields){
    const w=a.length/n,dst=new a.constructor(vertices.length*w)
    for(let i=0;i<vertices.length;i++)for(let j=0;j<w;j++)dst[i*w+j]=a[vertices[i]*w+j]
    result[name]=dst
  }
  return {...part,indices:I.from(indices,i=>remap[i]),attributes:result}
}

// Compare two short FIFO windows. They model local vertex reuse, never
// measured shader invocations, render time or a particular graphics device.
export function vertexWork(indices,size,count){
  const last=new Int32Array(count).fill(-size)
  let missed=0
  for(const i of indices)if(missed-last[i]>=size)last[i]=++missed
  return missed
}
function cost(I,n){
  return [vertexWork(I,16,n),vertexWork(I,32,n)]
}
function order(I,n,strip){
  const data=Uint32Array.from(I)
  const [remap,count]=MeshoptEncoder.reorderMesh(data,true,strip)
  assert.equal(count,n,'Unreferenced vertex after packing')
  // Undo the global fetch remap. A change to draw order should not change
  // which site the same trunk can occupy or the order of its contact probes.
  const source=new Uint32Array(n)
  for(let i=0;i<n;i++)source[remap[i]]=i
  return I.constructor.from(data,i=>source[i])
}
export function finish(part){
  const packed=pack(part)
  const vertices=packed.attributes.POSITION.length/3,initial=part.attributes.POSITION.length/3
  const before=cost(part.indices,initial)
  let indices=packed.indices,after=cost(indices,vertices),method='authored'
  // Many blades and ribbons already visit each vertex just once. Skip the
  // search entirely if the mathematical lower bound has been reached.
  for(const strip of [false,true]){
    if(after[0]===vertices&&after[1]===vertices)break
    const test=order(packed.indices,vertices,strip),next=cost(test,vertices)
    if(next[0]<=after[0]&&next[1]<=after[1]&&(next[0]+next[1]<after[0]+after[1])){
      indices=test;after=next;method=strip?'strip':'cache'
    }
  }
  if(after.some((v,i)=>v>before[i]))return {...part,layout:{initial,vertices:initial,method:'authored',before,after:before}}
  return {...packed,indices,layout:{initial,vertices,method,before,after}}
}
