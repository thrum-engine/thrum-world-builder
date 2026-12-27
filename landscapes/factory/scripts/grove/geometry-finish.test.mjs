import test from 'node:test'
import assert from 'node:assert/strict'
import {finish,vertexWork} from './geometry-finish.mjs'
function corners({attributes,indices}){
  const n=attributes.POSITION.length/3,keys=Array.from({length:n},(_,i)=>Object.values(attributes).map(a=>{
    const row=a.byteLength/n
    return Buffer.from(a.buffer,a.byteOffset+i*row,row).toString('hex')
  }).join(':'))
  const list=[]
  for(let i=0;i<indices.length;i+=3)list.push(keys[indices[i]]+'/'+keys[indices[i+1]]+'/'+keys[indices[i+2]])
  return list.sort()
}
test('only identical corners merge after tangent splitting',()=>{
  const attributes={
    POSITION:new Float32Array(24),NORMAL:new Float32Array(24),
    _WIND:new Uint8Array(32),COLOR_0:new Uint8Array(32),TANGENT:new Float32Array(32),TEXCOORD_0:new Float32Array(16)
  }
  attributes._WIND[2*4+3]=12
  attributes.COLOR_0[3*4]=77
  attributes.TANGENT[4*4+3]=-1
  attributes.TEXCOORD_0[5*2]=1
  attributes.NORMAL[6*3+1]=-0
  const part={material:'bark',attributes,indices:Uint32Array.from([0,2,3,1,4,5,0,6,3]),fallbacks:0}
  const out=finish(part)
  assert.equal(out.attributes.POSITION.length,18)
  assert.deepEqual(corners(out),corners(part))
  assert(out.indices instanceof Uint16Array)
  assert.throws(()=>finish({...part,indices:[0,1,8]}),/outside vertex stream/)
})
test('scrambled geometry gains local reuse without changing even one wound face',()=>{
  const xyz=[],indices=[]
  for(let j=0;j<20;j++)for(let i=0;i<20;i++)xyz.push(i,0,j)
  for(let t=0;t<361;t++){
    const p=(t*137)%361,a=p%19+20*Math.floor(p/19)
    indices.push(a,a+20,a+1,a+1,a+20,a+21)
  }
  const input={attributes:{POSITION:Float32Array.from(xyz)},indices:Uint16Array.from(indices)}
  const out=finish(input)
  assert.deepEqual([...input.indices],indices)
  assert.deepEqual(corners(input),corners(out))
  assert.deepEqual(out.attributes,input.attributes)
  for(const i of [0,1])assert(out.layout.after[i]<out.layout.before[i]*.72)
  assert.deepEqual(finish(input),out)
})
test('reuse model counts a repeat at a full window and then an eviction',()=>{
  assert.equal(vertexWork([0,1,2,0,3,0],3,4),5)
  assert.equal(vertexWork([0,1,2,0,3,0],4,4),4)
})
