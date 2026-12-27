import * as Mikk from 'three/addons/libs/mikktspace.module.js'
import assert from 'node:assert/strict'
import {point,UP} from './math.mjs'
await Mikk.ready

// MikkTSpace produces a frame per triangle corner. Split only where one indexed
// vertex needs different tangent frames. Never average across a mirrored island.
// UV values here are already the exported values (V down the source image).
export function basis(part){
  const {indices,attributes:a}=part
  if(!a.TANGENT)return part
  const size=a.POSITION.length/3
  const widths=Object.fromEntries(Object.entries(a).map(([name,data])=>[name,data.length/size]))
  function corners(data,width){
    const dest=new Float32Array(indices.length*width)
    for(let i=0;i<indices.length;i++)for(let j=0;j<width;j++)dest[i*width+j]=data[width*indices[i]+j]
    return dest
  }
  const M=Mikk.generateTangents(corners(a.POSITION,3),corners(a.NORMAL,3),corners(a.TEXCOORD_0,2))
  const map=new Map(),vertices=[],tangents=[],dst=[]
  const n=point(),t=point()
  let fallbacks=0
  for(let i=0;i<indices.length;i++){
    const source=indices[i]
    n.fromArray(a.NORMAL,3*source)
    t.fromArray(M,4*i)
    const w=M[4*i+3]<0?-1:1
    t.addScaledVector(n,-t.dot(n)).normalize()
    if(!(t.lengthSq()>.97)){
      t.copy(n).cross(Math.abs(n.y)<.98?UP:point(1,0,0)).normalize()
      fallbacks++
    }
    const key=[source,w,Math.round(t.x*1e6),Math.round(t.y*1e6),Math.round(t.z*1e6)].join('/')
    if(!map.has(key)){
      map.set(key,vertices.length);vertices.push(source)
      tangents.push(t.x,t.y,t.z,w)
    }
    dst.push(map.get(key))
  }
  const attrs={}
  for(const [name,arr] of Object.entries(a)){
    const width=widths[name]
    if(name==='TANGENT'){attrs[name]=Float32Array.from(tangents);continue}
    const result=new arr.constructor(vertices.length*width)
    for(let i=0;i<vertices.length;i++)for(let k=0;k<width;k++)result[width*i+k]=arr[vertices[i]*width+k]
    attrs[name]=result
  }
  const I=vertices.length<=65535?Uint16Array:Uint32Array
  return {material:part.material,attributes:attrs,indices:I.from(dst),fallbacks}
}
export function checkBasis(){
  // One geometric edge with a mirrored UV seam. Green is +V on both sides.
  const part={material:'test',attributes:{
    POSITION:Float32Array.from([0,0,0,1,0,0,0,1,0,-1,0,0]),
    NORMAL:Float32Array.from([0,0,1,0,0,1,0,0,1,0,0,1]),
    TEXCOORD_0:Float32Array.from([0,0,1,0,0,1,1,0]),TANGENT:new Float32Array(16)
  },indices:new Uint16Array([0,1,2,0,2,3])}
  const out=basis(part),a=out.attributes
  assert.equal(a.POSITION.length/3,6)
  for(const [i,index] of out.indices.entries()){
    const n=point().fromArray(a.NORMAL,3*index),t=point().fromArray(a.TANGENT,4*index),sign=a.TANGENT[4*index+3]
    assert.equal(sign,i<3?1:-1)
    assert(n.cross(t).multiplyScalar(sign).distanceTo(UP)<1e-6,'+V points the wrong way')
  }
  return {corners:6,handedness:[1,-1],green:[0,1,0]}
}

