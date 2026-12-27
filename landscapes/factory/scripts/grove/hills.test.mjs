import test from 'node:test'
import assert from 'node:assert/strict'
import {hillTier,sectors} from './hills.mjs'
import {gather} from './surface-tier.mjs'
import {surfaceNormals} from './exhibit.mjs'

function warped(width,length,cut=false){
  const pos=[],tri=[]
  for(let z=0;z<length;z++)for(let x=0;x<width;x++){
    const i=x+z*width
    pos.push(x+.089*Math.sin(i),Math.sin(.3*x+.67*z)+.27*Math.sin(1.7*x-.9*z),z+.23*Math.cos(.58*i))
    if(x&&z&&!(cut&&x>=5&&x<9&&z>=3&&z<6))
      tri.push(i-width-1,i-1,i,i-width-1,i,i-width)
  }
  return {p:new Float32Array(pos),tri}
}
function check(p,ids){
  const edges=new Set(),rim=new Set(),faces=[]
  for(let i=0;i<ids.length;i+=3){
    const a=ids[i],b=ids[i+1],c=ids[i+2]
    for(const [f,t] of [[a,b],[b,c],[c,a]]){
      const edge=f+'-'+t
      assert(!edges.has(edge),'repeated directed edge')
      edges.add(edge)
      if(!rim.delete(t+'-'+f))rim.add(edge)
    }
    const [x,y,z]=p.subarray(3*a,3*a+3),[u,v,w]=p.subarray(3*b,3*b+3),[j,k,l]=p.subarray(3*c,3*c+3)
    const area=(w-z)*(j-x)-(u-x)*(l-z)
    assert(area>0)
    faces.push((X,Z)=>{
      const s=((Z-z)*(j-x)-(X-x)*(l-z))/area
      const t=((w-z)*(X-x)-(u-x)*(Z-z))/area
      if(s>=-1e-8&&t>=-1e-8&&s+t<1+1e-8)return y+s*(v-y)+t*(k-y)
    })
  }
  const sample=(x,z)=>{
    for(const hit of faces){
      const h=hit(x,z)
      if(h!=null)return h
    }
  }
  return {rim,sample}
}

test('repeated hill contraction bounds height over a warped footprint and preserves islands',()=>{
  const {p,tri}=warped(21,16,true),full=check(p,tri)
  const low=hillTier(p,tri,.35),after=check(p,low.indices)
  assert.deepEqual(low,hillTier(p,tri,.35))
  assert(low.indices.length<tri.length*.66&&low.rounds>=2)
  assert.deepEqual(after.rim,full.rim)
  assert(low.error<=.35+1e-10)
  const probe=(x,z)=>{
    const a=full.sample(x,z),b=after.sample(x,z)
    if(a==null)return assert.equal(b,undefined)
    assert(Math.abs(a-b)<=low.error+1e-7)
  }
  for(const i of new Set(tri))probe(p[3*i],p[3*i+2])
  for(let j=0;j<110;j++)for(let i=0;i<151;i++)probe(.122+.135*i,-.11+.143*j)
  assert.equal(hillTier(p,[...tri.slice(0,6).reverse(),...tri.slice(6)],.4),undefined)
})
test('sky slices keep shared normals, UVs and all primary faces exactly once',()=>{
  const {p,tri}=warped(15,26),n=surfaceNormals(p,tri)
  const parts=sectors(p,tri,[4,7,10,19],8)
  const id=(x,z)=>Math.round(x)+15*Math.round(z)
  const input=[],result=[]
  for(let i=0;i<tri.length;i+=3)input.push(tri.slice(i,i+3).join())
  assert.equal(parts.length,8)
  for(const ids of parts){
    const [verts,local,uv,normals]=gather(p,null,n,ids).args
    const ix=local.map(q=>id(verts[3*q],verts[3*q+2]))
    for(let i=0;i<local.length;i+=3)result.push(ix.slice(i,i+3).join())
    for(const q of new Set(local)){
      const v=id(verts[3*q],verts[3*q+2])
      assert.deepEqual(normals.slice(3*q,3*q+3),n.slice(3*v,3*v+3))
      assert.equal(uv[2*q],Math.fround(p[3*v]*.27))
      assert.equal(uv[2*q+1],Math.fround(p[3*v+2]*.27))
    }
    assert.deepEqual(check(p,hillTier(p,ids,.4).indices).rim,check(p,ids).rim)
  }
  assert.deepEqual(result.sort(),input.sort())
})
