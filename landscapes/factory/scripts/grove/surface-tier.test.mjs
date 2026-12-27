import test from 'node:test'
import assert from 'node:assert/strict'
import {terrainTier} from './surface-tier.mjs'

// Check the complete overlay, including half-integer diagonal crossings.
// Triangles are required to face upward and cover the whole rectangle.
function check(nx,nz,field,expected){
  const pos=[]
  for(let z=0;z<nz;z++)for(let x=0;x<nx;x++)pos.push(x-6,field(x,z),z-4)
  const p=new Float32Array(pos)
  const {indices,error,dense}=terrainTier(p,.022)
  const edges=new Map()
  const key=(a,b)=>a<b?a+'/'+b:b+'/'+a
  const samples=new Set()
  let max=0,area=0
  for(let j=0;j<indices.length;j+=3){
    const tri=indices.slice(j,j+3)
    const [a,b,c]=tri
    for(const [x,y] of [[a,b],[b,c],[c,a]]){
      const k=key(x,y)
      edges.set(k,(edges.get(k)??0)+1)
    }
    const xx=tri.map(i=>i%nx),zz=tri.map(i=>Math.floor(i/nx))
    const [x0,x1,x2]=xx,[z0,z1,z2]=zz
    const det=(z1-z0)*(x2-x0)-(x1-x0)*(z2-z0)
    assert(det>0)
    area+=.5*det
    const y=i=>p[i*3+1]
    for(let x=Math.min(...xx);x<=Math.max(...xx);x+=.5)for(let z=Math.min(...zz);z<=Math.max(...zz);z+=.5){
      const u=((z-z0)*(x2-x0)-(x-x0)*(z2-z0))/det
      const v=((x-x0)*(z1-z0)-(z-z0)*(x1-x0))/det
      if(u<0||v<0||u+v>1)continue
      samples.add(x+'/'+z)
      const ix=Math.min(nx-2,Math.floor(x)),iz=Math.min(nz-2,Math.floor(z)),k=iz*nx+ix
      const dx=x-ix,dz=z-iz
      const ref=y(k)*(1-Math.max(dx,dz))+y(k+nx+1)*Math.min(dx,dz)+
        y(k+1)*Math.max(0,dx-dz)+y(k+nx)*Math.max(0,dz-dx)
      max=Math.max(max,Math.abs(y(a)*(1-u-v)+y(b)*u+y(c)*v-ref))
    }
  }
  assert.equal(area,(nx-1)*(nz-1))
  assert.equal(samples.size,(2*nx-1)*(2*nz-1))
  for(let j=0;j<nx-1;j++)for(const r of [0,(nz-1)*nx]){
    const e=key(r+j,r+j+1);assert.equal(edges.get(e),1);edges.delete(e)
  }
  for(let j=0;j<nz-1;j++)for(const c of [0,nx-1]){
    const e=key(j*nx+c,(j+1)*nx+c);assert.equal(edges.get(e),1);edges.delete(e)
  }
  for(const n of edges.values())assert.equal(n,2)
  assert(Math.abs(max-error)<1e-6&&error<=.022)
  assert(dense>=expected)
  return indices.length/3
}
test('crossed diagonals and mixed terrain keep the true sampled error and closed edges',()=>{
  const length=check(19,31,(x,z)=>Math.sin(x+z*.44)*.012+(x===7&&z===5?1.31:0),1)
  assert(length<.5*18*30*2)
  check(7,7,(x,z)=>x*z%5*.08,2)
  check(3,3,(x,z)=>.4*x-.06*z,0)
})
test('unpaired lattice stays at source detail',()=>{
  const q=Float32Array.from({length:3*4*9},(_,i)=>i%3===0?(i/3)%4:0)
  assert.equal(terrainTier(q),undefined)
})


import {recessedFloor,terrainOcclusion} from './burial.mjs'
test('burial keeps visible triangles over interior pits, diagonal cuts, terrain seams and the survey edge',()=>{
  const spec={origin:[0,0],step:1,size:[6,6]},floor=new Float32Array(36)
  const filter=terrainOcclusion(spec,floor,.01)
  const buried=(a,b,c)=>!filter([...a,...b,...c],[0,1,2]).length
  const p=[.1,-.2,.12],q=[4.9,-.4,.15],r=[1.6,-.15,4.87]
  assert(buried(p,q,r))
  assert(buried(q,p,r))
  assert(!buried(q,[.2,-.008,.3],r))
  assert(!buried(q,[-.3,-1,.3],r))
  floor[14]=-1
  assert(!buried(p,q,r))
  assert(!buried(q,p,r))
  floor.fill(0)
  floor[0]=-1
  floor[7]=-1
  // The three corners are buried, but an edge crosses the 00-11 valley.
  const a=[.12,-.57,.82],b=[.82,-.57,.12],c=[.98,-.57,.25]
  assert(!buried(a,b,c))
  assert(!buried(c,b,a))
  assert(buried([.1,-1.2,.3],[.36,-1.1,.2],[.4,-1.5,.4]))
  assert(!buried([0,-1.2,.5],[1,-.1,.5],[1,-.3,.5]))
})
test('actual terrain bounds keep a buried slab if lowering the hillside could reveal it',()=>{
  const spec={origin:[-1,-1],size:[5,5],step:.5}
  const floor=new Float32Array(25),p=[]
  floor[6]=.041
  for(let i=0;i<25;i++)p.push(-1+(i%5)*.5,floor[i],-1+Math.floor(i/5)*.5)
  const conservative=recessedFloor(spec,floor)
  const coarse=terrainTier(p,.051,conservative.reserve)
  const slab=[-.5,.015,-.5,-.51,.012,-.5,-.5,.013,-.47]
  assert(coarse.error>0)
  assert.equal(terrainOcclusion(spec,floor,.006)(slab,[0,1,2]).length,0)
  assert.equal(terrainOcclusion(spec,conservative.low,.006)(slab,[0,1,2]).length,3)
  assert.equal(conservative.low[24],floor[24])
  assert.throws(()=>conservative.reserve(.1,.2,.4))
})

