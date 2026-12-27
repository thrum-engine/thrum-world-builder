// Match the directions that actually reach the eye, even when the new
// surface has different topology. Observe the opaque mesh from a sphere,
// then fit shared vertex normals with the original shell as a prior.
import assert from 'node:assert/strict'
import {project,fit} from './outline.mjs'
import {normalField} from './normal-field.mjs'
import {point} from './math.mjs'
import {refitNormals} from './reduce.mjs'

const read=(a,i)=>point().fromArray(a,i*3)
function bounds({p}){
  const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity]
  for(let i=0;i<p.length;i++){
    const k=i%3
    lo[k]=Math.min(lo[k],p[i]);hi[k]=Math.max(hi[k],p[i])
  }
  return {bounds:[lo,hi]}
}
// A UV seam alone should not be visible. A normal discontinuity is
// deliberate, so give each side of a crease its own unknown.
function nodes(shell){
  const lookup=new Map(),vertices=[]
  for(let i=0;i<shell.count;i++){
    const n=read(shell.n,i),key=[...read(shell.p,i).toArray(),...n.toArray()].join('/')
    if(!lookup.has(key))lookup.set(key,{n,rhs:point(),self:0,adj:new Map(),norm:n.clone()})
    vertices.push(lookup.get(key))
  }
  return {vertices,unique:[...lookup.values()]}
}

const grid=64,views=20
export function alignNormals(reference,shell){
  const frame=fit([bounds(reference),bounds(shell)])
  const high=normalField(),low=normalField(),images=new Map()
  const {vertices,unique}=nodes(shell)
  const target=[reference.buffers()],candidate=[shell.buffers()]
  const xyz=new Uint32Array(12*grid*grid),weights=new Float64Array(xyz.length)
  const sign=new Int8Array(4*grid*grid)
  // Keep the triangle and weights for the same winning sample as the
  // candidate normal. A buried, occluded or missing pixel casts no vote.
  const collect={begin(size,dir){low.begin(size,dir)},
    hit(part,x,y,a,b,c,u,v,w,front){
      const i=(y>>1)*low.width+(x>>1),d=low.depth[i]
      low.hit(part,x,y,a,b,c,u,v,w,front)
      if(low.depth[i]===d)return
      const j=i*3
      sign[i]=front?1:-1
      xyz[j]=a;xyz[j+1]=b;xyz[j+2]=c
      weights[j]=u;weights[j+1]=v;weights[j+2]=w
    }}
  let samples=0
  for(let i=0;i<views;i++){
    // The validation views use different angles from these fitting samples.
    const direction=[i*137.507764+27,Math.asin((i+.5)*2/views-1)*180/Math.PI]
    project(target,images,frame,direction,grid,4,null,high)
    project(candidate,images,frame,direction,grid,4,null,collect)
    for(let j=0;j<low.depth.length;j++){
      if(high.depth[j]===-Infinity||low.depth[j]===-Infinity)continue
      const n=read(high.normal,j),cos=read(low.normal,j).dot(n)
      if(cos<.25)continue
      const e=(low.depth[j]-high.depth[j])/(frame.span*.03)
      const weight=cos/(1+e*e)
      if(sign[j]===-1)n.negate()
      samples++
      for(let k=3*j;k<3*j+3;k++){
        const row=vertices[xyz[k]],g=weight*weights[k]
        row.rhs.addScaledVector(n,g)
        row.self+=g*weights[k]
        for(let l=3*j;l<3*j+3;l++)if(l!==k){
          const q=vertices[xyz[l]]
          row.adj.set(q,(row.adj.get(q)??0)+g*weights[l])
        }
      }
    }
  }
  assert(samples>0,'Missing common surface between detail levels')
  // Projected Gauss-Seidel on the unit sphere. Keep unseen vertices
  // unchanged. Enforce the orientation of every incident triangle.
  const f=point()
  for(let i=0;i<10;i++)for(const r of unique){
    if(!r.self)continue
    f.copy(r.rhs).addScaledVector(r.n,.1*r.self+1)
    for(const [q,g] of r.adj)f.addScaledVector(q.norm,-g)
    if(f.dot(r.n)>0)r.norm.copy(f).normalize()
  }
  for(const [i,row] of vertices.entries())row.norm.toArray(shell.n,3*i)
  return {samples,views,...refitNormals(shell)}
}

// Looking across a convex patch, the projected area that can face the
// viewer with its shading normal turned away is proportional to 1−N·F.
// Weight by face area and keep a prior on the authored highlights.
// This also protects UV islands on broad faces from tiny adjacent slivers.
export function temperNormals(shell,strength){
  assert(Number.isFinite(strength)&&strength>0&&strength<1)
  const {p,n,i}=shell,{vertices,unique}=nodes(shell)
  const a=point(),b=point(),f=point()
  for(let k=0;k<i.length;k+=3){
    a.fromArray(p,3*i[k])
    f.fromArray(p,3*i[k+1]).sub(a).cross(b.fromArray(p,3*i[k+2]).sub(a))
    const area=f.length()
    assert(area>0,'Collapsed triangle')
    for(let j=k;j<k+3;j++){
      const row=vertices[i[j]]
      row.rhs.add(f)
      row.self+=area
    }
  }
  for(const row of unique)if(row.self){
    f.copy(row.n).multiplyScalar((1-strength)*row.self).addScaledVector(row.rhs,strength)
    if(f.dot(row.n)>0)row.norm.copy(f).normalize()
  }
  for(const [j,row] of vertices.entries())row.norm.toArray(n,3*j)
  return {strength,...refitNormals(shell)}
}
