// Reduce a closed, indexed mesh without treating split UVs as holes.
// Collapse only to an existing endpoint. Material islands are carried by
// face corners and never used to decide the connectivity of the surface.
import assert from 'node:assert/strict'
import {point} from './math.mjs'

// After simplification a shading normal inherited from the source can aim
// through the reduced surface. Keep it where possible. At a steep fold,
// constrain only the affected corners, splitting vertices before tangent bake.
export function refitNormals(surface){
  const {p,n,c,uv,wind,i:indices}=surface
  const face=point(),a=point(),b=point(),v=point(),q=point()
  const corners=Array.from({length:p.length/3},()=>[])
  let bends=0,splits=0
  for(let k=0;k<indices.length;k+=3){
    a.fromArray(p,indices[k]*3)
    face.subVectors(b.fromArray(p,indices[k+1]*3),a).cross(q.fromArray(p,indices[k+2]*3).sub(a)).normalize()
    assert(face.lengthSq()>.9,'Collapsed triangle')
    const normal=face.clone()
    for(let j=k;j<k+3;j++)corners[indices[j]].push({j,normal})
  }
  for(const [id,fan] of corners.entries()){
    if(!fan.length)continue
    v.fromArray(n,3*id)
    const dot=({normal})=>v.dot(normal)
    if(fan.every(c=>dot(c)>=.015))continue
    bends++
    // Alternate projections make the smallest corrections to soft fans.
    for(let pass=0;pass<12;pass++){
      let changed=false
      for(const corner of fan)if(dot(corner)<.025){
        v.addScaledVector(corner.normal,.03-dot(corner)).normalize()
        changed=true
      }
      if(!changed)break
    }
    const good=fan.filter(c=>dot(c)>=.01)
    if(!good.length)v.copy(fan[0].normal)
    v.toArray(n,3*id)
    for(const corner of fan){
      if(dot(corner)>=.01)continue
      // Only a corner whose geometric normal cannot join the fan gets a
      // separate normal. Position, UV, tint and motion remain bit-identical.
      q.copy(corner.normal)
      b.fromArray(n,3*id)
      if(b.dot(q)>-.8)q.add(b).normalize()
      indices[corner.j]=p.length/3
      for(const [array,size] of [[p,3],[uv,2],[c,4],[wind,4]])array.push(...array.slice(size*id,size*(id+1)))
      n.push(q.x,q.y,q.z)
      splits++
    }
  }
  return {bends,splits}
}
const uvDet=(a,b,c)=>(a[0]-c[0])*(b[1]-c[1])-(a[1]-c[1])*(b[0]-c[0])
const scratch=point()
function normal(a,b,c,to=point()){
  return to.subVectors(b,a).cross(scratch.subVectors(c,a))
}
function newVertex(p){
  return {p,faces:new Set(),sources:new Set(),q:new Float64Array(10),last:-1}
}
function record(v,n,d){
  const a=[n.x,n.y,n.z,d]
  let k=0
  for(let i=0;i<4;i++)for(let j=i;j<4;j++)v.q[k++]+=a[i]*a[j]*(i===j?1:2)
}
function cost(v,p,d,gradient,weight){
  const {x,y,z}=p,q=v.q
  const mse=x*(q[0]*x+q[1]*y+q[2]*z+q[3])+y*(q[4]*y+q[5]*z+q[6])+z*(q[7]*z+q[8])+q[9]
  const seam=v.sources.size>1
  const loss=Math.max(0,mse)+d*.011
  if(!gradient)return loss*(seam?3.5:1)
  // Moving one vertex changes signed volume by 1/6 of its displacement
  // dotted with the sum of the incident (unnormalized) face normals.
  // Count gains too. A bulge at the rim is as visible as a dent.
  const dv=gradient.x*(v.p.x-x)+gradient.y*(v.p.y-y)+gradient.z*(v.p.z-z)
  return (loss+weight*Math.abs(dv))*(seam?1.55:1)
}
// Some generators pack a sub-texel face onto a line. Keep its local
// footprint but open the triangle by a fraction of a texel for tangents.
function unwrap(uvs){
  if(Math.abs(uvDet(...uvs))>1e-12)return uvs
  const out=uvs.map(q=>q.slice()),d=.00024
  let k=0,longest=0
  for(let j=0;j<3;j++){
    const a=out[j],b=out[(j+1)%3]
    const len=Math.hypot(a[0]-b[0],a[1]-b[1])
    if(len>longest){k=j;longest=len}
  }
  const a=out[k],b=out[(k+1)%3],c=out[(k+2)%3]
  if(longest<1e-7){
    b[0]=a[0]+(a[0]<.5?d:-d);c[1]=a[1]+(a[1]<.5?d:-d)
  }else{
    const x=(a[1]-b[1])*d/longest,y=(b[0]-a[0])*d/longest
    const s=c[0]+x>1||c[0]+x<0||c[1]+y>1||c[1]+y<0?-1:1
    c[0]+=s*x;c[1]+=s*y
  }
  return out
}
// A chart can face forward yet be stretched into a line by a reduction.
// Use the ratio of the two singular values of d(position) / d(uv).
// Testing the normalized trace against k + 1/k avoids a second square root.
function chartFits(p,q,r,a,b,c,det,limit){
  const x=q.x-p.x,y=q.y-p.y,z=q.z-p.z
  const i=r.x-p.x,j=r.y-p.y,k=r.z-p.z
  const s=b[0]-a[0],t=b[1]-a[1],u=c[0]-a[0],v=c[1]-a[1]
  const sq=(a,b,c)=>a*a+b*b+c*c
  const trace=sq(x*v-i*t,y*v-j*t,z*v-k*t)+sq(i*s-x*u,j*s-y*u,k*s-z*u)
  return trace<=(limit+1/limit)*Math.abs(det)*Math.sqrt(sq(y*k-z*j,z*i-x*k,x*j-y*i))
}
export function* reducedShell(pos,uv,indices,budgets,{maxStretch=0,radial=false,conserveVolume=false,charts,profileWeight=0}={}){
  const preserveChart=maxStretch>0
  assert(!preserveChart||maxStretch>=1)
  const coords=[],weld=new Map(),vertices=[],ids=[]
  for(let i=0;i<pos.length/3;i++){
    const p=point().fromArray(pos,3*i),key=p.toArray().join('/')
    if(!weld.has(key))weld.set(key,vertices.push(newVertex(p))-1)
    const v=weld.get(key)
    vertices[v].sources.add(i)
    ids.push(v);coords.push([uv[i*2],uv[2*i+1]])
  }
  // A chart corner can have two source indices when only the normal
  // is split. Keep the same UV identity on both sides for contraction.
  const key=[]
  if(preserveChart)for(const v of vertices){
    const same=new Map()
    for(const i of v.sources){
      // Identical UVs in different paints still straddle a material seam.
      const xy=coords[i].join('/')+(charts?'/'+charts[i]:'')
      if(!same.has(xy))same.set(xy,i)
      key[i]=same.get(xy)
    }
  }
  const faces=new Set()
  for(let i=0;i<indices.length;i+=3){
    const t=[indices[i],indices[i+1],indices[i+2]],v=t.map(a=>ids[a])
    const [a,b,c]=v.map(j=>vertices[j].p),n=normal(a,b,c)
    assert(n.lengthSq()>1e-22,'Repair the source mesh before reduction')
    n.normalize()
    const f={v,t:preserveChart?t.map(i=>key[i]):t,n}
    faces.add(f)
    for(const j of v){
      vertices[j].faces.add(f)
      record(vertices[j],n,-n.dot(a))
    }
  }
  const check=point()
  function collapse(i,j,tick){
    const a=vertices[i],b=vertices[j]
    if(a.last===tick||b.last===tick)return false
    const linked=new Set(),other=new Set(),bridge=[]
    for(const f of a.faces){
      for(const id of f.v)linked.add(id)
      if(f.v.includes(j)){bridge.push(f);continue}
      const u=f.v.indexOf(i),p=vertices[f.v[(u+1)%3]].p,q=vertices[f.v[(u+2)%3]].p
      normal(b.p,p,q,check)
      const len=check.lengthSq()
      if(len<1e-20||check.dot(f.n)<.26*Math.sqrt(len))return false
      if(radial&&check.dot(b.p)<=1e-5*Math.sqrt(len))return false
    }
    if(bridge.length!==2)return false
    for(const f of b.faces)for(const id of f.v)if(id!==i&&id!==j&&linked.has(id))other.add(id)
    if(other.size!==2)return false
    // A link condition prevents folds. Keep at least a three-face fan.
    if(a.faces.size+b.faces.size<7||a.faces.size+b.faces.size>28)return false
    const pairs=new Map()
    for(const f of bridge){
      const from=f.t[f.v.indexOf(i)],to=f.t[f.v.indexOf(j)]
      pairs.set(from,pairs.has(from)&&pairs.get(from)!==to?null:to)
    }
    // For a continuous unwrap, keep every surviving corner on the
    // target endpoint and reject moves across a seam or a chart fold.
    if(preserveChart)for(const f of a.faces){
      if(f.v.includes(j))continue
      const k=f.v.indexOf(i),idx=f.t[k],to=pairs.get(idx)
      if(to==null)return false
      const p=coords[f.t[(k+1)%3]],q=coords[f.t[(k+2)%3]]
      const area=uvDet(coords[to],p,q)
      if(Math.abs(area)<1e-10||area*uvDet(coords[idx],p,q)<=1e-23)return false
      if(!chartFits(b.p,vertices[f.v[(k+1)%3]].p,vertices[f.v[(k+2)%3]].p,coords[to],p,q,area,maxStretch))return false
    }
    for(const f of bridge){
      faces.delete(f)
      for(const v of f.v)vertices[v].faces.delete(f)
    }
    for(const f of a.faces){
      const k=f.v.indexOf(i),idx=f.t[k],to=pairs.get(idx)
      if(to!=null){
        const p=coords[f.t[(k+1)%3]],q=coords[f.t[(k+2)%3]]
        if(uvDet(coords[to],p,q)*uvDet(coords[idx],p,q)>1e-23)f.t[k]=to
      }
      f.v[k]=j
      b.faces.add(f)
      normal(vertices[f.v[0]].p,vertices[f.v[1]].p,vertices[f.v[2]].p,f.n).normalize()
    }
    for(let k=0;k<10;k++)b.q[k]+=a.q[k]
    a.last=b.last=tick
    a.faces.clear()
    return true
  }
  // Match units across differently sized specimens. These closed shells
  // are centred about the origin. A small batch bounds how long a score
  // can survive after neighbouring surfaces have changed.
  const gradients=conserveVolume?vertices.map(()=>point()):null
  const weight=conserveVolume?48/Math.sqrt(vertices.reduce((v,p)=>Math.max(v,p.p.lengthSq()),0)):0
  let tick=0
  for(const target of budgets){
    while(faces.size>target){
      tick++
      const options=[]
      if(gradients){
        for(const v of gradients)v.set(0,0,0)
        for(const {v:[i,j,k]} of faces){
          normal(vertices[i].p,vertices[j].p,vertices[k].p,check)
          gradients[i].add(check);gradients[j].add(check);gradients[k].add(check)
        }
      }
      for(const f of faces)for(let k=0;k<3;k++){
        // Each closed undirected edge contributes exactly once.
        const i=f.v[k],j=f.v[(k+1)%3]
        if(i>j)continue
        // A long thin object can lose most of its end-on silhouette
        // for very little displacement. Local X runs along its length.
        const a=vertices[i],b=vertices[j],offset=a.p.distanceToSquared(b.p)
        const d=offset+profileWeight*((a.p.y-b.p.y)**2+(a.p.z-b.p.z)**2)
        const x=cost(a,b.p,d,gradients?.[i],weight),y=cost(b,a.p,d,gradients?.[j],weight)
        options.push(x<y?{from:i,to:j,c:x}:{from:j,to:i,c:y})
      }
      options.sort((a,b)=>a.c-b.c||a.from-b.from||a.to-b.to)
      const start=faces.size
      for(const e of options){
        if(faces.size<=target||gradients&&faces.size<=start*.95)break
        collapse(e.from,e.to,tick)
      }
      if(start===faces.size)break
    }
    // Snapshot one tier. Retain the selected endpoint's original normal.
    const corners=[],points=[],map=new Map()
    let repaired=0
    for(const f of faces){
      const uvs=f.t.map(id=>coords[id]),atlas=unwrap(uvs)
      if(uvs!==atlas)repaired++
      for(let k=0;k<3;k++){
        const id=f.v[k],key=id*ids.length+f.t[k]
        const existing=uvs===atlas?map.get(key):undefined
        if(existing!=null)corners.push(existing)
        else{
          if(uvs===atlas)map.set(key,points.length)
          const vertex=vertices[id]
          corners.push(points.push({p:vertex.p,source:vertex.sources.values().next().value,uv:atlas[k],
            ...(charts?{chart:charts[f.t[k]],corner:f.t[k]}:{})})-1)
        }
      }
    }
    yield {points,corners,repaired,target}
  }
}
