// Audit the delivered triangles independently of the generator's collision proxy.
// For a non-coplanar triangle pair the intersection is a line segment.
// Sampling both ends alone misses a rod crossing the opaque interior of a
// cutout, so also check the span at up to half a texel intervals.
import {Vector3,Ray,Triangle} from 'three'
import assert from 'node:assert/strict'

const rest={count:21,base:1,tip:19}
const shapes={willow:{...rest,stem:'cane'},salal:{...rest,stem:'cane'},maple:{count:15,base:4,tip:13,stem:'cane'}}
function box(vertices){
  const lo=vertices[0].clone(),hi=lo.clone()
  for(const p of vertices){lo.min(p);hi.max(p)}
  return {lo,hi}
}
function triangle(positions,indices,i){
  return [positions[indices[i]],positions[indices[i+1]],positions[indices[i+2]]]
}
function positions(part){
  const src=part.attributes.POSITION
  return Array.from({length:src.length/3},(_,i)=>new Vector3().fromArray(src,i*3))
}
function overlap(a,b){
  return a.lo.x<=b.hi.x&&a.lo.y<=b.hi.y&&a.lo.z<=b.hi.z&&a.hi.x>=b.lo.x&&a.hi.y>=b.lo.y&&a.hi.z>=b.lo.z
}
function cells({lo,hi},add){
  const index=x=>Math.floor(x/.064)
  for(let i=index(lo.x);i<=index(hi.x);i++)
    for(let j=index(lo.y);j<=index(hi.y);j++)
      for(let k=index(lo.z);k<=index(hi.z);k++)add(i+2048*(j+2048*k))
}
function wood(part){
  const p=positions(part),grid=new Map()
  for(let i=0;i<part.indices.length;i+=3){
    const t=triangle(p,part.indices,i),row={i,t,...box(t)}
    cells(row,k=>{
      if(!grid.has(k))grid.set(k,[])
      grid.get(k).push(row)
    })
  }
  return grid
}
function edges(tri,other,out){
  const r=new Ray()
  for(let i=0;i<3;i++){
    r.origin.copy(tri[i])
    r.direction.subVectors(tri[(i+1)%3],tri[i])
    const lengthSq=r.direction.lengthSq()
    r.direction.normalize()
    const hit=r.intersectTriangle(...other,false,new Vector3())
    if(hit&&hit.distanceToSquared(r.origin)<=lengthSq+1e-14)out.push(hit)
  }
}
function uvAt(t,uv,hit){
  const w=Triangle.getBarycoord(hit,...t,new Vector3())
  return [0,1].map(i=>uv[i]*w.x+uv[i+2]*w.y+uv[i+4]*w.z)
}
const pixel=(n,w)=>Math.floor((n-Math.floor(n))*w)
export function pierce(t,uv,b,alpha,anchor,radius){
  const hits=[]
  edges(t,b,hits);edges(b,t,hits)
  if(!hits.length)return null
  const p=hits[0],q=hits.reduce((a,x)=>x.distanceToSquared(p)>a.distanceToSquared(p)?x:a)
  const {data,info:{width,height}}=alpha
  const [u,v]=uvAt(t,uv,p),[s,z]=uvAt(t,uv,q)
  const steps=Math.max(1,Math.ceil(2*Math.hypot((u-s)*width,(v-z)*height)))
  for(let j=0;j<=steps;j++){
    const f=j/steps
    if(data[pixel(u+f*(s-u),width)+pixel(v+f*(z-v),height)*width]<128)continue
    const hit=p.clone().lerp(q,f)
    if(hit.distanceToSquared(anchor)>radius*radius)return hit
  }
  return null
}

// Connected blades occupy separate runs of vertices. Decode the runs
// from triangles, since a tightly curled blade may need more sections
// than a straight sibling. Neither draw order nor atlas row is an ID.
export function bladeSpans(size,indices){
  const reach=new Uint32Array(size)
  for(let i=0;i<indices.length;i+=3){
    const a=indices[i],b=indices[i+1],c=indices[i+2],lo=Math.min(a,b,c)
    assert(Math.max(a,b,c)<size,'Leaf index outside the vertex stream')
    reach[lo]=Math.max(reach[lo],a,b,c)
  }
  const spans=[]
  let end=-1
  for(let i=0;i<size;i++){
    if(i>end)spans.push({start:i,triangles:[]})
    end=Math.max(end,reach[i])
    if(i===end)spans.at(-1).length=1+i-spans.at(-1).start
  }
  const owner=new Uint32Array(size)
  for(let i=0;i<spans.length;i++){
    const {start,length}=spans[i]
    owner.fill(i,start,start+length)
  }
  for(let i=0;i<indices.length;i+=3)spans[owner[indices[i]]].triangles.push(i)
  return spans
}

export function bladeTest(parts,images){
  const blade=parts.find(p=>Object.hasOwn(shapes,p.material))
  if(!blade)return
  // Read both deployed grids. The fourth vertex lies on the first rib
  // only on the previous five-column maple. Some totals divide by both.
  const uv0=blade.attributes.TEXCOORD_0
  const legacy=blade.material==='maple'&&uv0[7]===uv0[1]
  const {count,base,tip,stem}=legacy?{count:20,base:7,tip:17,stem:'cane'}:shapes[blade.material]
  const branch=parts.find(p=>p.material===stem)??(blade.material==='salal'&&parts.find(p=>p.material==='blade'))
  if(!branch)return
  const alpha=images.get(blade.material)
  assert(alpha&&alpha.info.channels===1,'Expected a greyscale cutout')
  const p=positions(blade),{indices:I,attributes:{TEXCOORD_0:uv}}=blade
  const grid=wood(branch),spans=bladeSpans(p.length,I),total=spans.length
  for(const s of spans)assert(blade.material==='maple'?s.length===count:
    s.length>=6&&s.length<=count&&s.length%3===0,'Unrecognized leaf topology')
  function inspect(id,points,allow=.125){
    const {start,length,triangles}=spans[id]
    const end=blade.material==='maple'?tip:length-2
    const root=points[base],radius=root.distanceTo(points[end])*allow
    for(const i of triangles){
      const t=[points[I[i]-start],points[I[i+1]-start],points[I[i+2]-start]]
      const bounds=box(t),candidates=new Set()
      cells(bounds,k=>{for(const r of grid.get(k)??[])if(overlap(r,bounds))candidates.add(r)})
      if(!candidates.size)continue
      const coords=[0,1,2].flatMap(k=>[uv[2*I[i+k]],uv[2*I[i+k]+1]])
      for(const rod of candidates){
        const hit=pierce(t,coords,rod.t,alpha,root,radius)
        if(hit)return {leaf:id,triangle:i/3,wood:rod.i/3,point:hit.toArray()}
      }
    }
  }
  return {material:blade.material,total,base,tip,count,spans,points:id=>{
    const {start,length}=spans[id]
    return p.slice(start,start+length)
  },inspect}
}
export function crossings(parts,images){
  const audit=bladeTest(parts,images)
  if(!audit)return
  const {material,total,points,inspect}=audit,contacts=[]
  for(let id=0;id<total;id++){
    const row=inspect(id,points(id))
    if(row)contacts.push(row)
  }
  return {material,total,pierced:contacts.length,fraction:contacts.length/total,contacts}
}
export const crossingMethod='Static L0, wood through visible leaf. Both triangle edge directions, alpha ≥ 0.5 at up to half-texel spacing. One witness per affected leaf. Exclude a sphere of radius 1/8 base-to-tip distance at the insertion. Excludes contact between leaves, coplanar overlap and wind.'


// UV seams and separate closed shells do not imply detached geometry.
// Join shared vertices exactly, then join intersecting triangle pairs by
// sweeping their bounding boxes from left to right. Static opaque geometry
// only. A fully enclosed island or a grazing coplanar join needs review.
function partitionsOf(parts){
  const vertices=new Map(),parent=[],faces=[]
  function root(i){
    let r=i
    while(parent[r]!==r)r=parent[r]
    while(parent[i]!==i){const prev=parent[i];parent[i]=r;i=prev}
    return r
  }
  for(const part of parts){
    const p=positions(part),index=part.indices
    const keys=p.map(q=>{
      const key=q.toArray().join('/')
      if(vertices.has(key))return vertices.get(key)
      const id=parent.length
      vertices.set(key,id)
      parent.push(id)
      return id
    })
    for(let i=0;i<index.length;i+=3){
      const id=root(keys[index[i]])
      parent[root(keys[index[i+1]])]=id
      parent[root(keys[index[i+2]])]=id
      const tri=triangle(p,index,i)
      faces.push({id,tri,material:part.material,triangle:i/3,...box(tri)})
    }
  }
  const groups=new Map()
  for(const f of faces){
    const id=root(f.id)
    if(!groups.has(id))groups.set(id,{id,faces:[],lo:f.lo.clone(),hi:f.hi.clone()})
    const g=groups.get(id)
    g.faces.push(f);g.lo.min(f.lo);g.hi.max(f.hi)
  }
  const ordered=[...groups.values()].sort((a,b)=>a.lo.x-b.lo.x)
  return {ordered,root,parent,groups}
}
export function contactGraph(parts){
  const {ordered,root,parent,groups}=partitionsOf(parts)
  function hit(a,b){
    for(const f of a.faces){
      if(!overlap(f,b))continue
      for(const q of b.faces){
        if(!overlap(f,q))continue
        const hits=[]
        edges(f.tri,q.tri,hits)
        if(!hits.length)edges(q.tri,f.tri,hits)
        if(hits.length)return true
      }
    }
    return false
  }
  for(let i=0;i<ordered.length;i++){
    const a=ordered[i]
    for(let j=i+1;j<ordered.length&&ordered[j].lo.x<=a.hi.x;j++){
      const b=ordered[j]
      if(root(a.id)!==root(b.id)&&overlap(a,b)&&hit(a,b))parent[root(b.id)]=root(a.id)
    }
  }
  const partitions=new Map()
  for(const g of groups.values()){
    const id=root(g.id),f=g.faces[0]
    const row=partitions.get(id)??{pieces:0,triangles:0,material:f.material,triangle:f.triangle,point:f.tri[0].toArray()}
    row.low=Math.min(row.low??Infinity,g.lo.y)
    row.high=Math.max(row.high??-Infinity,g.hi.y)
    row.pieces++
    row.triangles+=g.faces.length
    partitions.set(id,row)
  }
  const result=[...partitions.values()].sort((a,b)=>b.triangles-a.triangles)
  return {pieces:groups.size,assemblies:result.length,separated:result.slice(1),unrooted:result.filter(r=>r.low>0)}
}

// A rosette is allowed to overlap inside the sheath. Report how far the
// leaves still intersect outside it. Measure on the finished triangles,
// independent of the growth constraints or the material's chart layout.
export function rosetteIntersections(parts){
  const {ordered}=partitionsOf(parts)
  const base=ordered.reduce((a,b)=>a.lo.y<b.lo.y?a:b)
  const leaves=ordered.filter(g=>g!==base)
  for(const g of leaves){
    let dist=0
    for(const f of g.faces)for(const p of f.tri)dist=Math.max(dist,p.lengthSq())
    g.reach=Math.sqrt(dist)
  }
  const crossings=[]
  for(let i=0;i<leaves.length;i++){
    const a=leaves[i]
    for(let j=i+1;j<leaves.length&&leaves[j].lo.x<=a.hi.x;j++){
      const b=leaves[j]
      if(!overlap(a,b))continue
      let far=null
      for(const f of a.faces){
        if(!overlap(f,b))continue
        for(const q of b.faces){
          if(!overlap(f,q))continue
          const hits=[]
          edges(f.tri,q.tri,hits)
          edges(q.tri,f.tri,hits)
          for(const p of hits)if(!far||p.lengthSq()>far.lengthSq())far=p
        }
      }
      if(far)crossings.push({triangle:[a.faces[0].triangle,b.faces[0].triangle],
        reach:far.length()/Math.min(a.reach,b.reach),at:far.toArray()})
    }
  }
  crossings.sort((a,b)=>b.reach-a.reach)
  return {leaves:leaves.length,crossings}
}

// Separate the intended fork contacts from one cap cutting into another.
// Recover components across UV and material splits on the delivered triangles.
// Test open intersection segments. Coplanar overlap and complete containment
// require a different check. Skip adjacent triangles in the same shell.
export function shellContacts(parts){
  const shells=[...partitionsOf(parts).groups.values()]
  const crosses=[],totals=new Map()
  const byX=(a,b)=>a.lo.x-b.lo.x
  for(const [shell,g] of shells.entries()){
    for(const f of g.faces)f.shell=shell
    crosses.push(...g.faces)
  }
  crosses.sort(byX)
  for(const [i,a] of crosses.entries()){
    for(let j=i+1;j<crosses.length&&crosses[j].lo.x<=a.hi.x;j++){
      const b=crosses[j]
      if(!overlap(a,b))continue
      if(a.shell===b.shell&&a.tri.some(x=>b.tri.some(y=>x.equals(y))))continue
      const hits=[]
      edges(a.tri,b.tri,hits)
      edges(b.tri,a.tri,hits)
      if(hits.length<2||!hits.some(p=>p.distanceToSquared(hits[0])>1e-14))continue
      const [u,v]=a.shell<b.shell||a.shell===b.shell&&a.material<=b.material?[a,b]:[b,a]
      const key=[u.shell,v.shell,u.material,v.material].join('/')
      const row=totals.get(key)??{shells:[u.shell,v.shell],materials:[u.material,v.material],
        triangles:[u.triangle,v.triangle],pairs:0,lo:hits[0].clone(),hi:hits[0].clone()}
      row.pairs++
      for(const p of hits){row.lo.min(p);row.hi.max(p)}
      totals.set(key,row)
    }
  }
  const joins=[...totals.values()].map(({lo,hi,...q})=>({...q,bounds:[lo.toArray(),hi.toArray()]}))
  return {bodies:shells.length,joins}
}

