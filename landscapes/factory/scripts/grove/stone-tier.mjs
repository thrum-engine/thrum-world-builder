import assert from 'node:assert/strict'
import {Model} from './mesh.mjs'
import {point} from './math.mjs'
import {reducedShell} from './reduce.mjs'

// Cut the painted specimen down from its finest shell. Keep each vertex
// on a real source sample and keep the unwrap, contact and crease coherent
// across both reductions. The full specimen owns placement and collision.
export function stoneTiers(specimen,budgets){
  // The larger slabs can shed most of their broad faces. Cobbles are
  // already lean. Save enough vertices to round their distant outline.
  const {variant,round}=specimen.tags
  // Keep the 23 m contour within 5% of the previous level, including
  // the slivers of the faceted stones in an oblique view.
  budgets??=variant>=6?[608,142]:round?[120,74]:[208,78]
  const [src]=specimen.parts(),output=[specimen]
  for(const {points,corners,repaired,target:budget} of reducedShell(src.p,src.uv,src.i,budgets,{maxStretch:5,radial:true,conserveVolume:true})){
    assert.equal(repaired,0)
    const level=output.length,mesh=new Model('rock-'+specimen.tags.variant+'-'+level)
    const m=mesh.part(src.material)
    for(const v of points){
      const j=v.source
      const n=point().fromArray(src.n,3*j)
      m.vertex(v.p,n,v.uv[0],v.uv[1],src.c.slice(4*j,4*j+3).map(u=>u/255))
    }
    m.i=corners
    const shading=fairCorners(m)
    mesh.tags={...specimen.tags,level,budget,shading}
    output.push(mesh)
  }
  return output
}
// The corner of a split chart must be constrained by the complete fan,
// including faces on the other side. Refit only where the retained
// master's normal would turn through a new facet.
function fairCorners(m){
  const fans=new Map(),vertices=[]
  for(let i=0;i<m.count;i++){
    const p=point().fromArray(m.p,3*i),key=p.toArray().join('/')
    if(!fans.has(key))fans.set(key,{p,normal:point().fromArray(m.n,3*i),indices:[],planes:[]})
    const fan=fans.get(key)
    fan.indices.push(i)
    vertices.push(fan)
  }
  for(let j=0;j<m.i.length;j+=3){
    const a=vertices[m.i[j]],b=vertices[m.i[j+1]],c=vertices[m.i[j+2]]
    const n=b.p.clone().sub(a.p).cross(c.p.clone().sub(a.p)).normalize()
    assert(n.dot(a.p)>0)
    for(const v of [a,b,c])v.planes.push(n)
  }
  let bends=0
  for(const {normal,indices,planes} of fans.values()){
    const n=normal.clone()
    for(let i=0;i<32;i++){
      let changed=false
      for(const f of planes){
        const d=f.dot(n)
        if(d<.19){n.addScaledVector(f,.21-d).normalize();changed=true}
      }
      if(!changed)break
    }
    assert(planes.every(f=>n.dot(f)>.17),'Rock normal folded through its incident faces')
    if(n.dot(normal)<.999999)bends++
    for(const j of indices)n.toArray(m.n,3*j)
  }
  return {bends,splits:0}
}

