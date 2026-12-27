// Inspect final indexed positions, including edges split by material and UV seams.
// Cards, tubes rooted inside other parts and closed shells have different contracts.
import assert from 'node:assert/strict'
import {point} from './math.mjs'

export function topology(model){
  const vertices=new Map(),edges=new Map(),weight=[],parent=[]
  let triangles=0,degenerate=0,inconsistentWind=0,split=0,uvZero=0
  const materials={}
  function root(i){
    while(parent[i]!==i){parent[i]=parent[parent[i]];i=parent[i]}
    return i
  }
  function edge(i,j){
    const from=root(i),to=root(j)
    if(from!==to)parent[to]=from
    if(i===j)return
    const code=Math.min(i,j)*0x1000000+Math.max(i,j)
    const value=edges.get(code)||0
    // Total appearances in the high field, reversed in the low one.
    edges.set(code,value+4096+(i>j?1:0))
  }
  const q=point(),a=point(),b=point(),normal=point()
  // Edge incidence alone cannot detect an inside-out isolated leaf. Check
  // shading normals against oriented area before any renderer culls it.
  let inverted=0,opposing=0,area=0,invertedArea=0
  const byMaterial={}
  for(const {material,attributes,indices} of model.parts){
    const {POSITION:p,TEXCOORD_0:uv,NORMAL:n,_WIND:w}=attributes
    const ids=[]
    assert(p.length/3<0x1000000&&n.length===p.length)
    for(let i=0;i<p.length/3;i++){
      q.fromArray(p,3*i)
      assert(Number.isFinite(q.lengthSq())&&Math.abs(a.fromArray(n,3*i).lengthSq()-1)<.001,model.name+' position or normal')
      const key=q.x+'/'+q.y+'/'+q.z
      const wind=w?w[4*i]*16777216+w[4*i+1]*65536+w[4*i+2]*256+((w[4*i+1]||w[4*i+2])?w[4*i+3]:0):0
      let index=vertices.get(key)
      if(index===undefined){
        index=vertices.size;vertices.set(key,index);parent.push(index);weight.push(wind)
      }else{
        split++
        if(weight[index]!==wind)inconsistentWind++
      }
      ids.push(index)
    }
    for(let i=0;i<indices.length;i+=3){
      const x=indices[i],y=indices[i+1],z=indices[i+2]
      assert(ids[x]!=null&&ids[y]!=null&&ids[z]!=null)
      edge(ids[x],ids[y]);edge(ids[y],ids[z]);edge(ids[z],ids[x])
      q.fromArray(p,3*z)
      const face=a.fromArray(p,3*x).sub(q).cross(b.fromArray(p,3*y).sub(q))
      const weight=face.length()
      if(weight<1e-11)degenerate++
      else{
        const agreement=face.dot(normal.fromArray(n,3*x))+face.dot(normal.fromArray(n,3*y))+face.dot(normal.fromArray(n,3*z))
        area+=weight
        if(agreement<0)opposing++
        if(agreement< -1.5*weight){
          inverted++
          invertedArea+=weight
          byMaterial[material]=(byMaterial[material]??0)+1
        }
      }
      const u=uv[2*z],v=uv[2*z+1]
      const det=(uv[2*x]-u)*(uv[2*y+1]-v)-(uv[2*y]-u)*(uv[2*x+1]-v)
      if(Math.abs(det)<1e-14)uvZero++
    }
    triangles+=indices.length/3
    materials[material]=(materials[material]||0)+indices.length/3
  }
  let boundary=0,misoriented=0,nonManifold=0
  for(const value of edges.values()){
    const n=Math.floor(value/4096)
    if(n===1)boundary++
    if(n>2)nonManifold++
    if(n===2&&value%4096!==1)misoriented++
  }
  const result={triangles,materials,points:vertices.size,split,components:new Set(parent.map(root)).size,
    boundary,misoriented,nonManifold,degenerate,uvZero,inconsistentWind,
    shading:{inverted,opposing,invertedFraction:area?invertedArea/area:0,byMaterial}}
  if(model.tags?.closed){
    assert(!boundary&&!misoriented&&!nonManifold&&!degenerate&&!inconsistentWind&&!uvZero,
      model.name+' has unsealed joins '+JSON.stringify(result))
  }
  if(model.tags?.shells!=null){
    assert(result.components===model.tags.shells&&!boundary&&!misoriented&&!nonManifold&&!degenerate&&
      !inconsistentWind&&!uvZero,model.name+' must stay sealed '+JSON.stringify(result))
  }
  return result
}

// Singular-value ratio of the UV-to-surface map. The ratio is independent
// of scene scale and texel density. Supply relative map dimensions for
// non-square atlases. Ribbons and stems can legitimately be anisotropic,
// so report the worst location for review instead of failing all materials.
export function textureStretch({attributes,indices,material},width=1,height=1){
  const {POSITION:p,TEXCOORD_0:uv}=attributes
  if(!uv||!indices?.length)return null
  let peak=0,worst=null,area=0,stretched=0
  const a=point(),b=point(),c=point(),u=point(),v=point(),normal=point()
  const bands=new Float64Array(97)
  for(let i=0;i<indices.length;i+=3){
    const l=indices[i],m=indices[i+1],n=indices[i+2]
    c.fromArray(p,3*l)
    a.fromArray(p,3*m).sub(c);b.fromArray(p,3*n).sub(c)
    const size=normal.crossVectors(a,b).length()
    const du=(uv[2*m]-uv[2*l])*width,dv=(uv[2*m+1]-uv[2*l+1])*height
    const eu=(uv[2*n]-uv[2*l])*width,ev=(uv[2*n+1]-uv[2*l+1])*height
    const det=Math.abs(du*ev-dv*eu)
    if(det<=1.e-14||size<1.e-13)continue
    u.copy(a).multiplyScalar(ev).addScaledVector(b,-dv)
    v.copy(b).multiplyScalar(du).addScaledVector(a,-eu)
    const x=u.lengthSq(),y=v.lengthSq(),xy=u.dot(v)
    const k=(x+y+Math.hypot(x-y,2*xy))/(2*size*det)
    assert(Number.isFinite(k),'Invalid texture coordinates at '+material+' triangle '+i/3)
    area+=size
    if(k>8)stretched+=size
    bands[clampIndex(k)]+=size
    if(k>peak){
      peak=k
      worst={triangle:i/3,point:c.addScaledVector(a,1/3).addScaledVector(b,1/3).toArray(),
        normal:normal.normalize().toArray(),width:Math.sqrt(size)*4}
    }
  }
  if(!worst)return null
  let mass=0,q=0
  for(;q<bands.length;q++){mass+=bands[q];if(mass>=.95*area)break}
  return {material,peak,p95Bound:q===96?peak:Math.min(peak,2**(q/8)),fractionAbove8:stretched/area,worst}
}
function clampIndex(r){return Math.min(96,Math.max(0,Math.ceil(Math.log2(r)*8)))}

