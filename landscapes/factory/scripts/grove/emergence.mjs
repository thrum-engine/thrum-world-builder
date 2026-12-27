// Rooted patches can have many independent feet. At a drop in detail
// another vertex or an entire edge can move outside the near silhouette.
// Compile the stationary part of every stem once, in local space. The
// signature depends on those edges alone, independent of leaf shape.
import assert from 'node:assert/strict'
const rooted={
  salal:['cane','blade'],tuft:['culm','blade'],flower:['petal'],sorrel:['sorrel']
}
export function clusterBase(id,entry,models){
  const [kind,variant]=id.split('-'),solids=rooted[kind]
  if(!solids||kind==='tuft'&&Number(variant)<3)return
  const points=new Map(),edges=new Map()
  for(const tier of entry.levels){
    for(const {attributes,indices,material} of models[tier.name].parts){
      if(!solids.includes(material))continue
      const {POSITION:p,_WIND:w}=attributes
      assert(w&&w.length*3===p.length*4,'Missing attachment weights '+id)
      const names=[]
      for(let i=0,k=0;i<p.length;i+=3,k+=4){
        if(p[i+1]>=0||w[k]||w[k+1]||w[k+2])continue
        const xyz=[p[i]+0,p[i+1]+0,p[i+2]+0]
        const key=xyz.join('/')
        points.set(key,xyz)
        names[i/3]=key
      }
      for(let i=0;i<indices.length;i+=3)for(let k=0;k<3;k++){
        const a=names[indices[i+k]],b=names[indices[i+(k+1)%3]]
        if(!a||!b||a===b)continue
        const pair=a<b?[a,b]:[b,a]
        edges.set(pair.join(' '),pair)
      }
    }
  }
  assert(points.size&&edges.size,'Missing buried stems in '+id)
  const keys=[...points.keys()].sort(),order=new Map(keys.map((k,i)=>[k,i*3]))
  return {xyz:keys.flatMap(k=>points.get(k)),pairs:[...edges.keys()].sort().flatMap(k=>edges.get(k).map(v=>order.get(v)))}
}

const work=new WeakMap()
// y minus the 00–11 triangulation is linear until an edge crosses an x,
// z or x-z grid line. Reuse shared vertices between thin stems and UV
// seams. The scratch buffer belongs to a base, never to an instance.
export function clusterGap(base,p,grid,height){
  const {xyz,pairs}=base
  let v=work.get(base)
  if(!v){v=new Float64Array(xyz.length);work.set(base,v)}
  const [ox,oz]=grid.origin,h=grid.step
  const [rx,rz]=p.tilt,ry=p.yaw,[sx,sy,sz]=p.scale
  const ca=Math.cos(rx),sa=Math.sin(rx),cb=Math.cos(ry),sb=Math.sin(ry),cc=Math.cos(rz),sc=Math.sin(rz)
  let high=-Infinity
  for(let i=0;i<xyz.length;i+=3){
    const x=xyz[i]*sx,y=xyz[i+1]*sy,z=xyz[i+2]*sz
    const u=x*cb+z*sb,d=z*cb-x*sb,w=y*ca-d*sa
    const X=p.x+u*cc-w*sc,Y=p.y+w*cc+u*sc,Z=p.z+y*sa+d*ca
    v[i]=(X-ox)/h;v[i+1]=Y;v[i+2]=(Z-oz)/h
    high=Math.max(high,Y-height(X,Z))
  }
  for(let i=0;i<pairs.length;i+=2){
    const a=pairs[i],b=pairs[i+1]
    const x=v[a],z=v[a+2],X=v[b],Z=v[b+2]
    for(let k=0;k<3;k++){
      const lo=k===0?x:k===1?z:x-z,hi=k===0?X:k===1?Z:X-Z
      for(let n=Math.floor(Math.min(lo,hi))+1;n<Math.max(lo,hi);n++){
        const t=(n-lo)/(hi-lo)
        const floor=height(ox+h*(x+t*(X-x)),oz+h*(z+t*(Z-z)))
        high=Math.max(high,v[a+1]+t*(v[b+1]-v[a+1])-floor)
      }
    }
  }
  return high
}

