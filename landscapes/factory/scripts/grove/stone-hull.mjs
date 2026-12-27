// A moving observer must collide with the physical rock at every detail
// level. Keep the compact offline envelope of the source around its root.
// The fitted proxy stays fixed even when the renderer changes LOD.
import assert from 'node:assert/strict'
import {nearestEdge} from './neighbours.mjs'
import {Euler,Matrix4,Vector3 as V} from 'three'
const round=n=>+n.toFixed(5)

export function supportVertices(parts){
  const vertices=[]
  for(const p of parts){
    assert(p.length>0&&p.length%3===0)
    for(let i=0;i<p.length;i+=3)vertices.push([Math.fround(p[i]),Math.fround(p[i+1]),Math.fround(p[i+2])])
  }
  const points=new Map()
  for(let i=0;i<24;i++)for(const h of [-.61,-.14,.08,.28,.59,1.15,2.1,6]){
    const a=2*Math.PI*i/24,x=Math.cos(a),z=Math.sin(a)
    let top=-Infinity,chosen
    for(const v of vertices){
      const f=x*v[0]+h*v[1]+z*v[2]
      if(f>top){top=f;chosen=v}
    }
    assert(chosen&&Number.isFinite(top))
    points.set(chosen.join('/'),chosen)
  }
  return [...points.values()]
}

// Find a small enclosing swept disc. The two opposite semicircles slide in
// from the extrema until further shortening would uncover a support point.
// Evaluate several radii too, so near-round shapes can use one cylinder.
export function swept(points,pad=.02){
  assert(points.length&&pad>0)
  let best,score=Infinity
  const projected=new Float64Array(2*points.length)
  for(let i=0;i<12;i++){
    const a=i*Math.PI/12,x=Math.cos(a),z=Math.sin(a)
    let lo=Infinity,hi=-Infinity,left=Infinity,right=-Infinity
    for(let j=0;j<points.length;j++){
      const p=points[j],u=x*p[0]+z*p[1],v=x*p[1]-z*p[0]
      left=Math.min(left,u);right=Math.max(right,u)
      lo=Math.min(lo,v);hi=Math.max(hi,v)
      projected[j*2]=u;projected[j*2+1]=v
    }
    if(right-left+.00001<hi-lo)continue
    const centre=(lo+hi)*.5
    for(const extra of [0,.072,.23]){
      const r=(hi-lo)*(.5+extra)
      let start=Infinity,end=-Infinity
      for(let j=0;j<projected.length;j+=2){
        const u=projected[j],d=projected[j+1]-centre
        const reach=Math.sqrt(Math.max(0,r*r-d*d))
        start=Math.min(start,u+reach);end=Math.max(end,u-reach)
      }
      const radius=r+pad,length=Math.max(end-start,0)
      const area=Math.PI*radius*radius+2*radius*length
      if(area>=score)continue
      const origin=length>.001?start:(start+end)*.5
      score=area
      best={x:x*origin-z*centre,z:z*origin+x*centre,radius,
        ...(length>.001?{endX:x*end-z*centre,endZ:z*end+x*centre}:{})}
    }
  }
  return best
}

// Convert the same ZXY transforms as the page, the rigid Thrum bridge
// (uniform scale) and the yaw-only decor batch. All game clients use one
// collision decision. Keep the original root as its tile ownership key.
export function clastBody(p,hull,ground,stepHeight=.23){
  const uniform=Math.cbrt(p.scale[0]*p.scale[1]*p.scale[2])
  const poses=[[p.scale,p.tilt],[[uniform,uniform,uniform],p.tilt],[[uniform,uniform,uniform],[0,0]]]
  const points=[],q=new V(),threshold=Math.max(0,stepHeight-.038)
  let top=-Infinity
  for(const [scale,[tilt,roll]] of poses){
    const m=new Matrix4().makeRotationFromEuler(new Euler(tilt,p.yaw,roll,'ZXY')).scale(new V(...scale))
    for(const v of hull){
      q.fromArray(v).applyMatrix4(m)
      const h=q.y+p.y-ground(q.x+p.x,q.z+p.z)
      top=Math.max(top,h)
      if(h>=threshold)points.push([q.x,q.z])
    }
  }
  // Avoid an impassable obstacle around a stone the player can step on.
  // Retain a small margin for errors between the hull and the fine floor.
  if(!points.length||top<stepHeight-.012)return
  const body=swept(points,.015+.015*uniform)
  const {id,asset,x,z}=p
  return {id,asset,root:[x,z],x:round(x+body.x),z:round(z+body.z),radius:round(body.radius),
    ...('endX' in body?{endX:round(x+body.endX),endZ:round(z+body.endZ)}:{})}
}


// Settle on the exposed horizontal section of the neighbouring stones.
// The loose material at the toe can key into another piece but two cores
// cannot occupy the same space. Work in a world-space index so a tile
// boundary never resets competition.
export function clastPacking(registry){
  const grid=new Map(),cell=4,key=n=>Math.floor(n/cell)
  function shape(p){
    const c=Math.cos(p.yaw),s=Math.sin(p.yaw)
    const [sx,sy,sz]=p.scale,k=Math.cbrt(sx*sy*sz)
    const hull=registry[p.asset].hull
    let extent=0
    const points=hull.map(([u,,v])=>{
      const a=sx*u,b=sz*v
      extent=Math.max(extent,Math.hypot(a,b),k*Math.hypot(u,v))
      return [c*a+s*b,c*b-s*a,k*(c*u+s*v),k*(c*v-s*u)]
    })
    return {x:p.x,z:p.z,extent,width:(x,z)=>{
      let span=0
      for(const [a,b,u,v] of points)span=Math.max(span,x*a+z*b,x*u+z*v)
      return span
    }}
  }
  function visit({x,z,extent},fn){
    for(let i=key(x-extent);i<=key(x+extent);i++)
      for(let j=key(z-extent);j<=key(z+extent);j++)fn(i+','+j)
  }
  return p=>{
    if(!registry[p.asset]?.hull)return 1
    const stone=shape(p),seen=new Set()
    let fit=1
    visit(stone,k=>{
      for(const old of grid.get(k)??[]){
        if(seen.has(old))continue
        seen.add(old)
        const x=old.x-p.x,z=old.z-p.z,d=Math.hypot(x,z)
        if(d>stone.extent+old.extent)continue
        if(d<.0001){fit=0;continue}
        const own=stone.width(x/d,z/d),other=old.width(-x/d,-z/d)
        // Allow a thin interlocked seam and overlap below ground.
        fit=Math.min(fit,(d/.855-other*old.fit)/Math.max(.0001,own))
      }
    })
    if(fit<.24||p.scale[0]*fit<.041)return 0
    stone.fit=fit
    stone.extent*=fit
    visit(stone,k=>{
      if(!grid.has(k))grid.set(k,[])
      grid.get(k).push(stone)
    })
    return fit
  }
}

// Only recent debris yields to the canopy. A rock's visible reach
// includes pitch, roll, anisotropic scale and the uniform variants used by
// adapters. Reserve its rotation-independent bound before tilting on the
// refined ground, and give the root flare a little room. Fine gravel can
// still collect around a trunk.
export function stemClearance(solids,registry){
  const woody=solids.filter(p=>registry[p.asset]?.canopy||/^(maple|stump)-/.test(p.asset))
    .map(p=>({...p,radius:p.radius+Math.min(.18,.034+.24*p.radius)}))
  const reach=new Map()
  for(const [id,e] of Object.entries(registry))if(id.startsWith('rock-')&&e.hull)
    reach.set(id,e.hull.reduce((r,v)=>Math.max(r,Math.hypot(...v)),0))
  const nearest=nearestEdge(woody,4)
  return p=>{
    const size=reach.get(p.asset)
    if(!size)return 1
    const scale=Math.max(...p.scale)
    if(scale<.065)return 1
    const r=scale*size
    const q=nearest(p.x,p.z)
    if(!q||q.distance>=r+.038)return 1
    return Math.max(0,(q.distance-.038)/r)
  }
}
