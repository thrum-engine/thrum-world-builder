// A reserved run consists of swept circles between consecutive posts.
// Gaps and the spaces between free-standing poles are genuinely open.
import {section} from '../world/terrain.mjs'
import {distanceTo} from '../world/habitat.mjs'

export function touches(a,b){
  const {x,z,endX=x,endZ=z}=a,{x:u,z:v}=b
  const point=x===endX&&z===endZ
  if(point)return b.endX==null?Math.hypot(u-x,v-z)<a.radius+b.radius:distanceTo(b,x,z)<a.radius
  if(b.endX==null)return distanceTo(a,u,v)<b.radius
  if(distanceTo(a,u,v)<b.radius||distanceTo(a,b.endX,b.endZ)<b.radius||
    distanceTo(b,x,z)<a.radius||distanceTo(b,endX,endZ)<a.radius)return true
  const dx=endX-x,dz=endZ-z,du=b.endX-u,dv=b.endZ-v
  const det=dx*dv-dz*du
  if(!det)return false
  const s=((u-x)*dv-(v-z)*du)/det,t=((u-x)*dz-(v-z)*dx)/det
  return s>=0&&s<=1&&t>=0&&t<=1
}

// Keep the full sweep in the index, including a long rail whose owning
// page lies on the other side of a seam.
export function obstacleIndex(lines,ignore=(p,q)=>p.owner===q.owner){
  const bins=new Map(),cell=x=>Math.floor(x/8)
  function visit({x,z,endX=x,endZ=z,radius:r},fn){
    const right=cell(Math.max(x,endX)+r),bottom=cell(Math.max(z,endZ)+r)
    for(let i=cell(Math.min(x,endX)-r);i<=right;i++)for(let j=cell(Math.min(z,endZ)-r);j<=bottom;j++){
      const hit=fn(i+','+j)
      if(hit)return hit
    }
  }
  for(const f of lines)for(const p of f.bodies)visit(p,k=>{
    if(!bins.has(k))bins.set(k,[])
    bins.get(k).push(p)
  })
  return p=>visit(p,k=>{
    for(const q of bins.get(k)??[])if(!ignore(p,q)&&touches(p,q))return q.owner
  })
}

// Adjacent rails share a post. Every other pair must leave its full
// clearance, even when two stretches of the same line cross mid-span.
export function crossingSpan(bodies){
  const index=obstacleIndex([{bodies}],(p,q)=>p===q||
    p.endX===q.x&&p.endZ===q.z||q.endX===p.x&&q.endZ===p.z)
  return bodies.find(index)
}

// The original through-trail is a sampled curve, separate from the
// game's named paths. Match the same one-metre row knots as its profile.
export function lineConflict(world,design,p){
  return design.blocker(p)??trailConflict(world,p)
}
export function trailConflict(world,p){
  if(world.trail?.enabled===false||!world.trail)return
  const {z,endZ=z}=p
  const {origin:[,az],length}=world.grid
  const radius=world.trail.width/2,pad=radius+p.radius
  const lo=Math.max(0,Math.floor(Math.min(z,endZ)-az-pad))
  const hi=Math.min(length,Math.ceil(Math.max(z,endZ)-az+pad))
  let x=section(world,az+lo).path
  for(let i=lo;i<hi;i++){
    const endX=section(world,az+i+1).path
    if(touches(p,{x,z:az+i,endX,endZ:az+i+1,radius}))return 'trail'
    x=endX
  }
}
