// Relations between placements use distances to real footprints. A log
// can attract a seedling at either end even if its owner page is far away.
import assert from 'node:assert/strict'
import {clamp} from './math.mjs'

const identifier=s=>typeof s==='string'&&/^[a-z][a-z0-9-]{0,62}$/.test(s)
export function relation(near,face){
  if(near===undefined){
    assert(face!=='parent','Facing a parent requires a near rule')
    return
  }
  assert(near&&Object.keys(near).every(k=>['family','layer','range'].includes(k))&&
    ((near.layer===undefined&&identifier(near.family))||(near.family===undefined&&identifier(near.layer))),
    'Choose one earlier layer or a family of existing solids')
  const {range}=near
  assert(Array.isArray(range)&&range.length===2&&range.every(Number.isFinite)&&range[0]>=0&&range[1]>=range[0],
    'Give the nearest permitted clearance from the centre to a parent edge in metres')
  return near
}

export function nearestParent(solids,near){
  const sources=solids.filter(s=>near.layer?s.layer===near.layer:!s.layer&&s.asset?.startsWith(near.family+'-'))
  return nearestEdge(sources,near.range[1])
}

// Index the swept bounds, including the far end of logs rooted in another
// page. Both directed attraction and exclusions use the same distance.
export function nearestEdge(solids,max){
  const side=Math.max(4,max)
  const cells=new Map()
  const key=(x,z)=>Math.floor(x/side)+','+Math.floor(z/side)
  for(const s of solids){
    const {x,z,endX=x,endZ=z,radius}=s,r=radius+max
    assert([x,z,endX,endZ,r].every(Number.isFinite)&&r>0)
    for(let i=Math.floor((Math.min(x,endX)-r)/side);i<=Math.floor((Math.max(x,endX)+r)/side);i++)
      for(let j=Math.floor((Math.min(z,endZ)-r)/side);j<=Math.floor((Math.max(z,endZ)+r)/side);j++){
        const k=i+','+j
        if(!cells.has(k))cells.set(k,[])
        cells.get(k).push(s)
      }
  }
  return (x,z,source=false)=>{
    let best
    for(const s of cells.get(key(x,z))??[]){
      const dx=(s.endX??s.x)-s.x,dz=(s.endZ??s.z)-s.z
      const t=dx||dz?clamp(((x-s.x)*dx+(z-s.z)*dz)/(dx*dx+dz*dz)):0
      const a=s.x+t*dx,b=s.z+t*dz
      const distance=Math.hypot(a-x,b-z)-s.radius
      if(distance>max||best&&(distance>best.distance||distance===best.distance&&s.id>=best.id))continue
      best={id:s.id,distance,x:a,z:b,...(source?{source:s}:{})}
    }
    return best
  }
}
