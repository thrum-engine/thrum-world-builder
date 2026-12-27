// Shared authoring and preview rules. All lengths are metres.
export const cellSize=20
export const key=(x,z)=>Math.floor(x/cellSize)+'_'+Math.floor(z/cellSize)
export function wanted(tiles,x,z,dx,dz,held){
  // Read ahead eight metres. A larger retention radius prevents reversal churn.
  const result=[]
  for(const name of tiles){
    const [i,j]=name.split('_').map(Number)
    const range=(x,z)=>Math.hypot(Math.max(0,Math.abs((i+.5)*cellSize-x)-cellSize/2),
                                  Math.max(0,Math.abs((j+.5)*cellSize-z)-cellSize/2))
    const distance=range(x,z)
    if(distance<24 || range(x+dx*8,z+dz*8)<24 || (held.has(name)&&distance<34))
      result.push({name,distance})
  }
  return result.sort((a,b)=>a.distance-b.distance)
}
export function tier(distance,previous){
  if(distance<(previous==='near'?14:11))return 'near'
  if(distance<(previous?23:21))return 'mid'
  return 'hidden'
}
export function distanceTo(p,x,z){
  const u=p.endX-p.x,v=p.endZ-p.z
  const t=u||v?Math.max(0,Math.min(1,((x-p.x)*u+(z-p.z)*v)/(u*u+v*v))):0
  return Math.hypot(x-p.x-t*u,z-p.z-t*v)-p.radius
}
// Substeps are bounded by the walker's radius, independent of the display rate.
export function walk(x,z,dx,dz,allowed){
  const n=Math.max(1,Math.ceil(Math.hypot(dx,dz)/.1))
  for(let i=0;i<n;i++){
    const a=x+dx/n,b=z+dz/n
    if(allowed(a,z,x,z))x=a
    if(allowed(x,b,x,z))z=b
  }
  return {x,z}
}

export const keyForStem=(x,z)=>Math.floor(x/4)+','+Math.floor(z/4)

export function collisionRule(manifest,ground,cleared,stemSolids,player={}){
  const {radius=.24,wadingDepth=.36,stepHeight=.23}=player
  return function allowed(x,z,fromX,fromZ){
    const y=ground(x,z)
    if(manifest.enabled!==false&&y+z*manifest.fall-(manifest.datum??0)< -wadingDepth)return false
    if(Math.abs(y-ground(fromX,fromZ))>stepHeight+1e-6)return false
    for(const p of manifest.solids){
      if(cleared.has(p.id))continue
      const d=distanceTo(p,x,z)
      if(d<radius&&d<distanceTo(p,fromX,fromZ))return false
    }
    for(const p of stemSolids.get(keyForStem(x,z))||[]){
      const d=Math.hypot(x-p.x,z-p.z)
      if(d<p.radius+radius&&d<Math.hypot(fromX-p.x,fromZ-p.z))return false
    }
    return true
  }
}
