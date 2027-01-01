// Tree crowns can shelter a route. Rigid wood, roots and low branches
// cannot occupy its walking volume. Share one test between casting and
// delivery, independent of which way a tree must turn to sit on the bed.
const rings=new WeakMap()
const unit=.2
function sections(model) {
  if(rings.has(model))return rings.get(model)
  const bands=new Map()
  for(const {attributes,indices} of model.parts){
    const p=attributes.POSITION
    for(let i=0;i<indices.length;i+=3){
      const a=indices[i]*3,b=indices[i+1]*3,c=indices[i+2]*3
      const high=Math.floor(Math.max(p[a+1],p[b+1],p[c+1])/unit)
      const low=Math.floor(Math.min(p[a+1],p[b+1],p[c+1])/unit)
      const r=Math.sqrt(Math.max(p[a]**2+p[a+2]**2,p[b]**2+p[b+2]**2,p[c]**2+p[c+2]**2))
      for(let j=low;j<=high;j++)if(!(bands.get(j)>=r))bands.set(j,r)
    }
  }
  rings.set(model,bands)
  return bands
}

export function crossSection(source,p) {
  const spec=source.registry[p.asset],scale=p.scale[1]
  if(!spec?.radius&&!spec?.canopy)return
  const mesh=source.models?.[spec.levels?.[0]?.name]
  if(!mesh?.parts?.length)return
  const bands=sections(mesh)
  return (bottom,top)=>{
    let radius=0
    const a=Math.floor((bottom-p.y)/(unit*scale)),b=Math.floor((top-p.y)/(unit*scale))
    for(let i=a;i<=b;i++)radius=Math.max(radius,bands.get(i)??0)
    return radius*scale
  }
}

export function intersects(p,x,z,r) {
  const dx=x-p.x,dz=z-p.z
  return Math.abs(dx*p.cos-dz*p.sin)<p.w+r && Math.abs(dx*p.sin+dz*p.cos)<p.d+r
}

export function encroaches(clear,plant,stem,profile) {
  const {x,z}=plant
  return clear.find(box=>{
    if(intersects(box,x,z,stem))return true
    if(!box.walk||!profile)return false
    const r=profile(...box.walk)
    return r>0&&intersects(box,x,z,r)
  })
}
