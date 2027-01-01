// Projected rest size in a 720-pixel-high perspective view. This is also the
// convention used by Thrum's wood/stand.rs and wood/detail.rs.
export const modelPixels=triangles=>Math.min(150,Math.max(20,Math.sqrt(.9*triangles)))
export const usefulMesh=(before,after)=>after>0&&4*after<=3*before

// Keep a sparse crown on reduced wood if most of the saving comes
// from branches. Bound the work against both of the authored meshes.
export function withCrown(first,leaves,next,thin){
  const mixed=next-thin+leaves
  if(thin>0&&thin<leaves&&thin<=next&&4*leaves<=first&&9*mixed<=5*first&&3*mixed<=4*next)return mixed
}

// Missing a foot is more conspicuous than losing a few twig tips. Compare
// every alternative with the original, in the same metres, as in wood/sources.rs.
export function fitsPlant(original,other){
  const h=original.height-original.low
  const width=other.crown/original.crown
  return h>0&&other.height>other.low&&Math.abs(original.low-other.low)<=.2*h&&
    Math.abs(original.height-other.height)<=.3*h&&width>=.6&&width<=1.4
}

export function plantShape([lo,hi],crown){
  return {low:lo[1],height:hi[1],crown:crown??Math.max(-lo[0],hi[0],-lo[2],hi[2])}
}

// Measure the actual reach about the foot. The farthest vertex need not
// be on either axis. The engine performs this same measurement on upload.
export function plantReach(parts){
  let r2=0
  for(const {attributes:{POSITION:p}} of parts)
    for(let i=0;i<p.length;i+=3)r2=Math.max(r2,p[i]**2+p[i+2]**2)
  return Math.sqrt(r2)
}

// Measured once on the decoded geometry, never on a placement or frame.
// Match the branching crowns in thrum-asset-gpu's load/model.rs. Pure
// fronds, custom cutoffs and replacement textures keep their own masks.
export function canopy(parts,materials){
  let total=0,solid=0,largest=0,leaf
  for(const {name,geometry} of parts){
    const m=materials[name],count=geometry.index?.count
    if(!count||!geometry.attributes._wind)return
    total+=count
    if(!m.mask)solid+=count
    else if(m.sides&&count>largest){largest=count;leaf=name}
  }
  if(leaf===undefined||solid*5<total||total>6*65536)return
  const {map,cutoff=.5}=materials[leaf]
  if(!map||cutoff!==.5)return
  let area=0
  for(const {name,geometry} of parts)if(name===leaf){
    const p=geometry.attributes.position,f=geometry.index.array
    for(let i=0;i<f.length;i+=3){
      const a=f[i],b=f[i+1],c=f[i+2]
      const x=p.getX(a),y=p.getY(a),z=p.getZ(a)
      const u=p.getX(b)-x,v=p.getY(b)-y,w=p.getZ(b)-z
      const l=p.getX(c)-x,m=p.getY(c)-y,n=p.getZ(c)-z
      area+=.5*Math.hypot(v*n-w*m,w*l-u*n,u*m-v*l)
    }
  }
  if(area>0&&Number.isFinite(area))return {leaf,map,area,total:total/3,leaves:largest/3,parts:parts.length}
}

export function leafChoice(a,b,middle,far){
  if(!a||!b||a.map!==b.map)return
  if(middle&&far&&a.parts===2&&b.parts===2&&withCrown(a.total,a.leaves,b.total,b.leaves)){
    const [lo,hi]=middle
    if(Math.abs(far[1][1]-hi[1])<=.002*(hi[1]-lo[1])){
      return {name:b.leaf,keep:a.leaf}
    }
  }
  if(b.area<a.area){
    return {name:b.leaf,cutoff:Math.max(.38,.5-.6*(1-b.area/a.area))}
  }
}

export function leafFringe(middle,far,materials,levels){
  const a=canopy(middle,materials),b=a&&canopy(far,materials)
  const leaf=leafChoice(a,b,levels?.[1].bounds,levels?.[2].bounds)
  if(leaf?.keep!==undefined)return {name:leaf.name,original:middle.find(p=>p.name===leaf.keep)}
  return leaf
}

// Each band runs from the larger number down to the smaller one on retreat.
// The engine spreads them by ±6% over neighbouring plants.
export function meshBands(original,lighter,spread=1) {
  const floor=1.6*modelPixels(original)
  const starts=lighter.map((t,i)=>{
    const density=Math.min(1,Math.max(.8,Math.sqrt(2*t/(i?lighter[i-1]:original))))
    return Math.max(floor,6.5*density*modelPixels(t)/Math.max(1,spread))
  })
  if(starts.length===2)starts[0]=Math.max(starts[0],1.5*starts[1])
  return starts.map(start=>[.8*start,start])
}

const unit=x=>Math.max(0,Math.min(1,x))

// Grove's WebGL preview has the three authored meshes, with no baked views.
// Keep its close-up and streaming limits. Inside them use the projected
// size of this individual, including its non-uniform scale.
const profiles=new WeakMap()
export function previewPlant(entry,p) {
  if(!entry.species||entry.levels.length!==3)return
  const [,middle,far]=entry.levels
  let safe=profiles.get(entry)
  if(safe===undefined){
    safe=usefulMesh(middle.triangles,far.triangles)&&fitsPlant(plantShape(middle.bounds),plantShape(far.bounds))
    profiles.set(entry,safe)
  }
  const [lo,hi]=middle.bounds
  const height=(hi[1]-lo[1])*p.scale[1]
  const radius=Math.max(...[0,2].map(i=>Math.max(-lo[i],hi[i])*p.scale[i]))
  const [[end,start]]=meshBands(middle.triangles,[far.triangles],1.6*radius/height)
  // Give adjacent plants stable, different thresholds even in a planted row.
  const seed=Math.imul(Math.round(p.x*100),73856093)^Math.imul(Math.round(p.z*100),19349663)
  const spread=.94+.12*(seed&65535)/65535
  const limit=entry.ranges[2]*p.range
  return {start,end,last:safe?2:1,height:height*spread,centre:(lo[1]+hi[1])*.5*p.scale[1],
    close:Math.min(entry.ranges[0]*p.range,limit*.5),limit}
}

// Match the unjittered view in wood/stand.rs. A sustained approach can
// cross the whole band while the two meshes dissolve. Ignore one-off
// jumps. A reset discards travel as well as mesh history.
export function cameraLead(state,{x,y,z},back,steps){
  const delta=steps&&state.travel!==undefined?
    (state.x-x)*back[8]+(state.y-y)*back[9]+(state.z-z)*back[10]:0
  const travel=delta>0?delta*(20/steps-1):0
  const ahead=Math.min(travel,state.travel??0)
  state.x=x;state.y=y;state.z=z;state.travel=travel
  return ahead
}

// Account for perspective at the edge of a wide picture without
// expanding the streaming envelope or promoting the whole cell.
export function projectedDistance(distance,depth,ahead=0){
  const d=depth>0?Math.max(.8*distance,depth*depth/distance):distance
  return Math.max(.1,d-Math.min(.5*d,ahead))
}

// The fractional part measures progress across a band. The last mesh
// also dissolves before its cell can be unloaded.
export function previewLevel(plant,d,centre,zoom) {
  const {start,end,height,close,limit,last}=plant
  if(d<1.08*close)return unit((d/close-.92)/.16)
  if(d>.925*limit)return last+unit((d/limit-.925)/.125)
  if(last===1)return last
  const high=zoom*height/Math.max(.1,centre)
  const share=unit((start-high)/(start-end))
  const afterClose=unit((d/close-1.16)/.22)
  const beforeLimit=unit((d/limit-.73)/.18)
  return 1+Math.max(beforeLimit,Math.min(share,afterClose))
}

export function previewShadow(d,canopy,radius,level,last=2) {
  const change=edge=>unit((d/edge-.9)/.2)
  const limit=canopy?52:radius<.145?0:radius<.38?6:radius<.82?15:52
  if(!limit||d>=limit)return last+1
  const detail=Math.min(last,canopy?change(3.2)+change(17):change(1.3)+change(Math.min(5,.75*limit)))
  return Math.max(level,detail+unit((d/limit-.9)*10))
}

// Use twentieths as in wood/detail.rs. Hold the destination through a
// small camera bob. Finish the fade even when the walker stands still.
export function settlePlant(state,wanted,steps) {
  const goal=Math.round(wanted)
  if(!steps||state.goal===undefined){
    state.goal=goal
    state.shown=goal*20
  }else{
    if(Math.abs(wanted-state.goal)>.66)state.goal=goal
    state.shown=Math.min(state.shown+steps,Math.max(state.shown-steps,state.goal*20))
  }
  return state.shown/20
}
