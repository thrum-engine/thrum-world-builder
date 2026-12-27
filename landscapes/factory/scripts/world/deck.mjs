// Shared by the game authoring tools and the browser reviewer.
const eps=1e-7
const mix=(a,b,t)=>a+(b-a)*t

// Coordinates in the local frame of a straight run. Its two skew cuts
// are common to adjacent runs. A board can be wider along the outer edge.
export function deckPoint(r,t,side){
  const d=t*r.length+mix(r.enter,r.leave,t)*side
  return [r.x+r.u*d-r.v*side,r.z+r.v*d+r.u*side]
}
export function deckCorners(r,a=0,b=1){
  return [deckPoint(r,a,-r.half),deckPoint(r,b,-r.half),deckPoint(r,b,r.half),deckPoint(r,a,r.half)]
}
export function station(r,x,z){
  const dx=x-r.x,dz=z-r.z,s=dz*r.u-dx*r.v
  if(Math.abs(s)>r.half+eps)return
  const t=(dx*r.u+dz*r.v-r.enter*s)/(r.length+(r.leave-r.enter)*s)
  if(t>=-eps&&t<=1+eps)return Math.max(0,Math.min(1,t))
}
export function topOf(r,t){
  return r.level+r.rise*Math.min(r.count-1,Math.floor(t*r.count))
}

export function deckSurface(runs,ground){
  if(!runs?.length)return ground
  const entries=runs.map(r=>{
    const p=deckCorners(r),xs=p.map(q=>q[0]),zs=p.map(q=>q[1])
    return {r,l:Math.min(...xs)-eps,t:Math.min(...zs)-eps,right:Math.max(...xs)+eps,b:Math.max(...zs)+eps}
  })
  function deck(x,z){
    for(const box of entries){
      if(x<box.l||z<box.t||x>box.right||z>box.b)continue
      const t=station(box.r,x,z)
      if(t!==undefined)return topOf(box.r,t)
    }
  }
  const height=(x,z)=>deck(x,z)??ground(x,z)
  height.deck=deck
  height.runs=runs
  height.ground=ground
  return height
}
