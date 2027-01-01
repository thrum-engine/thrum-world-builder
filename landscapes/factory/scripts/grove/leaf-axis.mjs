// A frond keeps its azimuth, fold and wind phase for its lifetime. Give a
// shaded, crowded frond less reach. The floor is local to the root, in m.
import {clamp,mix,plus,point} from './math.mjs'

export function bladeReach(env,az,span){
  if(!env)return span
  const space=env.boughScale?.(0,0,0,Math.cos(az),Math.sin(az),span)??1
  const gap=env.lightAzimuth==null?0:Math.cos(az-env.lightAzimuth)*.067*(env.leanBoost??1)
  return span*clamp(space+gap,.46,1.15)
}

// A tapered two-sided rib replaces a tube below a pixel. Follow the
// *same* centreline as the blade, including the bare stalk at its foot.
export function rib(surf,path,radii,sides,uv,wind,color){
  const [u0,v0,u1,v1]=uv,last=path.length-1
  for(let i=0;i<=last;i++){
    const t=i/last,p=path[i],across=sides[i]
    const axis=path[Math.min(last,i+1)].clone().sub(path[Math.max(0,i-1)])
    const n=point().crossVectors(across,axis).normalize()
    const v=mix(v1,v0,t),c=color(t),w=wind(t,p,i)
    const b=surf.vertex(plus(p,across,-radii[i]),n,u0,v,c,w)
    surf.vertex(plus(p,across,radii[i]),n,u1,v,c,w)
    if(i)surf.quad(b-2,b-1,b+1,b)
  }
}

// A narrow pedicel remains attached at both ends even when the head
// turns. The triangles use a small opaque sample of the organ chart.
export function filament(surface,a,b,width,side,uv,tint,start,end){
  const n=point().crossVectors(side,b.clone().sub(a)).normalize()
  const [u0,v0,u1,v1]=uv
  const i=surface.vertex(plus(a,side,-width),n,u0,v1,tint,start)
  surface.vertex(plus(a,side,width),n,u1,v1,tint,start)
  surface.vertex(b,n,mix(u0,u1,.5),v0,tint,end)
  surface.i.push(i,i+1,i+2)
}
