// Calcareous attachments along the last regular high-water band. Anchor
// each shell in a triangle of the actual, fluted support. Keep the dark
// aperture and the chalky lip readable against the wet wood up close.
import {noise,point,plus,ramp,scale,TAU,UP} from './math.mjs'

// A ring at the tide line can land very close to a bend. Keep its inside
// edge on its own side of the next ring's plane, with a little clearance.
// The sockets, daughter roots, outside of the bend and buried toe stay put.
export function fitStilt(path,radii){
  const last=path.length-1
  const tangent=i=>path[i+1].clone().sub(path[Math.max(0,i-1)]).normalize()
  let planes
  // The toe ends in a point. Only pairs of rings can overlap.
  for(let i=0;i<last-1;i++){
    const r=1.6*Math.max(radii[i],radii[i+1]) // include the bark flutes
    if(path[i].distanceToSquared(path[i+1])>4*r*r)continue
    const a=tangent(i),b=tangent(i+1),step=path[i+1].clone().sub(path[i])
    const left=step.dot(a)*.92,right=step.dot(b)*.92
    // At most r times the sine of the turn projects onto the other axis.
    const gap=Math.min(left,right)
    if(gap<=0||r*r*(1-a.dot(b)**2)<gap*gap)continue
    planes??=[]
    const first=planes[i]??=[],second=planes[i+1]??=[]
    first.push(b.divideScalar(right))
    second.push(a.divideScalar(-left))
  }
  if(!planes)return
  const side=point()
  return (q,p,i)=>{
    if(!planes[i])return
    side.subVectors(q,p)
    let scale=1
    for(const plane of planes[i])scale=Math.max(scale,side.dot(plane))
    if(scale>1)q.copy(p).addScaledVector(side,1/scale)
  }
}

export function stiltScars(wood,first,r,level,wind){
  const stop=wood.i.length
  let count=0
  const read=i=>point().fromArray(wood.p,wood.i[i]*3)
  for(let i=first;i<stop;i+=3){
    const a=read(i),b=read(i+1),c=read(i+2)
    const p=a.clone().lerp(b,r(.28,.72)).lerp(c,r(.18,.51))
    const d=p.y-level
    if(d>.054||d<-.62||p.y<.03)continue
    const colony=ramp(.38,.71,noise(p.x*4+p.y,p.z*4-p.y*2,51))
    if(r()>.29*colony)continue
    const n=b.clone().sub(p).cross(c.clone().sub(p)).normalize()
    if(Math.abs(n.y)>.9)continue
    const u=n.clone().cross(UP).normalize(),v=n.clone().cross(u)
    const size=r(.009,.025)
    grow(p,n,u,v,size)
    // Brood in the shelter of an older shell on the same submerged
    // face. Lerp toward a vertex so every base stays on real wood.
    if(colony>.55&&d<-.075){
      for(const corner of [a,b,c]){
        const run=corner.distanceTo(p)
        const reach=size*r(.94,1.71)
        if(run<reach*1.25)continue
        const q=p.clone().lerp(corner,reach/run)
        if(q.y>.025&&q.y<level)grow(q,n,u,v,size*r(.37,.79))
      }
    }
  }
  return count
  function grow(p,n,u,v,size){
    const col=scale([.94,.97,.91],r(.27,1))
    const start=wood.count,w=wind(p)
    const large=size>.017
    const sides=large?6:5
    const lift=r(.58,1.06)
    for(let j=0;j<sides;j++){
      const angle=TAU*(j+r(-.16,.16))/sides
      const x=Math.cos(angle),y=Math.sin(angle)
      const dir=u.clone().multiplyScalar(x).addScaledVector(v,y*.86)
      const q=plus(p,dir,size*r(.78,1.12)).addScaledVector(n,-.28*size)
      const normal=plus(n,dir,.92).normalize()
      wood.vertex(q,normal,.87+x*.035,.4+y*.035,scale(col,.44),w)
      if(large){
        const lip=plus(p,dir,size*r(.36,.57)).addScaledVector(n,lift*size*r(.84,1.13))
        wood.vertex(lip,plus(n,dir,.32).normalize(),.87+x*.018,.4+y*.018,col,w)
      }
    }
    const hub=wood.vertex(plus(p,n,size*lift*(large?.42:1)),n,.87,.4,large?scale(col,.076):col,w)
    for(let j=0;j<sides;j++){
      const a=start+j*(large?2:1),b=start+((j+1)%sides)*(large?2:1)
      if(large)wood.i.push(a,b,a+1,b,b+1,a+1,a+1,b+1,hub)
      else wood.i.push(a,b,hub)
    }
    count++
  }
}
