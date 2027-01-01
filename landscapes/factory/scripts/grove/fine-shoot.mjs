import {mix,point,plus,UP} from './math.mjs'

// A subpixel side shoot retains each node on its central rail. One
// offset rail gives it thickness. The midrib provides opaque pigment
// on both sides without a third set of triangles along the seam.
export function fineShoot(leaf,trace,path,radii,stem,tint,socket,joints,{twig=false}={}){
  const axis=path[1].clone().sub(path[0]).normalize()
  // A ribbon attached to another ribbon shares an exact point and
  // its four wind bytes. A volumetric parent needs its socket checked.
  const {room,inside}=socket?socket(path[0],axis):{room:Infinity}
  const baseWidth=Math.min(room*.74,2.25*radii[0])
  if(socket){
    joints.shoots++
    if(!inside||room<.00001)joints.unverified++
    if(2.25*radii[0]>room)joints.oldOverhangs++
  }
  const last=path.length-1
  const direction=path[last].clone().sub(path[0])
  const side=point().crossVectors(direction,UP).normalize()
  // A horizontal strip can vanish at eye level, leaving its leaves in
  // mid-air. Tilt the free edge down, preserving its width from above.
  // The socket keeps its fitted width and each bud keeps its exact pin.
  if(twig){
    if(!side.lengthSq())side.set(1,0,0)
    if(direction.lengthSq())side.applyAxisAngle(direction.normalize(),Math.PI/4)
  }
  const width=twig?2.25*Math.SQRT2:2.25
  const [,c,d]=trace.samples
  for(let i=0;i<=last;i++){
    const tangent=path[Math.min(last,i+1)].clone().sub(path[Math.max(0,i-1)])
    const normal=point().crossVectors(side,tangent).normalize()
    const v=trace.v+.019*i/last
    const base=leaf.vertex(path[i],normal,c.u,v,tint,stem[i])
    if(i<last)leaf.vertex(plus(path[i],side,i?width*radii[i]:baseWidth),normal,mix(c.u,d.u,.19),v,tint,stem[i])
    if(!i&&socket){
      const edge=point().fromArray(leaf.p,3*(base+1))
      const inset=room-edge.distanceTo(path[0])
      joints.smallestInset=Math.min(joints.smallestInset??Infinity,inset)
    }
    if(i&&i<last)leaf.quad(base-2,base-1,base+1,base)
    if(i===last)leaf.i.push(base-2,base-1,base)
  }
}
