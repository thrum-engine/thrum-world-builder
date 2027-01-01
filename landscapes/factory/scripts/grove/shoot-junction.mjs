// A daughter shoot starts inside the actual rendered wood of its parent.
// The visual join is an overlap, not a weld. Keep the open rim buried
// even when a distant, triangular parent has a small inradius. Close up,
// allow room for the collar and carry the parent bend through the join.
import {Box3,Ray,Triangle,Vector3 as V} from 'three'
import {limb} from './mesh.mjs'
import {mix,ramp} from './math.mjs'

export function socket(surface,start,stop){
  // The triangles of a stem arrive in ring order. A short run has a
  // tight box, even on a bowed branch. Reuse its indexed points for
  // all daughter shoots and skip whole runs during collar projection.
  const blocks=[],points=new Map(),p=new V(),n=new V()
  let nearFace
  function vertex(i){
    const index=surface.i[i]
    let v=points.get(index)
    if(!v){v=new V().fromArray(surface.p,3*index);points.set(index,v)}
    return v
  }
  for(let i=start;i<stop;){
    const bounds=new Box3(),faces=[],end=Math.min(stop,i+3*16)
    blocks.push({bounds,faces})
    for(;i<end;i+=3){
      const tri=new Triangle(vertex(i),vertex(i+1),vertex(i+2))
      bounds.expandByPoint(tri.a).expandByPoint(tri.b).expandByPoint(tri.c)
      faces.push({tri,i,bounds:new Box3().expandByPoint(tri.a).expandByPoint(tri.b).expandByPoint(tri.c)})
    }
  }
  function interior(origin,dir){
    const ray=new Ray(origin,dir)
    let room=Infinity,exit=Infinity,inside=false
    for(const {bounds,faces} of blocks){
      const near=bounds.clampPoint(origin,p).distanceToSquared(origin)
      const measure=near<room,hit=near<exit&&ray.intersectsBox(bounds)
      if(!measure&&!hit)continue
      for(const face of faces){
        const {tri}=face
        if(measure&&face.bounds.clampPoint(origin,p).distanceToSquared(origin)<room){
          tri.closestPointToPoint(origin,p)
          const d=origin.distanceToSquared(p)
          if(d<room){room=d;nearFace=face}
        }
        if(hit&&ray.intersectTriangle(tri.a,tri.b,tri.c,false,p)){
          const d=p.distanceToSquared(origin)
          if(d<exit){
            exit=d
            inside=tri.getNormal(n).dot(dir)>0
          }
        }
      }
    }
    return {room:Math.sqrt(room),exit:Math.sqrt(exit),inside}
  }
  // Estimate the tangent plane from the same vertex normals which light
  // the parent. A face normal alone would print each facet onto the fork.
  interior.plane=origin=>{
    const foot=new V(),weights=new V(),normal=new V()
    // Collar vertices arrive next to one another. The previous face
    // provides a tight initial upper bound. Ties still go to the first
    // authored triangle, even after a jump to another branch.
    let closest=nearFace,distance=Infinity
    if(closest){
      closest.tri.closestPointToPoint(origin,foot)
      distance=origin.distanceToSquared(foot)
    }
    for(const {bounds,faces} of blocks){
      if(bounds.clampPoint(origin,p).distanceToSquared(origin)>distance)continue
      for(const face of faces){
        if(face===closest||face.bounds.clampPoint(origin,p).distanceToSquared(origin)>distance)continue
        face.tri.closestPointToPoint(origin,p)
        const d=origin.distanceToSquared(p)
        if(d<distance||d===distance&&face.i<closest.i){
          distance=d;closest=face
          foot.copy(p)
        }
      }
    }
    nearFace=closest
    const {tri,i:start}=closest
    tri.getBarycoord(foot,weights)
    for(let i=0;i<3;i++){
      const index=surface.i[start+i]
      normal.addScaledVector(n.fromArray(surface.n,3*index),weights.getComponent(i))
    }
    const signed=tri.getNormal(n).dot(p.copy(origin).sub(foot))
    return {distance:Math.sqrt(distance),signed,normal:normal.normalize()}
  }
  return interior
}

// Let the parent turn into the new shoot. The swollen collar follows the
// tangent of the old wood at the seam, tapering back to the shoot normal.
// Keep the original open rim position and all authored leaf-bearing rings.
function comb(part,start,first,parent,radius,extra){
  const adjustments=[]
  const q=new V(),n=new V()
  let row=0,prior=part.uv[2*start+1]
  for(let i=start;i<part.count;i++){
    const v=part.uv[2*i+1]
    if(v!==prior){prior=v;if(++row>extra)break}
    q.fromArray(part.p,3*i)
    const plane=parent.plane(q)
    if(plane.signed>radius*1.25)continue
    n.fromArray(part.n,3*i)
    const facing=n.dot(plane.normal)
    // The inside of a tight crotch must still turn back on itself.
    const influence=ramp(-.87,-.13,facing)*(1-ramp(-.17,1.25,plane.signed/radius))
    if(!influence)continue
    const weight=influence*(row?.78:.92)
    const pos=q.clone(),original=n.clone()
    n.lerp(plane.normal,weight).normalize()
    if(row>0){
      const offset=radius*.231*influence*(1-ramp(.56,1.3,plane.distance/radius))
      q.addScaledVector(n,offset)
    }
    adjustments.push({i,original,pos,shade:n.clone(),next:q.clone()})
  }
  // At a tight fork the fitted tangent can turn past a side face,
  // especially on a triangular tube. Ease just that collar back until
  // its shading and the oriented surface agree. UV seam copies stay paired.
  if(!adjustments.length)return
  const stop=adjustments.at(-1).i
  const a=new V(),b=new V(),c=new V(),d=new V()
  function continuous(){
    for(let i=first;i<part.i.length;i+=3){
      const x=part.i[i],y=part.i[i+1],z=part.i[i+2]
      if(Math.min(x,y,z)>stop)continue
      a.fromArray(part.p,x*3)
      b.fromArray(part.p,y*3).sub(a)
      c.fromArray(part.p,z*3).sub(a)
      const face=b.cross(c).normalize()
      const light=d.fromArray(part.n,x*3).add(a.fromArray(part.n,y*3)).add(c.fromArray(part.n,z*3))
      if(face.dot(light)<.32)return false
    }
    return true
  }
  for(const f of [1,.83,.62,.4,0]){
    for(const {i,original,pos,shade,next} of adjustments){
      n.copy(original).lerp(shade,f).normalize().toArray(part.n,3*i)
      q.copy(pos).lerp(next,f).toArray(part.p,3*i)
    }
    if(continuous())break
  }
}

export function junctionStats(){
  return {shoots:0,collars:0,unverified:0,oldOverhangs:0,addedRings:0,smallestInset:null}
}
export function growStem(part,path,radii,sides,opt,{parent,report,detail=false,support=false}={}){
  const first=part.i.length,start=part.count
  if(!parent)limb(part,path,radii,sides,opt)
  else{
    const origin=path[0],distance=path[1].distanceTo(origin)
    const axis=path[1].clone().sub(origin).normalize()
    const {room,exit,inside}=parent(origin,axis)
    report.shoots++
    if(!inside||room<.00001){
      report.unverified++
      limb(part,path,radii,sides,opt)
    }else{
      // The room test is against triangles, including fluting, UV
      // seams, taper, bends and the coarsest side count.
      const indices=[0]
      const r0=radii[0],r1=radii[1]
      const radii0=[Math.min(room*.78,r0*.96)]
      const accent=[0]
      if(r0>room)report.oldOverhangs++
      // Express the join in radii, not fractions of an internode.
      // Preserve every original knot, including attachments above it.
      const neck=Math.min(exit,room+1.93*r0,.59*distance)
      if(detail&&distance>r0*2.15){
        // Fine twigs get a single shoulder. Wider forks can fill
        // the frame and need a curved transition on both sides.
        const collars=r0<.005?[[neck+.56*r0,.13]]:[[.68*neck,.185],[neck+.71*r0,.159],[neck+2.72*r0,.021]]
        for(const [d,bulge] of collars){
          if(d<indices.at(-1)*distance+r0*.46||d>distance-r0*.6)continue
          const t=d/distance
          indices.push(t)
          radii0.push(mix(r0,r1,t)*(1+bulge))
          accent.push(bulge)
        }
      }
      const extra=indices.length-1
      if(extra)report.collars++
      report.addedRings+=extra
      const points=indices.map(t=>origin.clone().lerp(path[1],t))
      points.push(...path.slice(1))
      const weight=k=>(k<=extra?indices[k]:k-extra)/(path.length-1)
      // A certified start lies inside solid wood. Only the outer tip
      // needs a cap even for an otherwise closed leader.
      const curve={...opt,cap:opt.cap==='both'?true:opt.cap,
        wind:opt.wind&&((_,p,k)=>opt.wind(weight(k),p,Math.max(0,k-extra))),
        flute:(t,dir,angle,k,n)=>{
          const f=opt.flute?opt.flute(weight(k),dir,angle,Math.max(0,k-extra),n):1
          return k===0?1:f*(1-(accent[k]??0)*dir.y*.44)
        }}
      if(typeof opt.color==='function')curve.color=(_,p,k)=>opt.color(weight(k),p,Math.max(0,k-extra))
      if(opt.shade)curve.shade=(q,dir,t)=>opt.shade(q,dir,weight(Math.round(t*(points.length-1))))
      limb(part,points,[...radii0,...radii.slice(1)],sides,curve)
      if(extra)comb(part,start,first,parent,r0,extra)
      // Check the emitted rim rather than relying on the nominal radius.
      let inset=room
      for(let j=start;j<part.count&&part.uv[2*j+1]===part.uv[2*start+1];j++)
        inset=Math.min(inset,room-origin.distanceTo(new V().fromArray(part.p,3*j)))
      if(inset<=0)throw Error('A shoot has an uncovered basal edge')
      report.smallestInset=Math.min(report.smallestInset??Infinity,inset)
    }
  }
  return support?socket(part,first,part.i.length):null
}

