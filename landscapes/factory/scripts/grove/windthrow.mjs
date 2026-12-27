import assert from 'node:assert/strict'
import {Euler,Quaternion} from 'three'
import {fall} from './wood.mjs'
import {fallenBole} from './fallen-bole.mjs'
import {Model} from './mesh.mjs'
import {readUnion} from './fuse.mjs'
import {reducedShell,refitNormals} from './reduce.mjs'
import {rounded,point} from './math.mjs'

// Shared broken boles. Local +X follows the axis. The first-end centreline is
// the height datum and the midpoint is directly above the placement root.
export const boles=[{length:4.34,radius:.238},{length:2.33,radius:.148},{length:3.72,radius:.291},{length:5.1,radius:.188},
  {length:4.63,radius:.181,washed:true,fan:true},{length:2.68,radius:.113,washed:true,fan:false}]
export function windthrow(variant,level){
  if(!boles[variant].washed)return fallenBole(variant,boles[variant],level)
  const {length}=boles[variant]
  const id='windthrow-'+variant
  const mesh=fall({id,start:[-length/2,0],end:[length/2,0],...boles[variant]},()=>0,level)
  const base=mesh.tags.start[1]
  mesh.name=id+'-'+level
  for(const s of mesh.parts())for(let i=1;i<s.p.length;i+=3)s.p[i]-=base
  for(const p of [mesh.tags.start,mesh.tags.end,...mesh.tags.inspect.flatMap(v=>[v.point,v.eye])])p[1]-=base
  return mesh
}

// Keep the sculpt's two nearest surfaces. Reduce the middle shell in
// one piece across both materials so the exposed grain cannot open at
// the bark seam. The long root fan needs its end profile even at 18 m.
export function washedTiers(variant,file){
  const [near,mid]=readUnion(windthrow(variant,0),file)
  const pos=[],n=[],c=[],uv=[],indices=[],charts=[]
  for(const s of mid.parts()){
    const first=pos.length/3
    for(const i of s.i)indices.push(first+i)
    pos.push(...s.p);n.push(...s.n);uv.push(...s.uv);c.push(...s.c)
    charts.push(...new Array(s.count).fill(s.material))
  }
  const {fan}=boles[variant],budget=fan?1260:920
  const [{points,corners,repaired}]=reducedShell(pos,uv,indices,[budget],{charts,profileWeight:fan?55:50})
  assert.equal(repaired,0)
  const far=new Model('windthrow-'+variant+'-2')
  const local=points.map(({p,source,chart,corner,uv})=>far.part(chart).vertex(p,point().fromArray(n,3*source),
    uv[0],uv[1],c.slice(4*corner,4*corner+3).map(v=>v/255)))
  for(let i=0;i<corners.length;i+=3){
    const [a,b,d]=corners.slice(i,i+3)
    const {chart}=points[a]
    assert(chart===points[b].chart&&chart===points[d].chart,'A reduced face spans two materials')
    far.part(chart).i.push(local[a],local[b],local[d])
  }
  far.tags={...mid.tags,level:2,budget,fixes:far.parts().map(refitNormals)}
  return [near,mid,far]
}

// A rigid log balances on the upper envelope of ground contacts. Find the
// pitch whose supporting samples straddle the centre, then solve the vertical
// offset. A conservative collision capsule covers the longest projection.
export function settle(p,bole,ground){
  const length=p.scale[0]*bole.length,R=bole.radius*p.scale[1]
  const a=-p.yaw,dx=Math.cos(a),dz=Math.sin(a)
  const samples=[]
  for(let i=0;i<=24;i++){
    const t=i/24,u=length*(t-.5),v=R*.34*Math.sin(4*t)
    const radius=R*(1.12-.38*t+.048*Math.sin(t*24))
    samples.push([u,v,-.1*R*t,radius])
  }
  // Preserve the actual length in all engines. Endpoints move inward
  // under pitch. Resolve the support plane at those projected positions.
  let lo=-.55,hi=.55,y,pitch
  for(let i=0;i<17;i++){
    pitch=(lo+hi)*.5
    let at=0
    const c=Math.cos(pitch),s=Math.sin(pitch)
    y=-Infinity
    for(const [u,v,w,radius] of samples){
      const offset=u*c-w*s
      const x=p.x+offset*dx-v*dz,z=p.z+offset*dz+v*dx
      const support=ground(x,z)+.74*radius-u*s-w*c
      if(support>y){y=support;at=u}
    }
    if(at>0)lo=pitch;else hi=pitch
  }
  const orient=new Quaternion().setFromEuler(new Euler(0,-a,pitch,'YZX'))
  const e=new Euler().setFromQuaternion(orient,'ZXY')
  p.tilt=[e.x,e.z];p.yaw=e.y
  p.y=rounded(y,5)
  return p
}
