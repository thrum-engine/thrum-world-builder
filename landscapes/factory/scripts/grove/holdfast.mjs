// A rosette growing on exposed wood or on a rock lip needs more than
// clearance. Send short clinging roots out of the sheath and down into
// the same solid surface the plant grew on. Units here are game metres.
import {Surface,limb} from './mesh.mjs'
import {random,point,polar,TAU,plus} from './math.mjs'

export function cling(part,plant,field,ground,ceiling){
  const {key,x,y,z,yaw,angle,h}=plant
  const rand=random('cling',key)
  const axis=polar(-yaw,Math.sin(angle),Math.cos(angle))
  const centre=plus(point(x,y,z),axis,.41*h)
  const height=(x,z)=>Math.min(field(x,z),ground(x,z)+ceiling)
  const phase=rand(0,TAU),count=h>.023?4:3
  let roots=0,forks=0
  function strand(origin,az,len,rad,split=false){
    const steps=split?3:6
    const u=rand(),v=rand(),turn=rand(-.49,.49),twist=rand(-.197,.197)
    const points=[origin],radii=[rad]
    for(let i=1;i<=steps;i++){
      const t=(i/steps)**1.17,a=az+turn*t+twist*Math.sin(Math.PI*1.93*t)
      const p=plus(origin,polar(a,len*t))
      const q=points.at(-1),run=Math.hypot(p.x-q.x,p.z-q.z)
      const top=field(p.x,p.z)
      if(top-ground(p.x,p.z)>ceiling+.003)break
      // A sharp discontinuity can be an unrelated boulder. Terminate
      // in the last sound contact instead of bridging to the far side.
      if(Math.abs(top-q.y)>run*1.48+rad*1.75)break
      const r=rad*(1-.89*t)*rand(.79,1.22)
      p.y=top+r*rand(.0,.47)
      points.push(p)
      radii.push(r)
    }
    if(points.length<4)return
    const pointEnd=points.at(-1)
    pointEnd.y=height(pointEnd.x,pointEnd.z)-radii.at(-1)*2
    const tile=rad*8
    limb(part,points,radii,split?3:5,{
      u,v,tile,taperUV:true,
      flute:(t,dir,a)=>1+.073*Math.cos(3*a+u*7.2+t*2),
      move:p=>{p.y=Math.min(p.y,ground(p.x,p.z)+ceiling)}
    })
    if(split){forks++;return}
    roots++
    if(rand()<.68){
      const offset=rand()<.5?1:-1
      strand(points[3],az+offset*rand(.6,1.28),len*rand(.36,.65),radii[3]*.71,true)
    }
  }
  for(let i=0;i<count;i++){
    const a=phase+TAU*i/count+rand(-.26,.26)
    const r=h*rand(.413,.618),len=h*rand(7.46,12.88)
    const start=plus(centre,polar(a,.37*h))
    strand(start,a,len,r)
  }
  return {roots,forks}
}

export function footholds(bounds,stepHeight){
  const [l,t,r,b]=bounds,ceiling=stepHeight-.02
  const tiles=new Map()
  const stats={sites:0,roots:0,forks:0,triangles:0,tiles:0}
  function add(p,field,ground){
    const {x,z,h}=p
    if(h<.006||x<l-2||x>r+2||z<t-2||z>b+2)return
    const hit={},rise=field(x,z,hit)-ground(x,z)
    if(rise<(hit.kind==='wood'?.015:.048)||rise>ceiling+.003)return
    const name='holdfast-'+Math.floor(x/32)+'-'+Math.floor(z/32)
    if(!tiles.has(name))tiles.set(name,new Surface('stipe'))
    const counts=cling(tiles.get(name),p,field,ground,ceiling)
    if(counts.roots){
      stats.sites++
      stats.roots+=counts.roots
      stats.forks+=counts.forks
    }
  }
  function emit(save){
    for(const [name,q] of tiles)if(q.i.length){
      save(name,q.p,q.i,new Float32Array(q.uv),new Float32Array(q.n))
      stats.triangles+=q.i.length/3
      stats.tiles++
    }
    return stats
  }
  return {add,emit}
}

