// Choose useful inspection views of a solid without moving what surrounds it.
// The return value also keeps every compromised pose for regression checks.
// This estimates line of sight against the closest mesh and floor at rest.
import {Box3,Matrix4,Ray,Vector3 as V} from 'three'
import {nearPlane,placement} from './solid-view.mjs'
import {nearbyGravel} from './gravel-pick.mjs'
const up=new V(0,1,0),deg=Math.PI/180
const round=n=>+n.toFixed(5)

function shape(model,matrix){
  const inv=matrix.clone().invert()
  const box=model.bounds.clone().applyMatrix4(matrix)
  const ray=new Ray(),offset=new V()
  return {box,cast(origin,direction,max,face){
    if(box.distanceToPoint(origin)>max)return max
    ray.set(origin,direction)
    if(!ray.intersectsBox(box))return max
    ray.origin.applyMatrix4(inv)
    offset.copy(origin).add(direction).applyMatrix4(inv).sub(ray.origin)
    const scale=offset.length()
    if(scale<1e-8)return max
    ray.direction.copy(offset).multiplyScalar(1/scale)
    const t=model.cast(ray,.001*scale,max*scale,face)
    return t<max*scale?t/scale:max
  }}
}

// Conservative broad phase around the review cameras. Test all calibrated
// rigid placements and the nearest representations of neighbouring plants.
export async function inspectVicinity({draws},{bytes,model,box,grass,gravel,aspect},hit,matrix,target,poses,floor){
  const region=new Box3()
  for(const s of poses.slice(1)){
    region.expandByPoint(new V(...s.eye))
    region.expandByPoint(new V(...s.at))
  }
  const groundView=hit.kind==='surface'||hit.kind==='gravel'
  const chips=gravel&&groundView?nearbyGravel(gravel,region.clone().expandByScalar(.24),hit.record):null
  if(hit.kind!=='surface')region.union(target.bounds.clone().applyMatrix4(matrix))
  region.expandByScalar(1.75)
  const adjacent=[]
  const add=(m,transform,role='neighbour')=>{
    const p=shape(m,transform)
    p.role=role
    if(p.box.intersectsBox(region))adjacent.push(p)
  }
  if(chips)add(chips,new Matrix4())
  const pos=new V()
  for(const [index,d] of draws.entries()){
    if(hit.kind==='surface'&&index===hit.draw)continue
    if(!d.mesh?.startsWith('mesh-')){
      if(groundView&&box&&d.mesh?.startsWith('drift-')&&box(d).applyMatrix4(placement(d)).intersectsBox(region)){
        add(await model(d),placement(d))
      }
      if(box&&/^(scarp-|joint-|holdfast-|bed-\d+-floor)/.test(d.mesh)&&box(d).intersectsBox(region)){
        add(await model(d),new Matrix4(),d.mesh.startsWith('holdfast-')?'attachment':'host')
      }
      continue
    }
    if(d.matrix){
      if(index===hit.draw)continue
      const M=new Matrix4().fromArray(d.matrix.flat())
      if(d.alternatives?.bounds){
        const [l,h]=d.alternatives.bounds
        if(!new Box3(new V(...l),new V(...h)).intersectsBox(region))continue
      }
      add(await model(d),M,'host')
    }else if(d.bank&&(!d.band||d.band[2]===0)){
      const [begin,count]=d.bank
      let g
      for(let j=begin;j<begin+count;j++){
        const a=j*28,s=bytes.readFloatLE(a+20)
        pos.set(bytes.readFloatLE(a+8),bytes.readFloatLE(a+12),bytes.readFloatLE(a+16))
        if(d.band&&region.distanceToPoint(pos)>d.band[0]*2.3*s+1.6)continue
        if(hit.key&&bytes.readBigUInt64LE(a).toString()===hit.key)continue
        g??=await model(d)
        const M=new Matrix4().makeRotationY(-bytes.readFloatLE(a+24)*deg)
        add(g,M.scale(new V(s,s,s)).setPosition(pos),/^mesh-(rock-|stump-|column-)/.test(d.mesh)?'host':'neighbour')
      }
    }
  }
  const subject=shape(target,matrix)
  const inspect=viewTest(subject,adjacent,floor,grass,aspect)
  inspect.connection=()=>connection(subject,adjacent,floor,hit)
  return inspect
}

export function viewTest(subject,nearby,floor,grass,aspect=16/9){
  return function inspect({eye,at,fov}){
    const from=new V(...eye),aim=new V(...at),forward=aim.clone().sub(from)
    const distance=forward.length()
    forward.normalize()
    const right=forward.clone().cross(up).normalize(),top=right.clone().cross(forward)
    const span=Math.tan(fov*deg*.5),reach=distance*1.35+.01
    // A clear centre can still leave a strip under the terrain. Check
    // corners across the physical near plane, including a little margin.
    const tip=from.clone().addScaledVector(forward,nearPlane),edge=new V()
    let floorGap=Infinity
    for(const i of [-1,-.5,0,.5,1])for(const j of [-1,0,1]){
      edge.copy(tip).addScaledVector(top,j*span*nearPlane).addScaledVector(right,i*span*nearPlane*aspect)
      floorGap=Math.min(floorGap,edge.y-floor(edge.x,edge.z))
    }
    const neighbours=nearby.filter(p=>p.box.distanceToPoint(from)<reach)
    const face={}
    let visible=0,clipped=0,blocked=0,interior=0,centre='clear',focus=1,nearest=reach
    for(const j of [0,-1,1,-2,2])for(const i of [0,-1,1,-2,2]){
      const ray=forward.clone().addScaledVector(right,i*.248*span).addScaledVector(top,j*.206*span).normalize()
      const s=subject.cast(from,ray,reach)
      let other=reach,back=false
      for(const p of neighbours){
        face.back=false
        const d=p.cast(from,ray,other,face)
        if(d<other){other=d;back=p.role==='host'&&face.back}
      }
      if(back&&other<s)interior++
      const end=Math.min(s,other)
      const count=Math.ceil(end/.068)
      for(let k=1;k<count;k++){
        const t=k*end/count
        if(from.y+t*ray.y<floor(from.x+t*ray.x,from.z+t*ray.z)){
          other=t
          break
        }
      }
      const d=Math.min(s,other)
      nearest=Math.min(nearest,d)
      const close=d*forward.dot(ray)<Math.max(nearPlane+.012,.2*distance)
      if(close)clipped++
      if(s<reach&&s<other)visible++
      if(other<s&&other<.94*distance)blocked++
      if(i===0&&j===0){
        focus=d/distance
        centre=close?'clipped':other<s&&other<.94*distance?'obscured':s<other?'subject':'clear'
      }
    }
    return {visible,clipped,blocked,interior,centre,floorGap:round(floorGap),grassRisk:grass?.({eye,at,fov}),focus:round(focus),nearest:round(nearest)}
  }
}


// Macro views move back and tighten the lens. For a small specimen its
// entire bounding sphere fits behind the clip plane. Keep the requested
// scale at the point of interest, even when the subject is off centre.
export function macroView(camera,envelope){
  if(!(envelope?.half>0&&envelope.half<=.47))return camera
  const p=new V(...camera.eye),axis=new V(...camera.at).sub(p)
  const distance=axis.length()
  if(!distance)return camera
  axis.normalize()
  const front=new V(...envelope.center).sub(p).dot(axis)-envelope.half
  const back=nearPlane+.016-front
  if(back<=0)return camera
  const fov=2/deg*Math.atan(Math.tan(.5*deg*camera.fov)*distance/(distance+back))
  return {...camera,eye:p.addScaledVector(axis,-back).toArray().map(round),fov:Math.max(6,fov)}
}

export function clearViews(samples,test,floor,{plant,clearance=.193}={}){
  const kept=[],stress=[],audit=[]
  for(const [index,s] of samples.entries()){
    if(!index||plant&&index>=8&&!s.purpose){kept.push(s);continue}
    const frame=camera=>macroView(camera,plant?.envelope)
    const full=(plant?[1,7]:[1,6,7]).includes(index),contact=(plant?[2,3,4,5,6]:[2,3,5]).includes(index)
    function assess(camera){
      const p=test(camera)
      if(!plant)return p
      const {eye,at}=camera
      const dy=eye[1]-at[1],dx=eye[0]-at[0],dz=eye[2]-at[2]
      const {front,covered,clipped}=plant(camera)
      return {...p,clearance:round(eye[1]-floor(eye[0],eye[2])),
        elevation:round(Math.atan2(dy,Math.hypot(dx,dz))/deg),front:round(front),covered:round(covered),selfClips:clipped}
    }
    function score(p){
      const preferred=full?6:9
      const centre=['obscured','clipped'].includes(p.centre)?8:0
      // A sloping bank can silently turn a low inspection into an
      // overhead view even if the growing point happens to be visible.
      const under=plant&&[5,7].includes(index),over=plant&&[3,6].includes(index)
      const tilt=under?Math.max(0,p.elevation+7):over?Math.max(0,37-p.elevation):0
      const plantCost=plant?(p.front<=.05?1000:0)+Math.min(12,p.selfClips*3)+
        (contact?Math.min(9,p.covered*1.3):0)+Math.max(0,.15-p.clearance)*40+Math.min(8,tilt*.23):0
      return plantCost+centre+(p.floorGap<.003?60:0)+Math.min(14,(p.grassRisk??0)*5)+(p.interior?24:0)+Math.min(14,p.clipped*1.6)+Math.min(9,p.blocked*.48)+
        Math.max(0,preferred-p.visible)*1.1+(p.visible===0?10:0)+
        (contact?Math.max(0,.68-p.focus)*11:0)
    }
    const before=assess(s)
    let winner=frame(s),after=winner===s?before:assess(winner),loss=score(after)
    if(index>=8&&plant){kept.push(winner);continue}
    // A centred image of empty ground also fails inspection. Try views
    // at similar elevations looking back towards this same exact point.
    if(loss>=2){
      const aim=new V(...s.at),offset=new V(...s.eye).sub(aim)
      const length=offset.length()
      if(plant&&[5,7].includes(index)){
        const angle=(index===7?-18:-37)*deg
        offset.y=0
        offset.setLength(length*Math.cos(angle))
        offset.y=length*Math.sin(angle)
      }
      for(const angle of [0,18,-18,36,-36,65,-65,93,-93,125,-125,165]){
        for(const [raise,stretch] of [[0,1],[.18,.92],[.34,1.12],[.04,.63]]){
          const cost=Math.abs(angle)*.026+raise*3+Math.abs(1-stretch)*3
          if(cost>=loss||!cost&&!plant)continue
          const v=offset.clone().applyAxisAngle(up,angle*deg).multiplyScalar(stretch)
          v.y+=length*raise
          const eye=aim.clone().add(v)
          eye.y=Math.max(eye.y,floor(eye.x,eye.z)+clearance)
          const updated=frame({...s,eye:eye.toArray().map(round)})
          const quality=assess(updated)
          const l=score(quality)+cost
          if(l<loss){winner=updated;after=quality;loss=l}
        }
      }
    }
    kept.push(winner)
    const row={view:index,before,after}
    if(winner!==s){
      row.original=samples.length+stress.length
      stress.push(s)
    }
    audit.push(row)
  }
  return {samples:[...kept,...stress],audit}
}

// A view can be full of a plant and reveal none of the attachment.
// Look for neighbouring image samples on both of the meeting surfaces
// within a small physical region of the stem. An intervening leaf, even
// one belonging to the plant in question, does not count as a joint.
export function connection(subject,nearby,floor,hit){
  const [x,y,z]=hit.root
  const size=subject.box.getSize(new V())
  const width=Math.max(size.x,size.z),height=size.y
  const radius=Math.min(.26,Math.max(.013,.18*height,.057*width))
  const at=new V(x,Math.max(y,floor(x,z))+.13*radius,z)
  const viewPoint=new V(),last=new V(),direction=new V(),point=new V()
  let winner=null,attempts=0,interior=0
  for(const altitude of [-32,-12,7,23,42,61]){
    const pitch=altitude*deg
    for(let i=0;i<16;i++){
      const a=i/8*Math.PI+.021*altitude
      const axis=new V(Math.cos(a)*Math.cos(pitch),Math.sin(pitch),Math.sin(a)*Math.cos(pitch))
      const half=size.clone().multiplyScalar(.5)
      const reach=subject.box.getCenter(new V()).sub(at).dot(axis)+Math.abs(axis.x)*half.x+Math.abs(axis.y)*half.y+Math.abs(axis.z)*half.z
      const far=Math.max(reach+nearPlane+.025,radius*4.6,.245)
      const extent=Math.max(radius*1.52,far*Math.tan(3*deg))
      const origin=viewPoint.copy(at).addScaledVector(axis,far)
      if(origin.y-floor(origin.x,origin.z)<.043)continue
      const right=new V().crossVectors(up,axis).normalize()
      const top=new V().crossVectors(axis,right)
      const objects=nearby.filter(p=>p.box.distanceToPoint(origin)<far+2*radius)
      const samples=[],face={}
      let backs=0
      let stem=0,host=0,attachment=0,pairs=0,ties=0,blocked=0,clipped=0
      for(let j=-5;j<=5;j++)for(let k=-8;k<=8;k++){
        direction.copy(axis).multiplyScalar(-far)
          .addScaledVector(right,extent*k/8*(16/9)).addScaledVector(top,extent*j/5)
        const target=direction.length(),limit=target+radius*2.35
        direction.normalize()
        let depth=subject.cast(origin,direction,limit)
        let id=depth<limit?'stem':'miss'
        for(const entity of objects){
          face.back=false
          const d=entity.cast(origin,direction,depth,face)
          if(d<depth){depth=d;id=entity.role==='host'&&face.back?'back':entity.role}
        }
        if(id==='back')backs++
        if(depth*far/target<nearPlane+.008)clipped++
        point.copy(origin).addScaledVector(direction,depth)
        const gap=point.distanceTo(at)
        if(id==='neighbour'||depth<target-1.6*radius)blocked++
        const kind=gap<radius&&id==='stem'?1:gap<radius*1.55&&id==='host'?2:
          gap<radius*1.36&&id==='attachment'?3:0
        if(kind===1)stem++
        if(kind===2)host++
        if(kind===3)attachment++
        if(kind>0){
          for(const d of [1,17]){
            if(d===1&&k===-8)continue
            const prior=samples[samples.length-d]
            if(!prior?.kind||kind===prior.kind)continue
            last.copy(origin).addScaledVector(prior.dir,prior.depth)
            if(last.distanceTo(point)>.61*radius)continue
            if(kind===1||prior.kind===1)pairs++
            else ties++
          }
        }
        samples.push({kind,depth,dir:direction.clone()})
      }
      attempts++
      if(backs){interior++;continue}
      if(!pairs||!host||stem<2||clipped>5)continue
      const score=pairs*1.7+Math.min(stem,host)*.24+Math.min(ties,12)*.54+
        Math.min(24,attachment)*.16-.17*blocked-clipped*1.6-.043*Math.abs(altitude)
      if(!winner||score>winner.score){
        const shot={eye:origin.toArray().map(round),at:at.toArray().map(round),
          fov:Math.max(6,2/deg*Math.atan(extent/far)),purpose:'stem and exposed support'}
        winner={shot,altitude,score,stem,host,attachment,pairs,ties,blocked,clipped}
      }
    }
  }
  return {attempts,interior,radius,samples:187,best:winner}
}


// Preserve each authored section. A close, steep view can put a foliage
// pivot behind the eye, even with its joint directly in front of the lens.
// Supplement such a view with the least changed clear line of sight.
// All candidates aim at the original point at the same projected scale.
export function sectionCandidates(s,pivot,floor){
  const at=new V(...s.at),offset=new V(...s.eye).sub(at)
  const d=offset.length(),radius=d*Math.tan(.5*s.fov*deg)
  const elevation=Math.asin(offset.y/d)
  const azimuth=Math.atan2(offset.x,offset.z)
  const result=[s],shift=pivot.clone().sub(at)
  for(const angle of [0,14,-14,33,-33,58,-58,86,-86,121,-121,153,-153,180]){
    for(const delta of [0,9,-9,21,-21]){
      const e=elevation+delta*deg,a=azimuth+angle*deg
      if(Math.abs(e)>85*deg||Math.abs(elevation)>8*deg&&Math.sign(e)!==Math.sign(elevation))continue
      const axis=new V(Math.sin(a)*Math.cos(e),Math.sin(e),Math.cos(a)*Math.cos(e))
      const reach=Math.max(d,axis.dot(shift)+.24,nearPlane+.115)
      if(!angle&&!delta&&reach===d)continue
      const eye=at.clone().addScaledVector(axis,reach)
      const fov=2/deg*Math.atan(radius/reach)
      if(fov<6||eye.y-floor(eye.x,eye.z)<.06)continue
      const turn=offset.angleTo(axis)/deg
      const cost=turn+.12*Math.abs(delta)+.11*(reach/d-1)
      result.push({...s,eye:eye.toArray().map(round),fov:round(fov),cost,turn:round(turn)})
    }
  }
  return [s,...result.slice(1).sort((a,b)=>a.cost-b.cost)]
}

export function inspectSections(pools,test,floor,study){
  const samples=[],audit=[]
  for(const [frame,poses] of pools.entries()){
    const s=poses[0]
    const inspect=camera=>{
      const {eye}=camera
      const self=study(camera),rest=test(camera)
      const clearance=round(eye[1]-floor(eye[0],eye[2]))
      const issues=[]
      if(self.front<=.05)issues.push('pivot')
      else if(study.closest&&!study.closest(camera))issues.push('detail band')
      if(clearance<.05)issues.push('under ground')
      if(rest.floorGap<.003||rest.centre==='clipped'||rest.interior||rest.clipped>=8)issues.push('clipped')
      // A much nearer branch can share both the instance and the material
      // of the fork we're inspecting. Count depth discontinuities even if
      // the centre ray reaches the intended part. Keep the failed view.
      else if(rest.clipped>=3||rest.focus<.65||self.clipped>=1||self.covered>=1.15)issues.push('foreground')
      if(rest.grassRisk>.47)issues.push('grass near lens')
      if(rest.centre==='obscured'||rest.blocked>11||!rest.visible)issues.push('sight line')
      return {clearance,...self,rest,issues}
    }
    const before=inspect(s)
    const row={frame,purpose:s.purpose,...before}
    let best=s
    if(before.issues.length){
      for(const {turn,cost,...candidate} of poses.slice(1)){
        const after=inspect(candidate)
        if(after.issues.length)continue
        row.alternative={turn,...after}
        best=candidate
        break
      }
      if(best===s)row.unresolved=true
    }
    samples.push(best)
    audit.push(row)
  }
  return {samples,audit}
}

