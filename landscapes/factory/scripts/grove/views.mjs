// Revisit a particular second in play after a material or placement change.
// Store world units and the source frame so the same defect can be retested.
import {join,resolve} from 'node:path'
import {json,fileHash} from './files.mjs'
import assert from 'node:assert/strict'
const rad=Math.PI/180
export function poses(trip,selection){
  // Use one camera convention for Thrum captures and Godot's revisit
  // mode. Older review files set both frame and second to retime the wind.
  const picks=selection.map(q=>typeof q==='number'?{frame:q}:
    q.frame!=null?{...q,second:undefined}:q.second!=null?q:{frame:0,...q})
  const frames=studyShots(trip,picks,58)
  const rows=trip.pose??trip.rows??trip.samples
  return frames.map(({eye,sourceFrame:frame,fov},index)=>{
    const choice=selection[index]
    const row=rows[frame]
    let yaw,pitch,t
    if(Array.isArray(row))[,,,yaw,pitch,t]=row
    else{
      const [x,y,z]=row.eye,[a,b,c]=row.at
      yaw=Math.atan2(x-a,z-c)
      pitch=Math.atan2(b-y,Math.hypot(a-x,c-z))
      t=row.simulationUs!=null?row.simulationUs/1e6:row.clock!=null?
        (row.clock-rows[0].clock+rows[0].delta)/1000:trip.fps?frame/trip.fps:0
    }
    const {turn=0,tilt=0,second,time}=picks[index]
    const tick=time??(choice.frame!=null?choice.second:undefined)??t??second??0
    const pose=[...eye,yaw-turn*rad,pitch+tilt*rad,tick]
    assert(pose.every(Number.isFinite)&&tick>=0,'Invalid replay pose')
    return {frame,pose,fov}
  })
}
export function reviewViews(settings,world){
  const {motion,frames,mirror=false,world:id}=json(settings)
  const file=resolve(join(settings,'..'),motion)
  const trip=json(file)
  assert((trip.world??id)===world&&(!id||id===world)&&typeof mirror==='boolean','Review a take of this world')
  return {source:fileHash(file),renderer:trip.renderer,world,fov:trip.fov??58,views:poses(trip,frames),mirror}
}

// Optional points of interest steer only the recorded camera. The walker,
// collision, population and player controls do not depend on these looks.
export function interests(looks=[],metres=Infinity){
  assert(Array.isArray(looks),'Expected a list of camera targets')
  return looks.map(({at,towards,radius=5,strength=.62})=>{
    assert([at,radius,strength].every(Number.isFinite)&&at>=0&&at<=metres+.01&&radius>0&&strength>0&&strength<=1,
      'Use a distance along the walk, a positive radius and strength in (0,1]')
    assert(Array.isArray(towards)&&towards.length===3&&towards.every(Number.isFinite),'Aim at a world-space position')
    return {at,towards,radius,strength}
  })
}

// A game can direct a visit using only a landmark and places of interest.
// Solve the actual walk against finished products, including local edits.
export async function planVisit(base,id,file,{physics=false}={}){
  const {read}=await import('./read.mjs')
  const {trek}=await import('./ramble.mjs')
  const products=join(base,'products')
  const {opening={},visit,looks}=json(file)
  const {scene}=read(products,id,[0,0,0,0])
  const s=opening.name==null?{}:scene.views.find(v=>v.name===opening.name)
  assert(s,'Unknown game landmark')
  const {x,z,yaw,pitch,fov=58}={...s,...opening}
  assert([x,z,yaw,pitch,fov].every(Number.isFinite)&&Math.abs(pitch)<85&&fov>=24&&fov<115)
  const {origin:[l,t],width,length}=scene.world.grid
  // Godot keeps the foot at least one metre inside the loaded terrain.
  const edge=Math.max(0,1-scene.game.player.radius-.11)
  const path=trek(products,id,[l+edge,t+edge,l+width-edge,t+length-edge],{eye:[x,0,z]},visit)
  if(physics)return path
  assert(path.points.length>=8&&path.metres>5,'Provide a longer visit')
  let run=0
  path.points=path.points.map(([x,z],i,a)=>{
    if(i)run+=Math.hypot(x-a[i-1][0],z-a[i-1][1])
    return [x,z,run]
  })
  return {opening:{x,z,yaw,pitch,fov},...path,looks:interests(looks,run)}
}


// A second look follows a recorded eye, not a landmark guessed from a
// screenshot. Turns change the gaze. With focus (metres), they orbit the
// chosen point in space instead, so underside and elevated views can see
// the same joint. A still checks geometry, not the original wind phase.
export function studyShots(motion,frames,baseFov){
  const rows=motion.pose??motion.rows??motion.samples
  assert(Array.isArray(rows)&&rows.length&&Array.isArray(frames)&&frames.length&&frames.length<=60,'Select 1–60 views')
  const browser=Array.isArray(motion.rows)
  let timeline
  if(browser){
    const t0=rows[0].clock-rows[0].delta
    assert(Number.isFinite(t0)&&rows.every((r,i)=>Number.isFinite(r.clock)&&(!i||r.clock>=rows[i-1].clock)))
    timeline=rows.map((r,i)=>({frame:i,t:(r.clock-t0)/1000,presented:r.presented})).filter((r,i)=>i===0||rows[i-1].presented<r.presented)
  }
  return frames.map((request,index)=>{
    const choice=typeof request==='number'?{frame:request}:request
    let {frame,second,turn=0,tilt=0,raise=0,focus=0,right=0,forward=0}=choice
    if(second!=null){
      assert(frame==null&&Number.isFinite(second)&&second>=0,'Specify a frame or elapsed second')
      if(browser){
        assert(second<=timeline.at(-1).t+.1,'Second after last submitted view')
        frame=timeline.reduce((a,b)=>Math.abs(a.t-second)<Math.abs(b.t-second)?a:b).frame
      }else frame=Math.round(second*motion.fps)
    }
    assert(Number.isSafeInteger(frame)&&frame>=0&&frame<rows.length,'Invalid source frame')
    const row=rows[frame],fov=choice.fov??row.fov??motion.fov??baseFov
    assert([turn,tilt,raise,focus,right,forward,fov].every(Number.isFinite)&&focus>=0&&fov>=6&&fov<=129,'Invalid review camera')
    let x,y,z,yaw,pitch
    if(Array.isArray(row))[x,y,z,yaw,pitch]=row
    else{
      ;[x,y,z]=row.eye
      const [a,b,c]=row.at
      yaw=Math.atan2(x-a,z-c)
      pitch=Math.atan2(b-y,Math.hypot(a-x,c-z))
    }
    const direction=(a,t)=>[-Math.sin(a)*Math.cos(t),Math.sin(t),-Math.cos(a)*Math.cos(t)]
    const old=direction(yaw,pitch)
    const facing=direction(yaw-turn*rad,pitch+tilt*rad)
    assert(Math.abs(pitch+tilt*rad)<Math.PI*.499,'View would roll beyond vertical')
    const move=[right*Math.cos(yaw)-forward*Math.sin(yaw),raise,-right*Math.sin(yaw)-forward*Math.cos(yaw)]
    const eye=[x,y,z].map((v,i)=>v+move[i]+focus*(old[i]-facing[i]))
    const at=eye.map((v,i)=>v+facing[i])
    assert([...eye,...at].every(Number.isFinite))
    return {name:'review-'+index+'-f'+frame,eye,at,fov,sourceFrame:frame,submitted:row.presented??row.submission??row.order}
  })
}
export function reviewThrum(scene,file,id,browser=false,records){
  const {motion,frames,world,cutaway,detailProbe,hold,recording}=json(file)
  const path=resolve(file,'..',motion)
  const take=json(path)
  assert((take.world??world)===id&&(!world||world===id),'Choose a recording of this world')
  const selection=studyShots(take,frames,scene.shots[0].fov)
  scene.review={recording:fileHash(path),renderer:take.renderer,world:id,frames}
  if(recording)assert.equal(scene.review.recording,recording,'Different motion recording')
  if(hold!==undefined){
    assert(!cutaway&&!detailProbe,'Choose one diagnostic per take')
    Object.assign(scene,isolate(scene,records,hold))
    scene.review.hold=hold
  }
  if(cutaway)scene.review.cutaway=cutaway
  // Isolate vegetation detail switches without moving the eye, changing
  // pixel density or resetting the history differently for the two takes.
  // Limit this to ordinary batches. Tree impostors have their own planner.
  if(detailProbe!==undefined){
    assert(!cutaway,'Choose one diagnostic per take')
    const {ratio,families}=detailProbe??{}
    assert(Number.isFinite(ratio)&&ratio>=.25&&ratio<=3,'Expected a projected size multiplier')
    assert(Array.isArray(families)&&families.length&&families.every(k=>/^(tuft|sorrel|salal|fern|flower|rock|glass|litter|stump|column)$/.test(k)),'Choose ground families without tree impostors')
    const matched=new Set()
    scene.draws=scene.draws.map(d=>{
      if(!d.bank||!d.band)return d
      const family=d.mesh.split('-')[1]
      if(!families.includes(family))return d
      matched.add(family)
      const [h,p,low,high]=d.band
      return {...d,band:[h,p,low*ratio,high*ratio]}
    })
    assert(families.every(k=>matched.has(k)),'Detail probe family missing from this world')
    scene.review.detailProbe={ratio,families}
  }
  scene.shots=browser?[scene.shots[0],...selection]:selection
  return scene
}

// For a matched pair, keep one entire plant or rigid object in its old
// or new representation. Draw lists are split around the site. Its wind
// key and all neighbours, streamed detail and lighting stay in place.
export const holdDetail=(draws,records,hold)=>isolate({draws},records,hold).draws

export function isolate({draws,impostors},records,{site,meshes}){
  assert(typeof site==='string'&&Array.isArray(meshes),'Supply a site and a list of meshes')
  if(/^draw-\d+$/.test(site)){
    const index=Number(site.slice(5)),d=draws[index]
    assert(d?.alternatives&&meshes.length===1&&[d.mesh,...d.alternatives.levels.map(a=>a[0])].includes(meshes[0]),
      'Selected solid or level is absent')
    const {alternatives,...surface}=d
    return {draws:draws.with(index,{...surface,mesh:meshes[0]})}
  }
  assert(/^\d{1,20}$/.test(site)&&records&&records.length%28===0,'Choose a placement in a retained bank')
  let index=-1
  const key=BigInt(site)
  for(let i=0;i<records.length;i+=28)if(records.readBigUInt64LE(i)===key){
    assert(index===-1,'Ambiguous site')
    index=i/28
  }
  assert(index>=0,'Placement absent')
  const affects=d=>d.bank&&index>=d.bank[0]&&index<d.bank[0]+d.bank[1]
  const tiers=new Map()
  for(const d of draws.filter(affects)){
    assert(d.band,'Already held')
    const level=d.band.slice(2).join('/')
    if(!tiers.has(level))tiers.set(level,[])
    tiers.get(level).push(d.mesh)
  }
  const crowns=impostors?.filter(affects)??[]
  assert(crowns.length<=1,'Ambiguous crown')
  if(crowns.length)tiers.set('crown',['crown-'+crowns[0].species])
  assert(tiers.size&&(!meshes.length||[...tiers.values()].some(t=>t.length===meshes.length&&t.every(m=>meshes.includes(m)))),
    'Select all materials of a single available level')
  // An entry changing to a distant crown must not render both versions.
  // Preserve the planner and thresholds of every other instance.
  function split(list,held){return list.flatMap(d=>{
    if(!affects(d))return [d]
    const [start,n]=d.bank,parts=[]
    if(index>start)parts.push({...d,bank:[start,index-start]})
    const pinned=held(d)
    if(pinned)parts.push({...pinned,bank:[index,1]})
    const tail=start+n-index-1
    if(tail)parts.push({...d,bank:[index+1,tail]})
    return parts
  })}
  const result={draws:split(draws,({band,...rest})=>meshes.includes(rest.mesh)&&rest)}
  if(crowns.length)result.impostors=split(impostors,({transition,...d})=>meshes.includes('crown-'+d.species)&&{...d,threshold:1e6})
  return result
}

