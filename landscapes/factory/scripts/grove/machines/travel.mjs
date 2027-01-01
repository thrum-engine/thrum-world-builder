// Fixed-step route acceptance. Pure pursuit controls curvature rather than
// teleporting along the plan. Sample the whole moving envelope on the
// same two triangles per cell used to support players and wheels.
import assert from 'node:assert/strict'
import {clamp,mix} from '../math.mjs'
import {tangent} from '../street-profile.mjs'
import {atPose} from './site.mjs'
import {navigate,nearestRoad} from './navigation.mjs'

export const stepSeconds=1/60
const angle=a=>Math.atan2(Math.sin(a),Math.cos(a))
const length=(x,z)=>Math.hypot(x,z)
const pose=(x,z,yaw,pitch=0,roll=0)=>({x,z,yaw,pitch,roll,c:Math.cos(yaw),s:Math.sin(yaw)})
const section=(p,x,z)=>[p.x+p.c*x+p.s*z,p.z+p.c*z-p.s*x]
const vec=(p,[u,y,v])=>{
  const [x,z]=section(p,u,v)
  return [x,p.y+y+u*Math.tan(p.roll)-v*Math.tan(p.pitch),z]
}
const socketsAt=(p,kit)=>Object.fromEntries(Object.entries(kit.sockets).map(([id,at])=>[id,vec(p,at)]))
const at=p=>[p.x,p.y,p.z]
const endpoint=(p,kit)=>({at:at(p),yaw:p.yaw,pitch:p.pitch,roll:p.roll,sockets:socketsAt(p,kit)})

function envelope(kit){
  if(kit.bounds)return kit.bounds
  const points=[...kit.footprint,...(kit.sockets.propeller?[[kit.sockets.propeller[0],kit.sockets.propeller[2]]]:[])]
  return [Math.min,Math.max].map(f=>[f(...points.map(p=>p[0])),0,f(...points.map(p=>p[1]))])
}

// Probe the hull vertices, edge mid-points and an interior fan. The
// propeller is a separate, deeper contact beyond the transom.
function sounding(kit){
  const tests=[[0,0]],{footprint}=kit
  for(let i=0;i<footprint.length;i++){
    const [x,z]=footprint[i],[u,v]=footprint[(i+1)%footprint.length]
    tests.push([x,z],[.5*x,.5*z],[(x+u)/2,(z+v)/2],[(x+u)/4,(z+v)/4])
  }
  const propeller=kit.sockets.propeller
  return (p,site,measure)=>{
    p.y=site.stage(p.z)-kit.physics.waterline
    let depth=Infinity
    for(const [x,z] of tests){
      const d=site.depth(...section(p,x,z))
      depth=Math.min(d,depth)
    }
    measure('underKeel',depth-kit.physics.draft,p)
    if(propeller){
      const [x,,z]=propeller
      let shaft=Infinity
      for(const u of [-.095,0,.095])shaft=Math.min(shaft,site.depth(...section(p,x+u,z)))
      measure('underProp',shaft-kit.physics.clearDepth,p)
    }
  }
}

function wheelContact(kit){
  const {wheelbase,track,radius,restHeight,groundClearance,suspensionTravel}=kit.physics
  const hubs=kit.parts.filter(p=>p.drive!==undefined).map(p=>kit.sockets[p.socket])
  assert.equal(hubs.length,4,'Four named wheel sockets required')
  const corners=new Set()
  for(const [x,y,z] of hubs){
    assert(Math.abs(Math.abs(x)*2-track)<.001&&Math.abs(Math.abs(z)*2-wheelbase)<.001,'Wheel centres do not match chassis')
    assert(Math.abs(y+restHeight-radius)<.001,'Wheel contact height does not match restHeight')
    corners.add(Math.sign(x)+','+Math.sign(z))
  }
  assert.equal(corners.size,4,'Repeated wheel')
  return (p,site,measure,peak)=>{
    const ground=hubs.map(([x,,z])=>site.height(...section(p,x,z)))
    let cross=0,rise=0
    for(let i=0;i<4;i++){
      cross+=ground[i]*Math.sign(hubs[i][0])
      rise-=ground[i]*Math.sign(hubs[i][2])
    }
    const y=ground.reduce((sum,h)=>sum+h,0)/4,grade=rise/(2*wheelbase),camber=cross/(2*track)
    p.y=y+restHeight
    p.pitch=Math.atan(grade)
    p.roll=Math.atan(camber)
    peak('grade',Math.abs(grade))
    peak('roll',Math.abs(p.roll))
    for(let i=0;i<4;i++){
      const [x,,z]=hubs[i]
      const compression=ground[i]-(y+camber*x-grade*z)
      measure('suspension',suspensionTravel/2-Math.abs(compression),p)
      if(site.wet)measure('freeboard',-site.depth(...section(p,x,z)),p)
    }
    for(const x of [-track/2,0,track/2])for(const z of [-wheelbase/2,0,wheelbase/2]){
      measure('chassis',y+camber*x-grade*z+groundClearance-site.height(...section(p,x,z)),p)
    }
  }
}

function advance(line,p,s){
  // Keep the search on this turn of a switchback.
  for(let i=0;i<3;i++){
    const [x,z]=line.at(s),[tx,tz]=tangent(line,s,.7)
    s=clamp(s+(p.x-x)*tx+(p.z-z)*tz,0,line.length)
  }
  return s
}

function guide(state,line,s,kit,request,cap){
  const {p,v,curvature}=state
  const {wheelbase=0,track=0,maxSteer,hullLength}=kit.physics
  const tail=wheelbase/2,remaining=line.length-s
  const lead=Math.max(2.45,v*.88)
  const station=s+lead-tail
  let [x,z]=line.at(station)
  if(station>line.length){
    const [tx,tz]=tangent(line,line.length,1.3)
    x+=tx*(station-line.length)
    z+=tz*(station-line.length)
  }
  // A road vehicle pivots around its rear axle. The inner tyre is
  // the limiting Ackermann angle. A boat has its own turning circle.
  const dx=x-p.x-p.s*tail,dz=z-p.z-p.c*tail
  const desired=-2*(p.c*dx-p.s*dz)/Math.max(.0001,dx*dx+dz*dz)
  const max=wheelbase?1/(wheelbase/Math.tan(maxSteer)+track/2):1/(hullLength*.85)
  const dk=stepSeconds*(wheelbase?.7:.51)
  const k=clamp(curvature+clamp(desired-curvature,-dk,dk),-max,max)
  const acceleration=wheelbase?1.85:1.2
  // Reserve some braking authority for the changing projected station
  // on a bend. Continue integrating until the wheels are stationary.
  const braking=Math.sqrt(1.64*acceleration*remaining)
  const target=Math.min(cap,request.speed??5,braking,Math.sqrt(2.35/Math.max(.0001,Math.abs(desired))))
  const next=clamp(target,v-acceleration*stepSeconds,v+acceleration*stepSeconds)
  const ds=(v+next)*.5*stepSeconds
  const dy=ds*k,yaw=p.yaw+dy
  const px=p.x+p.s*tail-ds*Math.sin(p.yaw+dy*.5)-Math.sin(yaw)*tail
  const pz=p.z+p.c*tail-ds*Math.cos(p.yaw+dy*.5)-Math.cos(yaw)*tail
  return {p:pose(px,pz,yaw),v:next,curvature:k}
}

const codes={solid:'SOLID_CONTACT',underKeel:'HULL_GROUNDED',underProp:'PROP_GROUNDED',road:'LANE_EXIT',
  suspension:'WHEEL_LIFT',chassis:'HIGH_CENTERED',freeboard:'ROAD_SUBMERGED'}

export function simulate(site,kit,request){
  const result={kit:request.kit,name:request.name,mode:kit.type==='car'?'drive':'boat',points:[],issues:[]}
  const path=navigate(site,kit,request)
  if(path.error)return {...result,issues:[{code:path.error,at:request.start}]}
  const {line,network,adjusted,streets,sampled}=path
  const [x,z]=line.at(0),[tx,tz]=tangent(line,0,1.3)
  const car=kit.type==='car',probe=car?wheelContact(kit):sounding(kit)
  let state={p:pose(x,z,request.yaw??Math.atan2(-tx,-tz)),v:0,curvature:0}
  const limit=Math.ceil((20+line.length*3/Math.min(request.speed??5,3))/stepSeconds)
  const hull=envelope(kit),clearance={},closest={},maximum={},controls=[]
  const issue=(code,p,extra={})=>result.issues.push({code,at:at(p),...extra})
  const peak=(key,val)=>maximum[key]=Math.max(maximum[key]??0,val)
  function measure(key,d,p,hit){
    if(d<(clearance[key]??Infinity)){
      clearance[key]=d
      closest[key]={at:at(p),hit}
    }
  }
  let metres=0,last=-1,step=0,s=0
  const end=line.at(line.length)
  for(;;step++){
    const {p,v,curvature}=state
    s=advance(line,p,s)
    probe(p,site,measure,peak)
    let cap=kit.physics.maxSpeed??8
    const bounds=atPose('body',p.x,p.z,p.c,p.s,hull)
    const {gap,hit}=site.gap(bounds)
    measure('solid',gap,p,hit)
    const w=Math.abs(bounds.c)*bounds.w+Math.abs(bounds.s)*bounds.d
    const d=Math.abs(bounds.s)*bounds.w+Math.abs(bounds.c)*bounds.d
    if(!site.inside(bounds.x-w,bounds.z-d)||!site.inside(bounds.x+w,bounds.z+d)){
      issue('OUTSIDE_SURVEY',p)
      break
    }
    let steer=curvature
    if(car){
      const {wheelbase,track}=kit.physics
      steer=Math.atan2(curvature*wheelbase,1-Math.abs(curvature)*track*.5)
      for(const [u,v] of kit.footprint){
        const {d,road}=nearestRoad(network,section(p,u,v))
        measure('road',road.width/2-d,p,road.id)
        cap=Math.min(cap,road.speed??Infinity)
      }
      peak('steer',Math.abs(steer))
    }
    peak('speed',v)
    peak('yawRate',Math.abs(curvature*v))
    peak('lateralAcceleration',Math.abs(curvature*v*v))
    if(!step){
      result.start=at(p)
      result.yaw=p.yaw
      result.departure=endpoint(p,kit)
    }
    const done=line.length-s<.001&&v<1e-6
    if(done||metres-last>=.95||step===limit){
      result.points.push(at(p))
      controls.push([step*stepSeconds,p.yaw,v,steer,p.pitch,p.roll])
      last=metres
    }
    if(done)break
    if(step===limit){issue('NO_ARRIVAL',p);break}
    state=guide(state,line,s,kit,request,cap)
    metres+=Math.hypot(state.p.x-p.x,state.p.z-p.z)
  }
  const {p}=state
  const miss=length(p.x-end[0],p.z-end[1])
  if(miss>.32)issue('STOP_ERROR',p,{miss})
  if(request.endYaw!==undefined&&Math.abs(angle(p.yaw-request.endYaw))>.17)issue('BERTH_HEADING',p)
  for(const [name,value] of Object.entries(clearance))if(value<0)result.issues.push({code:codes[name],...closest[name],margin:value})
  const arrival=endpoint(p,kit)
  if(request.dock){
    const {id,which,maxStep=.23,wadingDepth=0}=request.dock
    const ramp=site.solids.find(s=>s.id===id&&s.landing)
    const board=(which==='end'?arrival:result.departure).sockets.boarding
    if(!ramp||!board)issue('DOCK_MISSING',p,{id})
    else{
      const [x,y,z]=ramp.landing
      const gap=length(board[0]-x,board[2]-z),step=board[1]-y
      const submerged=site.depth(x,z)>0?Math.max(0,site.stage(z)-y):0
      result.dock={id,which,gap,step,maxStep,submerged,wadingDepth,boarding:board,landing:ramp.landing}
      if(gap>.75||Math.abs(step)>maxStep)result.issues.push({code:'BOARDING_GAP',at:board,id,gap,step,maxStep})
      if(submerged>wadingDepth)result.issues.push({code:'DOCK_SUBMERGED',at:ramp.landing,id,submerged,wadingDepth})
    }
  }
  return {...result,adjusted,streets,sampled,arrival,controls,metres,steps:step,seconds:step*stepSeconds,
    clearance,closest,maximum,miss}
}
