// A road has engineering constraints. Its geometry is independent of the
// player, a camera path and the order in which the map is built. Distances
// and design speeds use the horizontal projection, including during flight.
import assert from 'node:assert/strict'
import {requireValue} from './problems.mjs'
import {mix,ramp,clamp} from './math.mjs'

const terrain=new Set(['road','viaduct','city','lake','marsh','cave','tunnel','falls'])
const valid=(x,low=0,high=Infinity)=>Number.isFinite(x)&&x>low&&x<=high
function legs(points){
  const n=points.length,edges=points.map(({x,z},i)=>{
    const to=points[(i+1)%n],len=Math.hypot(to.x-x,to.z-z)
    assert(valid(len,1,10000),'Coincident or remote control points at '+points[i].id)
    return {tx:(to.x-x)/len,tz:(to.z-z)/len,len}
  })
  return points.map((p,i)=>{
    const a=edges[(i+n-1)%n],b=edges[i]
    const theta=Math.atan2(a.tx*b.tz-a.tz*b.tx,a.tx*b.tx+a.tz*b.tz)
    assert(Math.abs(theta)<Math.PI-.025,'Add another corner to round the reversal at '+p.id)
    const cut=p.radius*Math.tan(Math.abs(theta)*.5)
    return {...p,...b,theta,cut,length:Math.abs(theta)*p.radius,
      enter:[p.x-a.tx*cut,p.z-a.tz*cut],exit:[p.x+b.tx*cut,p.z+b.tz*cut]}
  })
}
function launch(p,q,len,flight,h){
  const {offset,rampM,degrees}=flight
  const {gravityMps2:g,recoveryMps2:a}=h
  assert(valid(offset)&&valid(rampM)&&offset>=rampM&&valid(degrees,0,45),'Check the takeoff distance, ramp and angle at '+p.id)
  const speed=flight.speedMps??h.topMps
  assert(valid(speed,0,h.topMps)&&speed>=h.minMps,'Invalid launch speed')
  const k=Math.tan(degrees*Math.PI/180),u=k*speed,v0=p.y+rampM*k/2
  // Project the unpowered arc and solve the remaining drop for a
  // constant upward recovery acceleration. The final velocity is level.
  const apex=v0+u*u/(2*g),drop=apex-q.y
  assert(drop>.1&&p.y>q.y,'The launch needs a lower receiving reach')
  const w=Math.sqrt(2*drop/(1/g+1/a)),airS=(u+w)/g,catchS=w/a
  const airborneM=airS*speed,catchM=catchS*speed
  const start=offset-rampM,touch=offset+airborneM,rest=touch+catchM
  assert(rest<=len-.01,p.id+' needs '+rest.toFixed(2)+' m of straight for launch and recovery, has '+len.toFixed(2)+' m')
  assert(k*speed*speed/rampM<=a,'Ramp too short for the vehicle at '+p.id)
  function profile(s){
    if(s<start)return [p.y,0,'approach']
    if(s<offset){
      const grade=k*(s-start)/rampM
      return [p.y+grade*(s-start)/2,grade,'ramp']
    }
    if(s<touch){
      const t=(s-offset)/speed
      return [v0+t*(u-.5*g*t),(u-g*t)/speed,'flight']
    }
    if(s<rest){
      const t=(rest-s)/speed
      return [q.y+.5*a*t*t,-a*t/speed,'catch']
    }
    return [q.y,0,'outlet']
  }
  return {start,touch,rest,offset,v0,airS,catchS,airborneM,catchM,speed,apex,apexM:offset+speed*u/g,
    sinkMps:w,landingY:q.y,profile}
}
function alignment(route,h){
  const {points,width,verge=3,jumps=[]}=route
  for(const name of ['topMps','minMps','lateralMps2','gravityMps2','recoveryMps2','accelMps2','brakeMps2','width','maxGrade'])
    assert(valid(h?.[name],0,1000),'Set the vehicle '+name)
  assert(valid(h.clearance??1.55,.65,50)&&valid(h.length??3.9,.05,60),'Set vehicle clearance and length in metres')
  assert(h.topMps>=h.minMps&&valid(width,h.width+1.1,150)&&valid(verge,0,60),'Give the vehicle room to pass and a positive verge')
  assert(Array.isArray(points)&&points.length>=3&&points.length<=1024,'A closed route needs 3–1024 points')
  const ids=new Set()
  for(const p of points){
    assert(/^[a-z][a-z0-9-]{0,62}$/.test(p.id)&&!ids.has(p.id),'Invalid or duplicate point '+p.id)
    assert([p.x,p.z,p.y].every(x=>Number.isFinite(x)&&Math.abs(x)<100000)&&terrain.has(p.run),'Check position and run type at '+p.id)
    assert(valid(p.radius,width*.5+verge,5000),'The inside edge folds over at '+p.id)
    ids.add(p.id)
  }
  assert(Array.isArray(jumps)&&new Set(jumps.map(j=>j.from)).size===jumps.length&&jumps.every(j=>ids.has(j.from)),'Each jump names a different straight')
  const path=legs(points),sections=[],drops=[]
  let total=0
  for(let i=0;i<path.length;i++){
    const p=path[i],q=path[(i+1)%path.length]
    const len=p.len-p.cut-q.cut
    assert(len>=Math.max(1,width*.1),p.id+' to '+q.id+' has overlapping bends. Move the controls apart or tighten a bend.')
    const {tx,tz,exit:[x,z],run}=p
    const f=jumps.find(j=>j.from===p.id)
    assert(!!f===(run==='falls'),'Each falls run needs a jump at '+p.id)
    const jump=f?launch(p,q,len,f,h):null
    if(jump){
      const {profile,...info}=jump
      drops.push({...info,from:p.id,station:total,x:x+tx*info.offset,z:z+tz*info.offset,tx,tz,top:p.y,base:q.y})
    }else{
      const grade=1.5*Math.abs(q.y-p.y)/len
      requireValue(grade<=h.maxGrade,'Grade '+grade.toFixed(3)+' exceeds the vehicle limit at '+p.id,
        'ROAD_GRADE','course/'+p.id,grade,h.maxGrade,'Lengthen the straight or reduce the elevation change.',{unit:'rise/run',at:[x,z]})
      if(run==='lake'||run==='marsh')assert(q.y===p.y,'Set a level reach across the water')
    }
    const limit=jump?jump.speed:Math.min(h.topMps,Math.sqrt(h.recoveryMps2*len*len/(6*Math.abs(q.y-p.y)||1e-12)))
    const land=(s)=>{
      const u=s/len
      return [mix(p.y,q.y,ramp(0,1,u)),(q.y-p.y)*6*u*(1-u)/len,'land']
    }
    sections.push({id:p.id,run,start:total,len,limit,
      breaks:jump?[jump.start,jump.offset,jump.apexM,jump.touch,jump.rest]:[],
      at(s){
        const [y,grade,phase]=(jump?.profile??land)(s)
        return {x:x+s*tx,z:z+s*tz,y,tx,tz,grade,curve:0,phase,level:jump?q.y:y}
      }})
    total+=len
    if(q.length<1e-7)continue
    const curve=Math.sign(q.theta)/q.radius
    const approach=Math.min(h.topMps,Math.sqrt(h.lateralMps2*(q.radius-(width-h.width)/2)))
    const [ex,ez]=q.enter
    sections.push({id:q.id+'@turn',run:q.run==='falls'?'city':q.run,start:total,len:q.length,
      limit:approach,breaks:[],at(s){
        const a=s*curve,c=Math.cos(a),b=Math.sin(a)
        return {x:ex+(b*tx-(1-c)*tz)/curve,z:ez+(b*tz+(1-c)*tx)/curve,
          y:q.y,tx:c*tx-b*tz,tz:b*tx+c*tz,grade:0,curve,phase:'land',level:q.y}
      }})
    total+=q.length
  }
  assert(total<100000,'Break this route into smaller circuits')
  return {sections,drops,total}
}
function envelope(arr,h,length){
  const n=arr.length
  // A corner limits both ends of a straight. A cyclic forward pass caps
  // acceleration and the reverse pass reserves braking distance.
  for(const direction of [1,-1]){
    const a=direction>0?h.accelMps2:h.brakeMps2
    for(let i=0;i<2*n;i++){
      const left=arr[((i*direction)%n+n)%n],right=arr[(((i+1)*direction)%n+n)%n]
      const ds=direction*(right.s-left.s)
      const cap=Math.sqrt(left.speed**2+2*a*(ds<0?length+ds:ds))
      right.speed=Math.min(right.speed,cap)
    }
  }
  for(const r of arr)assert(r.speed+1e-6>=h.minMps,'Minimum speed infeasible at '+r.id+'. Increase the radius or soften the grade.')
}
export function line(route,h,spacing=2){
  assert(valid(spacing,.15,6),'Invalid sampling interval')
  const {sections,drops,total}=alignment(route,h),rows=[]
  const runs=[]
  for(const [i,section] of sections.entries()){
    const {len,start,id,run,at,limit,breaks}=section
    const stops=[0,...breaks,len],first=rows.length
    const prev=sections[(i+sections.length-1)%sections.length]
    for(let k=1;k<stops.length;k++){
      const a=stops[k-1],b=stops[k]
      if(b-a<1e-8)continue
      const count=Math.ceil((b-a)/spacing)
      for(let j=0;j<count;j++){
        const d=mix(a,b,j/count)
        rows.push({id,run,s:start+d,offset:d,...at(d),speed:d===0?Math.min(limit,prev.limit):limit})
      }
    }
    runs.push({id,run,start,len,limit,first,count:rows.length-first})
  }
  envelope(rows,h,total)
  for(const drop of drops){
    for(const r of rows)if(r.id===drop.from&&r.offset>=drop.start&&r.offset<=drop.rest)
      assert(r.speed+1e-6>=drop.speed,'Approach or runout too short to hold launch speed at '+drop.from)
  }
  rows.push({...rows[0],s:total})
  let seconds=0
  for(let i=0;i<rows.length;i++){
    const r=rows[i],prev=rows[i-1]
    if(prev)seconds+=2*(r.s-prev.s)/(r.speed+prev.speed)
    r.seconds=seconds
  }
  return {schema:1,width:route.width,verge:route.verge??3,length:total,seconds,vehicle:h,runs,drops,rows}
}

