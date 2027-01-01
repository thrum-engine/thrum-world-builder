// A district lowers to ordinary Grove paths and pads. No mesh, building
// style or vehicle type is selected here. The receiving game resolves the
// optional kit IDs and owns the entrances and activities placed on them.
import {issue,requireValue} from './problems.mjs'
import {sample} from '../world/terrain.mjs'
import {designStreet,inspectStreet,lineOf} from './street-profile.mjs'
import {subdivide} from './parcels.mjs'
import {traverse} from './path-profile.mjs'
import {pavement} from './pavement.mjs'
import {layoutFor} from './layout.mjs'
import {elevate,inspectElevated} from './elevated.mjs'
import {bearing,foundationPlan} from './foundation.mjs'

const between=(x,a,b)=>Number.isFinite(x)&&x>=a&&x<=b
function validate(request,world,player){
  const check=(ok,name,value,advice)=>requireValue(ok,advice,'STREET_INPUT','settlement/'+name,value,null,advice)
  check(request&&typeof request==='object'&&!Array.isArray(request)&&Object.keys(request).every(k=>k==='streets'),
    '',null,'Supply settlement.streets.')
  check(Array.isArray(request.streets)&&request.streets.length>0&&request.streets.length<=128,
    'streets',request.streets?.length,'Use between one and 128 named streets.')
  const names=['id','kind','points','width','speed','maxGrade','shoulder','switchbacks','lots','deck']
  const {origin:[x,z],width:w,length:l}=world.grid
  const ids=new Set()
  return request.streets.map((s,i)=>{
    const at='streets/'+i
    check(s&&typeof s==='object'&&!Array.isArray(s),at,null,'Use a street object.')
    for(const k of Object.keys(s))check(names.includes(k),at+'/'+k,k,'Choose a listed street control.')
    const {id,kind='road',width=kind==='road'?5:2,speed=7,points,maxGrade=kind==='road'?.125:Math.min(.5,player.maxGrade??1),
      shoulder=kind==='road'?3:1.75,switchbacks=true}=s
    check(typeof id==='string'&&/^[a-z][a-z0-9-]{0,40}$/.test(id)&&!ids.has(id)&&id!=='trail',
      at+'/id',id,'Give each street a unique lowercase ID.')
    ids.add(id)
    check(['road','footpath'].includes(kind),at+'/kind',kind,'Choose road or footpath.')
    check(between(width,kind==='road'?3:1.2,32)&&between(shoulder,1,16),at+'/width',width,
      'Use 3–32 m on roads, 1.2–32 m on paths and 1–16 m shoulders.')
    check(between(speed,.1,80)&&between(maxGrade,.005,kind==='road'?.125:1),at+'/speed',speed,
      'Set a speed in m/s and grade as rise/run, at most 1:8 on a road.')
    check(typeof switchbacks==='boolean',at+'/switchbacks',switchbacks,'Use a boolean switchback option.')
    if(s.deck!==undefined){
      check(kind==='footpath'&&width<=12&&!s.lots&&s.deck&&typeof s.deck==='object'&&!Array.isArray(s.deck)
        &&Object.keys(s.deck).every(k=>['asset','support','guard','tread','boardGap'].includes(k)),
        at+'/deck',null,'Use a supported pedestrian deck up to 12 m wide. Keep frontages on land.')
    }
    check(Array.isArray(points)&&points.length>=2&&points.length<=1024,at+'/points',points?.length,
      'Provide two or more [x,z] points in world metres.')
    for(const [j,p] of points.entries()){
      const margin=width/2
      check(Array.isArray(p)&&p.length===2&&between(p[0],x+margin,x+w-margin)&&between(p[1],z+margin,z+l-margin)
        &&(!j||Math.hypot(p[0]-points[j-1][0],p[1]-points[j-1][1])>=1),
        at+'/points/'+j,p,'Keep the full width inside the survey and leave at least a metre between points.')
    }
    return {...s,kind,width,speed,maxGrade,shoulder,switchbacks}
  }).sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0)
}

export function planSettlement(world,data,spec,player={}){
  const rows=validate(spec.settlement,world,player)
  const streets=rows.map(s=>s.deck?elevate(s,world,data,player):designStreet(s,world,data))
  const profiles=new Map(streets.filter(s=>!s.feature).map(s=>[s.street.id,s]))
  const paths=streets.map(({street:{id,width,kind,shoulder,maxGrade},line})=>({id,kind,width,shoulder,maxGrade,points:line.points}))
  const features=[...world.features??[],...streets.filter(s=>s.feature).map(s=>s.feature)]
  const district={...world,paths:[...world.paths??[],...paths],features}
  const {lots,rejected,pads}=subdivide(district,data,streets,spec)
  return {world:{...district,features:[...features,...pads]},streets,profiles,lots,rejected}
}

function inspectApproach(lot,world,ground,resolution){
  const {approach:[x,z],entry:[a,b],elevation,center,size,yaw}=lot
  const length=Math.hypot(a-x,b-z),tx=(a-x)/length,tz=(b-z)/length
  let grade=0,wet=false
  for(const side of [0,-.6,.6]){
    const shift=([u,v])=>[u+tz*side,v-tx*side]
    let prev
    traverse(world.grid,shift([x,z]),shift([a,b]),(u,v,t)=>{
      const y=ground(u,v)
      if(world.river.enabled!==false&&y<=(world.river.datum??0)-v*world.river.fall)wet=true
      if(prev)grade=Math.max(grade,Math.abs(y-prev.y)/((t-prev.t)*length))
      prev={y,t}
    },resolution)
  }
  // Inspect the building wall line, threshold and two jambs separately
  // from the larger pad that the layout pass graded beneath them.
  const body=foundationPlan({id:lot.id,center,size,yaw,elevation,
    entry:{side:'+z',width:Math.min(1.4,size[0]-.31),depth:.5}},()=>true)
  const {maxError}=bearing(body,ground,elevation,world.grid,resolution)
  return {width:1.2,grade,wet,maxError}
}

export function inspectSettlement(plan,data,player={}){
  const {world}=plan
  const ground=(x,z)=>sample(data,world,x,z)
  return inspect(plan,ground,player,1)
}

// Remeasure the delivered detail triangles. An extra centimetre of
// displacement can turn a legal crest into a jump at vehicle speed.
export function verifySettlement(report,world,ground,player={},resolution=1){
  const streets=report.streets.map(street=>{
    const line=lineOf(world.paths.find(p=>p.id===street.id).points)
    const steps=street.centerline.length-1
    return {street:{...street,maxGrade:street.limit},line,steps,step:line.length/steps,bends:street.bends}
  })
  return inspect({...report,world,streets},ground,player,resolution)
}

function inspect(plan,ground,player,resolution){
  const {world}=plan
  const {walkways}=layoutFor(world)
  const streets=plan.streets.map(s=>{
    const deck=walkways.find(w=>w.path===s.street.id)
    return deck?inspectElevated(s.street,deck,world,ground,player,resolution):inspectStreet(s,world,ground,resolution)
  })
  const lots=plan.lots.map(lot=>({...lot,access:inspectApproach(lot,world,ground,resolution)}))
  const issues=[]
  for(const s of streets)if(!s.clear){
    const path='settlement/streets/'+s.id
    if(s.maxGrade>s.limit+1e-6)issues.push(issue('STREET_GRADE',path,s.maxGrade,s.limit,
      'Lengthen the climb or move the bend away from nearby grading.',{id:s.id,at:s.worst,unit:'rise/run'}))
    for(const [name,radius,at] of [['crest',s.minCrest,s.crestAt],['dip',s.minDip,s.dipAt]]){
      if(s.limits&&radius!==null&&radius<s.limits[name])issues.push(issue('STREET_'+name.toUpperCase(),path,
        radius,s.limits[name],'Ease this transition or lower the road speed.',{id:s.id,at,unit:'m'}))
    }
  }
  for(const p of lots){
    const path='settlement/streets/'+p.street+'/lots/'+p.address,location={id:p.id,at:p.entry}
    if(p.access.wet)issues.push(issue('DOOR_WATER',path,1,0,'Move the frontage above the waterline.',location))
    if(p.access.grade>(player.maxGrade??1))issues.push(issue('DOOR_GRADE',path,p.access.grade,player.maxGrade??1,
      'Lengthen the approach or move the frontage to a gentler slope.',{...location,unit:'rise/run'}))
  }
  const graph=pavement(world,lots,ground,player,resolution)
  return {streets,lots,rejected:plan.rejected,issues,graph}
}
