// A bounded, steady game-world study. Solve a surface upstream from the
// tide line and allocate one conserved discharge across the through route.
// Each section is the wetted interval around the authored +Z channel.
// Disconnected hollows can store water but cannot supply velocity.
import {floodSurvey} from './hydrology.mjs'
import {throughFlow,current} from './current.mjs'
import {requireValue} from './problems.mjs'
import {clamp} from './math.mjs'
import {triangleStage} from './water-surface.mjs'
import {sample} from './survey.mjs'
import {accessSurvey} from './dry-access.mjs'

export const seasonalAssumptions=[
  'Independent, steady comparison on the final graded bed. No additional erosion, storage or surge timing.',
  'One +Z reach with absolute sea Y at the mouth. Inflow is direct or event runoff divided over the stated hours, plus base flow.',
  'Wide-channel Manning strips, downstream critical control or higher sea, negligible acceleration. No salinity, waves or tidal reversals.',
  'Backwater is stage rise versus the lower of this sea and the authored low outlet, at the same inflow. Report its reach above 0.02 m.',
  'Stage uses the requested inflow. Current is a through-flow cue capped at 2.5 m/s downstream, limited by the tightest whole section.',
  'Wet lateral boundaries mark a clipped study. Extend the survey to close the banks before interpreting area or discharge.',
  'Access uses Grove ground and path elevations. Recheck elevated decks with drywalk. Berths are point checks, not hull sweeps.'
]

const fail=(ok,key,value,limit,message)=>requireValue(ok,message,'ESTUARY','estuary/'+key,value,limit,message)

export function inflow({flow,catchment}){
  if(!catchment)return {flowM3s:flow}
  const {areaKm2,rainMm,hours,runoff,baseM3s=0}=catchment
  // 1 mm over a square kilometre is 1,000 cubic metres.
  const runoffM3=areaKm2*rainMm*1000*runoff
  const flowM3s=baseM3s+runoffM3/(hours*3600)
  fail(flowM3s<=5000,'catchment',flowM3s,5000,'Use a smaller catchment or a longer runoff period.')
  return {flowM3s,runoffM3,hours,baseM3s}
}

// Wide-section approximation. Integrate parallel strips on the existing
// metre grid and project onto a cross section normal to the channel.
// Conveyance increases monotonically with stage, even over flat benches.
function rating(h,nx,row,y,mouth){
  const k=row.index
  if(h[k]>=y)return 0
  let a=k,b=k,sum=0
  while(a>row.first&&h[a-1]<y)a--
  while(b<row.first+nx-1&&h[b+1]<y)b++
  for(let i=a;i<=b;i++){
    const d=y-h[i]
    sum+=d*(mouth?Math.sqrt(d):Math.cbrt(d*d))
  }
  return sum*row.normal
}

// Ignore acceleration and storage. For each upstream section solve
// Q = K(y) sqrt((y - downstream) / distance), using a Manning roughness.
// At a free outlet use a shallow critical-flow control. The tide can
// drown it. This is a stage estimate, not a transient wave simulation.
function stages(h,nx,sections,sea,q,n){
  // Integrate in double precision. Rounding every section to a float32
  // would accumulate a fictitious slope across a long near-flat sea.
  const heads=new Float64Array(sections.length)
  if(q===0)return heads.fill(sea)
  for(let j=sections.length-1;j>=0;j--){
    const row=sections[j],mouth=j===sections.length-1,next=mouth?sea:heads[j+1]
    const carry=y=>rating(h,nx,row,y,mouth)*(mouth?Math.sqrt(9.81):Math.sqrt((y-next)/row.span)/n)
    let lo=Math.max(next,h[row.index]),hi=lo
    if(!mouth||carry(lo)<q){
      hi+=.25
      while(carry(hi)<q&&hi-lo<4096)hi=lo+2*(hi-lo)
      fail(carry(hi)>=q,'flow',q,null,'Reduce the flow or widen the outlet.')
      for(let k=0;k<38&&hi-lo>1e-9;k++){
        const mid=(lo+hi)/2
        if(carry(mid)<q)lo=mid
        else hi=mid
      }
    }
    heads[j]=hi
  }
  return heads
}

function channelRows(data,world){
  const {rows,nx}=data,{step,origin:[x0,z0]}=world.grid
  fail(world.river&&world.river.enabled!==false,'river',null,null,'Choose a surveyed +Z river ending at the sea.')
  const sections=rows.map(({center},j)=>{
    const x=Math.round((center-x0)/step)
    fail(x>0&&x<nx-1,'river',center,[x0,x0+(nx-1)*step],'Keep the channel axis between two banks at every section.')
    const span=Math.hypot(step,center-rows[j+1<rows.length?j+1:j-1].center)
    return {first:j*nx,index:j*nx+x,span,normal:step*step/span,x:center,z:z0+j*step}
  })
  let distance=0
  for(let j=sections.length-1;j>=0;j--){
    const row=sections[j]
    if(j+1<sections.length)distance+=row.span
    row.fromMouth=distance
  }
  return sections
}

function access(world,data,heads,q){
  // Only the mouth, and the head when there is inflow, supply water.
  // Never seed every row along an isolated branch beyond a saddle.
  const offsite=world.grid.origin[0]-world.grid.step
  const rows=data.rows.map(({center},j)=>({
    center:j===data.nz-1||(!j&&q>0)?center:offsite,stage:heads[j]
  }))
  const controls={kind:'river',low:-1,mean:0,high:1,surge:1,events:0,strength:0}
  const {flood_threshold}=floodSurvey(world,{h:data.h,nx:data.nx,nz:data.nz,rows},controls)
  return flood_threshold
}

function transport(chart,world,nx,nz,requested){
  const through=throughFlow(chart,nx,nz),step=world.grid.step
  const {width,depth}=world.river
  const apply=q=>current(chart,nx,nz,step,{width,depth,speed:q/(width*depth*.61)},through)
  const {rangeM3s:[capacity]}=apply(requested)
  const delivered=capacity<requested-1e-6?capacity:requested
  // Never report a full inflow upstream and silently lose part of it in
  // a constriction. The least capacity governs the whole visual current.
  if(delivered<requested)apply(delivered)
  let min=Infinity,max=0,openRows=0,peakMs=0,peakDownstreamMs=0
  for(let j=0;j<nz;j++){
    let sum=0
    for(let i=j*nx;i<(j+1)*nx;i++){
      const p=4*i
      sum+=(chart[p+1]-chart[p])*step*chart[p+3]
      peakMs=Math.max(peakMs,Math.hypot(chart[p+2],chart[p+3]))
      peakDownstreamMs=Math.max(peakDownstreamMs,chart[p+3])
    }
    min=Math.min(min,sum)
    max=Math.max(max,sum)
    if([j*nx,(j+1)*nx-1].some(i=>chart[4*i]<chart[4*i+1]))openRows++
  }
  return {deliveredM3s:delivered,limited:delivered<requested,
    unassignedM3s:requested-delivered,rangeM3s:[min,max],peakMs,peakDownstreamMs,openRows,
    maxErrorM3s:Math.max(Math.abs(min-delivered),Math.abs(max-delivered))}
}

export function seasonalWater(data,world,forcing){
  const {h,nx,nz,hydrologyReport:{controls}}=data
  const {sea,roughness=.04}=forcing
  const sections=channelRows(data,world),budget=inflow(forcing),q=budget.flowM3s
  const base=controls.kind==='river'?data.rows.at(-1).stage:0
  const referenceSea=Math.min(sea,base+controls.low)
  const heads=Float32Array.from(stages(h,nx,sections,sea,q,roughness))
  const reference=referenceSea===sea?heads:Float32Array.from(stages(h,nx,sections,referenceSea,q,roughness))
  const threshold=access(world,data,heads,q)
  const depth=new Float32Array(h.length),backwater=new Float32Array(h.length)
  const chart=new Float32Array(4*h.length)
  let wetM2=0,backwaterM=0,maximumDepthM=0,backwaterM2=0
  for(let j=0;j<nz;j++){
    const rise=Math.max(0,heads[j]-reference[j])
    const row=sections[j]
    row.level=heads[j];row.reference=reference[j]
    if(rise>=.02&&threshold[row.index]<=heads[j]&&h[row.index]<heads[j])
      backwaterM=Math.max(backwaterM,row.fromMouth)
    for(let i=0;i<nx;i++){
      const k=j*nx+i
      const wet=threshold[k]<=heads[j]&&heads[j]>h[k]
      chart[4*k]=h[k]
      chart[4*k+1]=wet?heads[j]:h[k]
      if(!wet)continue
      const area=world.grid.step**2*(i===0||i===nx-1?.5:1)*(j===0||j===nz-1?.5:1)
      wetM2+=area
      depth[k]=heads[j]-h[k]
      maximumDepthM=Math.max(maximumDepthM,depth[k])
      backwater[k]=rise
      if(rise>=.02)backwaterM2+=area
    }
  }
  const flux=transport(chart,world,nx,nz,q)
  const flowX=new Float32Array(h.length),flowZ=new Float32Array(h.length)
  for(let k=0;k<h.length;k++){
    flowX[k]=chart[4*k+2]
    flowZ[k]=chart[4*k+3]
  }
  const profile=sections.map(({x,z,index,level,reference,fromMouth})=>({
    x,z,level,reference,fromMouth,bed:h[index],speed:Math.hypot(flowX[index],flowZ[index])}))
  const summary={...budget,sea,referenceSea,roughness,...flux,maximumDepthM,wetM2,backwaterM,backwaterM2}
  const point=([x,z])=>{
    const {origin:[x0,z0],step}=world.grid
    const a=clamp((x-x0)/step,0,nx-1),b=clamp((z-z0)/step,0,nz-1)
    const i=Math.min(nx-2,Math.floor(a)),j=Math.min(nz-2,Math.floor(b))
    const y=sample(data,world,x,z),d=heads[j]-heads[j+1]
    const stage=heads[j]-(b-j)*d
    const crest=triangleStage(threshold,j*nx+i,nx,a-i>=b-j,y,d,b-j)
    const wet=stage+1e-6>=crest&&stage>y
    const ref=reference[j]+(b-j)*(reference[j+1]-reference[j])
    const flow=v=>sample({h:v,nx,nz},world,x,z)
    return {stage,depth:wet?stage-y:0,speed:wet?Math.hypot(flow(flowX),flow(flowZ)):0,
      backwater:wet?Math.max(0,stage-ref):0}
  }
  return {summary,profile,point,fields:{depth,backwater,flowX,flowZ}}
}

// Keep the coordinates of the worst station for each named support so
// an agent can adjust just that crossing and rerun the identical study.
export function seasonalRisks({point},data,world,profiles,player,sites){
  const records=new Map(),recommendations=[]
  const {freeboard}=data.hydrologyReport.controls
  const fords=new Set((world.paths??[]).filter(p=>p.crossing==='ford').map(p=>p.id))
  const checks=accessSurvey(data,world,profiles,(id,x,z,y)=>{
    const {stage,depth}=point([x,z])
    const d=stage-y
    // depth is zero in dry hollows even when the sea is above them.
    if(depth>0&&d>(records.get(id)?.depth??0))records.set(id,{id,at:[x,z],depth:d,liftM:d+freeboard})
  })
  const dryFailures=[],blocked=[]
  for(const {id,kind} of checks){
    const row=records.get(id)
    if(!row)continue
    if(row.depth>player.wadingDepth)blocked.push(row)
    if(!fords.has(id)){
      dryFailures.push(row)
      recommendations.push({...row,kind,action:'inspect-deck-or-lift',targetY:point(row.at).stage+freeboard})
    }else if(row.depth>player.wadingDepth)recommendations.push({...row,kind,action:'review-crossing'})
  }
  const stranded=[]
  const probes=sites.map(({id,kind,at,berth,height})=>{
    const p={id,kind,at,height,...point(at)}
    if(berth){
      p.clearanceM=p.depth-berth.draft-berth.margin
      if(p.clearanceM<0){
        const deficit={id,at,clearanceM:p.clearanceM}
        stranded.push(deficit)
        recommendations.push({...deficit,action:'review-mooring'})
      }
    }
    return p
  })
  return {sites:probes,dryFailures,blocked,stranded,recommendations}
}
