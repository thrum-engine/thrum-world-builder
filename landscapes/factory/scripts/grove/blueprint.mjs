import {blueprintSchema} from './blueprint-schema.mjs'
import sharp from 'sharp'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {survey,sample,section} from './survey.mjs'
import {pathProfiles,waterProfiles,sightline} from './path-profile.mjs'
import {layoutFor,featureDistance} from './layout.mjs'
import {wallBodies,measureTerraces} from './foundation.mjs'
import {measurePads} from './support.mjs'
import {lineConflict} from './line-clearance.mjs'
import {checkWalkway} from './walkway-check.mjs'
import {clamp,rounded} from './math.mjs'
import {sha,save,stamp,fileHash,publish,tools,json} from './files.mjs'
import {drawBlueprint} from './blueprint-draw.mjs'
import {accessSurvey} from './dry-access.mjs'

function detailWindow(bounds,views,window){
  const [l,t,r,b]=bounds
  if(window){
    const [x,z,u,v]=window
    assert(window.length===4&&window.every(Number.isFinite)&&x>=l&&z>=t&&u<=r&&v<=b&&u-x>=4&&v-z>=4,
      'Use --bounds=x0,z0,x1,z1 inside the survey, at least 4 metres across')
    return window
  }
  const span=(lo,hi,values,min)=>{
    let a=values.length?hi:(lo+hi)/2,c=values.length?lo:a
    for(const n of values){a=Math.min(a,clamp(n,lo,hi));c=Math.max(c,clamp(n,lo,hi))}
    const size=Math.min(hi-lo,Math.max(min,Math.ceil(c-a)+24))
    const start=clamp(Math.round((a+c-size)/2),lo,hi-size)
    return [start,start+size]
  }
  const [x,u]=span(l,r,views.map(v=>v.x),120)
  const [z,v]=span(t,b,views.map(v=>v.z),80)
  return [x,z,u,v]
}

// Frame the layout the designer is working on. A camera at the start of
// a path shouldn't crop its destination. Broad catchment and planting
// controls are still visible in the overview and never drive the zoom.
export function detailBounds(extent,cameras,world,bounds){
  const focus=cameras.filter(v=>v.height<4)
  const add=([x,z],r=0)=>{
    focus.push({x:x-r,z:z-r})
    if(r)focus.push({x:x+r,z:z+r})
  }
  for(const path of world.paths??[])for(const p of path.points)add(p,path.width/2)
  for(const f of world.features??[]){
    if(f.kind==='sightline')continue
    if(f.center)add(f.center,f.size?Math.hypot(...f.size)/2:f.radius??0)
    if(f.points)for(const p of f.points)add(p,(f.width??0)/2)
  }
  return detailWindow(extent,focus,bounds)
}

export function blueprint({world,spec,views,source,works,study},player,bounds){
  const data=survey(world,source)
  const {grid:{origin:[x,z],width,length}}=world
  const extent=[x,z,x+width,z+length]
  const cameras=views.filter(v=>[v.x,v.z,v.height,v.yaw,v.pitch].every(Number.isFinite)&&
    v.x>=x&&v.x<=x+width&&v.z>=z&&v.z<=z+length)
  const detail=detailBounds(extent,cameras,world,bounds)
  const profiles=pathProfiles(world,data,player)
  const paths=profiles.map(p=>p.summary)
  const dry=world.river.enabled===false,flood=spec.hydrologyReport
  let low=Infinity,high=-Infinity,wet=0
  for(let i=0;i<data.h.length;i++){
    const y=data.h[i]
    low=Math.min(low,y);high=Math.max(high,y)
    if(flood){
      const {kind,mean}=flood.controls
      const stage=mean+(kind==='river'?data.rows[Math.floor(i/data.nx)].stage:0)
      if(y<stage&&data.fields.flood_threshold[i]<=stage+1e-6)wet++
    }else if(!dry&&y<data.rows[Math.floor(i/data.nx)].stage)wet++
  }
  const features=[
    ...world.features??[],
    ...(spec.forest?.clearings??[]).map(({x,z,radius},i)=>({id:'clearing-'+i,kind:'clearing',center:[x,z],radius})),
    ...(spec.reserved??[]).map(([x,z,radius],i)=>({id:'reserve-'+i,kind:'reserve',center:[x,z],radius})),
    ...(spec.anchors??[]).map(([id,asset,x,z])=>({id,asset,kind:'anchor',center:[x,z]})),
    ...(spec.zones??[]).map(f=>({id:f.id,kind:'zone',radius:f.radius,...(f.path?{points:f.path}:{center:f.center})})),
    ...(world.edits??[]).map(({x,z,radius,raise=0},i)=>({id:'edit-'+i,kind:'edit',center:[x,z],radius,raise})),
    ...(study.logs??[]).map(({id,start,end,radius})=>({id,kind:'log',points:[start,end],radius})),
    ...(works?.plots??[]).map(({id,x,z,width})=>({id,kind:'lot',center:[x,z],size:[width,width]}))
  ]
  const choices=(spec.decisions??[]).map(({action,id,x,z})=>action==='keep'?{action,id,center:[x,z]}:{action,id})
  const design=layoutFor(world),conflicts=[]
  function protect(id,[x,z],radius=0,[endX,endZ]=[x,z]){
    const feature=design.blocker({x,z,radius,endX,endZ})
    if(feature)conflicts.push({code:'placement',feature,id,at:[x,z],
      suggestion:'Move '+feature+' clear of '+id+' or revise the placement in the game.'})
  }
  for(const p of choices)if(p.center){
    protect(p.id,p.center)
    if(!dry&&sample(data,world,...p.center)<=section(world,p.center[1]).stage){
      const source=design.water.find(f=>featureDistance(f,...p.center)<f.feather)
      conflicts.push({code:'placement',feature:source?.id??'river',id:p.id,at:p.center,
        suggestion:'Keep the ground under '+p.id+' above water. Adjust the bank or water level.'})
    }
  }
  for(const p of features){
    if(p.kind==='anchor')protect(p.id,p.center)
    if(p.kind==='log')protect(p.id,p.points[0],p.radius,p.points[1])
  }
  for(const f of design.embeds)for(const wall of wallBodies(f)){
    const hit=design.blocker(wall)
    if(hit)conflicts.push({code:'placement',feature:hit,id:f.id,at:[wall.x,wall.z],
      suggestion:'Move '+hit+' clear of the wall or end it on the entry apron.'})
  }
  const lines=design.lines.map(({id,radius,length,posts,spans,bodies})=>{
    for(const body of bodies){
      const feature=lineConflict(world,design,body)
      if(feature)conflicts.push({code:'placement',feature,id:body.id,at:[body.x,body.z],
        suggestion:'Move '+id+' clear of '+feature+' or leave a gap through the crossing.'})
    }
    return {id,radius,length,spans,posts:posts.map(p=>({...p,level:sample(data,world,...p.center)}))}
  })
  const ground=(x,z)=>sample(data,world,x,z)
  const pads=measurePads(design.footprints,world.grid,ground)
  const walkways=design.walkways.map(f=>checkWalkway(f,world,ground,player))
  const terraces=design.embeds.filter(f=>f.benches).map(f=>({id:f.id,
    tiers:measureTerraces(f,ground,ground(...f.center),world.grid)}))
  const {erosionReport:storm,settlementReport:settlement}=spec
  const erosion=storm&&{passes:storm.controls.passes,changed:storm.changed,sinks:storm.sinks,maxCut:storm.maxCut,
    maxFill:storm.maxFill,netM3:storm.netM3,erodedM3:storm.erodedM3,depositedM3:storm.depositedM3,
    exportedM3:storm.exportedM3,suspendedM3:storm.suspendedM3,slumpedM3:storm.slumpedM3,
    abrasionM3:storm.abrasionM3,saltationM3:storm.saltationM3,roundoffM3:storm.roundoffM3,arms:storm.arms??[]}
  const summary={schema:1,id:spec.id,name:spec.name??spec.id,units:'metres',bounds:extent,detail,
    ...(erosion?{erosion}:{}),...(settlement?{settlement}:{}),
    ...(flood?{hydrology:{...flood.controls,locked:flood.locked,lowWetM2:flood.lowWetM2,meanWetM2:flood.meanWetM2,
      highWetM2:flood.highWetM2,surgeWetM2:flood.surgeWetM2,isolatedM2:flood.isolatedM2,intertidalM2:flood.intertidalM2,
      scourM3:flood.scourM3,accretionM3:flood.accretionM3,exportedM3:flood.exportedM3,
      access:accessSurvey(data,world,profiles),...(flood.earthwork?{earthwork:flood.earthwork}:{})}}:{}),
    ...(pads.length?{pads}:{}),
    ...(terraces.length?{terraces}:{}),
    ...(walkways.length?{walkways}:{}),
    ...(spec.geology?.incision?{incision:spec.geology.incision}:{}),
    earthwork:spec.grading?.earthwork??null,
    elevation:[rounded(low,3),rounded(high,3)],contourInterval:Math.max(1,Math.ceil((high-low)/25)),
    heights:sha(Buffer.from(data.h.buffer,data.h.byteOffset,data.h.byteLength)),
    water:{enabled:!dry||!!flood,submergedSampleFraction:rounded(wet/data.h.length,5),profiles:waterProfiles(world,data),
      course:dry?[]:world.river.course.map(([z,x])=>[x,z])},
    player:{radius:player.radius,maxGrade:player.maxGrade??1,wadingDepth:player.wadingDepth},
    paths,features,choices,conflicts,...(lines.length?{lines}:{}),sightlines:cameras.map(v=>sightline(world,data,v))}
  return {summary,profiles,data,world,track:works?.track}
}

export async function publishBlueprint(out,land,player,bounds,options){
  return publishChart(out,land,blueprint(land,player,bounds),options)
}
export async function publishChart(out,land,chart,options){
  const {summary}=chart
  const views=options?await (await import('./blueprint-views.mjs')).planViews(chart,land,options):null
  const key=stamp([summary,blueprintSchema,land.world,land.spec.construction,sharp.versions,process.platform,
    ...(views?[views.key]:[]),
    ...['blueprint-draw','blueprint','path-profile','walkway','../world/deck'].map(name=>fileHash(join(tools,name+'.mjs')))])
  const dir=join(out,'blueprints',summary.id+'-'+key)
  await publish(dir,async folder=>{
    const perspective=await views?.draw(folder)
    save(join(folder,'blueprint.json'),perspective?{...summary,perspective}:summary)
    save(join(folder,'blueprint.schema.json'),blueprintSchema)
    await drawBlueprint(chart,join(folder,'blueprint.png'))
    const files=['blueprint.json','blueprint.png','blueprint.schema.json',...perspective?.images.map(v=>v.file)??[]]
    return {key,files:Object.fromEntries(files.map(f=>[f,fileHash(join(folder,f))]))}
  })
  const perspective=views?json(join(dir,'blueprint.json')).perspective:null
  const {erosion,hydrology,settlement}=summary
  return {id:summary.id,map:join(dir,'blueprint.png'),summary:join(dir,'blueprint.json'),schema:join(dir,'blueprint.schema.json'),
    ...(erosion?{erosion}:{}),
    ...(hydrology?{hydrology}:{}),
    ...(settlement?{settlement:{streets:settlement.streets.map(({id,length,bends,maxGrade,minCrest,minDip,clear})=>
      ({id,length,bends,maxGrade,minCrest,minDip,clear})),lots:settlement.lots.length,rejected:settlement.rejected.length,
      components:settlement.graph.components,doors:Object.keys(settlement.graph.doors).length,issues:settlement.issues}}:{}),
    ...(perspective?{perspective:{...perspective,images:perspective.images.map(v=>({...v,file:join(dir,v.file)}))}}:{}),
    elevation:summary.elevation,earthwork:summary.earthwork,paths:summary.paths.map(({points,...p})=>p),features:summary.features.length,
    ...(summary.pads?{pads:summary.pads}:{}),
    ...(summary.incision?{incision:summary.incision}:{}),
    ...(summary.lines?{lines:summary.lines.map(f=>({id:f.id,posts:f.posts.length,spans:f.spans.length}))}:{}),
    ...(summary.walkways?{walkways:summary.walkways}:{}),
    waterProfiles:summary.water.profiles,conflicts:summary.conflicts,sightlines:summary.sightlines.length}
}
