// Diagnostic probes share the survey's triangle interpolation and saddle
// test, including inside partially inundated triangles. Distances are m.
import {sample} from './survey.mjs'
import {waterHistory} from './hydrology.mjs'
import {accessSurvey} from './dry-access.mjs'
import {requireValue} from './problems.mjs'

export const stages=['low','mean','high','surge']
const byStage=read=>Object.fromEntries(stages.map(k=>[k,read(k)]))
const fail=(ok,id,actual,limit,how)=>requireValue(ok,how,'FLOOD_STUDY',id,actual,limit,how)

export function landmarks(data,world,profiles,{points={},berths={}},baseline,previous){
  const {origin:[x0,z0],width,length}=world.grid
  const bounds=[x0,z0,x0+width,z0+length]
  const records=[],ids=new Set()
  const {controls}=data.hydrologyReport
  const read=(h,at)=>sample({...data,h},world,...at)
  function add(id,kind,at,boat){
    if(!at)return
    const [x,z]=at
    const inside=x>=x0&&x<=x0+width&&z>=z0&&z<=z0+length
    if(!inside&&!['point','berth'].includes(kind))return
    fail(inside,id,at,bounds,'Move '+id+' inside the survey.')
    fail(!ids.has(id),id,id,null,'Use a distinct local ID for each landmark, path, feature and berth.')
    ids.add(id)
    const height=read(data.h,at),water=waterHistory(data,world,x,z)
    const depths=byStage(stage=>{
      const level=water.high_water-controls.high+controls[stage]
      return level+1e-6>=water.flood_threshold?Math.max(0,level-height):0
    })
    const record={id,kind,at,height,deltaM:height-read(baseline,at),
      ...(previous?{stepM:height-read(previous,at)}:{}),...water,depths}
    if(data.weatherReport)record.weather=Object.fromEntries(Object.keys(data.weatherReport.hashes)
      .map(field=>[field,read(data.fields[field],at)]))
    if(boat){
      const {draft,margin=0}=boat
      const clearance=byStage(k=>depths[k]-draft-margin)
      record.berth={draft,margin,clearance,stranded:stages.filter(k=>clearance[k]<0)}
    }
    records.push(record)
  }
  for(const [id,boat] of Object.entries(berths))add(id,'berth',boat.at,boat)
  for(const [id,at] of Object.entries(points))add(id,'point',at)
  for(const f of world.features??[])add(f.id,f.kind,f.center??f.points?.[Math.floor(f.points.length/2)])
  for(const {samples,summary:{id}} of profiles){
    const p=samples[Math.floor(samples.length/2)]
    if(p)add(id,'path',[p.x,p.z])
  }
  return records
}

// Retain each stage's greatest encroachment, not only the worst storm.
// Wading capability is independent of the designer's dry-access target.
export function accessHistory(data,world,profiles,player){
  const {controls}=data.hydrologyReport
  const history=new Map()
  const examine=(id,x,z,y,crest,base)=>{
    if(!history.has(id))history.set(id,byStage(()=>({depth:0,at:null})))
    const record=history.get(id)
    for(const k of stages){
      const stage=base+controls[k],d=stage-y
      if(stage+1e-6>=crest&&d>record[k].depth)record[k]={depth:d,at:[x,z]}
    }
  }
  const access=accessSurvey(data,world,profiles,examine)
  const fords=new Set((world.paths??[]).filter(p=>p.crossing==='ford').map(p=>p.id))
  const dryFailures=[],blocked=[]
  for(const row of access){
    row.stages=history.get(row.id)
    row.ford=fords.has(row.id)
    for(const k of stages){
      const {depth,at}=row.stages[k]
      if(depth<=0)continue
      const issue={id:row.id,stage:k,depth,at}
      if(!row.ford)dryFailures.push(issue)
      if(depth>player.wadingDepth)blocked.push(issue)
    }
  }
  return {access,dryFailures,blocked}
}

export function changes(world,data,delta,sites){
  const {origin:[x0,z0],width,length}=world.grid
  const {nx,h,fields:{scour,accretion,drift}}=data
  function locate(i,value){
    const x=x0+i%nx,z=z0+Math.floor(i/nx)
    let nearest=null
    for(const {id,at} of sites){
      const distance=Math.hypot(x-at[0],z-at[1])
      if(!nearest||distance<nearest.distance)nearest={id,at,distance}
    }
    return {value,at:[x,z],nearest}
  }
  let cut=0,fill=0,eroded=0,bank=0,cutM3=0,fillM3=0
  for(let i=0;i<delta.length;i++){
    const dy=delta[i],x=i%nx,z=Math.floor(i/nx)
    const m2=(x===0||x===width?.5:1)*(z===0||z===length?.5:1)
    if(dy<delta[cut])cut=i
    if(dy>delta[fill])fill=i
    if(dy<0)cutM3-=dy*m2
    else fillM3+=dy*m2
    if(scour[i]>scour[eroded])eroded=i
    if(accretion[i]>accretion[bank])bank=i
  }
  const wrack=[],spacing=Math.max(4,Math.min(width,length)/12)
  for(let n=0;n<3;n++){
    let best=-1,score=0
    for(let i=0;i<h.length;i++){
      if(drift[i]<=score)continue
      const x=x0+i%nx,z=z0+Math.floor(i/nx)
      if(wrack.some(({at})=>(at[0]-x)**2+(at[1]-z)**2<spacing**2))continue
      best=i;score=drift[i]
    }
    if(best<0)break
    wrack.push(locate(best,score))
  }
  return {cutM3,fillM3,cut:delta[cut]<0?locate(cut,delta[cut]):null,
    fill:delta[fill]>0?locate(fill,delta[fill]):null,
    scour:scour[eroded]?locate(eroded,scour[eroded]):null,
    accretion:accretion[bank]?locate(bank,accretion[bank]):null,wrack}
}
