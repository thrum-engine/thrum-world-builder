// Flooding is a reachability problem. A low basin stays dry behind a
// levee until the water has a path over its lowest saddle. The native
// solver uses the same triangle edges and row profile as the ground.
import {sample} from '../world/terrain.mjs'
import {erosionControls,hydraulicMobility,solve} from './erosion.mjs'
import {sha} from './files.mjs'
import {requireValue} from './problems.mjs'
import {raiseControls} from './dry-access.mjs'
import {firstConnectedStage} from './water-surface.mjs'
export {firstConnectedStage}

const digest=h=>sha(Buffer.from(h.buffer,h.byteOffset,h.byteLength))
const keys=['kind','low','mean','high','surge','period','freeboard','events','strength','raise']
const fields=['wet_fraction','connected','flood_threshold','drift']
function check(ok,key,actual,limit,how){
  requireValue(ok,how,'HYDROLOGY','hydrology'+(key?'/'+key:''),actual,limit,how)
}

export function hydrologyControls(world,request){
  check(request&&typeof request==='object'&&!Array.isArray(request),'',request,keys,'Supply an object of water controls.')
  for(const key of Object.keys(request))check(keys.includes(key),key,key,keys,'Use a listed water control.')
  const {kind='coast'}=request,river=kind==='river'
  check(river||kind==='coast','kind',kind,['coast','river'],'Choose a tidal coast or a river.')
  check(!river||world.river?.enabled!==false&&world.river,'kind',kind,null,'Enable a channel before adding river floods.')
  const number=(key,defaultValue,min=-20000,max=20000)=>{
    const value=request[key]===undefined?defaultValue:request[key]
    check(Number.isFinite(value)&&value>=min&&value<=max,key,value,[min,max],'Choose '+key+' in ['+min+', '+max+'].')
    return value
  }
  const mean=number('mean',river||world.river?.enabled===false?0:world.river?.datum??0)
  const low=number('low',mean-(river?.20:.50)),high=number('high',mean+(river?.75:.62))
  const surge=number('surge',mean+(river?2.25:1.55))
  check(low<=mean&&mean<=high&&high<=surge,'',[low,mean,high,surge],null,'Use low ≤ mean ≤ high ≤ surge.')
  const period=number('period',240,.1,864000),freeboard=number('freeboard',.38,0,100)
  const events=number('events',3,0,24),strength=number('strength',1,0,2)
  check(Number.isInteger(events),'events',events,null,'Use a whole number of flood events.')
  const raise=request.raise===undefined?null:raiseControls(request.raise)
  return {kind,low,mean,high,surge,period,freeboard,events,strength,...(raise?{raise}:{})}
}

// Use absolute heights at the coast. In a river, flood stages are
// offsets above the local channel surface, including its downstream fall.
function inputs(world,{rows,nx},controls){
  const {kind,low,mean,high,surge,events,strength}=controls,river=kind==='river'
  const centers=Float32Array.from(rows,q=>river?(q.center-world.grid.origin[0])/world.grid.step:0)
  check(!river||centers.some(x=>x>-.5&&x<nx-.5),'kind',kind,null,'Cross the survey with the river centreline.')
  return [new Float32Array([river,low,mean,high,surge,events,strength]),centers]
}

export function shapeHydrology(world,data,request,spec={}){
  const controls=hydrologyControls(world,request)
  const locked=Boolean(spec.surface&&!spec.surface.detail)
  check(!locked||!controls.raise,'raise',controls.raise,null,'Enable surface.detail before lifting an imported survey.')
  if(locked)controls.events=0
  const args=inputs(world,data,controls)
  const {h,scour,accretion,exportedM3}=controls.events&&controls.strength?
    solve('banks',world,data,erosionControls(world,{passes:0}),[...args,hydraulicMobility(world,data,spec.decisions)],
      ['exportedM3'],['h','scour','accretion']):
    {h:data.h,scour:new Float32Array(data.h.length),accretion:new Float32Array(data.h.length),exportedM3:0}
  let netM3=0,changed=0,maxCut=0,maxFill=0,scourM3=0,accretionM3=0
  for(let i=0;i<h.length;i++){
    scourM3+=scour[i];accretionM3+=accretion[i]
    const dy=h[i]-data.h[i]
    if(!dy)continue
    netM3+=dy;changed++;maxCut=Math.max(maxCut,-dy);maxFill=Math.max(maxFill,dy)
  }
  const report={parent:digest(data.h),shaped:digest(h),controls,locked,changed,maxCut,maxFill,netM3,
    scourM3,accretionM3,exportedM3,roundoffM3:netM3+exportedM3}
  return {h,scour,accretion,rows:data.rows,report}
}

// Reconcile the pre-grading alluvium and talus with the recorded flood.
// measureErosion then accounts for any subsequent human cut and fill.
function applyFloodDeposits(erosion,banks){
  const {sediment_depth,talus}=erosion
  for(let p=0;p<sediment_depth.length;p++){
    const cut=banks.scour[p]
    talus[p]=Math.max(0,talus[p]-Math.max(0,cut-sediment_depth[p]))
    sediment_depth[p]=Math.max(0,sediment_depth[p]-cut)+banks.accretion[p]
  }
  erosion.h=banks.h
}

// Branch from the natural bed of a prior study. Land reclamation and
// road cuts apply only after the last event. Keep the sediment and rock
// layers in chronological order across successive floods.
export function evolveBanks(world,data,erosion,spec,previous){
  if(previous){
    check(previous.original===erosion.report.eroded,'after',erosion.report.eroded,previous.original,
      'Carry flood history only over the same original weathered terrain.')
    erosion.h=previous.h
    erosion.sediment_depth=previous.sediment_depth.slice()
    erosion.talus=previous.talus.slice()
  }
  const banks=shapeHydrology(world,{...data,h:erosion.h},spec.hydrology,spec)
  applyFloodDeposits(erosion,banks)
  const {report,scour,accretion}=banks
  const {controls:{events},scourM3,accretionM3,exportedM3,netM3}=report
  if(previous){
    for(let i=0;i<scour.length;i++){
      scour[i]+=previous.scour[i]
      accretion[i]+=previous.accretion[i]
    }
  }
  const prior=previous?.cumulative
  const cumulative={events:(prior?.events??0)+events,scourM3:(prior?.scourM3??0)+scourM3,
    accretionM3:(prior?.accretionM3??0)+accretionM3,exportedM3:(prior?.exportedM3??0)+exportedM3,
    netM3:(prior?.netM3??0)+netM3}
  const original=previous?.original??report.parent
  return {...banks,original,cumulative,sediment_depth:erosion.sediment_depth,talus:erosion.talus}
}

// Re-survey the final delivered heights. A road may impound water, and
// a grading cut may have reopened a channel that was previously isolated.
export function floodSurvey(world,data,controls){
  return solve('history',world,data,erosionControls(world,{passes:0}),inputs(world,data,controls),[],fields)
}

export function measureHydrology(world,{h},banks){
  const {width,length}=world.grid,nx=width+1,nz=length+1
  const {scour,accretion,rows,report}=banks,{controls}=report
  const data={h,rows,nx,nz}
  const history=floodSurvey(world,data,controls)
  const high_water=new Float32Array(h.length),surge_water=new Float32Array(h.length)
  const {kind,low,mean,high,surge}=controls
  const area={lowWetM2:0,meanWetM2:0,highWetM2:0,surgeWetM2:0,isolatedM2:0}
  for(let j=0;j<nz;j++){
    const base=kind==='river'?rows[j].stage:0
    const first=j*nx,last=first+nx
    high_water.fill(base+high,first,last);surge_water.fill(base+surge,first,last)
    const weight=j===0||j===length?.5:1
    for(let i=0,p=first;i<nx;i++,p++){
      const m2=i===0||i===width?weight*.5:weight
      const head=history.flood_threshold[p]-base
      if(head<=low+1e-6)area.lowWetM2+=m2
      if(head<=mean+1e-6)area.meanWetM2+=m2
      if(head<=high+1e-6)area.highWetM2+=m2
      if(history.connected[p])area.surgeWetM2+=m2
      else if(h[p]<=surge_water[p])area.isolatedM2+=m2
    }
  }
  area.intertidalM2=area.highWetM2-area.lowWetM2
  const layers={...history,high_water,surge_water,scour,accretion}
  const hashes=Object.fromEntries(Object.entries(layers).map(([name,field])=>[name,digest(field)]))
  const hydrologyReport={...report,...area,result:digest(h),hashes}
  return {fields:layers,hydrologyReport}
}

// Continuous fields follow the exact terrain diagonal. Re-evaluate the
// binary connection after interpolation rather than averaging 0/1 flags.
export function waterHistory(data,world,x,z){
  if(!data.fields?.flood_threshold)return null
  const {nx=world.grid.width+1,nz=world.grid.length+1,fields:f,hydrologyReport:{controls}}=data
  const at=h=>sample({h,nx,nz},world,x,z)
  const height=at(data.h),high_water=at(f.high_water),surge_water=at(f.surge_water)
  const flood_threshold=firstConnectedStage(data,world,x,z,height),mean=high_water-controls.high+controls.mean
  const depth=stage=>stage+1e-6>=flood_threshold?Math.max(0,stage-height):0
  const connected=Number(surge_water+1e-6>=flood_threshold)
  const meanDepth=depth(mean),highDepth=depth(high_water),surgeDepth=depth(surge_water)
  const wet_fraction=flood_threshold<=high_water+1e-6?at(f.wet_fraction):0
  const drift=connected?at(f.drift):0
  return {wet_fraction,connected,high_water,surge_water,flood_threshold,drift,scour:at(f.scour),accretion:at(f.accretion),
    meanDepth,highDepth,surgeDepth,flooded:meanDepth>0}
}
