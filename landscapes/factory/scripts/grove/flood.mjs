// A study is read-only. Independent branches use the project's current
// source. "after" continues from a named natural bed, before human works.
import {mkdirSync,mkdtempSync,renameSync,rmSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {endianness} from 'node:os'
import Ajv from 'ajv'
import {landscape} from './build.mjs'
import {fileHash,publish,save,stamp} from './files.mjs'
import {floodSchema} from './input-schema.mjs'
import {requireValue} from './problems.mjs'
import {survey} from './survey.mjs'
import {pathProfiles} from './path-profile.mjs'
import {accessHistory,changes,landmarks} from './flood-assess.mjs'
import {drawFlood,drawComparison} from './flood-draw.mjs'
import {seasonalWater,seasonalRisks,seasonalAssumptions} from './flood-estuary.mjs'
import {drawEstuary,drawSeasons} from './flood-estuary-draw.mjs'

const valid=new Ajv({strict:true}).compile(floodSchema)
function check(ok,path,actual,limit,how){
  requireValue(ok,how,'FLOOD_STUDY',path,actual,limit,how)
}

function validate(request){
  if(!valid(request)){
    const {instancePath,message,params}=valid.errors[0]
    check(false,instancePath||'cases',params,null,'A flood study '+message+'. See describe schema flood.')
  }
  const lastUse=new Map(),seen=new Set()
  for(const [index,{id,after}] of request.cases.entries()){
    check(!seen.has(id),'cases/'+index+'/id',id,null,'Give each flood case a unique ID.')
    if(after){
      check(seen.has(after),'cases/'+index+'/after',after,[...seen],'Choose a previous flood case as the parent.')
      lastUse.set(after,index)
    }
    seen.add(id)
  }
  return lastUse
}

function writeGrid(folder,name,values){
  const bytes=Buffer.from(values.buffer,values.byteOffset,values.byteLength)
  writeFileSync(join(folder,name),endianness()==='LE'?bytes:Buffer.from(bytes).swap32())
  return name
}

// Write the raw arrays as each case finishes. Only branch points still
// needed by later events retain their sediment and terrain layers.
async function study(folder,plan,request,lastUse){
  const {id,file,profile:{player}}=plan
  const report={schema:1,id,baseline:request.cases[0].id,wadingDepth:player.wadingDepth,cases:[]}
  const cache=new Map(),files=['cases.json','report.json','comparison.png'],rows=[],seasons=[]
  let baseline
  save(join(folder,'cases.json'),request)
  for(const [index,row] of request.cases.entries()){
    const prior=cache.get(row.after),name=row.name??row.id
    const draft={terrain:row.terrain??prior?.draft.terrain,erosion:row.erosion??prior?.draft.erosion,
      hydrology:{...prior?.draft.hydrology,...row.hydrology},
      weatherHistory:row.weatherHistory??prior?.draft.weatherHistory}
    const {world,source,banks,spec}=landscape(file,{...plan,surveyDraft:{...draft,previous:prior?.banks}})
    const data=survey(world,source),{nx,nz,h,fields,hydrologyReport:water}=data
    if(prior)check(prior.banks.report.controls.kind===water.controls.kind,'cases/'+index+'/hydrology/kind',
      water.controls.kind,prior.banks.report.controls.kind,'Start a separate branch to change the water source.')
    const grid={origin:world.grid.origin,step:world.grid.step,nx,nz,units:'metres',format:'f32le',
      order:'X fastest, then Z',diagonal:'00-11',up:'+Y'}
    if(!baseline){
      baseline=h
      report.grid=grid
      report.heights=writeGrid(folder,'baseline.f32',h)
      files.push(report.heights)
    }else check(JSON.stringify(grid)===JSON.stringify(report.grid),'grid',grid,report.grid,
      'Keep the same grid registration throughout the study.')
    const profiles=pathProfiles(world,data,player)
    const sites=landmarks(data,world,profiles,request,baseline,prior?.h)
    const delta=Float32Array.from(h,(y,i)=>y-baseline[i])
    const raw={
      delta:writeGrid(folder,row.id+'.delta.f32',delta),
      scour:writeGrid(folder,row.id+'.scour.f32',fields.scour),
      accretion:writeGrid(folder,row.id+'.accretion.f32',fields.accretion),
      threshold:writeGrid(folder,row.id+'.threshold.f32',fields.flood_threshold)
    }
    if(data.weatherReport)for(const field of Object.keys(data.weatherReport.hashes)){
      raw[field]=writeGrid(folder,row.id+'.'+field+'.f32',fields[field])
    }
    if(prior)raw.step=writeGrid(folder,row.id+'.step.f32',Float32Array.from(h,(y,i)=>y-prior.h[i]))
    const entry={id:row.id,name,after:row.after??null,map:row.id+'.stages.png',raw,
      original:banks.original,cumulative:banks.cumulative,hydrology:water,weather:data.weatherReport,
      erosion:spec.erosionReport.controls,grading:spec.grading?.earthwork??null,
      stages:water.controls.kind==='river'?{datum:world.river.datum??0,fall:world.river.fall}:{datum:0,fall:0},
      sites,changes:changes(world,data,delta,sites),...accessHistory(data,world,profiles,player),
      stranded:sites.filter(s=>s.berth?.stranded.length).map(s=>({id:s.id,at:s.at,...s.berth}))}
    if(row.estuary){
      const result=seasonalWater(data,world,row.estuary),prefix=row.id+'.estuary'
      const {fields:layers,summary,profile}=result
      const risks=seasonalRisks(result,data,world,profiles,player,sites)
      const maps=Object.fromEntries(Object.entries(layers).map(([field,v])=>[
        field,writeGrid(folder,prefix+'.'+field+'.f32',v)]))
      entry.estuary={forcing:row.estuary,map:prefix+'.png',raw:maps,...summary,...risks,profile}
      seasons.push(await drawEstuary(join(folder,entry.estuary.map),report,entry,data,layers,world))
      files.push(entry.estuary.map,...Object.values(maps))
    }
    rows.push(await drawFlood(join(folder,entry.map),report,entry,data,delta,world))
    report.cases.push(entry)
    files.push(entry.map,...Object.values(raw))
    if(lastUse.get(row.after)===index)cache.delete(row.after)
    if(lastUse.has(row.id))cache.set(row.id,{draft,banks,h})
  }
  await drawComparison(join(folder,'comparison.png'),report,rows)
  if(seasons.length){
    report.estuaryAssumptions=seasonalAssumptions
    report.estuaryMap=seasons[0].row.estuary.map
    if(seasons.length>1){
      report.estuaryMap='seasons.png'
      await drawSeasons(join(folder,report.estuaryMap),report,seasons)
      files.push(report.estuaryMap)
    }
  }
  save(join(folder,'report.json'),report)
  return {report,files:Object.fromEntries(files.map(f=>[f,fileHash(join(folder,f))]))}
}

function seasonalSummary(dir,{map,sea,flowM3s,deliveredM3s,limited,openRows,wetM2,backwaterM,blocked,stranded}){
  return {map:join(dir,map),sea,flowM3s,deliveredM3s,limited,openRows,wetM2,backwaterM,
    blocked:blocked.map(p=>p.id),stranded:stranded.map(p=>p.id)}
}

export async function compareFloods(out,plan,request){
  const lastUse=validate(request),base=join(out,'floods')
  mkdirSync(base,{recursive:true})
  const scratch=mkdtempSync(join(base,'.study-'))
  try{
    const {report,files}=await study(scratch,plan,request,lastUse)
    const key=stamp(files),dir=join(base,plan.id+'-'+key)
    await publish(dir,async folder=>{
      for(const name of Object.keys(files))renameSync(join(scratch,name),join(folder,name))
      return {key,files}
    })
    return {id:report.id,baseline:report.baseline,grid:report.grid,report:join(dir,'report.json'),
      ...(report.estuaryMap?{estuaryMap:join(dir,report.estuaryMap)}:{}),
      map:join(dir,'comparison.png'),cases:report.cases.map(row=>{
        const {id,after,map,raw,cumulative,dryFailures,blocked,stranded,hydrology}=row
        return {id,after,...cumulative,highWetM2:hydrology.highWetM2,surgeWetM2:hydrology.surgeWetM2,
          dryFailures:[...new Set(dryFailures.map(i=>i.id))],blocked:[...new Set(blocked.map(i=>i.id))],
          stranded:stranded.map(i=>i.id),map:join(dir,map),delta:join(dir,raw.delta),
          ...(row.weather?{meanDamage:row.weather.meanDamage,maximumFetch:row.weather.maximumFetch}:{}),
          ...(row.estuary?{estuary:seasonalSummary(dir,row.estuary)}:{})}
      })}
  }finally{rmSync(scratch,{recursive:true,force:true})}
}
