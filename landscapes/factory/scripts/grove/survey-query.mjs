// Terrain questions have no dependency on a grown asset library. Use
// exactly the one-metre triangles under the blueprint and the game.
import {join,resolve} from 'node:path'
import {requireValue} from './problems.mjs'
import {json} from './files.mjs'
import {sample,survey,publishSurvey,section} from './survey.mjs'
import {measureErosion,erosionControls} from './erosion.mjs'
import {waterHistory} from './hydrology.mjs'

const check=(ok,name,actual,limit,how)=>requireValue(ok,how,'SURVEY_QUERY',name,actual,limit,how)

export function surveyQuery({world,source,spec}){
  const data=survey(world,source)
  if(!data.fields){
    // A read-only field study can also be requested for a locked DEM.
    const {h,rows}=data,controls=erosionControls(world,{passes:0},spec.climate?.sun)
    const derived=measureErosion(world,data,{h,parent:h,rows,report:{controls},
      sediment_depth:new Float32Array(h.length),talus:new Float32Array(h.length)})
    source={...source,h,...derived}
    data.fields=derived.fields
  }
  const {h,nx,nz,fields}=data
  const names=['height','shore',...Object.keys(fields)]
  const wet=world.river.enabled!==false
  const [x0,z0]=world.grid.origin,x1=x0+nx-1,z1=z0+nz-1
  function inside(x,z){
    check(Number.isFinite(x)&&Number.isFinite(z)&&x>=x0&&x<=x1&&z>=z0&&z<=z1,
      'at',[x,z],[x0,z0,x1,z1],'Choose [x,z] inside the survey.')
  }
  // Compile one projection per patch. Avoid sampling dozens of unrelated
  // layers for each stem or point on a mat. Water uses the same connected
  // flood calculation as a full site query, including the dry-bank fallback.
  function probe(keys){
    const layers=Object.entries(fields).filter(([key])=>keys.has(key))
      .map(([key,h])=>[key,{h,nx,nz}])
    const water=fields.flood_threshold&&['highDepth','meanDepth','surgeDepth','flooded','connected','wet_fraction',
      'flood_threshold','drift'].some(name=>keys.has(name))
    const stage=wet&&(keys.has('stage')||keys.has('shore')||!water&&(keys.has('highDepth')||keys.has('meanDepth')))
    const height=keys.has('height')||stage
    return (x,z)=>{
      inside(x,z)
      const values={}
      if(height)values.height=sample(data,world,x,z)
      if(stage){
        values.stage=section(world,z).stage
        values.shore=values.height-values.stage
      }
      for(const [key,field] of layers)values[key]=sample(field,world,x,z)
      if(water)Object.assign(values,waterHistory(data,world,x,z))
      return values
    }
  }
  function why(x,z){
    inside(x,z)
    const height=sample(data,world,x,z)
    const values=Object.fromEntries(Object.entries(fields).map(([name,h])=>[name,sample({h,nx,nz},world,x,z)]))
    const stage=wet?section(world,z).stage:null
    return {at:[x,z],height,stage,shore:wet?height-stage:null,...values,...waterHistory(data,world,x,z)}
  }
  function seek(x,z,metres,request){
    inside(x,z)
    check(Number.isFinite(metres)&&metres>0&&metres<=4096,'metres',metres,4096,'Use a positive radius up to 4096 metres.')
    check(request&&typeof request==='object'&&!Array.isArray(request),'ranges',null,names,'Specify one or more physical ranges.')
    const {limit=5,spacing=4,...ranges}=request
    check(Number.isInteger(limit)&&limit>=1&&limit<=32,'limit',limit,[1,32],'Return between one and 32 candidates.')
    check(Number.isFinite(spacing)&&spacing>=0&&spacing<=4096,'spacing',spacing,[0,4096],'Choose a spacing in metres.')
    const checks=Object.entries(ranges).map(([name,range])=>{
      check(names.includes(name)&&(wet||name!=='shore'),name,name,wet?names:names.filter(n=>n!=='shore'),
        'Use a listed terrain field. Shore requires an active river.')
      check(Array.isArray(range)&&range.length===2&&range.every(Number.isFinite)&&range[0]<=range[1],name,range,null,
        'Use a closed [minimum,maximum] range.')
      return {values:name==='height'?h:fields[name],lo:range[0],hi:range[1]}
    })
    check(checks.length,'ranges',null,names,'Specify one or more physical ranges.')
    const accepted=[],candidates=[]
    let visited=0
    // Visit doubling discs, sorting only the current annulus. A local
    // answer in a large world need not scan its distant corners.
    for(let inner=-1,r=Math.min(metres,Math.max(8,spacing));;inner=r,r=Math.min(metres,r*2)){
      candidates.length=0
      for(let j=Math.max(0,Math.ceil(z-z0-r));j<=Math.min(nz-1,z-z0+r);j++){
        const dz=z0+j-z
        column:for(let i=Math.max(0,Math.ceil(x-x0-r));i<=Math.min(nx-1,x-x0+r);i++){
          const dx=x0+i-x,d2=dx*dx+dz*dz,k=i+j*nx
          if(d2>r*r||inner>=0&&d2<=inner*inner)continue
          visited++
          for(const {values,lo,hi} of checks){
            const v=values?values[k]:h[k]-data.rows[j].stage
            if(v<lo||v>hi)continue column
          }
          candidates.push({x:x0+i,z:z0+j,d2})
        }
      }
      candidates.sort((a,b)=>a.d2-b.d2||a.z-b.z||a.x-b.x)
      for(const p of candidates){
        if(accepted.some(q=>(q.x-p.x)**2+(q.z-p.z)**2<spacing*spacing))continue
        accepted.push(p)
        if(accepted.length>=limit)break
      }
      if(accepted.length>=limit||r===metres)break
    }
    const matches=accepted.map(p=>({distance:Math.sqrt(p.d2),...why(p.x,p.z)}))
    return {at:[x,z],metres,ranges,spacing,limit,visited,matches}
  }
  return {source,why,seek,probe,data}
}

export async function queryCommand(cmd,args,base,land){
  const {world}=land,{source,why,seek}=surveyQuery(land)
  const [id,x,z,within,target]=args
  const header={id,heights:source.erosionReport.result}
  if(cmd==='field'){
    check(args.length===1,'argv',null,1,'Use field WORLD --survey for the complete physical field atlas.')
    const {dir}=await publishSurvey(join(base,'surveys'),world,source)
    return {...header,terrain:dir,fields:join(dir,'fields.json'),preview:join(dir,'fields.png'),diagnostics:join(dir,'survey.json')}
  }
  check(x?.trim()&&z?.trim()&&args.length===(cmd==='why'?3:5),'argv',null,cmd,
    'Use why WORLD X Z --survey or seek WORLD X Z METRES RANGES.json --survey.')
  if(cmd==='why')return {...header,...why(Number(x),Number(z))}
  const ranges=target.trim().startsWith('{')?JSON.parse(target):json(resolve(target))
  return {...header,...seek(Number(x),Number(z),Number(within),ranges)}
}
