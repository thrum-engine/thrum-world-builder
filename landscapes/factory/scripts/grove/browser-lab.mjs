// Repeat the same in-game route on hardware. One switch at a time.
// The manifest, device, page bytes and camera controller stay the same.
// A diagnostic isolates drawing work. It is never a shippable package.
import assert from 'node:assert/strict'
import {join,basename} from 'node:path'
import {mkdirSync,mkdtempSync} from 'node:fs'
import {json,save,stamp} from './files.mjs'
import {distribution,fixedState} from './browser-timing.mjs'

const small=/^mesh-(tuft|sorrel|litter|flower|rock-[0-5])-/u
const trees=/^mesh-(fir|maple|willow)-/u
const leave=(scene,p)=>{scene.draws=scene.draws.filter(d=>!p(d))}
const cases={
  baseline(){},
  // The atmosphere and controller still need the exact same shoreline.
  // Suppress the renderer contribution without removing the bed.
  water(s){if(s.water)s.omitWater=true},
  weather(s){s.weather=null},
  detail(s){s.grove.detail=false},
  shadow(s){for(const d of [...s.draws,...s.impostors??[]])d.shadow=false},
  undergrowth(s){leave(s,d=>d.bank&&!trees.test(d.mesh))},
  groundcover(s){leave(s,d=>d.bank&&small.test(d.mesh))},
  trees(s){leave(s,d=>d.bank&&trees.test(d.mesh));s.impostors=[]},
  foliage(s){leave(s,d=>d.bank);s.impostors=[]},
  // Keep the entire skyline and all plants in the colour pass.
  lowShadow(s){for(const d of s.draws)if(d.bank&&!trees.test(d.mesh))d.shadow=false},
  pebbleShadow(s){for(const d of s.draws)if(d.bank&&small.test(d.mesh))d.shadow=false}
}
export function omitLayer(data,name){
  assert(Object.hasOwn(cases,name),'Unknown isolate case '+name+'. Choose '+Object.keys(cases).join(', '))
  const scene=structuredClone(data)
  cases[name](scene)
  return scene
}
export function compareRoute({rows,render},end=81,start=13){
  // Report only the common part of the traverse past governor warm-up.
  const draws=rows.filter((r,i)=>i&&r.presented>rows[i-1].presented&&r.metres>=start&&r.metres<=end)
  const ms=draws.slice(1).map((r,i)=>r.clock-draws[i].clock)
  const time=draws.at(-1)?.clock-draws[0]?.clock
  const states={},fixed=fixedState(render)
  for(const r of draws){
    const q=r.quality,key=q?q.scale+'-'+q.tier:fixed
    states[key]=(states[key]??0)+1
  }
  return {range:[start,end],observed:[draws[0]?.metres,draws.at(-1)?.metres],
    complete:rows[0].metres<=start&&rows.at(-1).metres>=end,
    hz:time>0?ms.length*1000/time:null,gaps:distribution(ms),states,
    cpu:distribution(draws.map(r=>r.cpuMs)),triangles:distribution(draws.map(r=>r.triangles).filter(Number.isFinite))}
}
export async function isolate(game,base,flags,serve,test){
  const scene=json(join(game.dir,'scene.json'))
  const list=['baseline',...(flags.cases??'groundcover,pebbleShadow,lowShadow,shadow,trees,water,weather').split(','),'baseline']
  assert(list.length<=20&&list.every(k=>Object.hasOwn(cases,k)),'Use a comma-separated selection from '+Object.keys(cases).join(', '))
  assert(scene.survey?.metres>2,'A comparison needs a walk in this game')
  const folder=join(base,'browser','sessions',game.report.packageId)
  mkdirSync(folder,{recursive:true})
  const out=mkdtempSync(join(folder,'isolate-'))
  const end=scene.survey.metres*.97,start=scene.survey.metres*.16
  const report={package:game.report.packageId,renderer:'Thrum / Chrome WebGPU',
    contract:'Same game assets fetched. Named draw groups disabled for diagnostics. Texture allowance remains the full package estimate.',
    trials:[]}
  for(const [i,name] of list.entries()){
    const dir=join(out,String(i).padStart(2,'0')+'-'+name)
    mkdirSync(dir)
    const probe=omitLayer(scene,name),file=join(dir,'scene.json')
    save(file,probe)
    const id=stamp([game.report.packageId,name,probe])
    const diagnostic={...game,probe:file,report:{...game.report,packageId:id}}
    console.log('Isolate '+name+' '+dir)
    const site=await serve(diagnostic)
    try{
      const data=await test(diagnostic,site,dir,'measure',{...flags,benchmark:flags.benchmark??1150})
      const result=compareRoute(json(join(dir,'measure.json')),end,start)
      const trial={omitted:name,dir:basename(dir),trialId:id,travel:data.travel,issues:data.issues,...result}
      console.log(JSON.stringify(trial))
      report.trials.push(trial)
      save(join(out,'trials.json'),report)
    }finally{site.server.close();site.server.closeAllConnections()}
  }
  return {out,report:join(out,'trials.json'),count:report.trials.length}
}
