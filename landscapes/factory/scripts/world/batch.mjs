import {readFileSync,writeFileSync,mkdirSync,existsSync} from 'node:fs'
import {join,resolve,dirname} from 'node:path'
import {fileURLToPath} from 'node:url'
import {createHash} from 'node:crypto'
import {variation,evaluate} from './variants.mjs'
import {publish} from './export.mjs'
import {measure,loss,protectedChanges} from './measure.mjs'
const read=f=>JSON.parse(readFileSync(f))
const round=value=>Number(value.toFixed(3))
const short=obj=>Object.fromEntries(Object.entries(obj).map(([k,v])=>[k,round(v)]))

function candidate(base,brief,i){
  const {mode,seed=1,edits=[],...controls}=brief
  const recipe=mode==='local'?structuredClone(base):variation(base,{...controls,mode,seed:seed+i})
  if(edits.length){
    const layers=edits.map(layer=>{
      const result={...layer}
      for(const field of ['raise','planting','radius']){
        const v=layer[field]
        if(Array.isArray(v)){
          if(v.length!==2||!v.every(Number.isFinite))throw Error('Specify [start,end] for '+field)
          result[field]=v[0]+(v[1]-v[0])*i/Math.max(1,brief.count-1)
        }
      }
      return result
    })
    recipe.edits=[...(recipe.edits??[]),...layers]
  }
  return recipe
}

export function run(input,briefFile,root){
  const base=read(input),brief=read(briefFile)
  const {count,keep=Math.min(count,2),protect=[],targets={},view=base.views[0].name}=brief
  const pinFile=join(dirname(input),'feedback.jsonl')
  let note
  if(brief.pin!==undefined){
    if(brief.mode!=='local'||!Number.isInteger(brief.pin)||brief.pin<1)throw Error('Use a 1-based pin in local mode')
    note=readFileSync(pinFile,'utf8').trim().split('\n').filter(Boolean)[brief.pin-1]
    if(!note)throw Error('Unknown feedback pin')
    note=JSON.parse(note)
    const [x,,z]=note.point
    for(const layer of brief.edits??[]){
      layer.x??=x;layer.z??=z
    }
  }
  if(brief.mode==='local'&&!brief.edits?.length)throw Error('Specify at least one local edit')
  if(!base.views.some(v=>v.name===view))throw Error('Missing viewpoint '+view)
  const primary=brief.mode==='valley'?'Opening':view
  if(!Number.isInteger(count)||count<1||count>10000||!Number.isInteger(keep)||keep<1||keep>count||keep>12)
    throw Error('Use 1–10000 candidates and keep 1–12, at most count')
  if(!['ridges','valley','local'].includes(brief.mode))throw Error('Choose ridges, valley or local')
  const hash=createHash('sha256').update(JSON.stringify(note??null))
  for(const file of [input,briefFile,...['terrain','measure','inspect','variants','batch','export'].map(n=>new URL('./'+n+'.mjs',import.meta.url))]){
    hash.update(readFileSync(file)).update('\0')
  }
  const folder=join(root,hash.digest('hex').slice(0,16))
  const index=join(folder,'shortlist.json')
  if(existsSync(index)){
    const prior=read(index)
    const intact=[prior.base,...prior.best].every(({revision})=>{
      const path=join(folder,revision)
      if(!existsSync(join(path,'build.json')))return false
      const report=read(join(path,'build.json'))
      return Object.entries(report.hashes).every(([f,sha])=>
        existsSync(join(path,f))&&createHash('sha256').update(readFileSync(join(path,f))).digest('hex')===sha)
    })
    if(!intact)throw Error('Cached output changed. Use a fresh output directory.')
    return {folder,cached:true,...prior}
  }
  const baseRun=evaluate(base)
  function grade(r,d){
    const eye=r.views.find(v=>v.name===(r===base?view:primary))
    if(!eye)throw Error('Missing viewpoint '+view)
    const values=measure(r,d,eye,brief.edits?.[0])
    return {values:short(values),loss:round(loss(values,targets))}
  }
  const original=grade(base,baseRun.data)
  const records=[],rejected={}
  for(let i=0;i<count;i++){
    const recipe=candidate(base,brief,i)
    const {issues,data,checks}=evaluate(recipe,brief)
    if(protectedChanges(recipe,baseRun.data,data,protect))issues.push('Protected area changed')
    for(const issue of issues)rejected[issue]=(rejected[issue]||0)+1
    records.push({i,seed:brief.mode==="local"?undefined:recipe.study?.seed,issues,grade:round(checks.maxTrailGrade),
      ...(issues.length?{}:grade(recipe,data))})
  }
  const valid=records.filter(row=>!row.issues.length).sort((a,b)=>a.loss-b.loss||a.i-b.i)
  mkdirSync(folder,{recursive:true})
  const baseline=publish(base,folder,readFileSync(input),baseRun.data)
  const best=valid.slice(0,keep).map(({i,seed,loss,values})=>{
    const {report}=publish(candidate(base,brief,i),folder)
    return {i,seed,loss,values,revision:report.revision}
  })
  if(note && note.revision!==baseline.report.revision && !brief.rebasePin)
    throw Error('Pin was placed on another revision. Check the site before setting rebasePin.')
  const summary={view,primary,camera:note?.camera,count,passed:valid.length,rejected,base:{...original,revision:baseline.report.revision},best}
  writeFileSync(join(folder,'scores.json'),JSON.stringify(records,null,2))
  writeFileSync(join(folder,'brief.json'),JSON.stringify(brief,null,2))
  writeFileSync(index,JSON.stringify(summary,null,2))
  return {folder,cached:false,...summary}
}
if(resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const result=run(...process.argv.slice(2))
  console.log(JSON.stringify(result))
  if(!result.best.length)process.exitCode=2
}
