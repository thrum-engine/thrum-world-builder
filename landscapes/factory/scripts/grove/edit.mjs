// A transaction operates on one additional layout. It cannot replace a
// terrain recipe, game zone, imported mesh or tree decision. The full
// candidate is surveyed in memory before any source file is written.
import {dirname,join,relative,resolve} from 'node:path'
import {existsSync,linkSync,mkdirSync,readdirSync,renameSync,rmdirSync,statSync,unlinkSync,writeFileSync} from 'node:fs'
import {isDeepStrictEqual} from 'node:util'
import {gamePlan} from './game.mjs'
import {fileHash,json,sha} from './files.mjs'
import {local} from './project.mjs'
import {worldData} from './game-data.mjs'
import {landscape} from './build.mjs'
import {sample} from './survey.mjs'
import {blueprint,publishChart} from './blueprint.mjs'
import {layoutFile,readLayout,sections,validateLayout} from './layout-file.mjs'
import {failure,issue,requireValue,checkIssues} from './problems.mjs'

const use='Run describe edit for the argument order. Distances are in metres.'
function expect(ok,message){
  requireValue(ok,message,'EDIT_ARGUMENT','edit',null,null,use)
}
function number(v){
  const n=Number(v)
  expect(typeof v==='string'&&v.trim()&&Number.isFinite(n),'Expected a finite number in metres')
  return n
}
const point=(x,z)=>[number(x),number(z)]
function request(plan,[verb,name,...args]){
  const {id,root,file}=plan
  if(verb==='apply'){
    expect(name&&!args.length,'Supply one layout JSON file')
    const patch=validateLayout(json(resolve(name)),id)
    expect(sections.some(k=>patch[k]?.length),'Supply at least one path, feature or zone')
    return patch
  }
  expect(name,'Give the edit a stable ID')
  const row={id:name},first={schema:1,id}
  if(verb==='remove'){
    expect(!args.length,'Supply just the ID of an existing addition')
    return {remove:name}
  }
  if(verb==='carve'){
    expect(args.length===3,'Give X, Z and radius')
    return {...first,features:[{...row,kind:'clearing',center:point(...args),radius:number(args[2])}]}
  }
  if(verb==='link'){
    expect(args.length>=5&&args.length%2===1,'Give width and at least two X Z pairs')
    const points=[]
    for(let i=1;i<args.length;i+=2)points.push(point(args[i],args[i+1]))
    return {...first,paths:[{...row,kind:'footpath',width:number(args[0]),points}]}
  }
  if(verb==='embed'){
    expect(args.length===5||args.length===6,'Give a GLB, X, Z, width, depth and optional yaw')
    const [asset,x,z,w,d,yaw]=args
    return {...first,features:[{...row,kind:'embed',asset,center:point(x,z),size:point(w,d),...(yaw===undefined?{}:{yaw:number(yaw)})}]}
  }
  if(verb==='thin'){
    expect(args.length===4,'Give X, Z, radius and the fraction of canopy density to retain')
    const spec=worldData(root,json(file))
    const kind=spec.canopyBrief?json(local(root,relative(root,resolve(dirname(file),spec.canopyBrief)))).kind:spec.canopy
    expect(kind,'Set a canopy family before thinning')
    const fraction=number(args[3])
    expect(fraction>=0&&fraction<=1,'Choose a retained density from 0 to 1')
    return {...first,zones:[{...row,center:point(...args),radius:number(args[2]),density:{[kind]:fraction}}]}
  }
  expect(false,'Choose carve, link, embed, thin, apply, remove or show')
}

function merge(current,patch){
  const draft=structuredClone(current),changes=[]
  const find=id=>sections.find(k=>draft[k]?.some(row=>row.id===id))
  if(patch.remove){
    const id=patch.remove,k=find(id)
    requireValue(k,'Unknown addition '+id,'EDIT_MISSING',id,id,null,'Run edit with show. Only additions in this layout can be removed.')
    const before=draft[k].find(row=>row.id===id)
    changes.push({section:k,id,before})
    draft[k]=draft[k].filter(row=>row.id!==id)
    if(!draft[k].length)delete draft[k]
  }else for(const k of sections)for(const after of patch[k]??[]){
    const {id}=after,section=find(id)
    requireValue(!section||section===k,'The ID already names a different type of addition',
      'EDIT_ID',id,k,section,'Choose an independent ID or remove the old addition explicitly.')
    const items=(draft[k]??=[])
    const i=items.findIndex(row=>row.id===id),before=items[i]
    if(isDeepStrictEqual(before,after))continue
    changes.push({section:k,id,...(before?{before}:{}),after})
    if(i===-1)items.push(after)
    else items[i]=after
  }
  return {draft:validateLayout(draft,current.id),changes}
}

// Keep coordinate tuples on one line and separate the control points.
// An unchanged request leaves even a hand-formatted file byte-identical.
function print(value,depth=0){
  const list=Array.isArray(value)
  if(value===null||typeof value!=='object'||!Object.keys(value).length)return JSON.stringify(value)
  if(list&&value.every(n=>typeof n==='number'))return '['+value.join(', ')+']'
  const indent='  '.repeat(depth)
  const entries=Object.entries(value).map(([k,v])=>indent+'  '+(list?'':JSON.stringify(k)+': ')+print(v,depth+1))
  return (list?'[':'{')+'\n'+entries.join(',\n')+'\n'+indent+(list?']':'}')
}
const currentHash=file=>existsSync(file)?fileHash(file):'new'
function compare(file,expected){
  const actual=currentHash(file)
  requireValue(actual===expected,'The layout changed. Review the current file before applying edits.',
    'EDIT_STALE',file,actual,expected,'Run edit with show or --dry-run to review the latest revision.')
}

// Recheck the survey inputs after any asynchronous mesh fits and map
// rendering. The final lock serializes writers to the same overlay.
function sources({root,file,id},draft){
  const base=dirname(file)
  const inside=path=>local(root,relative(root,path))
  const spec=json(inside(file)),terrain=inside(resolve(base,spec.terrain))
  const inputs=[join(root,'grove.json'),file,terrain,join(base,id+'.choices.json')]
  for(const name of ['study','canopyBrief','course'])if(spec[name])inputs.push(resolve(base,spec[name]))
  if(spec.surface)inputs.push(resolve(base,spec.surface.file))
  if(spec.biome)inputs.push(join(root,'world/biomes',spec.biome+'.json'))
  const zones=inside(join(base,id+'.zones'))
  if(existsSync(zones))for(const name of readdirSync(zones).sort())if(name.endsWith('.json'))inputs.push(join(zones,name))
  for(const f of [...json(terrain).features??[],...draft.features??[]]){
    for(const entry of [f,f.rail,f.wall,f.support,f.guard,f.guard?.rail]){
      if(entry?.asset)for(const name of [entry.asset].flat())if(typeof name==='string')inputs.push(resolve(dirname(terrain),name))
    }
  }
  return sha(JSON.stringify([...new Set(inputs)].map(path=>[path,currentHash(inside(path))])))
}

function replace(plan,file,draft,expected,fingerprint,bytes){
  const lock=local(plan.root,relative(plan.root,file+'.lock'))
  try{mkdirSync(lock)}
  catch(e){
    if(e.code!=='EEXIST')throw e
    throw failure('Another layout edit is in progress',issue('EDIT_BUSY',file,null,null,
      'Retry after the other writer finishes. Check for an interrupted edit if the lock persists.'))
  }
  const next=join(lock,'next.json')
  try{
    const mode=existsSync(file)?statSync(file).mode&0o777:0o666
    writeFileSync(next,bytes,{flag:'wx',mode,flush:true})
    requireValue(sources(plan,draft)===fingerprint,'The world changed during the survey','EDIT_SOURCE',plan.file,null,null,
      'Review the source changes and repeat the survey.')
    local(plan.root,relative(plan.root,file))
    compare(file,expected)
    if(expected==='new')linkSync(next,file)
    else renameSync(next,file)
  }finally{
    if(existsSync(next))unlinkSync(next)
    rmdirSync(lock)
  }
}

function focus({grid:{origin:[x,z],width,length},paths=[]},changes){
  let l=Infinity,t=Infinity,r=-Infinity,b=-Infinity
  for(const {before,after} of changes){
    const row=after??before
    const route=typeof row.path==='string'?paths.find(p=>p.id===row.path)?.points:row.path
    const margin=Math.max(6,(row.radius??0)+4,...row.size??[],row.width??0)
    for(const [u,v] of row.center?[row.center]:row.points??route??[]){
      l=Math.min(l,u-margin);t=Math.min(t,v-margin)
      r=Math.max(r,u+margin);b=Math.max(b,v+margin)
    }
  }
  l=Math.max(x,Math.floor(l));t=Math.max(z,Math.floor(t))
  r=Math.min(x+width,Math.ceil(r));b=Math.min(z+length,Math.ceil(b))
  if(r-l>=4&&b-t>=4)return [l,t,r,b]
}

export async function edit(root,[id,verb,...args],flags={}){
  expect(id&&id!=='all'&&verb,'Choose a single world and an edit operation')
  expect(Object.keys(flags).every(k=>['game','dry-run','expect','out','map','bounds','perspective','settings'].includes(k)),
    'Edit only the main revision. Use --dry-run, --expect, --map, --perspective, --settings, --bounds or --out.')
  expect(!flags.settings||flags.perspective,'Use --settings with --perspective')
  expect(!flags.perspective||verb!=='show','Use blueprint to see a saved layout')
  root=resolve(root)
  const [plan]=gamePlan(root,id)
  const file=layoutFile(plan.file,id,root),before=currentHash(file)
  const current=readLayout(file,id)
  if(flags.expect!==undefined)compare(file,flags.expect)
  if(verb==='show'){
    expect(!args.length,'Use edit <world> show')
    return {id,file,revision:before,layout:current}
  }
  const {draft,changes}=merge(current,request(plan,[verb,...args]))
  const dryRun=!!flags['dry-run'],overwrite=changes.some(c=>c.before)
  requireValue(!overwrite||dryRun||flags.expect===before,'Review the existing addition before replacing or removing it.',
    'EDIT_REVIEW',file,flags.expect,before,'Run with --dry-run. After reviewing the diff, pass --expect with the before hash.')
  const fingerprint=sources(plan,draft)
  const land=landscape(plan.file,{...plan,layoutDraft:draft})
  const {world,spec}=land,{player,delivery}=plan.profile
  for(const z of draft.zones??[]){
    const {origin:[x,y],width,length}=world.grid
    for(const [u,v] of z.path??[z.center])requireValue(u>=x&&u<=x+width&&v>=y&&v<=y+length,
      'Zone '+z.id+' is outside the survey','LAYOUT_BOUNDS','zones/'+z.id,[u,v],[x,y,x+width,y+length],
      'Place each zone control point inside this survey.')
  }
  const bounds=flags.bounds?.split(',').map(s=>s.trim()?Number(s):NaN)??focus(world,changes)
  const chart=blueprint(land,player,bounds)
  const {summary,data}=chart
  const paths=summary.paths.filter(p=>p.kind!=='trail')
  const conflicts=summary.conflicts.map(({id,feature,at,suggestion})=>
    issue('EDIT_CONFLICT','layout/'+feature,id,null,suggestion,{at}))
  conflicts.push(...checkIssues({paths,waterProfiles:summary.water.profiles}))
  const bytes=print(draft)+'\n'
  const result={id,file,dryRun,before,after:changes.length?sha(bytes):before,changes,
    survey:{heights:summary.heights,earthwork:summary.earthwork,paths:paths.map(({id,maxGrade,gradeLimit,maxDepth})=>
      ({id,maxGrade,gradeLimit,maxDepth})),choices:summary.choices.length}}
  if(flags.map||flags.perspective){
    const out=flags.out?resolve(flags.out):join(root,'build/grove')
    const options=flags.perspective?{root,file:plan.file,profile:plan.profile,settings:flags.settings}:null
    const map=await publishChart(out,land,chart,options)
    result.map=map.map
    result.summary=map.summary
    if(map.perspective){
      result.perspective=map.perspective
      result.survey.placements=map.perspective.placements
    }
  }
  if(conflicts.length){
    const [first,...more]=conflicts
    throw failure('Resolve layout conflicts before saving '+id,{...first,...(result.map?{map:result.map}:{})},...more)
  }
  if(!result.perspective&&world.features?.some(f=>['embed','line','walkway'].includes(f.kind))){
    const {planEmbeds,seatEmbeds}=await import('./embed-plan.mjs')
    const fit=await planEmbeds(resolve(dirname(plan.file),spec.terrain),root,world,player,delivery.devices)
    const manifest=seatEmbeds(fit,world,(x,z)=>sample(data,world,x,z))
    result.survey.placements=manifest.placements.length
  }
  if(changes.length&&!dryRun)replace(plan,file,draft,before,fingerprint,bytes)
  return {...result,saved:!!changes.length&&!dryRun}
}
