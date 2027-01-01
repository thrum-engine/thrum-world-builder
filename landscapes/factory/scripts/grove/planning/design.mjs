// The only persisted products of design are standard game-owned recipes,
// a small ownership record and inexpensive review images. No renderer or
// asset generator is invoked to compare early artistic directions.
import assert from 'node:assert/strict'
import {existsSync,mkdirSync,mkdtempSync,rmSync,writeFileSync} from 'node:fs'
import {dirname,join} from 'node:path'
import {json,sha,tools} from '../files.mjs'
import {local} from '../project.mjs'
import {gamePlan} from '../game.mjs'
import {defaultAssetsRoot} from '../thrum-assets.mjs'
import {resolveKit} from '../kit-library.mjs'
import {landscape} from '../build.mjs'
import {blueprint,publishChart} from '../blueprint.mjs'
import {overlay} from '../sdk/blueprint.mjs'
import {brief,validateBrief} from '../sdk/brief.mjs'
import {validateCast,validateProduction} from '../sdk/validate.mjs'
import {planWalk} from '../sdk/bootstrap.mjs'
import {adjust,proposal} from './merge.mjs'
import {assignDoors} from './street.mjs'
import {layout} from './site.mjs'
import {carryLayers} from './layers.mjs'
import {stockReview} from './stock.mjs'
import {assignRoles} from './roles.mjs'
import {visitsFor} from './visits.mjs'

const read=(root,name)=>existsSync(local(root,name))?json(local(root,name)):undefined
function write(root,path,value) {
  const dst=local(root,path)
  mkdirSync(dirname(dst),{recursive:true})
  writeFileSync(dst,typeof value==='string'?value:JSON.stringify(value))
}

function direction(root,args) {
  const {request,world,adjust:patch}=args
  assert(!request||!patch,'Use one complete brief or a targeted adjustment')
  const plan=request??read(root,'world/brief.json')
  assert(plan,'Give design the one chosen request or write world/brief.json')
  validateBrief(plan)
  if(world||patch) {
    assert(patch&&world&&Object.hasOwn(plan.worlds,world),'Specify adjust and the existing world to change')
    const site=plan.worlds[world]
    site.design=adjust(site.design,patch)
    validateBrief(plan)
  }
  assert(Object.keys(plan.worlds).length,'Describe at least one world')
  return plan
}

function prepared(root,plan,assets,supply) {
  const scenes=new Map(),files=new Map(),sites={}
  function scene(id) {
    if(!scenes.has(id)){
      const {assetDir,manifest}=resolveKit(assets,id)
      scenes.set(id,manifest.files['scene.json']?json(local(assetDir,'scene.json')):manifest.semantics)
    }
    return scenes.get(id)
  }
  const profile={schema:1,game:plan.title,intent:Object.values(plan.worlds).map(s=>s.experience).join(' '),
    engine:'thrum',worlds:{},...json(join(tools,'planning/walk.json'))}
  const production={schema:1,worlds:{},references:plan.references}
  const cast={schema:1,worlds:{}},routes={schema:1,worlds:{}},journeys={schema:1,worlds:{}}
  for(const [id,site] of Object.entries(plan.worlds)) {
    assert(/^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$/.test(id)&&id.length>1&&site.design,'Specify a design for '+id)
    const ctx=layout(root,id,site.design,scene)
    ctx.assignments=assignRoles(ctx,site,supply.worlds.find(w=>w.id===id),production)
    sites[id]=ctx
    const base='world/'+id+'/'
    profile.worlds[id]=base+'stand.json'
    const biome='world/biomes/'+ctx.biome.id+'.json'
    if(!existsSync(local(root,biome))||read(root,'world/plan.lock.json')?.sources[biome])files.set(biome,ctx.biome)
    files.set(base+'stand.json',ctx.stand)
    files.set(base+'terrain.json',ctx.terrain)
    production.worlds[id]=ctx.production
    if(ctx.actors.length)cast.worlds[id]=ctx.actors
    routes.worlds[id]=ctx.routes
    if(ctx.journeys.length)journeys.worlds[id]=ctx.journeys
  }
  files.set('grove.json',profile)
  files.set('world/brief.json',plan)
  files.set('world/production.json',production)
  files.set('world/cast.json',cast)
  files.set('world/walks.json',routes)
  files.set('world/routes.json',journeys)
  return {files,sites,production,cast}
}

async function derive(root,stage,base,plan,assets,walk,supply) {
  const {files,sites,production,cast}=prepared(root,plan,assets,supply)
  const input=[...files].filter(([p])=>!['world/production.json','world/cast.json'].includes(p))
  const initial=proposal(root,new Map(input),{partial:true})
  const layers={},pending=[]
  for(const {path,after} of initial.rows)write(stage,path,after)
  for(const game of gamePlan(stage,'all')){
    const ctx=sites[game.id]
    const path='world/biomes/'+ctx.biome.id+'.json'
    if(!files.has(path))write(stage,path,ctx.biome)
    ctx.biome=read(stage,path)
    Object.assign(layers,carryLayers(root,stage,game))
    const land=landscape(game.file,game)
    // Only the actual parcel solver can name the lots to open.
    if(ctx.open.size)assignDoors(land,ctx)
    pending.push({game,ctx,land})
  }
  const visits='world/visits.json'
  if(read(root,'world/plan.lock.json')?.sources[visits]||walk&&!existsSync(local(root,visits)))
    files.set(visits,visitsFor(sites,read(stage,'grove.json')))
  validateProduction(production)
  validateCast(cast)
  const draft=proposal(root,files)
  for(const {path,after} of draft.rows)write(stage,path,after)
  const staged=read(stage,'world/production.json'),players=read(stage,'world/cast.json')
  validateProduction(staged)
  validateCast(players)
  const access=read(stage,'world/walks.json')
  const worlds=[]
  for(const {game,ctx,land} of pending){
    const routes=access.worlds[game.id]??[]
    const chart=await publishChart(base,land,overlay(blueprint(land,game.profile.player),
      staged.worlds[game.id],routes,ctx.scene))
    worlds.push({id:game.id,map:chart.map,summary:chart.summary,controls:land.spec.hydrology,
      places:ctx.focus,assignments:ctx.assignments,walks:routes.map(r=>r.id)})
  }
  const stock=await stockReview(root,assets,base,plan.title,sites,staged,players,supply.queue)
  return {worlds,draft,stock,layers}
}

export async function design(root,args,{assets=defaultAssetsRoot()}={}) {
  const plan=direction(root,args)
  const supply=brief(root,{request:plan,assets})
  const base=local(root,'build/grove')
  mkdirSync(base,{recursive:true})
  const stage=mkdtempSync(join(base,'survey-'))
  try{
    const {worlds,draft,stock,layers}=await derive(root,stage,base,plan,assets,args.walk,supply)
    const host=args.walk?planWalk(root,{recipes:stage}).rows:[]
    const revision=sha(JSON.stringify([draft.rows,host,!!args.build,layers,worlds,stock,supply.queue]))
    const result={title:plan.title,decision:supply.decision,revision,worlds,stock,queue:supply.queue,
      changed:[...draft.changed,...host.map(r=>r.path)],preserved:draft.preserved,applied:false}
    if(!args.commit)return {...result,next:'Review the survey, then repeat with commit set to revision.'}
    assert(args.commit===revision,'The design or game changed. Review the current survey before applying.')
    if(args.build)for(const w of worlds)for(const m of w.assignments)assert(!m.missing,
      'Resolve '+w.id+'/'+m.id+' first. See the sourcing queue in the design preview.')
    await draft.apply(host,async()=>{
      if(!args.build)return
      const {sdk}=await import('../sdk.mjs')
      const {verifySite}=await import('./verify.mjs')
      const {delta,...summary}=await sdk(root,{observe:async(report,outputs)=>{
        result.checks=await verifySite(root,report,outputs)
      }})
      result.delivery=summary
    })
    result.applied=true
    return result
  }finally{rmSync(stage,{recursive:true,force:true})}
}
