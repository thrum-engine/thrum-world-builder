// The studio works on ordinary projects beneath the current workspace.
// Domain work stays in the same libraries used by the standalone Grove CLI.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {existsSync} from 'node:fs'
import Ajv from 'ajv'
import {local} from '../project.mjs'
import {json,sha} from '../files.mjs'
import {gamePlan} from '../game.mjs'
import {issue,failure} from '../problems.mjs'
import {defaultAssetsRoot} from '../thrum-assets.mjs'
import {searchKits} from '../kit-search.mjs'
import {verbs} from './verbs.mjs'
import {selection} from './inspect.mjs'

const ajv=new Ajv({strict:true,ownProperties:true})
const validators=new Map(verbs.map(({name,inputSchema})=>[name,ajv.compile(inputSchema)]))

function check(name,args) {
  const valid=validators.get(name)
  assert(valid,'Unknown operation '+name)
  if(!valid(args)){
    const why=valid.errors[0]
    throw failure(why.message,issue('WORLD_QUERY',name+why.instancePath,null,why.params,
      'Use describe to check available operations and the relevant input schema.'))
  }
}

async function about(root,schema) {
  const {inputSchemas}=await import('../input-schema.mjs')
  const schemas=inputSchemas()
  if(schema){
    assert(Object.hasOwn(schemas,schema),'Unknown schema '+schema)
    return schemas[schema]
  }
  let project
  if(root&&existsSync(local(root,'grove.json'))){
    const game=json(local(root,'grove.json'))
    const route=local(root,'world/visits.json')
    project={game:game.game,intent:game.intent,worlds:game.worlds,
      visits:existsSync(route)?Object.keys(json(route).visits):[]}
  }
  return {project,units:'metres, +Y up, -Z north, yaw in degrees',
    start:'Discuss the brief first. Compare cheap references only if useful. Use design with one worldBrief to preview a survey, then accept its revision.',
    operations:verbs.map(v=>v.name),schemas:Object.keys(schemas),
    edit:'Send complete rows with add, replace or remove by ID. Preview, apply using the revision, then deliver.'}
}

async function survey(name,root,base,plan,args) {
  const {landscape}=await import('../build.mjs')
  const land=landscape(plan.file,plan)
  const {spec,world,source}=land
  if(name==='inspect'||args.at) {
    const {surveyQuery}=await import('../survey-query.mjs')
    const query=surveyQuery(land)
    if(name==='inspect'){
      const hit=selection(root,plan.id,args.id)
      return {...hit,site:query.why(hit.at[0],hit.at[2])}
    }
    assert((args.radius===undefined)===(args.ranges===undefined),'Use radius and ranges together')
    return args.ranges?query.seek(...args.at,args.radius,args.ranges):query.why(...args.at)
  }
  assert(!args.radius&&!args.ranges,'Supply at for a terrain search')
  const {productionMap}=await import('./blueprint.mjs')
  const {map,summary,settlement,elevation,earthwork}=await productionMap(root,base,land,plan.profile.player)
  const result={world:plan.id,map,summary,elevation,earthwork,settlement}
  if(name==='city') {
    const lots=spec.settlementReport?.lots
    assert(lots,'Define a settlement in this world to survey its streets and addresses')
    if(args.lot){
      result.lot=lots.find(l=>l.id===args.lot)
      assert(result.lot,'Unknown lot '+args.lot)
    }else result.addresses=lots.slice(0,128).map(l=>l.id)
    return result
  }
  const {publishSurvey}=await import('../survey.mjs')
  const {dir}=await publishSurvey(join(base,'surveys'),world,source)
  return {...result,terrain:dir,fields:join(dir,'fields.json'),heightmap:join(dir,'terrain.height.png'),
    diagnostics:join(dir,'survey.json'),hydrology:spec.hydrology,weather:spec.weatherReport}
}

export async function execute(name,args,workspace=process.cwd()) {
  check(name,args)
  if(name==='asset')return searchKits(defaultAssetsRoot(),args)
  const base=resolve(workspace)
  const root=!args.game?undefined:args.game==='.'?base:local(base,args.game)
  if(name==='describe')return about(root,args.schema)
  if(name==='design') {
    const {design}=await import('../planning/design.mjs')
    return design(root,args)
  }
  if(name==='brief') {
    const {brief}=await import('./brief.mjs')
    return brief(root,args)
  }
  if(name==='concept'){
    const {concepts}=await import('./concepts.mjs')
    return concepts(root,args)
  }
  local(root,'grove.json')
  local(root,'world')
  const out=local(root,'build/grove')
  if(name==='lay'||name==='populate') {
    const {propose}=await import('./propose.mjs')
    return propose(root,name==='populate'?{...args,group:'actors'}:args)
  }
  if(name==='visit') {
    const {visit}=await import('./visit.mjs')
    return visit(root,args.name,{target:args.target,feedback:args.feedback})
  }
  if(name==='deliver'||name==='check'&&!args.route) {
    assert(!args.world,'The SDK compiles a game together. Specify world only with route.')
    const {sdk}=await import('../sdk.mjs')
    return sdk(root,{dryRun:name==='check'})
  }
  assert(args.world&&args.world!=='all','Specify a single registered world')
  const plan=gamePlan(root,args.world)[0]
  if(name==='settle') {
    const {settleLayout}=await import('../settle.mjs')
    const {previous}=await import('./managed.mjs')
    const job=sha(JSON.stringify([previous(root),sha(JSON.stringify(json(join(defaultAssetsRoot(),'index.json')))),plan.id,args.plan]))
    const proof=local(root,'build/grove/settle/'+job)
    const result=await settleLayout(args.plan,{game:root,world:plan.id,out:proof})
    return {...result,proof}
  }
  if(name==='check'){
    const {checkDryWalk}=await import('../drywalk.mjs')
    return checkDryWalk(out,plan,args.route)
  }
  if(name==='flood') {
    const {compareFloods}=await import('../flood.mjs')
    return compareFloods(out,plan,args.study)
  }
  return survey(name,root,out,plan,args)
}
