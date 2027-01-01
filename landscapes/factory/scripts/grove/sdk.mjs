// Public Thrum SDK delivery. A game owns its recipes, rules and camera.
// Grove owns deterministic derivation, layout checks and generated files.
import assert from 'node:assert/strict'
import {existsSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {gamePlan} from './game.mjs'
import {local} from './project.mjs'
import {json,sha} from './files.mjs'
import {withWorldSpecies} from './game-species.mjs'
import {buildWorld} from './build.mjs'
import {checked,inputs,rules} from './reuse.mjs'
import {preflight} from './check.mjs'
import {read} from './read.mjs'
import {authoring,compilerRevision,referenceLocks,reuse} from './sdk/dependencies.mjs'
import {validateProduction,validateCast} from './sdk/validate.mjs'
import {stock} from './sdk/stock.mjs'
import {studies} from './sdk/concepts.mjs'
import {previous,publishGame} from './sdk/managed.mjs'
import {adapter,compileScene} from './sdk/compile.mjs'

export async function sdk(gameRoot = process.cwd(), {dryRun = false, force = false, preview, observe} = {}) {
  assert(!preview||dryRun,'A proposed layout needs a dry run')
  const root = resolve(gameRoot)
  const base = local(root,'build/grove')
  const out = local(root,'build/grove/products')
  const plans = gamePlan(root,'all')
  assert(plans.every(p=>p.profile.engine === 'thrum'), 'Choose the Thrum game SDK in grove.json')
  const config = local(root,'world/production.json')
  const settings = preview?.production??(existsSync(config) ? json(config) : {schema:1,worlds:{}})
  validateProduction(settings)
  const castFile=local(root,'world/cast.json')
  const cast=preview?.cast??(existsSync(castFile)?json(castFile):{schema:1,worlds:{}})
  validateCast(cast)
  for (const id of [...Object.keys(settings.worlds),...Object.keys(cast.worlds)]) assert(plans.some(p=>p.id===id),'Unknown world '+id)
  const audio=Object.values(settings.worlds).some(w=>w.soundscape)
  const revision = compilerRevision(audio), validation = rules()
  const references = referenceLocks(root,settings.references)
  const localKits = studies(root,settings)
  const key=authoring(root,plans,revision)
  const cached=!force&&!preview&&reuse(root,out,key)
  if(cached)await observe?.(cached.report)
  if(cached) return summary(cached.report,cached.bytes,cached.delta,dryRun,
    plans.map(({id})=>({id,ok:true,reused:true})),true)
  const outputs = new Map(), scenes = [], checks = []
  const audioCache=audio&&!force?{root,files:previous(root).files}:null
  const library = stock(outputs,settings.pins,undefined,localKits)
  for (const [id,members] of Object.entries(settings.include??{})) {
    const asset=library.kit(id)
    if (members==='actor') asset.cast()
    else for (const name of members) asset.model(name)
  }
  for (const plan of plans) await withWorldSpecies(root,plan.file,async()=>{
    const {id,file} = plan
    let physical
    const {descriptor,dir} = await buildWorld(file,out,{...plan,receiveSurvey:s=>{physical=s}})
    assert.equal(id, descriptor.id)
    const product=inputs(out,id)
    const source = {...product,tools:validation}
    const {stats,reused} = checked(base,source,'blocks',force,()=>preflight(out,id))
    checks.push({id,reused,ok:stats.ok})
    assert(stats.ok && stats.verifiedAllKeys, 'World failed preflight. Run grove check '+id+' before delivery.')
    const {grid} = json(join(dir,'scene.json')).world
    const [x,z] = grid.origin
    const site = read(out,id,[x,z,x+grid.width,z+grid.length],{rootFilter:()=>false})
    site.physical=physical
    site.audioCache=audioCache
    assert.deepEqual(site.descriptor,descriptor,'The world changed during delivery. Re-run grove sdk.')
    const scene=await compileScene(site,settings.worlds[id]??{},outputs,library,cast.worlds[id])
    scene.report.product=sha(JSON.stringify(product))
    scenes.push(scene)
  })
  assert.equal(compilerRevision(audio), revision, 'Generator changed during the build. Re-run grove sdk.')
  assert.equal(authoring(root,plans,revision),key,'An input changed during delivery. Re-run grove sdk.')
  const origins={}
  outputs.set('src/rules/world.rs',adapter(scenes,origins))
  const report = {key,origins,authored:authoring(root,plans,null),references,game:plans[0].profile.name,stock:library.receipt(),worlds:scenes.map(scene=>scene.report)}
  await observe?.(report,outputs)
  if(observe)assert.equal(authoring(root,plans,revision),key,'The world changed while reviewing the delivery.')
  const delta = publishGame(root,outputs,report,{dryRun})
  const bytes=[...outputs.values()].reduce((s,data)=>s+Buffer.byteLength(data),0)
  return summary(report,bytes,delta,dryRun,checks,false)
}

function summary(report,bytes,delta,dryRun,checks,cached) {
  return {game:report.game,dryRun,cached,checks,worlds:report.worlds.map(w=>({
    id:w.id,placements:w.placements,groups:w.groups.length,grid:w.terrain.grid.width,
    props:w.staging.items.length,actors:w.staging.actors.length,doors:w.staging.doors,lights:w.staging.lamps,
    sounds:w.staging.sounds?.length??0})),
    kits:report.stock.length,privateKits:report.stock.filter(k=>k.concept).map(k=>k.id),bytes,delta}
}

if (process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  const flags = process.argv.slice(2)
  assert(flags.every(f=>['--dry-run','--force'].includes(f)),'Use sdk.mjs [--dry-run] [--force] in a Thrum game')
  console.log(JSON.stringify(await sdk(process.cwd(),{dryRun:flags.includes('--dry-run'),force:flags.includes('--force')})))
}
