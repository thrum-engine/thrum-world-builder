// One generated world module serves the entire game. Keep each reviewed file
// once, then seal a receipt for the union. Neither authoring inputs nor
// hand-written game code belong in the snapshot.
import assert from 'node:assert/strict'
import {existsSync,readFileSync,readdirSync} from 'node:fs'
import {json,sha,stamp} from './files.mjs'
import {gamePlan} from './game.mjs'
import {local,once,record} from './project.mjs'
import {previous,publishGame} from './sdk/managed.mjs'

const shelf='sdk-editions/'
const object=hash=>{
  assert(/^[a-f0-9]{64}$/.test(hash),'Invalid SDK object digest')
  return shelf+'objects/'+hash
}
const ids=report=>report.worlds.map(w=>w.id)
const complete=(root,receipt)=>receipt.report&&Object.keys(receipt.files).every(name=>existsSync(local(root,name)))

export function currentSdk(root){
  const receipt=previous(root)
  return complete(root,receipt)?stamp(receipt):undefined
}

export function readSdk(base,plan,edition){
  assert(/^[a-f0-9]{20}$/.test(edition),'Use the full edition identifier')
  const file=local(base,shelf+edition+'.json')
  if(!existsSync(file))return
  const content=json(file)
  assert.equal(stamp(content),edition,'The retained SDK edition has changed')
  const {report,files}=content
  assert(content.schema===1&&files['src/rules/world.rs'],'Incomplete SDK edition')
  const world=report.worlds.find(w=>w.id===plan.id)
  if(!world)return
  assert(plan.profile.engine==='thrum'&&report.game===plan.profile.name,'Choose an SDK edition of this game')
  return {schema:2,game:report.game,engine:'thrum',descriptor:world.source,version:edition,
    artifact:{sdk:content},count:world.placements}
}

export function sdkRows(base,plan,active){
  const dir=local(base,shelf),rows=[]
  for(const name of existsSync(dir)?readdirSync(dir).sort():[]){
    if(!/^[a-f0-9]{20}\.json$/.test(name))continue
    const edition=name.slice(0,20),r=readSdk(base,plan,edition)
    if(r)rows.push({edition,version:edition,active:edition===active,descriptor:r.descriptor,
      instances:r.count,worlds:ids(r.artifact.sdk.report)})
  }
  return rows
}

export function activateSdk(root,base,content,dry){
  const {files,report}=content
  // A changed scene list can break references from hand-written game rules.
  // Restoring an existing list must work even when a recipe no longer parses.
  const plans=gamePlan(root,'all',{},{verifyWorlds:false})
  assert.deepEqual(plans.map(p=>p.id).sort(),ids(report).sort(),
    'The game world list changed. Restore it in grove.json before activating this edition.')
  const outputs=new Map()
  for(const [name,hash] of Object.entries(files)){
    const bytes=readFileSync(local(base,object(hash)))
    assert.equal(sha(bytes),hash,'Changed SDK edition file '+name)
    outputs.set(name,bytes)
  }
  const delta=publishGame(root,outputs,report,{dryRun:dry})
  return {dry,game:report.game,worlds:ids(report),delta}
}

// Deduplicate across worlds, editions and names without linking editable
// files to the retained objects. Publish the receipt last.
function retain(root,base,content,outputs){
  for(const [name,hash] of Object.entries(content.files)){
    const bytes=outputs?outputs.get(name):readFileSync(local(root,name))
    if(!outputs)assert.equal(sha(bytes),hash,'SDK file changed during staging '+name)
    once(base,object(hash),bytes)
  }
  const edition=stamp(content)
  record(base,shelf+edition+'.json',content)
  return edition
}

export function keepSdk(root,{report,outputs}){
  const base=local(root,'build/grove')
  const prior=previous(root)
  const active=complete(root,prior)?stamp(prior):undefined
  if(!outputs){
    assert(active&&stamp(report)===stamp(prior.report),'SDK delivery changed during staging')
    return {edition:retain(root,base,prior),active}
  }
  // The game might have been delivered directly with `grove sdk`. Keep that
  // version too, so the first staged change has a review and a rollback.
  if(active&&prior.report.game===report.game&&!existsSync(local(base,shelf+active+'.json')))
    retain(root,base,prior)
  const files=Object.fromEntries([...outputs.keys()].sort().map(name=>[name,sha(outputs.get(name))]))
  const edition=retain(root,base,{schema:1,files,report},outputs)
  return {edition,active}
}

// Staging and normal delivery use the very same SDK compiler and publication
// checks. A warm compile can reuse the verified live files.
export async function prepareSdk(root,{dryRun=false,stage=false,force=false}={}){
  const {sdk}=await import('./sdk.mjs')
  let compiled
  const preview=await sdk(root,{dryRun:true,force,observe:(report,outputs)=>{compiled={report,outputs}}})
  if(dryRun)return preview
  const {report,outputs}=compiled
  const {edition,active}=keepSdk(root,compiled)
  const summary={...preview,dryRun:false,edition,version:edition,staged:stage,previous:active}
  if(stage)return {...summary,active,activeEdition:active}
  const delta=outputs?publishGame(root,outputs,report):preview.delta
  return {...summary,delta,active:edition,unchanged:active===edition}
}

export function sdkChanges(world,before,edition,a,b){
  assert(a&&b,'Compare two SDK editions or two historical editions')
  const added=Object.keys(b.files).filter(f=>!a.files[f])
  const removed=Object.keys(a.files).filter(f=>!b.files[f])
  const changed=Object.keys(a.files).filter(f=>b.files[f]&&a.files[f]!==b.files[f])
  const scenes=[a,b].map(c=>c.report.worlds.find(w=>w.id===world))
  return {world,before,edition,added,changed,removed,unchanged:Object.keys(b.files).length-added.length-changed.length,
    worlds:[...new Set([...ids(a.report),...ids(b.report)])].map(id=>{
      const scene=c=>c.report.worlds.find(w=>w.id===id)
      return {id,placements:[scene(a)?.placements,scene(b)?.placements],
        changed:stamp(scene(a)??null)!==stamp(scene(b)??null)}
    }),placement:{before:scenes[0].placements,after:scenes[1].placements,
      sameArea:scenes[0].source.area===scenes[1].source.area}}
}
