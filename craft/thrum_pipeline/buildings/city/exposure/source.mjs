// Read-only bridge to the same pinned gallery, local ground and flood paths as Grove.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {validateBytes} from 'gltf-validator'
import {resolveKit} from '../../../../../landscapes/factory/scripts/grove/kit-library.mjs'
import {gameSurvey} from '../../../../../landscapes/factory/scripts/grove/fit-foundation.mjs'
import {previous} from '../../../../../landscapes/factory/scripts/grove/sdk/managed.mjs'
import {stock} from '../../../../../landscapes/factory/scripts/grove/sdk/stock.mjs'

async function load({recipe:r,library,game,world,anchor}){
  const {manifest:m,assetDir}=resolveKit(resolve(library),r.kit)
  assert(m.schema===2&&!!r.elevated!==!!r.member,'Select an elevated building or a named family member')
  const member=m.semantics.members?.[r.member]
  const displayed=r.elevated ? m.semantics.elevated : member?.model
  const clean=r.elevated ? m.semantics.water_history?.control :
    m.semantics.members?.[member?.water_history?.control]?.model
  const model=clean??displayed
  assert(model&&Object.hasOwn(m.files,model)&&Object.hasOwn(m.files,displayed),'Missing static model')
  const points=r.elevated ? m.semantics.tide.piles_xz_m : [[0,0]]
  const poses={points,model,displayed,preview:join(assetDir,displayed),path:join(assetDir,model),
    fingerprint:m.fingerprint,sha256:m.files[model]}
  if(!(game||world||anchor))return {...poses,columns:points.map(()=>r.column),source:'recipe'}
  assert(game&&world&&anchor,'Supply --game, --world and --anchor together')
  const report=previous(resolve(game)).report
  const actual=report?.worlds.find(w=>w.id===world)?.staging?.items.find(i=>i.id===anchor)
  const entry=report?.stock.find(k=>k.id===m.id)
  assert(entry?.fingerprint===m.fingerprint&&entry.files[displayed]===m.files[displayed],
    'Use the kit and model pinned to the current game build')
  const delivered=stock(new Map(),{[m.id]:{fingerprint:entry.fingerprint}},resolve(library)).kit(m.id)
  assert.equal(actual?.model,delivered.model(displayed),'Select an instance of the same delivered model')
  const {at,yaw,source,controls,probe}=await gameSurvey(resolve(game),world,{anchor})
  const columns=points.map(point=>{
    const b=probe(point)
    const z=height=>+(height-at[1]).toFixed(5)
    return {kind:controls.kind,low_m:z(b.low),mean_m:z(b.mean),high_m:z(b.high),surge_m:z(b.surge),
      bed_m:z(b.ground),threshold_m:z(b.flood_threshold),connected:!!b.connected}
  })
  return {...poses,columns,at,yaw,source}
}

const request=JSON.parse(readFileSync(0,'utf8'))
if(request.validate){
  const results=[]
  for(const path of request.validate){
    const {issues}=await validateBytes(new Uint8Array(readFileSync(path)))
    assert(!issues.numErrors&&!issues.numWarnings,JSON.stringify(issues.messages.slice(0,4)))
    results.push({errors:issues.numErrors,warnings:issues.numWarnings})
  }
  console.log(JSON.stringify(results))
}else console.log(JSON.stringify(await load(request)))
