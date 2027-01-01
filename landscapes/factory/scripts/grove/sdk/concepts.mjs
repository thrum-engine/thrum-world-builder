// Local art is intentionally a separate namespace from published MIT/CC0
// stock. A content pin and exact member digests protect every cached replay.
import assert from 'node:assert/strict'
import {existsSync,readFileSync} from 'node:fs'
import {resolve,join} from 'node:path'
import {execFile} from 'node:child_process'
import {performance} from 'node:perf_hooks'
import {repo,sha,json} from '../files.mjs'
import {local} from '../project.mjs'
import {kitFiles} from '../kit-library.mjs'
import {checkPayloadLinks} from '../kit-audit.mjs'
import {failure,issue} from '../problems.mjs'
import {symbol} from './syntax.mjs'

export function conceptKit(game,id,pin) {
  symbol(id)
  assert(/^[a-f0-9]{64}$/.test(pin),'Supply the local manifest SHA-256 for '+id)
  const assetDir=local(game,'build/grove/concepts/'+id+'/'+pin)
  const path=local(assetDir,'manifest.json')
  if(!existsSync(path))throw failure('Rebuild or restore the pinned private study '+id,
    issue('MISSING_STUDY','concepts/'+id,null,pin,'Run concept with stage build. Review the new digest before changing the pin.'))
  const raw=readFileSync(path)
  assert.equal(sha(raw),pin,'Changed private manifest '+id)
  const manifest=JSON.parse(raw)
  assert(manifest.schema===2&&manifest.id===id&&manifest.scope==='private'&&
    manifest.license==='reference-only'&&manifest.rights?.decision==='private-review'&&
    ['building','family'].includes(manifest.kind),'Expected an offline private kit '+id)
  assert.deepEqual(kitFiles(assetDir),manifest.files,'Changed private study '+id)
  assert.deepEqual(json(local(assetDir,'scene.json')),manifest.semantics,'Private semantics changed for '+id)
  checkPayloadLinks(manifest)
  return {assetDir,manifest,pin}
}

export function studies(game,settings) {
  const resolved=new Map()
  for (const [id,pin] of Object.entries(settings.concepts??{})){
    assert(!Object.hasOwn(settings.pins??{},id),'Both private and published pins supplied for '+id)
    resolved.set(id,conceptKit(game,id,pin))
  }
  return resolved
}

// Run only the installed studio driver in its own directory. Neither the
// job file nor an MCP argument may nominate an interpreter or a plugin path.
export async function makeConcept(root,{id,stage='review',family,size,samples,reference,pin,overrides}) {
  const craft=resolve(process.env.THRUM_CRAFT??join(repo,'../craft'))
  const python=join(craft,'.venv/bin/python')
  assert(existsSync(python),'Install the studio Craft environment or set THRUM_CRAFT')
  const listing=stage==='recipes'
  let params
  if(stage!=='prepare')assert(!reference&&!pin&&!overrides,'Only prepare accepts a new reference, pin or overrides')
  if(stage==='prepare'){
    assert(root&&id&&family,'Supply a game, an ID and a family')
    symbol(id)
    symbol(family)
    if(reference)symbol(reference)
    params=JSON.stringify({game:root,id,stage,family,reference,pin,overrides})
  }else if(!listing){
    assert(root&&id&&!family,'Supply a game and an ID for world/concepts/<id>.json')
    symbol(id)
    assert.equal(json(local(root,'world/concepts/'+id+'.json')).id,id,'Name the recipe after the kit')
    params=JSON.stringify({game:root,id,stage,size,samples})
  }else if(family)symbol(family)
  const args=listing?['thrum.py','asset','recipes',...family?[family]:[]]:['-m','thrum_pipeline.asset.concepts.cli']
  const result=await new Promise((ok,fail)=>{
    const child=execFile(python,args,{cwd:craft,encoding:'utf8',maxBuffer:4*1024*1024,
      env:{...process.env,PYTHONPATH:craft,THRUM_OFFLINE:'1'}},(error,stdout,stderr)=>{
        if(error&&!stdout)fail(new Error('Concept builder stopped. '+(stderr||error.message).slice(-600)))
        else ok({stdout,stderr,status:error?1:0})
      })
    child.stdin.on('error',error=>{if(error.code!=='EPIPE')fail(error)})
    child.stdin.end(params)
  })
  if(!result.stdout)throw new Error('Concept builder stopped. '+result.stderr.slice(-600))
  const report=JSON.parse(result.stdout)
  if(result.status!==0)throw failure(report.error??'Check the measured asset budgets',
    issue('CONCEPT_REVIEW',id??family,report.over_budget??null,null,
      'Inspect the measurements and the family schema before changing the request.',
      {measurements:report.measurements,preview:report.preview}))
  if(report.mounted){
    const kit=conceptKit(root,id,report.sha256)
    const members=kit.manifest.semantics.members
    report.members=Object.entries(members).slice(0,20).map(([id,m])=>({
      id,model:m.model,dimensions:m.size_m,footprint:m.footprint_m,pivot:m.pivot,lods:m.lods?.length??0}))
    report.next='Preview lay with this concepts map. Only selected meshes and the private notice enter the game.'
  }
  return report
}

// Work is parallel, receipts keep the requested order. A bad silhouette should
// not discard the successful studies or publish half a change to the project.
export async function concepts(root,request,build=makeConcept) {
  const {ids,stage,id,family}=request
  if(!ids)return build(root,request)
  assert(!id&&!family&&!['recipes','prepare'].includes(stage),'Supply either one ID or a list of IDs to build')
  assert(ids.length&&ids.length<=64&&new Set(ids).size===ids.length,'Choose one to 64 distinct studies')
  ids.forEach(symbol)
  const start=performance.now(),rows=[]
  let next=0
  async function lane(){
    while(next<ids.length){
      const index=next++,id=ids[index]
      try{
        const r=await build(root,{...request,ids:undefined,id})
        const {family,sha256,models,entry,preview,measurements,metrics,mounted,review}=r
        rows[index]={id,family,sha256,models,entry,preview,measurements,triangles:metrics?.triangles,
          cached:Object.values(r.cache??{}).every(s=>s.reused),review,seconds:r.seconds,concepts:mounted?.concepts}
      }catch(e){
        rows[index]={id,error:e.message.slice(0,800)}
      }
    }
  }
  await Promise.all([lane(),lane()])
  const passed=rows.every(r=>!r.error),pins=Object.assign({},...rows.map(r=>r.concepts))
  return {stage,passed,calls:0,seconds:+((performance.now()-start)/1000).toFixed(3),
    ...(passed&&Object.keys(pins).length?{concepts:pins}:{}),studies:rows.map(({concepts,...row})=>row)}
}
