#!/usr/bin/env node
// Exercise all 21 PNW species in the public Thrum Game SDK. The archived
// projection validator below remains usable for previously captured studies.
// Use --check-only for a renderer-free build, or --target chrome-webgpu to
// capture in headless Chrome instead of the default offscreen target.
import assert from 'node:assert/strict'
import {existsSync,mkdirSync,mkdtempSync,readFileSync,rmSync} from 'node:fs'
import {basename,join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseArgs} from 'node:util'
import {init,local,templates} from './project.mjs'
import {publishStudy,captureStudy} from './integration/public-study.mjs'
import {checked,inputs,rules} from './reuse.mjs'
import {preflight} from './check.mjs'
import {SPECIES} from './species-registry.mjs'
import {json,repo,save} from './files.mjs'

export const MiB=1024*1024
export const STARTER_BOTANICAL=['fir','willow','fern','sorrel','salal','tuft','flower','maple']
export const STARTER_NON_BOTANICAL=['litter','rock','windthrow','stump']
export const EXTENDED_PNW_SPECIES=[
  'cedar','alder','hemlock',
  'salmonberry','huckleberry','dogwood',
  'ladyfern','deerfern',
  'bleedingheart','trillium','foamflower',
  'polypore','cushionmoss'
]
export const ALL_21_SPECIES=[...STARTER_BOTANICAL,...EXTENDED_PNW_SPECIES]

export const DEFAULT_EXTENDED_DENSITIES=Object.freeze({
  cedar:0.014,
  alder:0.028,
  hemlock:0.016,
  salmonberry:0.24,
  huckleberry:0.20,
  dogwood:0.30,
  ladyfern:0.34,
  deerfern:0.38,
  bleedingheart:0.65,
  trillium:0.38,
  foamflower:0.85,
  polypore:0.35,
  cushionmoss:0.90
})

export const DEFAULT_IN_SITU=Object.freeze({
  maxTrees:6,
  maxNurse:38,
  maxFern:64,
  maxShrub:32,
  maxCreeper:64,
  maxMeshMiB:4.5,
  maxBatches:12
})

export const BUDGET_CAPS=Object.freeze({
  sharedMeshBytes:64*MiB,
  totalMeshBytes:96*MiB,
  astc4x4PayloadBytes:64*MiB
})

const PNG_MAGIC='89504e470d0a1a0a'

export function assertDeliveryUnmodified(groveConfig,referenceConfig){
  assert(groveConfig?.delivery,'Missing delivery settings in scratch grove.json')
  assert(referenceConfig?.delivery,'Missing delivery settings in reference grove.json')
  assert.deepEqual(groveConfig.delivery,referenceConfig.delivery,
    'Scratch grove.json delivery budgets must match unmodified examples/grove.json')
}

export function buildRiverBend21Stand(baseStand,{species=SPECIES,densities=DEFAULT_EXTENDED_DENSITIES}={}){
  assert(baseStand&&typeof baseStand==='object','Expected River Bend stand recipe object')
  assert.equal(baseStand.canopy,'fir','River Bend starter canopy must remain fir')
  assert(baseStand.understory&&typeof baseStand.understory==='object','Missing understory map')
  assert(baseStand.floor?.density&&typeof baseStand.floor.density==='object','Missing floor.density map')

  for(const id of [...STARTER_BOTANICAL.slice(1),...STARTER_NON_BOTANICAL]){
    assert(Array.isArray(baseStand.understory[id])&&baseStand.understory[id].length>0,
      `Missing starter understory family ${id}`)
    assert((baseStand.floor.density[id]??0)>0,`Missing starter floor.density for ${id}`)
  }

  const next=structuredClone(baseStand)
  for(const id of EXTENDED_PNW_SPECIES){
    const spec=species[id]
    assert(spec,`Registered species module missing for ${id}`)
    assert(Array.isArray(spec.variants)&&spec.variants.length>0,`Species ${id} has no variants`)
    const density=densities[id]
    assert(typeof density==='number'&&Number.isFinite(density)&&density>0,
      `Expected positive floor.density for ${id}`)
    next.understory[id]=[...spec.variants]
    next.floor.density[id]=density
  }
  return next
}

export function enableRiverBendInSitu(baseThrumSettings,inSitu=DEFAULT_IN_SITU){
  assert(baseThrumSettings&&typeof baseThrumSettings==='object','Expected River Bend thrum settings object')
  assert(baseThrumSettings.projection&&typeof baseThrumSettings.projection==='object','Missing projection section')
  const next=structuredClone(baseThrumSettings)
  next.projection.inSitu={...inSitu}
  return next
}

// Keep all 21 species and their authored densities under the starter's
// 64 MiB Chrome mesh cap. Nine of the ten stone variants leave room for
// every botanical form. This choice applies only to the expansion study.
export function studyStand(baseStand){
  const stand=buildRiverBend21Stand(baseStand)
  stand.understory.rock=stand.understory.rock.filter(id=>id!==9)
  return stand
}

export function summarizeResidentSpecies(statsTypes){
  const resident={}
  for(const [type,count] of Object.entries(statsTypes??{})){
    if(!Number.isFinite(count)||count<=0)continue
    const speciesId=type.split('-')[0]
    resident[speciesId]=(resident[speciesId]??0)+count
  }
  return resident
}

export function verifyPngDimensions(file,expectedWidth=1280,expectedHeight=720){
  assert(existsSync(file),`Missing PNG capture ${file}`)
  const buf=readFileSync(file)
  assert(buf.length>=24,`Truncated PNG file ${file}`)
  assert.equal(buf.subarray(0,8).toString('hex'),PNG_MAGIC,`Invalid PNG signature in ${file}`)
  const width=buf.readUInt32BE(16)
  const height=buf.readUInt32BE(20)
  assert.equal(width,expectedWidth,`Expected width ${expectedWidth} in ${file}, got ${width}`)
  assert.equal(height,expectedHeight,`Expected height ${expectedHeight} in ${file}, got ${height}`)
  return {width,height}
}

export function validateWorldEvidence(worldId,{
  checkReport,
  projectionReport,
  stillsReceipt,
  stillsDir=null,
  expectedShots,
  requireFlow=false,
  requireAll21=false,
  requireInSitu=false,
  requireKeptId=null
}){
  assert(checkReport&&typeof checkReport==='object',`${worldId}: missing check report`)
  assert.equal(checkReport.ok,true,`${worldId}: checkReport.ok must be true`)
  assert.equal(checkReport.budget?.ok,true,`${worldId}: budget check failed`)
  assert.equal(checkReport.budget?.failures?.length,0,
    `${worldId}: budget failures: ${JSON.stringify(checkReport.budget?.failures)}`)

  const sharedMeshBytes=checkReport.shared?.meshBytes
  assert(typeof sharedMeshBytes==='number'&&sharedMeshBytes>0&&sharedMeshBytes<=BUDGET_CAPS.sharedMeshBytes,
    `${worldId}: sharedMeshBytes ${sharedMeshBytes} exceeds 64 MiB cap (${BUDGET_CAPS.sharedMeshBytes})`)

  assert(projectionReport&&typeof projectionReport==='object',`${worldId}: missing projection report`)
  const inSitu=projectionReport.stats?.inSitu??null
  const inSituBytes=inSitu?.meshBytes??0
  if(requireInSitu){
    assert(inSituBytes>0,`${worldId}: projection.inSitu must produce geometry (meshBytes=${inSituBytes})`)
    assert((inSitu?.nurse?.polypore??0)>0&&(inSitu?.nurse?.cushionmoss??0)>0,
      `${worldId}: projection.inSitu nurse flora must grow both polypore and cushionmoss (got ${JSON.stringify(inSitu?.nurse)})`)
  }
  const totalMeshBytes=sharedMeshBytes+inSituBytes
  assert(totalMeshBytes>=sharedMeshBytes&&totalMeshBytes<=BUDGET_CAPS.totalMeshBytes,
    `${worldId}: totalMeshBytes ${totalMeshBytes} exceeds 96 MiB cap (${BUDGET_CAPS.totalMeshBytes})`)

  const astc4x4PayloadBytes=projectionReport.publication?.profiles?.ASTC4x4?.payload
  assert(typeof astc4x4PayloadBytes==='number'&&astc4x4PayloadBytes>0&&astc4x4PayloadBytes<=BUDGET_CAPS.astc4x4PayloadBytes,
    `${worldId}: astc4x4PayloadBytes ${astc4x4PayloadBytes} exceeds 64 MiB cap (${BUDGET_CAPS.astc4x4PayloadBytes})`)

  const counts=checkReport.counts??{}
  const resident=summarizeResidentSpecies(projectionReport.stats?.types)

  if(requireKeptId){
    const kept=checkReport.choices?.kept??[]
    assert(kept.some(entry=>entry?.id===requireKeptId),
      `${worldId}: pinned choice ${requireKeptId} missing from checkReport.choices.kept`)
  }

  if(requireAll21){
    for(const id of ALL_21_SPECIES){
      assert((counts[id]??0)>0,`${worldId}: missing placed world count for species ${id}`)
      assert((resident[id]??0)>0,`${worldId}: missing resident study count for species ${id}`)
    }
  }

  assert(stillsReceipt&&typeof stillsReceipt==='object',`${worldId}: missing stills receipt`)
  assert.equal(stillsReceipt.consumer?.modified,false,
    `${worldId}: ../thrum-engine must remain unmodified (consumer.modified=${stillsReceipt.consumer?.modified})`)

  const images=stillsReceipt.summary?.images
  assert(Array.isArray(images)&&images.length===expectedShots,
    `${worldId}: expected ${expectedShots} stills, got ${images?.length}`)

  for(let i=0;i<expectedShots;i++){
    const expectedFile=String(i).padStart(5,'0')+'.png'
    const shot=images[i]
    assert.equal(shot?.file,expectedFile,`${worldId}: shot[${i}] file mismatch (${shot?.file})`)
    assert.equal(shot?.clipped,0,`${worldId}: ${expectedFile} has ${shot?.clipped} clipped pixels`)
    if(requireFlow){
      assert.equal(shot?.flow,true,`${worldId}: ${expectedFile} expected flow: true, got ${shot?.flow}`)
    }
    if(stillsDir){
      verifyPngDimensions(join(stillsDir,expectedFile),1280,720)
    }
  }

  return {
    checkOk:checkReport.ok,
    sharedMeshBytes,
    inSitu,
    totalMeshBytes,
    astc4x4PayloadBytes,
    counts,
    resident,
    images
  }
}

// Check the public placements themselves. A routed overview only sees a
// subset of the original stand, and cannot prove that a pinned tree survived.
export function sdkPopulation(game,world,files,held){
  const resident={}
  let found=0
  for(const group of world.groups){
    const prefix='assets/world/'+world.id+'/'+group.asset+'-p'
    const pages=Object.keys(files).filter(name=>name.startsWith(prefix)&&/^\d+\.data\.bin$/.test(name.slice(prefix.length)))
    let count=0
    for(const name of pages){
      const data=readFileSync(local(game,name))
      assert.equal(data.toString('ascii',0,4),'TPL1')
      for(let offset=4;offset<data.length;){
        const start=offset+21,end=start+data[offset+20]
        assert(end>start&&end<=data.length,'Invalid SDK placement in '+name)
        if(held&&end-start===held.length&&data.toString('utf8',start,end)===held)found++
        offset=end
        count++
      }
    }
    assert.equal(count,group.count,'Incomplete placement bank for '+group.asset)
    const species=group.asset.split('-')[0]
    resident[species]=(resident[species]??0)+count
  }
  assert.equal(Object.values(resident).reduce((a,b)=>a+b,0),world.placements,'Wrong SDK population')
  if(held)assert.equal(found,1,'Expected one pinned choice '+held)
  return resident
}

export async function verifyPnwIntegration({outDir=null,env=process.env,checkOnly=false,target='offscreen'}={}){
  assert(['offscreen','chrome-webgpu'].includes(target),'Choose offscreen or chrome-webgpu')
  const runs=env.THRUM_RUN||join(repo,'tmp/runs')
  mkdirSync(runs,{recursive:true})
  const work=mkdtempSync(join(runs,'pnw-integration-'))
  const game=join(work,'game')
  const out=outDir?resolve(outDir):work
  try{
    mkdirSync(game)
    init(game,'thrum','both')
    assertDeliveryUnmodified(json(join(game,'grove.json')),json(join(templates,'grove.json')))
    const stand=join(game,'world/grove/stand.json')
    save(stand,studyStand(json(stand)))
    const content=await publishStudy(game,{render:!checkOnly})
    const base=join(game,'build/grove'),products=join(base,'products')
    const result={engine:'thrum',target:checkOnly?null:target,adapter:content.files['src/rules/world.rs'],
      palette:{species:ALL_21_SPECIES,rockVariants:json(stand).understory.rock},worlds:{}}
    assert.deepEqual(content.report.worlds.map(w=>w.id),['river-bend','cinder'])
    for(const world of content.report.worlds){
      const {id}=world
      const {stats}=checked(base,{...inputs(products,id),tools:rules()},'blocks',false,()=>preflight(products,id))
      assert(stats.ok&&stats.verifiedAllKeys&&stats.budget.ok,'Budget or preflight failed for '+id)
      assert.deepEqual(stats.descriptor,world.source,'SDK and checked worlds differ')
      const resident=sdkPopulation(game,world,content.files,id==='river-bend'?'fir/-6/-8':undefined)
      if(id==='river-bend')for(const kind of ALL_21_SPECIES){
        assert(stats.counts[kind]>0&&resident[kind]>0,'Missing SDK species '+kind)
      }
      const study=result.worlds[id]={checkOk:true,counts:stats.counts,resident,placements:world.placements,
        sharedMeshBytes:stats.shared.meshBytes,estimatedBlockBytes:stats.shared.blocks,images:[]}
      if(!checkOnly){
        const capture=await captureStudy(game,content,id,target,out)
        study.images=capture.frames.map(({file,width,height,sha256})=>{
          verifyPngDimensions(join(capture.dir,file),width,height)
          return {file,width,height,sha256}
        })
        study.capture=basename(capture.dir)
      }
    }
    if(outDir){mkdirSync(out,{recursive:true});save(join(out,'report.json'),result)}
    return result
  }finally{
    if(!env.THRUM_RUN)rmSync(work,{recursive:true,force:true,maxRetries:3})
  }
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const {values}=parseArgs({options:{out:{type:'string'},target:{type:'string'},'check-only':{type:'boolean'}}})
  const report=await verifyPnwIntegration({outDir:values.out,target:values.target,checkOnly:values['check-only']})
  console.log(JSON.stringify({engine:report.engine,target:report.target,worlds:Object.fromEntries(
    Object.entries(report.worlds).map(([id,w])=>[id,{checkOk:w.checkOk,placements:w.placements,
      sharedMeshMiB:+(w.sharedMeshBytes/MiB).toFixed(2),estimatedBlockMiB:+(w.estimatedBlockBytes/MiB).toFixed(2),
      speciesPlaced:Object.keys(w.counts).length,speciesDelivered:Object.keys(w.resident).length,shots:w.images.length}]))
  },null,2))
}
