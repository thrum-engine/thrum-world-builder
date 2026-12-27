#!/usr/bin/env node
// Deterministic multi-biome Thrum Metal verification CLI.
// Initializes an isolated scratch Thrum project via init(), populates all 21
// Pacific Northwest botanical species with projection.inSitu in River Bend
// while keeping Cinder Reach and examples/ untouched, verifies check/deliver
// budgets (64 MiB ASTC4x4, 96 MiB total mesh, 64 MiB shared kit), renders
// 7 golden-hour River Bend and 5 default-daylight Cinder Reach Metal stills,
// and saves images + report.json to --out <dir> before scratch cleanup.
//
// Usage:
//   npm run scratch -- node factory/scripts/grove/verify-pnw-integration.mjs [--out DIR]
import assert from 'node:assert/strict'
import {copyFileSync,existsSync,mkdirSync,mkdtempSync,readFileSync,rmSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseArgs} from 'node:util'
import {init,templates} from './project.mjs'
import {run as runCli} from './cli.mjs'
import {thrumRun} from './thrum-run.mjs'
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

export function resolveEngineEnv(env=process.env){
  const thrumRoot=resolve(env.THRUM_ROOT||'/Users/ryannel/Workspace/thrum-engine')
  const thrumCook=resolve(env.THRUM_COOK||join(thrumRoot,'target.noindex/release/thrum-cook'))
  assert(existsSync(join(thrumRoot,'crates/thrum-app/Cargo.toml')),
    `Thrum engine workspace not found at THRUM_ROOT=${thrumRoot}`)
  assert(existsSync(thrumCook),
    `Thrum cooker binary not found at THRUM_COOK=${thrumCook}`)
  return {thrumRoot,thrumCook}
}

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

export async function verifyPnwIntegration({outDir=null,env=process.env}={}){
  const {thrumRoot,thrumCook}=resolveEngineEnv(env)
  const prevRoot=process.env.THRUM_ROOT
  const prevCook=process.env.THRUM_COOK
  process.env.THRUM_ROOT=thrumRoot
  process.env.THRUM_COOK=thrumCook

  let ownWorkDir=null
  let workDir
  if(env.THRUM_RUN){
    mkdirSync(env.THRUM_RUN,{recursive:true})
    workDir=mkdtempSync(join(env.THRUM_RUN,'pnw-integration-'))
  }else{
    const runsRoot=join(repo,'tmp/runs')
    mkdirSync(runsRoot,{recursive:true})
    ownWorkDir=mkdtempSync(join(runsRoot,'pnw-integration-'))
    workDir=ownWorkDir
  }

  try{
    const gameDir=join(workDir,'game')
    const buildDir=join(workDir,'build')
    mkdirSync(gameDir,{recursive:true})

    // Initialize clean Thrum game project with both starter worlds without mutating examples/.
    init(gameDir,'thrum','both')

    // Assert unmodified device and per-cell budgets from examples/grove.json.
    const referenceGrove=json(join(templates,'grove.json'))
    const scratchGrove=json(join(gameDir,'grove.json'))
    assertDeliveryUnmodified(scratchGrove,referenceGrove)

    // Verify pinned starter choices preserved.
    const choicesFile=join(gameDir,'world/grove/river-bend.choices.json')
    assert(existsSync(choicesFile),'Missing river-bend.choices.json in initialized scratch game')

    // Populate all 21 PNW species and enable projection.inSitu on River Bend only.
    const standPath=join(gameDir,'world/grove/stand.json')
    const stand21=buildRiverBend21Stand(json(standPath))
    save(standPath,stand21)

    const rbThrumPath=join(gameDir,'world/river-bend.thrum.json')
    const rbThrum=enableRiverBendInSitu(json(rbThrumPath))
    save(rbThrumPath,rbThrum)

    // Build, check, and deliver both worlds to Thrum.
    await runCli(gameDir,['--game',gameDir,'--out',buildDir,'deliver','all'])

    // Render 7 golden-hour River Bend Metal stills and 5 default-daylight Cinder Reach stills.
    const rbStills=await thrumRun(gameDir,'river-bend',buildDir,'stills',{light:'golden'})
    const ciStills=await thrumRun(gameDir,'cinder',buildDir,'stills',{})

    const rbCheck=json(join(buildDir,'checks/river-bend.json'))
    const rbReceipt=json(join(rbStills.out,'receipt.json'))
    const rbProjection=json(join(buildDir,'exhibit',rbReceipt.projection,'projection.json'))

    const ciCheck=json(join(buildDir,'checks/cinder.json'))
    const ciReceipt=json(join(ciStills.out,'receipt.json'))
    const ciProjection=json(join(buildDir,'exhibit',ciReceipt.projection,'projection.json'))

    const riverBend=validateWorldEvidence('river-bend',{
      checkReport:rbCheck,
      projectionReport:rbProjection,
      stillsReceipt:rbReceipt,
      stillsDir:rbStills.out,
      expectedShots:7,
      requireFlow:true,
      requireAll21:true,
      requireInSitu:true,
      requireKeptId:'fir/-6/-8'
    })

    const cinder=validateWorldEvidence('cinder',{
      checkReport:ciCheck,
      projectionReport:ciProjection,
      stillsReceipt:ciReceipt,
      stillsDir:ciStills.out,
      expectedShots:5,
      requireFlow:false,
      requireAll21:false,
      requireInSitu:false,
      requireKeptId:null
    })

    assert.equal(rbReceipt.consumer.revision,ciReceipt.consumer.revision,
      'Engine revision mismatch between River Bend and Cinder Reach runs')

    const report={
      engine:{
        revision:rbReceipt.consumer.revision,
        modified:rbReceipt.consumer.modified
      },
      worlds:{
        'river-bend':riverBend,
        cinder
      }
    }

    if(outDir){
      const dest=resolve(outDir)
      const rbDest=join(dest,'river-bend')
      const ciDest=join(dest,'cinder')
      mkdirSync(rbDest,{recursive:true})
      mkdirSync(ciDest,{recursive:true})
      for(const shot of riverBend.images){
        copyFileSync(join(rbStills.out,shot.file),join(rbDest,shot.file))
      }
      for(const shot of cinder.images){
        copyFileSync(join(ciStills.out,shot.file),join(ciDest,shot.file))
      }
      save(join(dest,'report.json'),report)
    }

    return report
  }finally{
    if(prevRoot===undefined)delete process.env.THRUM_ROOT
    else process.env.THRUM_ROOT=prevRoot
    if(prevCook===undefined)delete process.env.THRUM_COOK
    else process.env.THRUM_COOK=prevCook
    if(ownWorkDir)rmSync(ownWorkDir,{recursive:true,force:true,maxRetries:3})
  }
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const {values}=parseArgs({options:{out:{type:'string'}}})
  const report=await verifyPnwIntegration({outDir:values.out??null})
  console.log(JSON.stringify({
    engine:report.engine,
    worlds:Object.fromEntries(Object.entries(report.worlds).map(([id,w])=>[id,{
      checkOk:w.checkOk,
      sharedMeshMiB:+(w.sharedMeshBytes/MiB).toFixed(2),
      inSituMeshMiB:+((w.inSitu?.meshBytes??0)/MiB).toFixed(2),
      totalMeshMiB:+(w.totalMeshBytes/MiB).toFixed(2),
      astc4x4MiB:+(w.astc4x4PayloadBytes/MiB).toFixed(2),
      speciesPlaced:Object.keys(w.counts).length,
      speciesResident:Object.keys(w.resident).length,
      shots:w.images.length
    }]))
  },null,2))
}
