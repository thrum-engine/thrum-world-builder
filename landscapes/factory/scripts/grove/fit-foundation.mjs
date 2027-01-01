#!/usr/bin/env node
// Reuse the SDK's exposure calculation before cutting a pile, selecting an
// approach elevation or repainting a water gauge. This never updates a game.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {existsSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseArgs} from 'node:util'
import {json,publish,repo,save,sha} from './files.mjs'
import {gamePlan} from './game.mjs'
import {extensionName} from './game-data.mjs'
import {withWorldSpecies} from './game-species.mjs'
import {hydrologyControls} from './hydrology.mjs'
import {kitFiles,resolveKit} from './kit-library.mjs'
import {exposure} from './sdk/adaptation.mjs'
import {previous} from './sdk/managed.mjs'
import {offset} from './sdk/syntax.mjs'
import {defaultAssetsRoot} from './thrum-assets.mjs'

const tidy=x=>+x.toFixed(5)
const levels=['low','mean','high','surge']
const stages=(sample,floor)=>Object.fromEntries(levels.map(k=>[k+'_m',tidy(sample[k]-floor)]))

// For planning before a game exists. A river column uses the supplied
// channel datum. An actual sloping river requires the surveyed path below.
export function rangeSurvey({hydrology,bed_m,datum_m}){
  const controls=hydrologyControls({river:{enabled:true}},hydrology)
  assert(Array.isArray(bed_m)&&bed_m.length===2&&bed_m.every(Number.isFinite)&&bed_m[0]<=bed_m[1],
    'Supply [lowest, highest] bed_m in world metres')
  if(controls.kind==='river')assert(Number.isFinite(datum_m),'Supply the local river datum_m')
  else assert(datum_m===undefined||datum_m===0,'Coastal stages are absolute')
  const values=Object.fromEntries(levels.map(key=>[key,controls[key]+(datum_m??0)]))
  const ground=bed_m[0]
  return {controls,bed_m,at:[0,0,0],yaw:0,source:'range',
    probe:()=>({...values,ground,flood_threshold:ground,connected:values.surge>=ground})}
}

export async function gameSurvey(root,id,{anchor,at,yaw}){
  assert(id&&id!=='all'&&Boolean(anchor)!==Boolean(at),'Supply --world with either --anchor or --at X,Z')
  const [plan]=gamePlan(root,id)
  const {landscape}=await import('./build.mjs')
  const physical=await withWorldSpecies(root,plan.file,()=>landscape(plan.file,plan))
  const {sample,survey}=await import('./survey.mjs')
  const {world,spec,source}=physical
  assert(spec.hydrology,'Add hydrology to the stand before fitting supports')
  const {origin:[x0,z0],step,width,length}=world.grid
  let base,ground,sourceName
  if(anchor){
    const receipt=previous(root).report?.worlds.find(w=>w.id===id)
    const pose=receipt?.staging?.anchors[anchor]
    assert(pose?.at&&Number.isFinite(pose.yaw),'Run grove sdk for a current anchor, or specify --at X,Z')
    const {read}=await import('./read.mjs')
    const old=read(join(root,'build/grove/products'),id,[x0,z0,x0+width*step,z0+length*step],{rootFilter:()=>false})
    assert.deepEqual(old.descriptor,receipt.source,'Rebuild the changed game before using an SDK anchor')
    assert.deepEqual(receipt.hydrology,spec.hydrologyReport,'The survey changed. Use --at X,Z to fit the new design')
    ground=old.ground
    base=pose.at
    yaw??=pose.yaw
    sourceName='sdk:'+id+'/'+anchor
  }else{
    assert(/^[^,]+,[^,]+$/.test(at),'Expected --at X,Z')
    const [x,z]=at.split(',').map(Number)
    base=[x,0,z]
    const data=survey(world,source)
    ground=(a,b)=>sample(data,world,a,b)
    sourceName='survey:'+id
  }
  yaw=Number(yaw??0)
  assert(base.every(Number.isFinite)&&Number.isFinite(yaw),'Invalid survey location')
  const water=exposure({physical,ground})
  const probe=([u,v])=>{
    const [x,,z]=offset(base,yaw,[u,0,v])
    assert(x>=x0&&x<=x0+width*step&&z>=z0&&z<=z0+length*step,'Outside the survey at '+[x,z])
    return {x,z,ground:ground(x,z),...water.sample(x,z)}
  }
  return {at:base,yaw,controls:water.controls,source:sourceName,probe,water}
}

export function fitFoundation(site,survey,{embed=site.tide?.embed_m,clearance=.72}={}){
  const {controls,probe,source,at,yaw}=survey
  const detail=site.tide
  assert(detail?.piles_xz_m?.length&&detail.gauge,'Choose a kit with bearings and a gauge')
  assert(Number.isFinite(embed)&&embed>0,'Expected positive embedment in metres')
  assert(Number.isFinite(clearance)&&clearance>=.72,'Reserve at least 0.72 m below the floor for the braced support')
  assert(controls.freeboard>=.37,'Raise hydrology.freeboard to at least 0.37 m to clear the bearers and surge stripe')
  const supports=detail.piles_xz_m.map(probe)
  const base=[[0,0],...site.footprint].map(probe)
  const gauge=probe([detail.gauge[0],detail.gauge[2]])
  const floor=Math.max(...[...base,...supports].map(row=>row.surge))+controls.freeboard
  for(const sample of [...base,...supports,gauge]){
    assert([sample.ground,sample.flood_threshold,...levels.map(key=>sample[key])].every(Number.isFinite),
      'Survey contains an invalid bed, water level or flood threshold')
  }
  assert(floor-gauge.ground>=.36999,'The bank covers the gauge. Move it or raise the landing')
  assert(floor-gauge.surge>=.36999,'The gauge crest reaches the bearer. Increase the site freeboard')
  const beds=supports.map(row=>row.ground)
  const [bottom,top]=survey.bed_m??[Math.min(...beds),Math.max(...beds)]
  assert(floor-top>=clearance-1e-6,'Raise the floor or move the landing. Bed clearance is '+tidy(floor-top)+' m')
  // Round up to the next centimetre, retaining embedment under every toe.
  const depth=Math.max(1,Math.ceil((floor-bottom+embed-1e-6)*100)/100)
  assert(depth<=5,'A '+depth+' m pile exceeds the 5 m frame. Use a shallower site or a different foundation')
  const bearings=supports.map((b,i)=>({
    xz_m:detail.piles_xz_m[i],...stages(b,floor),bed_m:tidy(b.ground-floor),
    connected:Boolean(b.connected),threshold_m:tidy(b.flood_threshold-floor)
  }))
  const profile={kind:controls.kind,clearance_m:clearance,bed_m:[tidy(bottom-floor),tidy(top-floor)],
    gauge_bed_m:tidy(gauge.ground-floor),bearings}
  const tide={...stages(gauge,floor),embed_m:embed,profile}
  const report={source,at:[at[0],tidy(floor),at[2]],yaw,controls,bed_m:[tidy(bottom),tidy(top)],
    piles:supports.length,visible_m:[tidy(floor-top),tidy(floor-bottom)],toe_m:tidy(floor-depth),
    minimum_embed_m:tidy(bottom-floor+depth),
    wet:bearings.filter(b=>b.connected&&b.high_m>=Math.max(b.threshold_m,b.bed_m)).length,
    gauge:levels.filter(name=>gauge[name]>=gauge.ground)}
  return {pier_depth:depth,tide,report}
}

export async function fitLanding(id,options){
  const {out,game,survey,build,as:name}=options
  assert(out&&Boolean(game)!==Boolean(survey),'Supply --out and either --game or --survey')
  if(survey)assert(!['anchor','at','world','yaw'].some(key=>key in options),'Location flags require --game')
  assert(extensionName(name)&&name!==id&&name.length<=25,'Give the fitted release a distinct --as name')
  const {assetDir,manifest:m}=resolveKit(resolve(options.assets??defaultAssetsRoot()),id,{kind:'building'})
  assert(m.schema===2&&m.files['recipe.json']&&m.semantics.style==='timber','Expected a rebuildable timber kit')
  const design=json(join(assetDir,'recipe.json'))
  const place=game?await gameSurvey(resolve(game),options.world,options):rangeSurvey(json(resolve(survey)))
  const {report,tide,pier_depth}=fitFoundation(m.semantics,place,{
    embed:options.embed===undefined?undefined:Number(options.embed),
    clearance:options.clearance===undefined?undefined:Number(options.clearance)
  })
  const recipe={...design,id:name,tide,pier_depth}
  const folder=resolve(out)
  const fit={kit:id,parent:m.fingerprint,recipe:name,...report,pier_depth}
  const key=sha(JSON.stringify({recipe,fit}))
  const proof=await publish(folder,async dir=>{
    save(join(dir,'recipe.json'),recipe)
    save(join(dir,'site.json'),fit)
    return {key,files:kitFiles(dir)}
  })
  assert.equal(proof.key,key,'The site changed. Select a new --out directory')
  const result={...fit,recipe:join(folder,'recipe.json')}
  if(build){
    const craft=resolve(repo,'../craft')
    const job=join(folder,'job')
    assert(existsSync(join(craft,'.venv/bin/python'))&&existsSync(join(craft,'thrum.py')),
      'Use --build in the World Builder checkout with Craft installed. The portable tool still produces recipe.json.')
    try{
      execFileSync(join(craft,'.venv/bin/python'),['thrum.py','asset','waterside',result.recipe,job],
        {cwd:craft,encoding:'utf8',env:{...process.env,THRUM_OFFLINE:'1'},stdio:['ignore','pipe','pipe']})
    }catch(error){throw new Error((error.stdout+'\n'+error.stderr).trim().slice(-1200),{cause:error})}
    result.release=join(job,'kit/kit.json')
    const scene=json(join(job,'kit/scene.json'))
    assert.deepEqual(scene.site.tide.profile,tide.profile)
    if(place.water){
      result.sdk=place.water.foundation({id:name,foundation:'piles'},scene.site,{at:[...report.at],yaw:place.yaw})
    }
  }
  return result
}

export async function fitCommand(args){
  const fields='game world assets anchor at yaw out as survey embed clearance'.split(' ')
  const options=Object.fromEntries(fields.map(k=>[k,{type:'string'}]))
  const {positionals,values}=parseArgs({args,options:{...options,build:{type:'boolean'}},allowPositionals:true})
  assert.equal(positionals.length,1,'Use fit-foundation.mjs KIT --as ID --survey FILE --out JOB [--build]')
  return fitLanding(positionals[0],values)
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  try{
    console.log(JSON.stringify(await fitCommand(process.argv.slice(2)),null,2))
  }catch(error){
    console.error(JSON.stringify({ok:false,code:'FOUNDATION_FIT',reason:error.message}))
    process.exitCode=1
  }
}
