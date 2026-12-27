#!/usr/bin/env node
// One command for private studies, named ingredients and exported meshes.
// Receipts contain only game-relative paths. Never publish to a sibling
// library as a side effect of inspecting someone's work.
import assert from 'node:assert/strict'
import {copyFileSync,existsSync,mkdirSync,mkdtempSync,rmSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseArgs} from 'node:util'
import {local} from './project.mjs'
import {json,publish,stamp} from './files.mjs'
import {hashes} from './catalog.mjs'
import {extensionName} from './game-data.mjs'
import {withGameSpecies} from './game-species.mjs'
import {assetInputs} from './asset-inputs.mjs'
import {families} from './recipe.mjs'
import {SPECIES} from './species-registry.mjs'
import {library} from './read.mjs'
import {modelFromRead} from './thrum-assets.mjs'
import {inspectModelSheet} from './macro-inspect.mjs'
import {verifySpecies} from './verify-species.mjs'
import {stampKinds} from './stamp-source.mjs'

async function family(root,id,inputs,dir,cache,panelSize,exportMesh){
  const file='world/families/'+id+'.json'
  const brief=existsSync(local(root,file))?inputs.recipe(file):{kind:id}
  const {kind}=brief
  assert(extensionName(kind)&&(brief.id??kind)===id,'Invalid family brief '+id)
  return withGameSpecies(root,[kind],async()=>{
    assert(families[kind],'Unknown family '+kind)
    assert(!exportMesh||!SPECIES[kind],'Publish a botanical family through the species gate')
    if(SPECIES[kind])inputs.species(kind)
    const {makeFamily}=await import('./family.mjs')
    const {dir:folder,kit}=await makeFamily(cache,brief,undefined,{assetsRoot:null})
    inputs.include(Object.keys(json(join(kit.dir,'inputs.json')).sources))
    const models=library(kit.dir,'library')
    const {name,registry}=json(join(folder,'family.json'))
    if(stampKinds.includes(kind)){
      const {packStamps}=await import('./stamp-release.mjs')
      const {inspectStamps}=await import('./stamp-review.mjs')
      const packed=await packStamps(join(cache,'stamps'),id,kind,kit,models)
      const review=await inspectStamps(packed,name,dir,panelSize)
      if(exportMesh)await exportMesh({dir:packed.dir,mesh:packed.mesh})
      return {label:name,kit:kit.key,registry,...review}
    }
    const sheets=[]
    for(const [key,asset] of Object.entries(kit.registry)){
      const row=registry[key],model=modelFromRead(models[asset.levels[0].name])
      const file=key+'.png'
      const shot=await inspectModelSheet(model,kit.dir,join(dir,file),panelSize,
        {title:name,distance:asset.ranges[0],subtitle:key+'   /   LOD 0   /   '+row.levels.length+' levels'})
      sheets.push({asset:key,...shot,file})
    }
    if(exportMesh)await exportMesh({dir:kit.dir,base:'library',registry:kit.registry})
    return {label:name,kit:kit.key,registry,sheets}
  })
}

export async function verifyAsset(root,kind,id,{outDir,source,panelSize=448,exportMesh,maxDetached}={}){
  assert(['species','prop','family','leaves','bark','material'].includes(kind)&&extensionName(id),
    'Use craft <species|family|prop|leaves|bark|material> <id> [image or material role]')
  const study=['leaves','bark','material'].includes(kind)
  assert(study?typeof source==='string'&&source.length:source===undefined,
    study?'Supply the game image or material role after the id':'Supply one asset id')
  assert(Number.isInteger(panelSize)&&panelSize>=128&&panelSize<=1536,'Choose a panel size of 128–1536 px')
  const base=outDir?resolve(outDir):local(root,'build/grove/craft')
  mkdirSync(base,{recursive:true})
  const cache=mkdtempSync(join(base,'.review-')),dir=join(cache,'evidence')
  mkdirSync(dir)
  const inputs=assetInputs(root)
  try{
    let data
    if(kind==='species'){
      data=await withGameSpecies(root,[id],async()=>{
        inputs.species(id)
        const result=await verifySpecies(id,{outDir:dir,panelSize,allVariants:true,portable:true,exportMesh,maxDetached})
        return {...result,biome:SPECIES[id].biome,ranges:SPECIES[id].ranges}
      })
    }else if(kind==='family')data=await family(root,id,inputs,dir,cache,panelSize,exportMesh)
    else if(kind==='prop'){
      const {inspectProp}=await import('./prop-review.mjs')
      const plan=inputs.recipe('world/props/'+id+'.json',true)
      data=await inspectProp(id,plan,inputs.read,dir,panelSize)
    }else{
      const {inspectStudy}=await import('./study-review.mjs')
      data=await inspectStudy(kind,id,source,inputs,dir,panelSize)
    }
    if(data.packed){
      const limit=maxDetached??.05
      assert(Number.isFinite(limit)&&limit>=0&&limit<=1,'max-detached must be a fraction from 0 to 1')
      for(const row of data.sheets)assert(row.worstDetached<=limit,
        row.asset+' disconnected silhouette at thumbnail or first detail change ('+row.worstDetached+' > '+limit+')')
    }
    const provenance=inputs.review(kind,id)
    const files=hashes(dir)
    const report=JSON.parse(JSON.stringify({schema:1,kind,id,provenance,...data,files}))
    const destination=join(base,kind+'-'+id+'-'+stamp(report))
    const result=await publish(destination,async target=>{
      for(const file of Object.keys(files))copyFileSync(join(dir,file),join(target,file))
      return report
    })
    assert.deepEqual(result,report,'Edited asset receipt in '+destination)
    return {directory:destination,report:result}
  }finally{rmSync(cache,{recursive:true,force:true})}
}

export async function craft(root,pos,{out,size}={}){
  assert(pos.length<=3,'Expected one asset per review')
  const [kind,id,source]=pos
  const {directory,report}=await verifyAsset(root,kind,id,{source,outDir:out,panelSize:size==null?448:Number(size)})
  return {kind,id,directory,report:join(directory,'product.json'),license:report.provenance.license,
    review:report.provenance.missing,sheets:report.sheets.map(s=>join(directory,s.file)),
    misses:report.sheets.flatMap(s=>s.misses??[]),continuity:report.continuity,
    transitions:report.transitions?.filter(t=>t.file).map(t=>join(directory,t.file))}
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const {values,positionals}=parseArgs({allowPositionals:true,options:{
    game:{type:'string'},out:{type:'string'},size:{type:'string'}
  }})
  console.log(JSON.stringify(await craft(resolve(values.game??'.'),positionals,values)))
}
