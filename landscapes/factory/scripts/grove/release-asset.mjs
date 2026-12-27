import assert from 'node:assert/strict'
import {copyFileSync,cpSync,mkdirSync,mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join,resolve} from 'node:path'
import {json,save,sources} from './files.mjs'
import {inspect} from './catalog.mjs'
import {ATLAS_GROUPS} from './species-registry.mjs'
import {optimizeLosslessPng,speciesFingerprint} from './thrum-assets.mjs'
import {installKit,kitFiles,kitFingerprint} from './kit-library.mjs'
import {verifyAsset} from './verify-asset.mjs'
import {checkPropCoverage,makeStockProp} from './props/stock.mjs'

// Copy the actual interchange which passed verification, with one selectable
// scene per level so a glTF viewer never piles all variants on top of a tree.
async function meshKit(pack,id,{dir,base,species,registry,mesh}){
  if(mesh){
    cpSync(dir,pack,{recursive:true})
    return mesh
  }
  const doc=json(join(dir,base+'.gltf'))
  assert.equal(doc.buffers.length,1)
  assert.equal(doc.buffers[0].uri,base+'.bin')
  doc.buffers[0].uri=id+'.bin'
  copyFileSync(join(dir,base+'.bin'),join(pack,id+'.bin'))
  for(const image of doc.images??[]){
    const file=image.uri
    assert(/^[\w.-]+\.(?:png|jpe?g)$/.test(file),'Unexpected texture '+file)
    image.uri='textures/'+file
    const target=join(pack,image.uri)
    copyFileSync(join(dir,file),target)
    const original=species?.atlas.some(k=>ATLAS_GROUPS[k].file===file&&ATLAS_GROUPS[k].source)
    if(file.endsWith('.png')&&!original)await optimizeLosslessPng(target)
  }
  doc.scenes=doc.nodes.map(({name},i)=>({name,nodes:[i]}))
  save(join(pack,id+'.gltf'),doc)
  if(!species)return {biome:'families',registry}
  const {biome,scientific,archetype,layer,variants,ranges,pitch,crownRadius,stemRadius,wind,transmission,roughness}=species
  return {biome,scientific,archetype,layer,variants,ranges,pitch,crownRadius,stemRadius,wind,transmission,
    roughness,fingerprint:speciesFingerprint(id)}
}

function textureKit(pack,dir,{kind,atlas,maps,role}){
  const textures={}
  for(const [channel,file] of Object.entries(maps??{cutout:atlas.file})){
    const path='textures/'+file
    copyFileSync(join(dir,file),join(pack,path))
    textures[channel]=path
  }
  return {biome:kind==='material'?'materials':kind,role,textures,traceGrid:atlas?.traceGrid}
}

function notice(pack,provenance){
  const {copyright,stock,record,source}=provenance
  const template=readFileSync(join(sources,'LICENSE'),'utf8')
  const license=copyright?template.replace(/^Copyright .+$/m,line=>
    Object.keys(stock).length?line+'\n'+copyright:copyright):template
  writeFileSync(join(pack,'LICENSE'),license)
  return {copyright,source,record,stock}
}

export async function publishAsset(kind,id,assetsRoot,{game,source,panelSize=512,maxDetached}={}){
  if(game!==undefined)assert(typeof game==='string'&&game.trim(),'Supply an explicit game directory')
  if(maxDetached!==undefined)assert(Number.isFinite(maxDetached)&&maxDetached>=0&&maxDetached<=.05,
    'Use a maximum detached fraction of 0.05 or less for a shared release')
  const work=mkdtempSync(join(tmpdir(),'grove-release-'))
  const root=game?resolve(game):join(work,'stock')
  try{
    const pack=join(work,'kit')
    mkdirSync(join(pack,'textures'),{recursive:true})
    const stock=kind==='prop'&&!game?await makeStockProp(root,id):null
    let mesh
    const {report,directory}=await verifyAsset(root,kind,id,{
      outDir:join(work,'review'),source,panelSize,maxDetached,
      exportMesh:async data=>{mesh=await meshKit(pack,id,data)}
    })
    const {label=id,sheets}=report
    const provenance=stock?{license:'MIT',stock:stock.stock}:report.provenance
    assert.equal(provenance.license,'MIT','Missing release record '+provenance.missing)
    const misses=sheets.flatMap(s=>s.misses??[])
    assert.equal(misses.length,0,'Resolve missed inspection cameras before publishing '+id+': '+misses.join(', '))
    if(kind==='prop'){
      const {releaseProp}=await import('./release-prop.mjs')
      mesh=await releaseProp(root,pack,report)
      if(stock){
        checkPropCoverage(id,report.continuity)
        mesh.generator=stock.generator
        mesh.continuity=report.continuity
      }
    }
    if(mesh){
      if(mesh.family){
        const {checkStampCoverage}=await import('./stamp-source.mjs')
        checkStampCoverage(mesh)
      }
      const check=await inspect(join(pack,id+'.gltf'))
      assert.equal(check.warnings,0,'Invalid published glTF '+JSON.stringify(check))
    }else mesh=textureKit(pack,directory,report)
    const preview=join(pack,'preview.png')
    copyFileSync(join(directory,sheets[0].file),preview)
    await optimizeLosslessPng(preview)
    // Keep game paths, source files, art studies and working reports private.
    const rights=notice(pack,provenance)
    const files=kitFiles(pack)
    const manifest={schema:1,license:'MIT',kind,id,label,rights,
      ...(mesh.textures?{widths:report.widths}:{units:'metres',up:'+Y'}),
      ...mesh,stats:report.variants,continuity:report.continuity,
      fingerprint:mesh.fingerprint??kitFingerprint(kind,id,rights,mesh,files),files}
    save(join(pack,'manifest.json'),manifest)
    return installKit(assetsRoot,pack)
  }finally{rmSync(work,{recursive:true,force:true})}
}
