#!/usr/bin/env node
// Single-species deterministic geometry gate and macro inspection renderer.
// Used identically by builders, DONE.json check items, and reviewers so every
// species is verified against the same topology, bearing, junction, glTF,
// continuity, and multi-angle close-up visual standards.
//
// Usage:
//   node factory/scripts/grove/verify-species.mjs <species-id> [--out DIR] [--performance] [--max-detached 0.04]
import assert from 'node:assert/strict'
import {copyFileSync,existsSync,mkdirSync,mkdtempSync,rmSync,writeFileSync} from 'node:fs'
import {basename,join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {tmpdir} from 'node:os'
import {parseArgs} from 'node:util'
import {SPECIES,ATLAS_GROUPS} from './species-registry.mjs'
import {compilePnwAtlases} from './botanical-atlas.mjs'
import {growLevels} from './archetypes.mjs'
import {traceBlades} from './blade-fit.mjs'
import {Document} from './gltf.mjs'
import {inspect} from './catalog.mjs'
import {library} from './read.mjs'
import {topology} from './topology.mjs'
import {bearing,growthEvidence} from './production.mjs'
import {inspectModelSheet} from './macro-inspect.mjs'
import {modelFromRead} from './thrum-assets.mjs'

export async function verifySpecies(id,{outDir=null,maxDetached=.05,panelSize=512,allVariants=false,portable=false,performance=false,exportMesh}={}){
  assert(Number.isFinite(maxDetached)&&maxDetached>=0&&maxDetached<=1,'max-detached must be a fraction from 0 to 1')
  const sp=SPECIES[id]
  assert(sp,`Unknown species "${id}". Registered: ${Object.keys(SPECIES).join(', ')}`)
  const workDir=mkdtempSync(join(tmpdir(),`verify-${id}-`))
  try{
    const atlases=await compilePnwAtlases(workDir,sp.atlas)
    let env=null
    const primaryAtlas=ATLAS_GROUPS[sp.atlas[0]]
    if(sp.compound==='trifoliate'||primaryAtlas?.traceGrid){
      const grid=primaryAtlas?.traceGrid??2
      env=await traceBlades(join(workDir,primaryAtlas.file),grid)
    }

    const doc=new Document()
    const statsByVariant={}
    for(const v of sp.variants){
      let prevTri=Infinity,prevBytes=Infinity
      const levels=[]
      for(const [lod,model] of growLevels(id,v,env).entries()){
        assert(model.tags?.animation?.wind,`${model.name} missing animation.wind metadata`)
        assert(Array.isArray(model.tags?.inspect)&&model.tags.inspect.length>0,`${model.name} missing tags.inspect cameras`)
        if((sp.layer==='tree'||sp.layer==='shrub')&&lod<2){
          assert(model.tags.junctions?.shoots>0&&model.tags.junctions.unverified===0,
            `${model.name} has unverified wood collars: ${JSON.stringify(model.tags.junctions)}`)
        }
        const stats=doc.add(model)
        doc.place(model.name)
        assert(stats.triangles<prevTri,`${model.name} triangles (${stats.triangles}) must decrease from ${prevTri}`)
        assert(stats.bytes<prevBytes,`${model.name} bytes (${stats.bytes}) must decrease from ${prevBytes}`)
        prevTri=stats.triangles;prevBytes=stats.bytes
        levels.push({lod,triangles:stats.triangles,bytes:stats.bytes,
          junctions:model.tags.junctions??null,inspect:model.tags.inspect.map(c=>c.name)})
      }
      statsByVariant[v]=levels
    }

    doc.write(workDir,id)
    const gltf=await inspect(join(workDir,`${id}.gltf`))
    assert.equal(gltf.errors,0,`${id} glTF validation errors: ${JSON.stringify(gltf)}`)
    assert.equal(gltf.warnings,0,`${id} glTF validation warnings: ${JSON.stringify(gltf)}`)

    const lib=library(workDir,id)
    for(const v of sp.variants){
      for(const lod of [0,1,2]){
        const name=`${id}-${v}-${lod}`
        const m=lib[name]
        assert(m,`Missing read-back mesh ${name}`)
        const t=topology(m)
        assert.equal(t.degenerate,0,`${name} degenerate triangles: ${t.degenerate}`)
        assert.equal(t.uvZero,0,`${name} zero-area UV triangles: ${t.uvZero}`)
        assert.equal(t.shading.opposing,0,`${name} opposing normals: ${t.shading.opposing}`)
        assert.equal(t.shading.inverted,0,`${name} inverted normals: ${t.shading.inverted}`)
        assert.equal(t.inconsistentWind,0,`${name} inconsistent wind: ${t.inconsistentWind}`)
        const stats=statsByVariant[v][lod]
        stats.bearing=bearing(`${id}-${v}`,m.parts)
        stats.topology=t
        growthEvidence(m)
        for(const p of m.parts){
          const {POSITION:pos,_WIND:w}=p.attributes
          for(let i=0;i<pos.length/3;i++){
            const rXZ=Math.hypot(pos[3*i],pos[3*i+2])
            if(pos[3*i+1]<=0.0001&&(p.material==='pnwbark'||rXZ<.15)&&sp.layer!=='epiphyte'){
              assert.equal(w[4*i]+w[4*i+1]+w[4*i+2],0,`${name} moved rooted vertex`)
            }
          }
        }
      }
    }

    const sheets=[]
    const targetDir=outDir?resolve(outDir):null
    if(targetDir)mkdirSync(targetDir,{recursive:true})

    const renderVariants=allVariants?sp.variants:sp.variants.slice(0,2)
    let worstDetached=0,worstIslands=0
    const warnings=[]
    for(const v of renderVariants){
      const model=modelFromRead(lib[`${id}-${v}-0`])
      const sheetPath=targetDir?join(targetDir,`${id}-v${v}.png`):join(workDir,`${id}-v${v}.png`)
      const res=await inspectModelSheet(model,workDir,sheetPath,panelSize,{title:sp.label,distance:sp.ranges[0],
        subtitle:sp.scientific+'   /   Variant '+v+'   /   LOD 0'})
      worstDetached=Math.max(worstDetached,res.worstDetached)
      worstIslands=Math.max(worstIslands,res.worstIslands)
      for(const scale of ['thumbnail','projected']){
        const {pixels,projections}=res[scale]
        for(const {angle,detached,traced} of projections)if(detached>maxDetached)
          warnings.push({variant:v,scale,pixels,angle,detached,afterTracing:traced.detached})
      }
      if(targetDir)sheets.push({variant:v,...res,file:portable?basename(res.file):res.file})
    }
    assert(worstDetached<=maxDetached,`${id} disconnected silhouette at thumbnail or ${sp.ranges[0]} m (${worstDetached} > ${maxDetached})`)

    let atlasPreview=null
    if(targetDir&&primaryAtlas&&existsSync(join(workDir,primaryAtlas.file))){
      atlasPreview=join(targetDir,`${id}-atlas${primaryAtlas.file.endsWith('.jpg')?'.jpg':'.png'}`)
      copyFileSync(join(workDir,primaryAtlas.file),atlasPreview)
      if(portable)atlasPreview=basename(atlasPreview)
    }

    const summary={
      species:id,label:sp.label,scientific:sp.scientific,archetype:sp.archetype,
      atlases:Object.fromEntries(Object.entries(atlases).map(([k,v])=>[k,{width:v.width,height:v.height}])),
      gltf:{errors:gltf.errors,warnings:gltf.warnings},
      continuity:{worstDetached,worstIslands,maxDetached,warnings},
      variants:statsByVariant,
      sheets,atlasPreview
    }
    if(performance){
      const {plantPerformance}=await import('./plant-performance.mjs')
      summary.performance=await plantPerformance(workDir,sp,lib,statsByVariant)
    }
    if(targetDir)writeFileSync(join(targetDir,`${id}-report.json`),JSON.stringify(summary,null,2))
    if(exportMesh)await exportMesh({dir:workDir,base:id,species:sp})
    return summary
  }finally{
    rmSync(workDir,{recursive:true,force:true})
  }
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const {values,positionals}=parseArgs({
    allowPositionals:true,
    options:{
      out:{type:'string'},
      game:{type:'string'},
      'all-variants':{type:'boolean'},
      'max-detached':{type:'string'},
      performance:{type:'boolean'},
      size:{type:'string'}
    }
  })
  const [id]=positionals
  if(!id){
    console.error('Usage: node factory/scripts/grove/verify-species.mjs <species-id> [--out DIR] [--performance] [--max-detached 0.05]')
    process.exit(2)
  }
  const {withGameSpecies}=await import('./game-species.mjs')
  const summary=await withGameSpecies(values.game&&resolve(values.game),[id],()=>verifySpecies(id,{
    outDir:values.out??null,
    allVariants:values['all-variants'],
    performance:values.performance,
    maxDetached:values['max-detached']?Number(values['max-detached']):.05,
    panelSize:values.size?Number(values.size):512
  }))
  console.log(JSON.stringify(summary,null,2))
}
