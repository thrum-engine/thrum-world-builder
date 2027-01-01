import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync,mkdirSync,rmSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import sharp from 'sharp'
import {SPECIES,ATLAS_GROUPS,ARCHETYPES,BIOMES,listSpecies,listBiomes,suitability,planPalette,registerSpecies} from './species-registry.mjs'
import {compilePnwAtlases} from './botanical-atlas.mjs'
import {growSpecies} from './archetypes.mjs'
import {checkContinuity} from './macro-inspect.mjs'
import {topology} from './topology.mjs'
import {bearing,growthEvidence} from './production.mjs'
import {Document} from './gltf.mjs'
import {inspect} from './catalog.mjs'
import {growInSitu,growInSituHeroTree,growInSituNurseFlora} from './in-situ.mjs'
import {mesh as writeGlb} from './exhibit.mjs'
import {verifySpecies} from './verify-species.mjs'
import {publishSpeciesAsset,loadPrebuiltSpecies} from './thrum-assets.mjs'
import {library as exportedKit} from './read.mjs'
import {SPECIES_MODULES} from './species/index.mjs'
import {Surface} from './mesh.mjs'
import {point} from './math.mjs'

test('species registry covers all PNW biome niches, 9 world biomes, and enforces device budgets',()=>{
  assert(listBiomes().length>=9,'Covers major world biomes')
  assert.equal(ARCHETYPES.length,10,'Covers 10 universal plant archetypes')
  const all=listSpecies({biome:'temperate'})
  assert.equal(all.length,13)
  assert.equal(listSpecies({biome:'temperate',layer:'tree'}).length,3)
  assert.equal(listSpecies({biome:'temperate',layer:'shrub'}).length,3)
  assert.equal(listSpecies({biome:'temperate',archetype:'fern'}).length,2)
  assert.equal(listSpecies({biome:'temperate',archetype:'forb'}).length,3)

  const waterline={dy:.4,slope:.18,moisture:.88,sun:.78,shade:.22,clearance:1.4}
  const deepDuff={dy:3.5,slope:.22,moisture:.72,sun:.20,shade:.82,clearance:1.8}
  assert(suitability(SPECIES.dogwood,waterline)>suitability(SPECIES.trillium,waterline))
  assert(suitability(SPECIES.trillium,deepDuff)>suitability(SPECIES.dogwood,deepDuff))
  assert.equal(suitability(SPECIES.cedar,{...deepDuff,clearance:.5}),0,'Respects trail clearance')

  const full=planPalette(all.map(s=>s.id),{remainingMeshMiB:12,remainingMetalTextureMiB:12,remainingChromeTextureMiB:44,maxNewDraws:300})
  assert.equal(full.withinBudget,true)
  assert.equal(full.admitted.length,13)
  const expectedAtlases=[...new Set(all.flatMap(s=>s.atlas))].sort()
  assert.deepEqual(full.atlases.sort(),expectedAtlases)

  const tight=planPalette(['cedar','alder','salmonberry','ladyfern','trillium','polypore'],{
    remainingMeshMiB:2.5,remainingMetalTextureMiB:10,remainingChromeTextureMiB:36,maxNewDraws:80
  })
  assert.equal(tight.withinBudget,false)
  assert(tight.admitted.includes('cedar'))
  assert(tight.dropped.some(d=>d.reasons.includes('mesh')))
})

test('PNW botanical PBR atlases compile cleanly with 2048x1024 bark, dogwood cyme, and valid normals',async()=>{
  const dir=mkdtempSync(join(tmpdir(),'pnw-atlas-'))
  try{
    const allAtlases=Object.keys(ATLAS_GROUPS).sort()
    const out=await compilePnwAtlases(dir,allAtlases)
    assert.deepEqual(Object.keys(out).sort(),allAtlases)
    for(const [id,group] of Object.entries(ATLAS_GROUPS)){
      assert.equal(out[id].width,group.width,`${id} width`)
      assert.equal(out[id].height,group.height,`${id} height`)
    }

    for(const file of ['pnw-leaves.cutout.png','pnw-forbs.cutout.png']){
      const {data,info:{width,height,channels}}=await sharp(join(dir,file)).raw().toBuffer({resolveWithObject:true})
      assert.equal(width,1024);assert.equal(height,1024);assert.equal(channels,4)
      for(let slot=0;slot<8;slot++){
        const ox=(slot%4)*256,oy=Math.floor(slot/4)*512
        let opaque=0
        for(let y=0;y<512;y+=4)for(let x=0;x<256;x+=4){
          if(data[((oy+y)*width+ox+x)*4+3]>127)opaque++
        }
        const frac=opaque/(128*64)
        assert(frac>.05,`${file} slot ${slot} coverage too low: ${frac}`)
      }
    }

    const barkN=await sharp(join(dir,'pnw-bark.normal.jpg')).raw().toBuffer({resolveWithObject:true})
    assert.equal(barkN.info.width,1024)
    assert.equal(barkN.info.height,512)
    let zSum=0
    for(let i=2;i<barkN.data.length;i+=3*16)zSum+=barkN.data[i]
    const meanZ=zSum/(barkN.data.length/(3*16))
    assert(meanZ>180,`Expected outward tangent normal Z > 180, got ${meanZ}`)
  }finally{
    rmSync(dir,{recursive:true,force:true})
  }
})

test('all registered botanical species pass topology, bearing, collared junctions, continuity, inspect tags & gltf-validator',async()=>{
  const dir=mkdtempSync(join(tmpdir(),'pnw-gltf-'))
  try{
    await compilePnwAtlases(dir,Object.keys(ATLAS_GROUPS))
    const {traceBlades}=await import('./blade-fit.mjs')
    const traced=new Map()
    for(const sp of Object.values(SPECIES)){
      const primary=ATLAS_GROUPS[sp.atlas?.[0]]
      if(!primary||(!primary.traceGrid&&sp.compound!=='trifoliate'))continue
      const grid=primary.traceGrid??2
      const key=`${primary.file}:${grid}`
      if(!traced.has(key)){
        const shape=await traceBlades(join(dir,primary.file),grid)
        const forms=shape.leafForms
        assert.equal(forms.length,grid*grid,`${primary.file} traced forms`)
        traced.set(key,shape)
      }
    }
    const doc=new Document()
    for(const [id,sp] of Object.entries(SPECIES)){
      const primary=ATLAS_GROUPS[sp.atlas?.[0]]
      const key=primary&&(primary.traceGrid||sp.compound==='trifoliate')?`${primary.file}:${primary.traceGrid??2}`:null
      const env=traced.get(key)??null
      let prevTri=Infinity,prevBytes=Infinity
      for(const lod of [0,1,2]){
        const model=growSpecies(id,0,lod,env)
        const docModel={name:model.name,tags:model.tags,parts:model.parts().map(p=>p.buffers())}
        const t=topology(docModel)
        assert.equal(t.degenerate,0,`${model.name} degenerate`)
        assert.equal(t.uvZero,0,`${model.name} uvZero`)
        assert.equal(t.shading.opposing,0,`${model.name} opposing`)
        assert.equal(t.shading.inverted,0,`${model.name} inverted`)
        assert.equal(t.inconsistentWind,0,`${model.name} inconsistentWind`)
        assert(t.triangles<prevTri,`${model.name} triangles not decreasing`)
        bearing(`${id}-0`,docModel.parts)
        growthEvidence(docModel)
        assert(model.tags.animation?.wind,`${model.name} missing animation metadata`)
        assert(Array.isArray(model.tags.inspect)&&model.tags.inspect.length>0,`${model.name} missing tags.inspect close-up cameras`)
        if((sp.layer==='tree'||sp.layer==='shrub')&&lod<2){
          assert(model.tags.junctions?.shoots>0&&model.tags.junctions.unverified===0,`${model.name} must verify all wood forks`)
        }

        // Root collar vertices at or below soil must stay pinned to zero wind
        for(const p of docModel.parts){
          const {POSITION:pos,_WIND:w}=p.attributes
          for(let i=0;i<pos.length/3;i++){
            const rXZ=Math.hypot(pos[3*i],pos[3*i+2])
            if(pos[3*i+1]<=0.0001&&(p.material==='pnwbark'||rXZ<.15)&&sp.layer!=='epiphyte'){
              assert.equal(w[4*i]+w[4*i+1]+w[4*i+2],0,`${model.name} moved rooted vertex`)
            }
          }
        }
        const stats=doc.add(model)
        assert(stats.bytes<prevBytes,`${model.name} bytes not decreasing`)
        prevTri=t.triangles;prevBytes=stats.bytes
        doc.place(model.name)
      }
      // Enforce silhouette continuity (zero floating islands on compact crowns, <=4% on airy lacy crowns)
      if(['cedar','hemlock','salmonberry','ladyfern','deerfern','bleedingheart','trillium','foamflower','polypore'].includes(id)){
        const c=await checkContinuity(growSpecies(id,0,0,env),dir)
        const limit=['hemlock','bleedingheart','salmonberry'].includes(id)?.04:0
        assert(c.worstDetached<=limit,`${id} has floating detached silhouette islands: ${JSON.stringify(c)}`)
      }
    }
    doc.write(dir,'pnw-species')
    const v=await inspect(join(dir,'pnw-species.gltf'))
    assert.equal(v.errors,0,`glTF validator errors: ${JSON.stringify(v)}`)
  }finally{
    rmSync(dir,{recursive:true,force:true})
  }
})

test('multi-biome extensibility: registering tropical palm, wetland reed & arid agave works with zero pipeline edits',()=>{
  const added=[]
  try{
    for(const spec of [
      {
        id:'test_palm',label:'Test palm',scientific:'Cocos test',biome:'tropical',archetype:'palm-rosette-tree',layer:'tree',
        variants:[0],atlas:['pnw-leaves','pnw-bark'],foliageMat:'pnwleaves',woodMat:'pnwbark',barkStrip:0,leafSlot:6,
        ranges:[12,32,160],pitch:7,crownRadius:2.4,stemRadius:.24,soilDepth:.2,
        niche:{dy:[.2,20],slope:[0,.6],moisture:[.6,1],sun:[.5,1],shade:[0,.5],trail:1.5},
        wind:{stem:.45,branch:.7,flutter:.8,gust:.7,touchRadius:0},
        forms:[{height:9.5,radius:.22,fronds:14,frondLen:2.4,frondWidth:.62,lean:.14}],estMeshKiB:420
      },
      {
        id:'test_reed',label:'Test marsh reed',scientific:'Phragmites test',biome:'wetland',archetype:'graminoid',layer:'ground',
        variants:[0],atlas:['pnw-leaves'],foliageMat:'pnwleaves',leafSlot:7,
        ranges:[4,10,28],pitch:.6,crownRadius:.18,stemRadius:.01,soilDepth:.1,
        niche:{dy:[0,1.2],slope:[0,.4],moisture:[.7,1],sun:[.4,1],shade:[0,.6],trail:.3},
        wind:{stem:.7,branch:.85,flutter:.9,gust:.85,touchRadius:.3},
        forms:[{blades:22,height:1.1,width:.024,arch:.6,spread:.12}],estMeshKiB:120
      },
      {
        id:'test_agave',label:'Test desert agave',scientific:'Agave test',biome:'arid',archetype:'succulent',layer:'ground',
        variants:[0],atlas:['pnw-forbs'],foliageMat:'pnwforbs',leafSlot:7,
        ranges:[4,12,32],pitch:1.4,crownRadius:.38,stemRadius:.04,soilDepth:.05,
        niche:{dy:[.5,60],slope:[0,1.1],moisture:[0,.35],sun:[.7,1],shade:[0,.3],trail:.6},
        wind:{stem:.08,branch:.1,flutter:.08,gust:.1,touchRadius:0},
        forms:[{blades:16,height:.46,width:.10,thick:.026}],estMeshKiB:160
      }
    ]){
      registerSpecies(spec)
      added.push(spec.id)
      let prevTri=Infinity
      for(const lod of [0,1,2]){
        const m=growSpecies(spec.id,0,lod)
        const t=topology({name:m.name,tags:m.tags,parts:m.parts().map(p=>p.buffers())})
        assert.equal(t.degenerate+t.uvZero+t.shading.opposing+t.shading.inverted+t.inconsistentWind,0,m.name)
        assert(t.triangles<prevTri,m.name)
        prevTri=t.triangles
      }
    }
    assert(listSpecies({biome:'arid'}).some(s=>s.id==='test_agave'))
    assert(listSpecies({biome:'tropical'}).some(s=>s.id==='test_palm'))
    assert(listSpecies({biome:'wetland'}).some(s=>s.id==='test_reed'))
  }finally{
    for(const id of added)delete SPECIES[id]
  }
})

test('in-situ hero tree adapts boughs to nearby trunks and nurse flora conforms to 3D logs',()=>{
  const env={
    ground:(x,z)=>1.2+.15*x,
    surface:(x,z,hit)=>{
      const onLog=Math.abs(x-2)<.45&&Math.abs(z-3)<2
      if(hit)hit.kind=onLog?'wood':'ground'
      return 1.2+.15*x+(onLog?.38:0)
    },
    surfaceNormal:()=>point(.55,.83,0).normalize(),
    lightAt:()=>({x:.35,z:-.25,sky:.78}),
    trunkRepel:(x,z,m)=>Math.hypot(x-3.4,z-0)<(1.1+m)?{x:-1,z:0,clearance:.2}:null
  }
  const cedarWood=SPECIES.cedar.woodMat,cedarLeaf=SPECIES.cedar.foliageMat
  const treeParts={}
  const treeRes=growInSituHeroTree({x:0,z:0,scale:1,yaw:0,key:'1',speciesId:'cedar',variant:0},env,treeParts)
  assert(treeRes.verts>1000,'Hero cedar generated vertices')
  assert(treeRes.pruned>0,'Hero cedar pruned boughs near neighboring trunk')
  assert(treeParts[cedarWood]?.i.length>0&&treeParts[cedarLeaf]?.i.length>0)

  const polyMat=SPECIES.polypore.foliageMat,mossMat=SPECIES.cushionmoss.foliageMat
  const nurseParts={}
  const poly=growInSituNurseFlora({x:2.2,z:3,kind:'polypore',key:'2'},env,nurseParts)
  const moss=growInSituNurseFlora({x:2.0,z:3.2,kind:'cushionmoss',key:'3'},env,nurseParts)
  assert(poly.verts>50&&moss.verts>50)
  assert((nurseParts[polyMat]?.i.length??0)>50&&(nurseParts[mossMat]?.i.length??0)>50)
})

test('in-situ nurse flora gates per species atlas and continues past oversized candidates',async()=>{
  const runCase=async(textures,options={})=>{
    const dir=mkdtempSync(join(tmpdir(),'insitu-nurse-'))
    try{
      const srcDir=join(dir,'source')
      mkdirSync(srcDir,{recursive:true})
      writeFileSync(join(dir,'plants.bin'),Buffer.alloc(0))
      for(const f of textures)writeFileSync(join(srcDir,f),'stub')
      // Build a real steep-flanked wooden ridge mesh (slope 0.85 -> n.y ~0.76 for polypore + flat crest for cushionmoss)
      const pos=new Float32Array([
        -5,0,-6,  -2,2.55,-6,  2,2.55,-6,  5,0,-6,
        -5,0, 6,  -2,2.55, 6,  2,2.55, 6,  5,0, 6
      ])
      const idx=new Uint32Array([
        0,4,5, 0,5,1,  1,5,6, 1,6,2,  2,6,7, 2,7,3
      ])
      writeGlb('joint-log',srcDir,pos,idx)
      const floor=[{mesh:'joint-log',color:'bark'}]
      const draws=[]
      const source={area:dir,scene:{canopy:'fir',world:{seed:42,trail:{enabled:false},river:{enabled:false}},solids:[]}}
      const res=await growInSitu({
        source,dir,floor,draws,ground:()=>0,openings:null,limits:[-8,-8,8,8],
        saveMesh:(name,out,p,i)=>i.length/3,
        material:(mesh,color,tint,rough)=>({mesh,color,tint,rough}),
        options:{maxTrees:0,maxFern:0,maxShrub:0,maxCreeper:0,nurseShare:1,...options}
      })
      return {res,draws}
    }finally{
      rmSync(dir,{recursive:true,force:true})
    }
  }

  // Only pnw-forbs present -> zero nurse flora emitted (never references missing polypore/cushionmoss atlases)
  const forbsOnly=await runCase(['pnw-forbs.cutout.png'])
  assert.equal(forbsOnly.res.nurse.candidates,0)
  assert.equal(forbsOnly.res.nurse.grown,0)
  assert.equal(forbsOnly.draws.length,0)

  // Only polypore atlas present (no pnw-forbs) -> grows only polypore
  const polyOnly=await runCase([ATLAS_GROUPS[SPECIES.polypore.atlas[0]].file])
  assert(polyOnly.res.nurse.polypore>0,'Expected in-situ polypore without pnw-forbs')
  assert.equal(polyOnly.res.nurse.cushionmoss,0)
  assert(polyOnly.draws.every(d=>d.color===SPECIES.polypore.foliageMat))

  // Only cushionmoss atlas present (no pnw-forbs) -> grows only cushionmoss
  const mossOnly=await runCase([ATLAS_GROUPS[SPECIES.cushionmoss.atlas[0]].file])
  assert(mossOnly.res.nurse.cushionmoss>0,'Expected in-situ cushionmoss without pnw-forbs')
  assert.equal(mossOnly.res.nurse.polypore,0)
  assert(mossOnly.draws.every(d=>d.color===SPECIES.cushionmoss.foliageMat))

  // Tight budget where larger specimens (~90 KiB) exceed leftover room after 1 specimen,
  // while smaller (~66 KiB) specimens still fit via continue instead of break
  const tight=await runCase(
    [ATLAS_GROUPS[SPECIES.polypore.atlas[0]].file,ATLAS_GROUPS[SPECIES.cushionmoss.atlas[0]].file],
    {maxMeshMiB:165/1024,maxNurse:36}
  )
  assert(tight.res.nurse.grown>=2,'Expected continue to fit a smaller second nurse specimen within 165 KiB')
})

test('per-species modules and verify-species gate validate salmonberry end-to-end',async()=>{
  assert.deepEqual(SPECIES_MODULES.map(m=>m.spec.id).sort(),Object.keys(SPECIES).sort(),
    'Every built-in species owns exactly one module')
  const out=mkdtempSync(join(tmpdir(),'verify-salmon-'))
  try{
    const res=await verifySpecies('salmonberry',{outDir:out,panelSize:256})
    assert.equal(res.species,'salmonberry')
    assert.equal(res.gltf.errors,0)
    assert.equal(res.gltf.warnings,0)
    assert.equal(res.sheets.length,2)
    for(const sheet of res.sheets){
      assert.equal(sheet.views.length,6)
      assert(sheet.views.slice(0,3).every(v=>v.coverage>0&&v.edge===0))
      assert.deepEqual(sheet.inspectNames,res.variants[sheet.variant][0].inspect.slice(0,3))
      assert.deepEqual(sheet.misses,[])
    }
    assert(res.atlasPreview,'Saved foliage atlas preview alongside macro sheets')
  }finally{
    rmSync(out,{recursive:true,force:true})
  }
})

test('thrum-assets publisher writes ready-to-use kit and loader caches with automatic procedural fallback',async()=>{
  const root=mkdtempSync(join(tmpdir(),'thrum-assets-test-'))
  const cacheOut=mkdtempSync(join(tmpdir(),'thrum-assets-use-'))
  try{
    const {assetDir,manifest}=await publishSpeciesAsset('salmonberry',root,{panelSize:256})
    assert.equal(manifest.id,'salmonberry')
    assert.equal(manifest.license,'MIT')
    assert.equal(manifest.kind,'species')
    assert.equal(manifest.continuity.maxDetached,.05)
    assert(manifest.continuity.worstDetached<=manifest.continuity.maxDetached)
    assert(manifest.files.LICENSE)
    assert(manifest.files['salmonberry.gltf']&&manifest.files['salmonberry.bin']&&manifest.files['preview.png'])

    const hit=loadPrebuiltSpecies('salmonberry',[0,1,2],cacheOut,{assetsRoot:root})
    assert(hit,'Expected verified cache hit from thrum-assets')
    assert.equal(hit.byVariant.size,3)
    assert.equal(hit.byVariant.get(0).length,3)

    const stored=exportedKit(assetDir,'salmonberry')
    const direct=loadPrebuiltSpecies('salmonberry',[0,1,2],null,{assetsRoot:root,buffersOnly:true})
    assert.equal(direct.byVariant.size,3)
    for(const cache of [hit,direct])for(const levels of cache.byVariant.values())for(const model of levels){
      const original=stored[model.name]
      assert.deepEqual(model.tags,original.tags)
      for(const [i,surface] of model.parts().entries()){
        const {indices,attributes}=surface.buffers(),before=original.parts[i]
        assert.deepEqual(surface.p,cache===direct?attributes.POSITION:Array.from(attributes.POSITION))
        if(cache===direct)assert.equal(surface.buffers().indices,indices)
        assert.deepEqual(indices,before.indices)
        for(const [k,value] of Object.entries(attributes))
          assert.deepEqual(value,before.attributes[k],model.name+' '+k)
      }
    }

    // Missing thrum-assets falls back cleanly to null (procedural build)
    assert.equal(loadPrebuiltSpecies('salmonberry',[0,1,2],cacheOut,{assetsRoot:null}),null)

    // Tampered file invalidates cache cleanly
    const {writeFileSync}=await import('node:fs')
    const receipt=join(assetDir,'manifest.json')
    const partial=structuredClone(manifest)
    delete partial.files['salmonberry.bin']
    writeFileSync(receipt,JSON.stringify(partial))
    assert.equal(loadPrebuiltSpecies('salmonberry',[0],cacheOut,{assetsRoot:root}),null)
    writeFileSync(receipt,JSON.stringify(manifest))
    writeFileSync(join(assetDir,'salmonberry.bin'),'tampered')
    assert.equal(loadPrebuiltSpecies('salmonberry',[0],null,{assetsRoot:root,buffersOnly:true}),null)
    assert.equal(loadPrebuiltSpecies('salmonberry',[0,1,2],cacheOut,{assetsRoot:root}),null)
  }finally{
    rmSync(root,{recursive:true,force:true})
    rmSync(cacheOut,{recursive:true,force:true})
  }
})
