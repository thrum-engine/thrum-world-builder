import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync,mkdirSync,mkdtempSync,rmSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import sharp from 'sharp'
import {SPECIES,ATLAS_GROUPS,registerAtlasGroup,registerSpecies} from './species-registry.mjs'
import {composePhotographicLeafSheet} from './organ-mesh.mjs'
import {describe} from './gltf.mjs'
import {families,assembly,familySpec,search} from './recipe.mjs'
import {catalogFiles} from './components.mjs'
import {catalog,fingerprint} from './catalog.mjs'
import {field,motionMasks} from './wind.mjs'
import {residentStand} from './banks.mjs'
import {foliageTransmissions} from './exhibit.mjs'
import {growInSitu,emitSpatialBatches} from './in-situ.mjs'
import {webFit,identify} from './browser-fit.mjs'
import {charge} from './surface-audit.mjs'
import {json} from './files.mjs'
import {Model} from './mesh.mjs'
import {leaf} from './broadleaf.mjs'
import {junctionStats} from './shoot-junction.mjs'
import {point,UP,TAU} from './math.mjs'

function registerTestSpecies(observedLeafForms){
  const leafGroupId='test_dyn_leaves'
  const accentGroupId='test_dyn_accent'
  const optOutZeroId='test_dyn_optout_zero'
  const optOutFalseId='test_dyn_optout_false'
  const speciesId='testdyn'

  registerAtlasGroup(leafGroupId,{
    file:'testdynleaf.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    traceGrid:2,
    sources:['maple','wax','salal','flush'],
    priority:3.92,
    compile:dir=>composePhotographicLeafSheet(join(dir,'testdynleaf.cutout.png'),{
      cellSize:256,toothFreq:13,toothDepth:.05,aspectX:.88,taperTip:.24,pleatDepth:.10
    })
  })
  registerAtlasGroup(accentGroupId,{
    file:'testdynaccent.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    material:'testdynblossom',
    compile:dir=>composePhotographicLeafSheet(join(dir,'testdynaccent.cutout.png'),{
      cellSize:256,toothFreq:10,toothDepth:.03,aspectX:.84,taperTip:.20,pleatDepth:.08
    })
  })
  registerAtlasGroup(optOutZeroId,{
    file:'testdynoptzero.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    traceGrid:2,windGrid:0
  })
  registerAtlasGroup(optOutFalseId,{
    file:'testdynoptfalse.cutout.png',width:512,height:512,
    rgba8Mips:1398101,blockMips:349525,cutout:true,
    traceGrid:2,windGrid:false
  })

  registerSpecies({
    id:speciesId,label:'Test dynamic tree',scientific:'Testa dynamica',biome:'temperate',
    archetype:'broadleaf-tree',layer:'tree',variants:[0],
    atlas:[leafGroupId,accentGroupId,'pnw-bark'],
    foliageMat:'testdynleaf',accentMat:'testdynblossom',woodMat:'pnwbark',
    barkStrip:1,leafSlot:0,
    ranges:[6,18,54],pitch:3.2,crownRadius:1.4,stemRadius:.12,soilDepth:.2,
    niche:{dy:[0,12],slope:[0,.9],moisture:[.2,1],sun:[.2,1],shade:[0,.8],trail:.6},
    wind:{stem:.4,branch:.65,flutter:.8,gust:.7,touchRadius:0},
    transmission:[.27,.63,.81,.33],
    roughness:{foliage:.71,accent:.58,wood:.83},
    forms:[{height:3.6,radius:.11,reach:1.3}],
    estMeshKiB:280,
    grow(species,variant,lod,env,helpers){
      observedLeafForms.push({lod,count:env?.leafForms?.length??0})
      const model=new Model(`${species.id}-${variant}-${lod}`)
      const wood=model.part(species.woodMat)
      const leaves=model.part(species.foliageMat)
      const accent=model.part(species.accentMat)
      const joints=junctionStats()
      const forms=env?.leafForms?.length===4?env.leafForms:helpers.defaultFourPanelForms()
      const activeForms=lod===0?forms:forms.map(f=>f.length>=7?(lod===1?[f[0],f[3],f[6]]:[f[0],f[6]]):f)

      const trunkSides=lod===0?8:lod===1?6:5
      const trunkPath=[
        point(0,-.12,0),point(0,.55,0),point(.03,1.35,.02),point(.05,2.25,.03),point(.04,3.10,.02)
      ]
      const trunkR=[.12,.095,.072,.048,.024]
      const host=helpers.growWoodStem(wood,trunkPath,trunkR,trunkSides,species.barkStrip,{
        color:[.78,.76,.72],
        wind:t=>helpers.windTuple(species,t*.45,t*.35,0,.15),
        cap:true,rootFlare:.28
      },{support:true,report:joints})

      const branches=lod===0?6:lod===1?4:2
      const bSides=lod===0?5:4
      for(let b=0;b<branches;b++){
        const az=b*TAU/branches+.35
        const baseY=1.25+b*(1.4/Math.max(1,branches))
        const len=(.78-.05*b)*(env?.boughScale?env.boughScale(0,baseY,0,Math.cos(az),Math.sin(az),.8):1)
        const p0=point(.02,baseY,.01)
        const p1=point(Math.cos(az)*len*.52,baseY+.26,Math.sin(az)*len*.52)
        const p2=point(Math.cos(az)*len,baseY+.44,Math.sin(az)*len)
        helpers.growWoodStem(wood,[p0,p1,p2],[.032,.020,.010],bSides,species.barkStrip,{
          color:[.74,.70,.65],
          wind:t=>helpers.windTuple(species,.3,.55*t,.2*t,.2+b*.1),
          cap:true
        },{parent:host,report:joints})

        const dir=p2.clone().sub(p1).normalize()
        const across=point().crossVectors(dir,UP).normalize()
        const face=point().crossVectors(across,dir).normalize()
        const perBranch=lod===0?3:lod===1?2:1
        for(let k=0;k<perBranch;k++){
          const f=k/Math.max(1,perBranch)
          const origin=p1.clone().lerp(p2,.35+.6*f)
          const lDir=dir.clone().addScaledVector(across,(k%2?1:-1)*.45).normalize().multiplyScalar(.34)
          const lAcross=point().crossVectors(lDir,UP).normalize()
          const lFace=point().crossVectors(lAcross,lDir).normalize()
          leaf(leaves,activeForms[(b+k)%4],origin,lDir,lAcross,lFace,[.92,.96,.88],
            helpers.windTuple(species,.35,.65,.78,.1+b*.11+k*.07),-.12,.14,0)
        }
        if(lod<2||b===0){
          const bDir=dir.clone().addScaledVector(UP,.35).normalize().multiplyScalar(.22)
          leaf(accent,activeForms[b%4],p2.clone(),bDir,across.clone(),face.clone(),[.98,.86,.90],
            helpers.windTuple(species,.3,.6,.72,.4+b*.1),-.08,.12,0)
        }
      }

      model.tags.junctions=joints
      model.tags.animation={wind:species.wind}
      model.tags.inspect=[{name:'crown',point:[0,2.2,0],eye:[2.2,2.4,2.2],width:2.4,height:2.4}]
      return model
    }
  })

  return ()=>{
    delete SPECIES[speciesId]
    delete ATLAS_GROUPS[leafGroupId]
    delete ATLAS_GROUPS[accentGroupId]
    delete ATLAS_GROUPS[optOutZeroId]
    delete ATLAS_GROUPS[optOutFalseId]
  }
}

test('dynamic species pipeline works end-to-end across gltf, recipe, components, catalog, wind, banks, exhibit, in-situ, and browser-fit',async t=>{
  const observedLeafForms=[]
  const cleanup=registerTestSpecies(observedLeafForms)
  t.after(cleanup)

  // 1. gltf.mjs: foliageMat, accentMat roughness, salmonberry dynamic lookup, unknown throw
  assert.deepEqual(describe('testdynleaf'),{
    base:'testdynleaf.cutout.png',sides:true,mask:true,rough:.71
  })
  assert.deepEqual(describe('testdynblossom'),{
    base:'testdynaccent.cutout.png',sides:true,mask:true,rough:.58
  })
  assert.deepEqual(describe('salmonberry'),{
    base:'salmonberry.cutout.png',sides:true,mask:true,rough:.79
  })
  assert.throws(()=>describe('totally_unknown_material_xyz'),/Missing material/)

  // 2. recipe.mjs & components.mjs: live families Proxy, sources out of includes, runtime catalogFiles & fingerprint
  assert.equal(Object.hasOwn(families,'testdyn'),true)
  assert(Object.keys(families).includes('testdyn'))
  assert(Object.entries(families).some(([k])=>k==='testdyn'))
  assert(search('dynamica').some(r=>r.kind==='testdyn'))
  assert.deepEqual(families.testdyn.assets,[])
  const allSources=['maple','wax','salal','flush','bark','drift','moss']
  assert.deepEqual(families.testdyn.sources,allSources)

  const famSpec=familySpec({kind:'testdyn'})
  const famPrep=assembly(famSpec)
  assert.deepEqual(famPrep.includes,[])
  assert.deepEqual(famPrep.sources,allSources)
  for(const src of allSources)assert(famPrep.inputs.includes(src))

  const dynFiles=catalogFiles(['testdyn'])
  assert(dynFiles.includes('species-registry.mjs'))
  assert(dynFiles.includes('archetypes.mjs'))
  assert(!dynFiles.includes('species/testdyn.mjs'))
  assert(catalogFiles(['salmonberry']).includes('species/salmonberry.mjs'))
  const fp=fingerprint(dynFiles)
  assert(typeof fp['archetypes.mjs']==='string')

  // 3. catalog.mjs: standalone + combined alongside maple:[0] without unused bakes or maple.cutout.png collision
  const out=mkdtempSync(join(tmpdir(),'species-pipeline-'))
  t.after(()=>rmSync(out,{recursive:true,force:true}))

  observedLeafForms.length=0
  const standalone=await catalog(out,famSpec)
  assert.equal(standalone.report.verification.errors,0)
  assert(observedLeafForms.length===3&&observedLeafForms.every(r=>r.count===4),
    `Expected traced 4-panel leafForms in standalone grow(): ${JSON.stringify(observedLeafForms)}`)
  const standaloneInputs=json(join(standalone.dir,'inputs.json'))
  for(const src of allSources){
    assert(Object.hasOwn(standaloneInputs.sources,src),`Standalone inputs.json missing source ${src}`)
  }
  const standaloneMaps=json(join(standalone.dir,'maps.json'))
  assert(Object.hasOwn(standaloneMaps.textures,'testdynleaf.cutout.png'))
  assert(Object.hasOwn(standaloneMaps.textures,'testdynaccent.cutout.png'))
  assert(!Object.hasOwn(standaloneMaps.textures,'maple.cutout.png'),'Must not bake untrimmed maple.cutout.png')
  assert(!Object.hasOwn(standaloneMaps.textures,'wax.jpg'),'Must not bake unused wax.jpg')
  assert(!Object.hasOwn(standaloneMaps.textures,'wax.normal.jpg'),'Must not bake unused wax.normal.jpg')
  assert(!Object.hasOwn(standaloneMaps.textures,'wax.orm.jpg'),'Must not bake unused wax.orm.jpg')

  const combined=await catalog(out,{canopy:'fir',variants:[4],understory:{maple:[0],testdyn:[0]}})
  assert.equal(combined.report.verification.errors,0)
  const combinedInputs=json(join(combined.dir,'inputs.json'))
  for(const src of allSources){
    assert(Object.hasOwn(combinedInputs.sources,src),`Combined inputs.json missing source ${src}`)
  }
  const combinedMaps=json(join(combined.dir,'maps.json'))
  assert(Object.hasOwn(combinedMaps.textures,'testdynleaf.cutout.png'))
  assert(Object.hasOwn(combinedMaps.textures,'maple.cutout.png'))
  assert(!Object.hasOwn(combinedMaps.textures,'wax.jpg'),'Combined build must not bake unused wax.jpg')

  // 4. wind.mjs: motionMasks, u=1/v=1 clamping, hi===lo zero-span safety, pinned [0,0,0,*] sockets, windGrid 0/false opt-out
  const address=x=>Math.min(255,Math.max(0,Math.floor(x*256)))
  const sample=(bytes,u,v)=>{
    const k=3*(address(u)+256*address(v))
    return [bytes[k],bytes[k+1]]
  }
  const edgeAndPinPart={
    name:'testdynleaf',type:'testdyn',
    a:{
      TEXCOORD_0:new Float32Array([
        0.10,0.45, // tile (0,0) base (hi)
        0.10,0.05, // tile (0,0) tip (lo), moving
        0.35,0.08, // tile (0,0) pinned 3D organ socket at small v (station > 0) with _WIND=[0,0,0,128]
        0.75,0.25, // tile (1,0) constant-V swatch (hi === lo)
        0.85,0.25, // tile (1,0) constant-V swatch (hi === lo)
        1.00,1.00, // tile (1,1) boundary u=1, v=1 (hi)
        0.60,0.60  // tile (1,1) tip (lo)
      ]),
      _WIND:new Uint8Array([
        10,20,0,64,
        20,40,180,64,
        0,0,0,128,
        10,10,90,64,
        10,10,90,64,
        10,20,0,64,
        20,40,190,64
      ])
    }
  }
  const dynField=field([edgeAndPinPart])
  assert(dynField.report.moving>0,'Expected moving vertices in dynamic traceGrid:2 field')
  assert.deepEqual(sample(dynField.bytes,0.35,0.08),[0,0],'Pinned [0,0,0,*] socket must stay [0,0] even under active station')
  assert.deepEqual(sample(dynField.bytes,0.75,0.25),[0,0],'Constant-V tile (hi===lo) must return [0,0] without throwing')
  assert.deepEqual(sample(dynField.bytes,1.0,1.0),[0,0],'Boundary u=1,v=1 base vertex must clamp cleanly without throwing')
  const tipSample=sample(dynField.bytes,0.10,0.05)
  assert(tipSample[0]>0&&tipSample[1]>0,'Moving blade tip should have non-zero wind')

  // Opt-out via windGrid: 0 and windGrid: false falls through to _WIND tip weights (w[i*4+2]/255)
  for(const optName of ['testdynoptzero','testdynoptfalse']){
    const optPart={
      name:optName,type:'testdyn',
      a:{
        TEXCOORD_0:new Float32Array([0.20,0.48,0.20,0.10]),
        _WIND:new Uint8Array([0,0,200,0,0,0,200,0])
      }
    }
    const optField=field([optPart])
    const bottomV=sample(optField.bytes,0.20,0.48)
    assert(bottomV[0]>0&&bottomV[1]>0,`${optName} must opt out of intervals() into _WIND tip weights at v=hi`)
  }

  // motionMasks() emits <mat>-breeze.linear.png for dynamic cutout materials
  const windDir=join(out,'wind-test')
  mkdirSync(windDir,{recursive:true})
  const windEntries={
    'testdyn-0-0':[
      {material:'testdynleaf',key:'mesh-testdyn-0-0-testdynleaf'},
      {material:'testdynblossom',key:'mesh-testdyn-0-0-testdynblossom'}
    ]
  }
  const windSource={
    registry:{'testdyn-0':{levels:[{name:'testdyn-0-0'}]}},
    models:{
      'testdyn-0-0':{
        name:'testdyn-0-0',
        parts:[
          {material:'testdynleaf',attributes:edgeAndPinPart.a},
          {
            material:'testdynblossom',
            attributes:{
              TEXCOORD_0:new Float32Array([0.25,0.25,0.75,0.75]),
              _WIND:new Uint8Array([0,0,180,0,0,0,220,0])
            }
          }
        ]
      }
    }
  }
  const windReport=await motionMasks(windSource,windEntries,windDir)
  assert(existsSync(join(windDir,'testdynleaf-breeze.linear.png')))
  assert(existsSync(join(windDir,'testdynblossom-breeze.linear.png')))
  assert.equal(windEntries['testdyn-0-0'][0].windTexture,'testdynleaf-breeze')
  assert.equal(windEntries['testdyn-0-0'][1].windTexture,'testdynblossom-breeze')
  assert(windReport.testdynleaf.moving>0&&windReport.testdynblossom.moving>0)

  // 5. banks.mjs: residentStand resolves roughness.foliage and roughness.accent dynamically
  const bankDir=join(out,'banks-test')
  mkdirSync(join(bankDir,'source'),{recursive:true})
  const mkAttr=()=>({
    POSITION:new Float32Array([0,0,0,.2,0,0,0,.8,0]),
    TEXCOORD_0:new Float32Array([0,0,1,0,0,1]),
    COLOR_0:new Uint8Array([255,255,255,255,255,255,255,255,255,255,255,255]),
    _WIND:new Uint8Array([0,0,0,0,0,0,0,0,0,0,100,0])
  })
  const bankSource={
    scene:{canopy:'fir',ground:{step:1},solids:[]},
    ground:()=>1,
    registry:{
      'testdyn-0':{
        ranges:[6,18,54],
        levels:[{name:'testdyn-0-0',bounds:[[-.5,0,-.5],[.5,3.5,.5]]}]
      }
    },
    models:{
      'testdyn-0-0':{
        name:'testdyn-0-0',
        parts:[
          {material:'pnwbark',attributes:mkAttr()},
          {material:'testdynleaf',attributes:mkAttr()},
          {material:'testdynblossom',attributes:mkAttr()}
        ]
      }
    },
    instances:[{id:'t0',key:'42',asset:'testdyn-0',x:2,y:1,z:2,scale:[1,1,1],yaw:0,tilt:[0,0],tone:1,range:1}]
  }
  const bankEntries={
    'testdyn-0-0':[
      {key:'m-wood',color:'pnw-bark',material:'pnwbark',triangles:1},
      {key:'m-leaf',color:'testdynleaf',material:'testdynleaf',windTexture:'testdynleaf-breeze',cutoff:.5,triangles:1},
      {key:'m-accent',color:'testdynaccent',material:'testdynblossom',windTexture:'testdynblossom-breeze',cutoff:.5,triangles:1}
    ]
  }
  const standRes=residentStand(bankSource,bankEntries,[-10,-10,10,10],bankDir,()=>0,(m,c,t,r)=>({mesh:m,color:c,tint:t,rough:r}),()=>[1,1,1,1])
  const leafDraw=standRes.draws.find(d=>d.mesh==='m-leaf')
  const accentDraw=standRes.draws.find(d=>d.mesh==='m-accent')
  const woodDraw=standRes.draws.find(d=>d.mesh==='m-wood')
  assert.equal(leafDraw.rough,.71,'residentStand must resolve roughness.foliage instead of .87')
  assert.equal(accentDraw.rough,.58,'residentStand must resolve roughness.accent instead of .87')
  assert.equal(woodDraw.rough,.86,'residentStand must preserve static pnwbark roughness')

  // 6. exhibit.mjs & in-situ.mjs: foliageTransmissions(), hero-tree promotion without pnw-leaves.cutout.png, emitSpatialBatches
  const trans=foliageTransmissions()
  assert.deepEqual(trans['testdynleaf'],[.27,.63,.81,.33])
  assert.deepEqual(trans['salmonberry'],SPECIES.salmonberry.transmission)
  assert.deepEqual(trans['pnw-leaves'],[.32,.64,.84,.28])

  const insituDir=join(out,'insitu-test')
  const insituSourceDir=join(insituDir,'source')
  mkdirSync(insituSourceDir,{recursive:true})
  await ATLAS_GROUPS.test_dyn_leaves.compile(insituSourceDir)
  await ATLAS_GROUPS.test_dyn_accent.compile(insituSourceDir)
  await sharp({create:{width:16,height:16,channels:3,background:{r:120,g:90,b:70}}}).jpeg().toFile(join(insituSourceDir,'pnw-bark.jpg'))
  await sharp({create:{width:8,height:8,channels:3,background:{r:20,g:40,b:0}}}).png().toFile(join(insituSourceDir,'testdynleaf-breeze.linear.png'))
  await sharp({create:{width:8,height:8,channels:3,background:{r:15,g:30,b:0}}}).png().toFile(join(insituSourceDir,'testdynblossom-breeze.linear.png'))
  assert(!existsSync(join(insituSourceDir,'pnw-leaves.cutout.png')),'Sanity check: pnw-leaves.cutout.png absent')

  const bankBuf=Buffer.alloc(28)
  bankBuf.writeBigUInt64LE(777n,0)
  bankBuf.writeFloatLE(0,8)   // x
  bankBuf.writeFloatLE(1.2,12) // y
  bankBuf.writeFloatLE(0,16)  // z
  bankBuf.writeFloatLE(1,20)  // scale
  bankBuf.writeFloatLE(0,24)  // yawDeg
  writeFileSync(join(insituDir,'plants.bin'),bankBuf)

  const insituDraws=[
    {mesh:'mesh-testdyn-0-0-pnwbark',bank:[0,1],band:[3.6,1.2,0,18]}
  ]
  const insituFloor=[]
  const insituSource={
    area:insituDir,
    scene:{
      canopy:'fir',
      solids:[],
      ground:{},
      game:{player:{stepHeight:.23,radius:.24}},
      world:{
        seed:17,
        grid:{origin:[-20,-20],width:40,length:40},
        river:{enabled:true,fall:0,width:6,course:[[-20,0],[20,0]]},
        trail:{enabled:false,side:1,offset:4,width:2}
      }
    }
  }
  const savedMeshes=[]
  observedLeafForms.length=0
  const insituRes=await growInSitu({
    source:insituSource,
    dir:insituDir,
    floor:insituFloor,
    draws:insituDraws,
    ground:(x,z)=>1.2+.38*x,
    openings:null,
    limits:[-10,-10,10,10],
    saveMesh:(name,dirPath,positions,indices)=>{savedMeshes.push(name);return indices.length/3},
    material:(mesh,color,tint,rough)=>({mesh,color,tint,rough}),
    options:{maxTrees:2,maxFern:0,maxShrub:0,maxCreeper:0,maxNurse:0}
  })
  assert.equal(insituRes.trees.grown,1,'Expected dynamic hero tree promotion without pnw-leaves.cutout.png')
  assert.equal(insituRes.retiredInstances,1,'Expected promoted hero tree retired from plants.bin')
  assert(observedLeafForms.some(r=>r.count===4),'Expected traced 4-panel leafForms passed to hero tree grow()')
  const insituLeaf=insituDraws.find(d=>d.mesh.startsWith('insitu-testdynleaf-'))
  const insituAccent=insituDraws.find(d=>d.mesh.startsWith('insitu-testdynblossom-'))
  const insituBark=insituFloor.find(d=>d.mesh.startsWith('insitu-pnwbark-'))
  assert(insituLeaf,'Expected dynamic foliage spatial batch')
  assert.equal(insituLeaf.color,'testdynleaf')
  assert.equal(insituLeaf.rough,.71)
  assert.equal(insituLeaf.cutout,true)
  assert.equal(insituLeaf.mask,'testdynleaf-breeze')
  assert.deepEqual(insituLeaf.transmission,[.27,.63,.81,.33])
  assert.equal(insituLeaf.band[3],96)
  assert(insituAccent,'Expected dynamic accent spatial batch')
  assert.equal(insituAccent.color,'testdynaccent')
  assert.equal(insituAccent.rough,.58)
  assert.equal(insituAccent.cutout,true)
  assert.equal(insituAccent.mask,'testdynblossom-breeze')
  assert.deepEqual(insituAccent.transmission,[.27,.63,.81,.33])
  assert(insituBark,'Expected rigid bark spatial batch in floor')
  assert(typeof emitSpatialBatches==='function')

  // 7. browser-fit.mjs: dynamic group.priority and 3.55 cutout default beat 1.55 fallback
  const images=[
    {name:'testdynleaf.cutout.png',width:1024,height:1024},    // explicit priority 3.92
    {name:'testdynaccent.cutout.png',width:1024,height:1024},  // cutout default 3.55
    {name:'unknown-sheet.cutout.png',width:1024,height:1024}   // fallback 1.55
  ]
  const tightLimit=charge(1024,1024,'RGBA8')+charge(512,512,'RGBA8')+charge(256,256,'RGBA8')+3*16384+4096
  const plan=webFit(images,tightLimit)
  assert.equal(identify('testdynleaf.cutout.png'),'testdynleaf')
  assert(plan.levels['testdynleaf.cutout.png']<=plan.levels['testdynaccent.cutout.png'],
    `Expected explicit priority 3.92 <= cutout default 3.55: ${JSON.stringify(plan.levels)}`)
  assert(plan.levels['testdynaccent.cutout.png']<plan.levels['unknown-sheet.cutout.png'],
    `Expected cutout default 3.55 to outrank 1.55 fallback: ${JSON.stringify(plan.levels)}`)

  const salmonImages=[
    {name:'salmonberry.cutout.png',width:1024,height:1024},
    {name:'unknown-sheet.cutout.png',width:1024,height:1024}
  ]
  const salmonLimit=charge(1024,1024,'RGBA8')+charge(512,512,'RGBA8')+2*16384+4096
  const salmonPlan=webFit(salmonImages,salmonLimit)
  assert(salmonPlan.levels['salmonberry.cutout.png']<salmonPlan.levels['unknown-sheet.cutout.png'],
    `Expected dynamic salmonberry priority 3.55 to beat 1.55 fallback: ${JSON.stringify(salmonPlan.levels)}`)
})
