import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync,mkdirSync,mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {init,templates} from './project.mjs'
import {ATLAS_GROUPS,SPECIES} from './species-registry.mjs'
import {fileHash,json} from './files.mjs'
import {
  ALL_21_SPECIES,
  BUDGET_CAPS,
  DEFAULT_EXTENDED_DENSITIES,
  DEFAULT_IN_SITU,
  EXTENDED_PNW_SPECIES,
  MiB,
  STARTER_BOTANICAL,
  STARTER_NON_BOTANICAL,
  assertDeliveryUnmodified,
  buildRiverBend21Stand,
  enableRiverBendInSitu,
  sdkPopulation,
  studyStand,
  summarizeResidentSpecies,
  validateWorldEvidence,
  verifyPngDimensions
} from './verify-pnw-integration.mjs'
import {pack} from './sdk/compile.mjs'
import {checkCapture} from './integration/public-study.mjs'

function makeFakePng(width,height){
  const buf=Buffer.alloc(32)
  Buffer.from('89504e470d0a1a0a','hex').copy(buf,0)
  buf.writeUInt32BE(13,8)
  buf.write('IHDR',12,'ascii')
  buf.writeUInt32BE(width,16)
  buf.writeUInt32BE(height,20)
  return buf
}

test('buildRiverBend21Stand preserves starter families and adds all 13 registered PNW species',()=>{
  const baseStand=json(join(templates,'world/stand.json'))
  const before=JSON.stringify(baseStand)
  const stand21=buildRiverBend21Stand(baseStand)

  assert.equal(JSON.stringify(baseStand),before,'baseStand must not be mutated')
  assert.equal(stand21.canopy,'fir')
  assert.deepEqual(stand21.forest,baseStand.forest)
  assert.deepEqual(stand21.marks,baseStand.marks)
  assert.deepEqual(stand21.sky,baseStand.sky)
  assert.deepEqual(stand21.materials,baseStand.materials)
  assert.deepEqual(stand21.strata,baseStand.strata)
  assert.deepEqual(stand21.shoals,baseStand.shoals)

  for(const id of [...STARTER_BOTANICAL.slice(1),...STARTER_NON_BOTANICAL]){
    assert.deepEqual(stand21.understory[id],baseStand.understory[id],`starter understory ${id} preserved`)
    assert.equal(stand21.floor.density[id],baseStand.floor.density[id],`starter density ${id} preserved`)
  }
  for(const id of EXTENDED_PNW_SPECIES){
    assert.deepEqual(stand21.understory[id],SPECIES[id].variants,`extended variants ${id}`)
    assert.equal(stand21.floor.density[id],DEFAULT_EXTENDED_DENSITIES[id],`extended density ${id}`)
    assert(stand21.floor.density[id]>0,`positive density ${id}`)
  }
  assert.equal(ALL_21_SPECIES.length,21)
})

test('the 21-species SDK study reserves room by trimming one rock variant in the scratch recipe only',()=>{
  const base=json(join(templates,'world/stand.json'))
  const stand=studyStand(base)
  assert.deepEqual(stand.understory.rock,base.understory.rock.slice(0,9))
  assert.equal(base.understory.rock.length,10)
  const full=buildRiverBend21Stand(base)
  assert.deepEqual(stand.floor,full.floor)
  for(const id of ALL_21_SPECIES)assert.deepEqual(stand.understory[id],full.understory[id])
})

test('all PNW and additional registered species use dedicated cutout atlases without pnw-leaves',()=>{
  assert.equal(Object.values(SPECIES).filter(s=>s.biome==='temperate').length,13)
  for(const [id,s] of Object.entries(SPECIES)){
    assert(!s.atlas.includes('pnw-leaves')&&s.foliageMat!=='pnwleaves'&&s.accentMat!=='pnwleaves',
      `${id} must not reference pnw-leaves`)
    const primary=ATLAS_GROUPS[s.atlas[0]]
    assert(primary?.cutout===true&&primary?.file===`${id}.cutout.png`,
      `${id} must declare dedicated cutout atlas ${id}.cutout.png`)
  }
  for(const id of ['polypore','cushionmoss']){
    assert(!SPECIES[id].atlas.includes('pnw-forbs')&&SPECIES[id].foliageMat!=='pnwforbs',
      `${id} must not reference pnw-forbs`)
  }
})

test('enableRiverBendInSitu adds calibrated projection.inSitu without altering other settings',()=>{
  const base=json(join(templates,'world/river-bend.thrum.json'))
  const before=JSON.stringify(base)
  const updated=enableRiverBendInSitu(base)

  assert.equal(JSON.stringify(base),before,'base settings must not be mutated')
  assert.deepEqual(updated.projection.inSitu,DEFAULT_IN_SITU)
  assert.equal(updated.projection.textureMiB,base.projection.textureMiB)
  assert.deepEqual(updated.lighting.golden,base.lighting.golden)
  assert.deepEqual(updated.metal,base.metal)
})

test('scratch init keeps grove.json delivery caps, choices, and Cinder Reach unmodified',()=>{
  const dir=mkdtempSync(join(tmpdir(),'pnw-init-test-'))
  try{
    init(dir,'thrum','both')
    const refGrove=json(join(templates,'grove.json'))
    const scratchGrove=json(join(dir,'grove.json'))
    assertDeliveryUnmodified(scratchGrove,refGrove)
    assert.equal(scratchGrove.delivery.devices.mac.meshMiB,96)
    assert.equal(scratchGrove.delivery.devices.mac.textureMiB,64)
    assert.equal(scratchGrove.delivery.devices.chrome.meshMiB,64)
    assert.equal(scratchGrove.delivery.devices.chrome.textureMiB,112)
    assert.equal(scratchGrove.delivery.maxInstances,8192)
    assert.equal(scratchGrove.delivery.maxPlacementKiB,512)
    assert.equal(scratchGrove.delivery.maxShapes,256)

    const choices=json(join(dir,'world/grove/river-bend.choices.json'))
    assert(choices.trees.some(t=>t.id==='fir/-6/-8'&&t.action==='keep'))

    assert.equal(
      readFileSync(join(dir,'world/grove/cinder.json'),'utf8'),
      readFileSync(join(templates,'world/cinder.json'),'utf8')
    )
    assert.deepEqual(Object.keys(scratchGrove.worlds),['river-bend','cinder'])

    // Mutating any cap must be rejected.
    const weakened=structuredClone(scratchGrove)
    weakened.delivery.devices.mac.textureMiB=128
    assert.throws(()=>assertDeliveryUnmodified(weakened,refGrove),/match unmodified/)
  }finally{
    rmSync(dir,{recursive:true,force:true})
  }
})

test('public SDK population counts match packed rows and exactly one pinned tree',t=>{
  const game=mkdtempSync(join(tmpdir(),'pnw-bank-'))
  t.after(()=>rmSync(game,{recursive:true,force:true}))
  const folder='assets/world/bend',name=folder+'/fir-1-p0.data.bin'
  mkdirSync(join(game,folder),{recursive:true})
  const held='fir/-6/-8',files={[name]:true}
  const world={id:'bend',groups:[{asset:'fir-1',count:2}],placements:2}
  const packed=pack([held,held+'0'].map(id=>({id,x:0,y:0,z:0,yaw:0,scale:[1,1,1]})),{x:0,z:0})
  writeFileSync(join(game,name),packed)
  assert.deepEqual(sdkPopulation(game,world,files,held),{fir:2})
  assert.throws(()=>sdkPopulation(game,world,files,'fir/-6'),/pinned/)
  assert.throws(()=>sdkPopulation(game,world,{},held),/Incomplete placement bank/)
  writeFileSync(join(game,name),packed.subarray(0,-1))
  assert.throws(()=>sdkPopulation(game,world,files,held),/Invalid SDK placement/)
})

test('a visit must match the SDK build, planned sequence and exact frame bytes',t=>{
  const dir=mkdtempSync(join(tmpdir(),'pnw-shot-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  const path=join(dir,'start.png')
  writeFileSync(path,makeFakePng(960,540))
  const frame={id:'start',file:'start.png',sha256:fileHash(path),width:960,height:540}
  const content={report:{key:'recipe',worlds:[{id:'bend'}]},files:{'src/rules/world.rs':'rust'}}
  const receipt={name:'bend',target:'offscreen',plan:{frames:[{id:'start'}],size:[960,540]},
    frames:[frame],delivery:{key:'recipe',adapter:'rust'}}
  checkCapture(receipt,content,dir)
  assert.throws(()=>checkCapture({...receipt,delivery:{adapter:'other'}},content,dir),/Different SDK game/)
  assert.throws(()=>checkCapture({...receipt,frames:[]},content,dir))
  writeFileSync(path,makeFakePng(640,480))
  assert.throws(()=>checkCapture(receipt,content,dir),/Changed frame/)
})

test('summarizeResidentSpecies aggregates projection stats.types by species prefix',()=>{
  const resident=summarizeResidentSpecies({
    'fir-0':12,'fir-2':18,'alder-1':5,'alder-3':7,'cushionmoss-0':40,'rock-4':9,'zero-0':0
  })
  assert.deepEqual(resident,{fir:30,alder:12,cushionmoss:40,rock:9})
})

test('validateWorldEvidence enforces exact budget caps, species coverage, PNG dimensions, and receipts',()=>{
  const dir=mkdtempSync(join(tmpdir(),'pnw-validate-test-'))
  try{
    const rbDir=join(dir,'rb')
    mkdirSync(rbDir,{recursive:true})
    const images=[]
    for(let i=0;i<7;i++){
      const file=String(i).padStart(5,'0')+'.png'
      writeFileSync(join(rbDir,file),makeFakePng(1280,720))
      images.push({name:`Shot${i}`,file,clipped:0,flow:true})
    }

    const counts=Object.fromEntries(ALL_21_SPECIES.map(id=>[id,10]))
    const types=Object.fromEntries(ALL_21_SPECIES.map(id=>[`${id}-0`,4]))
    const validInput={
      checkReport:{
        ok:true,
        budget:{ok:true,failures:[]},
        shared:{meshBytes:42*MiB},
        choices:{kept:[{id:'fir/-6/-8',asset:'fir-2'}],omitted:[]},
        counts
      },
      projectionReport:{
        publication:{profiles:{ASTC4x4:{payload:63.5*MiB}}},
        stats:{inSitu:{meshBytes:4.5*MiB,trees:6,nurse:{polypore:1,cushionmoss:4}},types}
      },
      stillsReceipt:{
        consumer:{revision:'abc123',modified:false},
        summary:{images}
      },
      stillsDir:rbDir,
      expectedShots:7,
      requireFlow:true,
      requireAll21:true,
      requireInSitu:true,
      requireKeptId:'fir/-6/-8'
    }

    const summary=validateWorldEvidence('river-bend',validInput)
    assert.equal(summary.checkOk,true)
    assert.equal(summary.sharedMeshBytes,42*MiB)
    assert.equal(summary.totalMeshBytes,46.5*MiB)
    assert.equal(summary.astc4x4PayloadBytes,63.5*MiB)
    assert.equal(summary.resident.trillium,4)

    // Reject ASTC4x4 over 64 MiB.
    const overTex=structuredClone(validInput)
    overTex.projectionReport.publication.profiles.ASTC4x4.payload=BUDGET_CAPS.astc4x4PayloadBytes+1
    assert.throws(()=>validateWorldEvidence('river-bend',overTex),/64 MiB cap/)

    // Reject total mesh over 96 MiB.
    const overMesh=structuredClone(validInput)
    overMesh.checkReport.shared.meshBytes=64*MiB
    overMesh.projectionReport.stats.inSitu.meshBytes=33*MiB
    assert.throws(()=>validateWorldEvidence('river-bend',overMesh),/96 MiB cap/)

    // Reject missing species in resident counts.
    const missingResident=structuredClone(validInput)
    delete missingResident.projectionReport.stats.types['foamflower-0']
    assert.throws(()=>validateWorldEvidence('river-bend',missingResident),/missing resident.*foamflower/)

    // Reject missing in-situ nurse flora (polypore or cushionmoss).
    const missingNursePolypore=structuredClone(validInput)
    missingNursePolypore.projectionReport.stats.inSitu.nurse.polypore=0
    assert.throws(()=>validateWorldEvidence('river-bend',missingNursePolypore),/polypore and cushionmoss/)

    const missingNurseMoss=structuredClone(validInput)
    missingNurseMoss.projectionReport.stats.inSitu.nurse.cushionmoss=0
    assert.throws(()=>validateWorldEvidence('river-bend',missingNurseMoss),/polypore and cushionmoss/)

    // Reject clipped pixel or missing flow.
    const clipped=structuredClone(validInput)
    clipped.stillsReceipt.summary.images[3].clipped=2
    assert.throws(()=>validateWorldEvidence('river-bend',clipped),/clipped/)

    const noFlow=structuredClone(validInput)
    noFlow.stillsReceipt.summary.images[0].flow=false
    assert.throws(()=>validateWorldEvidence('river-bend',noFlow),/flow: true/)

    // Reject modified engine.
    const dirtyEngine=structuredClone(validInput)
    dirtyEngine.stillsReceipt.consumer.modified=true
    assert.throws(()=>validateWorldEvidence('river-bend',dirtyEngine),/unmodified/)

    // Reject wrong PNG dimensions.
    const badPng=join(dir,'bad.png')
    writeFileSync(badPng,makeFakePng(640,480))
    assert.throws(()=>verifyPngDimensions(badPng,1280,720),/Expected width 1280/)
  }finally{
    rmSync(dir,{recursive:true,force:true})
  }
})
