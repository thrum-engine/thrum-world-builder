import assert from 'node:assert/strict'
import test from 'node:test'
import {copyFileSync,existsSync,mkdirSync,mkdtempSync,readdirSync,readFileSync,rmSync,symlinkSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import sharp from 'sharp'
import {BoxGeometry} from 'three'
import {Document} from './gltf.mjs'
import {asModel} from './read.mjs'
import {fileHash,json,save,sources} from './files.mjs'
import {pinLayer} from './layers.mjs'
import {verifyAsset,craft} from './verify-asset.mjs'
import {publishAsset} from './release-asset.mjs'
import {kitFiles} from './kit-library.mjs'
import {loadPrebuiltSpecies} from './thrum-assets.mjs'
import {withGameSpecies} from './game-species.mjs'
import {inspect} from './catalog.mjs'

const setup=t=>{
  const dir=mkdtempSync(join(tmpdir(),'craft-'))
  t.after(()=>rmSync(dir,{recursive:true,force:true}))
  for(const name of ['props','rights/prop','materials','species','families'])mkdirSync(join(dir,'world',name),{recursive:true})
  return dir
}
function box(root,id,{coarse=false,loose=false,rolled=false,x=0,flat=false,textured=false}={}){
  const doc=new Document({wind:false})
  const pbr={baseColorFactor:[.5,.4,.3,1],roughnessFactor:.7,metallicFactor:.2}
  if(textured)pbr.baseColorTexture=doc.texture('oak.png')
  doc.g.materials.push({pbrMetallicRoughness:pbr})
  doc.material=()=>0
  const parts=[0,...loose?[2]:[]].map(y=>{
    const g=new BoxGeometry(1,1,.4,coarse?1:2).rotateZ(rolled?.4:0).translate(x,y+.5,0)
    const {position,normal,uv}=g.attributes
    if(flat)uv.array.fill(0)
    return {material:'wood',indices:g.index.array,attributes:{
      POSITION:position.array,NORMAL:normal.array,TEXCOORD_0:uv.array}}
  })
  doc.add(asModel({name:id,parts}))
  doc.place(id)
  const path=join(root,'world/props',id+'.glb')
  doc.glb(path,root)
  return path
}
const settings={panelSize:128}
function approve(game,{provenance,kind,id}){
  const dir=join(game,'world/rights',kind)
  mkdirSync(dir,{recursive:true})
  const receipt={license:'MIT',decision:'approved',copyright:'Copyright 2026 Test',source:'Original test fixture',
    files:provenance.files}
  save(join(dir,id+'.json'),receipt)
}
test('a prop review verifies real LOD costs, foot area, active triangles, hashes and explicit MIT provenance',async t=>{
  const root=setup(t)
  box(root,'bench')
  box(root,'distant',{coarse:true})
  const file=join(root,'world/props/bench.json')
  save(file,{front:'-z',closed:true,lods:[{id:'distant',distance:9}]})
  const check=()=>verifyAsset(root,'prop','bench',settings)
  const {directory,report}=await check()
  assert.equal(report.sheets.length,2)
  assert(report.sheets.every(s=>s.views.length===6&&existsSync(join(directory,s.file))))
  assert.equal(report.provenance.license,null)
  assert.equal(Object.keys(report.provenance.files).length,3)
  assert(!JSON.stringify(report).includes(root))
  const [near,far]=report.levels
  assert(near.triangles>far.triangles&&near.meshBytes>far.meshBytes&&near.bearing.assemblies===1)
  assert(Math.abs(near.bearing.area-.4)<1e-6)
  assert.deepEqual(await check(),{directory,report})
  const approval=join(root,report.provenance.missing)
  approve(root,report)
  const approved=await check()
  assert.equal(approved.report.provenance.license,'MIT')
  assert.notEqual(approved.directory,directory)
  save(approval,{...json(approval),files:{}})
  await assert.rejects(check(),/exact current input hashes/)
  assert.deepEqual(json(join(directory,'product.json')),report)
  assert(!readdirSync(join(root,'build/grove/craft')).some(n=>n.startsWith('.')))
})

test('a loose part, collapsed end grain, edge bearing or a shifted or ineffective LOD fails before publication',async t=>{
  const root=setup(t)
  const check=()=>verifyAsset(root,'prop','bench',settings)
  await sharp({create:{width:8,height:8,channels:3,background:'#345645'}}).png().toFile(join(root,'oak.png'))
  for(const [options,error] of [[{loose:true},/unsupported part/],[{rolled:true},/level bearing/],
    [{flat:true,textured:true},/texture coordinates/]]){
    box(root,'bench',options)
    await assert.rejects(check(),error)
  }
  box(root,'bench')
  save(join(root,'world/props/bench.json'),{lods:[{id:'far',distance:11}]})
  box(root,'far')
  await assert.rejects(check(),/decrease triangles/)
  box(root,'far',{coarse:true,x:.02})
  await assert.rejects(check(),/placement origin/)
  assert.deepEqual(readdirSync(join(root,'build/grove/craft')),[])
})

test('botanical studies retain transparent holes and expose four cells while rejecting clipped or missing art',async t=>{
  const root=setup(t),source='organs.png'
  const px=Buffer.alloc(128*128*4)
  const draw=()=>sharp(px,{raw:{width:128,height:128,channels:4}}).png().toFile(join(root,source))
  await draw()
  const inspect=()=>verifyAsset(root,'leaves','palette',{...settings,source})
  await assert.rejects(inspect(),/Missing organ/)
  for(let i=0;i<px.length;i+=4){
    const x=(i/4)%64-32,y=(i/512|0)%64-32
    if(Math.hypot(x,y)>.01&&Math.hypot(x,y)<22)px.set([120,174,90,255],i)
  }
  await draw()
  const {report,directory}=await inspect()
  assert(report.atlas.cells.length===4&&report.atlas.cells.every(s=>s.coverage>.3&&s.coverage<.45))
  const alpha=await sharp(join(directory,report.atlas.file)).extractChannel(3).raw().toBuffer()
  assert.equal(alpha[260*1024+260],0)
  assert.equal(report.provenance.files[source],fileHash(join(root,source)))
  px.fill(90)
  for(let i=3;i<px.length;i+=4)px[i]=255
  await draw()
  await assert.rejects(inspect(),/margin/)
})

test('surface review checks stored inputs, outputs all three maps and confines photographs to the game',async t=>{
  const root=setup(t),source='study.png'
  copyFileSync(join(sources,'bark.png'),join(root,source))
  const output=await craft(root,['bark','pine',source],{size:'128'})
  const report=json(output.report)
  assert.deepEqual(report.widths,{albedo:1024,normal:512,orm:256})
  assert(Object.values(report.maps).every(n=>n.endsWith('.png')&&report.files[n]))
  const layer=pinLayer(root,'duff',[source])
  save(join(root,'world/materials/brown.json'),layer)
  const ground=()=>verifyAsset(root,'material','brown',{...settings,source:'duff'})
  const {report:m}=await ground()
  assert.equal(m.sheets[0].views.length,6)
  assert.equal(m.provenance.files[source],layer.source.sha256)
  writeFileSync(join(root,source),'changed')
  await assert.rejects(ground(),/re-pin/)
  symlinkSync(join(sources,'bark.png'),join(root,'linked.png'))
  await assert.rejects(craft(root,['bark','pine','linked.png']),/linked/)
  await assert.rejects(craft(root,['bark','pine','../study.png']),/game-relative/)
  await assert.rejects(craft(root,['prop','../../escape']),/Use craft/)
})

test('reviewing a game species includes every form, all exported levels and inherited source records',async t=>{
  const root=setup(t)
  writeFileSync(join(root,'world/species/mat.mjs'),"export const spec={id:'mat',template:'cushionmoss',label:'Mat'}")
  writeFileSync(join(root,'world/species/other.mjs'),"throw Error('unused')")
  const {report}=await verifyAsset(root,'species','mat',settings)
  assert.equal(report.sheets.length,2)
  assert(!JSON.stringify(report).includes(root))
  assert(Object.values(report.variants).every(row=>row.length===3&&row.every(r=>r.topology.triangles===r.triangles)))
  assert.deepEqual(Object.keys(report.provenance.stock).sort(),['bark','bough','fan','moss','patina','salal'])
  assert.deepEqual(Object.keys(report.provenance.files),['world/species/mat.mjs'])
  save(join(root,'world/families/cobbles.json'),{id:'cobbles',kind:'rock',variants:[6]})
  const {report:r}=await verifyAsset(root,'family','cobbles',settings)
  assert.equal(r.sheets.length,1)
  assert.equal(r.registry['rock-6'].levels.length,3)
  assert.equal(r.provenance.license,null)
})

test('only approved bytes reach a kit with one selectable scene per LOD and no source GLB',async t=>{
  const game=setup(t),out=join(game,'library')
  const run=()=>publishAsset('prop','seat',out,{...settings,game})
  await sharp({create:{width:8,height:8,channels:3,background:'#345645'}}).png().toFile(join(game,'oak.png'))
  box(game,'seat',{textured:true})
  box(game,'far',{coarse:true,textured:true})
  save(join(game,'world/props/seat.json'),{closed:true,lods:[{id:'far',distance:11}]})
  await assert.rejects(run(),/Missing release record/)
  assert(!existsSync(out))
  approve(game,(await verifyAsset(game,'prop','seat',settings)).report)
  const {assetDir,manifest}=await run()
  assert.deepEqual(manifest.files,kitFiles(assetDir))
  assert(!JSON.stringify(manifest).includes('world/props'))
  assert.equal(Object.keys(manifest.files).filter(f=>f.startsWith('textures/')).length,1)
  assert.equal(manifest.lods.length,2)
  assert(readFileSync(join(assetDir,'LICENSE'),'utf8').includes('Copyright 2026 Test'))
  const file=join(assetDir,'seat.gltf'),gltf=json(file)
  assert.equal((await inspect(file)).warnings,0)
  assert.deepEqual(gltf.scenes.map(s=>s.nodes),[[0],[1]])
  assert.equal(gltf.accessors[gltf.meshes[0].primitives[0].attributes.NORMAL].componentType,5122)
  assert.equal(json(join(out,'index.json')).assets[0].gltf,'assets/props/seat/seat.gltf')
  assert.deepEqual((await run()).manifest,manifest)
  writeFileSync(join(assetDir,'note.md'),'personal local note')
  await assert.rejects(run(),/edited kit/)
  assert.equal(readFileSync(join(assetDir,'note.md'),'utf8'),'personal local note')
  assert(!existsSync(join(out,'.grove-publish')))
})

test('failed index rebuild restores the previous kit, index and notice',async t=>{
  const game=setup(t),out=join(game,'library')
  const run=()=>publishAsset('prop','seat',out,{...settings,game})
  box(game,'seat')
  approve(game,(await verifyAsset(game,'prop','seat',settings)).report)
  const {assetDir,manifest}=await run(),index=join(out,'index.json'),before=fileHash(index)
  const bad=join(out,'assets/props/unfinished')
  mkdirSync(bad)
  save(join(bad,'manifest.json'),{license:'unknown'})
  save(join(game,'world/props/seat.json'),{label:'Changed caption'})
  const rights=join(game,'world/rights/prop/seat.json')
  save(rights,{...json(rights),files:{...json(rights).files,'world/props/seat.json':fileHash(join(game,'world/props/seat.json'))}})
  await assert.rejects(run(),/Invalid shared kit/)
  assert.deepEqual(kitFiles(assetDir),manifest.files)
  assert.deepEqual(json(join(assetDir,'manifest.json')),manifest)
  assert.equal(fileHash(index),before)
  assert(!existsSync(join(out,'.grove-publish')))
  rmSync(bad,{recursive:true})
  save(index,{customGameData:true})
  await assert.rejects(run(),/unrelated index/)
  assert.deepEqual(json(index),{customGameData:true})
  assert.deepEqual(json(join(assetDir,'manifest.json')),manifest)
})

test('approved game species and bark share an index, retain notice and omit private source names',async t=>{
  const game=setup(t),out=join(game,'library')
  writeFileSync(join(game,'world/species/mat.mjs'),"export const spec={id:'mat',template:'cushionmoss',biome:'heath',label:'Mat'}")
  await assert.rejects(publishAsset('family','mat',out,{...settings,game}),/species gate/)
  await assert.rejects(publishAsset('species','mat',out,{game,maxDetached:.051}),/0.05 or less/)
  approve(game,(await verifyAsset(game,'species','mat',settings)).report)
  const {assetDir,manifest}=await publishAsset('species','mat',out,{...settings,game})
  assert.equal(json(join(assetDir,'mat.gltf')).scenes.length,6)
  assert.deepEqual(Object.keys(manifest.rights.stock).sort(),['bark','bough','fan','moss','patina','salal'])
  assert(!JSON.stringify(manifest).includes('mat.mjs'))
  await withGameSpecies(game,['mat'],async()=>{
    const hit=loadPrebuiltSpecies('mat',[0,1],null,{assetsRoot:out})
    assert.equal(hit.byVariant.size,2)
  })
  const source='private-trunk.png'
  copyFileSync(join(sources,'bark.png'),join(game,source))
  approve(game,(await verifyAsset(game,'bark','pine',{...settings,source})).report)
  const bark=await publishAsset('bark','pine',out,{...settings,game,source})
  assert(!JSON.stringify(bark.manifest).includes(source))
  assert.deepEqual(kitFiles(bark.assetDir),bark.manifest.files)
  const assets=json(join(out,'index.json')).assets
  assert.equal(assets.length,2)
  assert.equal(assets.find(row=>row.kind==='bark').gltf,undefined)
})
