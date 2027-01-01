import assert from 'node:assert/strict'
import {cpSync,existsSync,mkdirSync,mkdtempSync,renameSync,rmSync,symlinkSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import test from 'node:test'
import sharp from 'sharp'
import {BoxGeometry} from 'three'
import {speciesRegistration} from './components.mjs'
import {fileHash,json,save} from './files.mjs'
import {Document} from './gltf.mjs'
import {checkPayloadLinks} from './kit-audit.mjs'
import {kitFiles,rebuildAssetsIndex,resolveKit} from './kit-library.mjs'
import {checkContract,publishKit,verifyLibrary} from './kit.mjs'
import {asModel} from './read.mjs'
import {scoped} from './registry-scope.mjs'
import {ATLAS_GROUPS,SPECIES} from './species-registry.mjs'

async function panels(file,mode){
  const width=384,height=256,data=Buffer.alloc(width*height*3)
  for(let y=0;y<height;y++)for(let x=0;x<width;x++){
    const index=(y*width+x)*3
    data[index]=mode==='blank'?0:x%128
    data[index+1]=mode==='blank'?0:y%128
    data[index+2]=mode?0:44*(Math.floor(x/128)+3*Math.floor(y/128))
  }
  await sharp(data,{raw:{width,height,channels:3}}).png().toFile(file)
}

async function pack(t,mode){
  const temp=mkdtempSync(join(tmpdir(),'kit-contract-'))
  t.after(()=>rmSync(temp,{recursive:true,force:true}))
  const root=join(temp,'library'),dir=join(temp,'job'),spec=join(dir,'kit.json')
  mkdirSync(dir)
  const doc=new Document({wind:false})
  const mesh=new BoxGeometry(1,1,1).translate(0,.5,0)
  doc.g.materials.push({pbrMetallicRoughness:{baseColorFactor:[1,.7,.5,1]}})
  doc.material=()=>0
  doc.add(asModel({name:'crate',parts:[{material:'wood',indices:mesh.index.array,attributes:{
    POSITION:mesh.attributes.position.array,NORMAL:mesh.attributes.normal.array,TEXCOORD_0:mesh.attributes.uv.array}}]}))
  doc.place('crate')
  doc.glb(join(dir,'crate.glb'),dir)
  await panels(join(dir,'preview.png'),mode)
  const files=kitFiles(dir)
  const kit={kind:'prop',biome:'test',id:'crate',entry:'crate.glb',payload:Object.keys(files),
    version:'1.0.0',label:'Stackable box',license:'MIT',semantics:{pivot:'ground'},
    rights:{source:'Original offline test',decision:'approved',generator:'kit.test.mjs',rebuild:'node --test',files}}
  save(spec,kit)
  return {spec,kit,root,dir,index:join(root,'index.json')}
}

test('real GLB and sheet survive publish, catalogue lookup, repeat and budget audit',async t=>{
  const {root,spec,index}=await pack(t)
  const one=await publishKit(spec,root)
  const {assetDir,manifest:m,entry}=resolveKit(root,'crate',{kind:'prop',biome:'test',fingerprint:one.manifest.fingerprint})
  assert.equal(entry,join(assetDir,'crate.glb'))
  assert.equal(m.budgets.triangles,12)
  assert.equal(m.budgets.vertices,24)
  assert.equal(m.budgets.models['crate.glb'].meshes[0].triangles,12)
  assert.deepEqual(m.files,kitFiles(assetDir))
  assert.equal(json(index).assets[0].manifestSHA256,fileHash(join(assetDir,'manifest.json')))
  assert.deepEqual(await publishKit(spec,root),one)
  assert.equal((await verifyLibrary(root)).models,1)
  assert.throws(()=>resolveKit(root,'crate',{fingerprint:'0'.repeat(24)}),/Stale kit/)
  const stale=json(index)
  stale.assets[0].entry='../crate.glb'
  save(index,stale)
  assert.throws(()=>resolveKit(root,'crate'),/Stale index/)
  await assert.rejects(verifyLibrary(root),/index v2/)
  m.budgets.triangles=13
  save(join(assetDir,'manifest.json'),m)
  rebuildAssetsIndex(root)
  await assert.rejects(verifyLibrary(root),/Budget changed/)
  writeFileSync(entry,'stale')
  assert.throws(()=>resolveKit(root,'crate'),/Changed kit/)
  await assert.rejects(publishKit(spec,root),/edited kit/)
})

test('edited receipts, missing rig or hinge assets, invalid licences and linked inputs fail closed',async t=>{
  const {root,dir,spec,kit,index}=await pack(t)
  for(const [changes,reason] of [
    [{license:'GPL-3.0'},/MIT or CC0/],
    [{license:'CC0-1.0'},/explicit notice/],
    [{rights:{...kit.rights,files:{}}},/payload hashes/],
    [{rights:{...kit.rights,decision:'pending'}},/approved provenance/],
    [{rights:{...kit.rights,stock:{drift:'0'.repeat(64)}}},/Unreviewed source/],
    [{entry:'preview.png'},/runtime entry/],
    [{payload:[...kit.payload,'../crate.glb']},/runtime path/],
    [{kind:'being'},/rig_family/],
    [{kind:'being',semantics:{rig_family:'example'}},/skinned being/],
    [{kind:'motion',semantics:{rig_family:'example'}},/motion clips/],
    [{kind:'building',semantics:{apron:[0,0,1],footprint:[[0,0],[1,0],[0,1]],
      doors:[{hinge:[0,0,0],model:'door.glb',swing_degrees:90}]}},/Missing door model/]
  ]){
    save(spec,{...kit,...changes})
    await assert.rejects(publishKit(spec,root),reason)
    assert(!existsSync(index))
  }
  save(spec,kit)
  renameSync(join(dir,'crate.glb'),join(dir,'source.glb'))
  symlinkSync('source.glb',join(dir,'crate.glb'))
  await assert.rejects(publishKit(spec,root),/linked destination/)
})

test('blank and repeated inspection cameras are rejected before install',async t=>{
  for(const [mode,pattern] of [['blank',/Empty preview/],['repeat',/Duplicate preview/]]){
    const {spec,root,index}=await pack(t,mode)
    await assert.rejects(publishKit(spec,root),pattern)
    assert(!existsSync(index))
  }
})

test('a failed index replacement restores the prior kit and preserves a competing publisher lock',async t=>{
  const {spec,kit,root,index}=await pack(t)
  const {assetDir}=await publishKit(spec,root)
  const before=fileHash(join(assetDir,'manifest.json'))
  save(spec,{...kit,version:'1.0.1'})
  save(index,{custom:'user inventory'})
  await assert.rejects(publishKit(spec,root),/unrelated index/)
  assert.equal(fileHash(join(assetDir,'manifest.json')),before)
  assert.deepEqual(json(index),{custom:'user inventory'})
  const lock=join(root,'.grove-publish')
  mkdirSync(lock)
  await assert.rejects(publishKit(spec,root),/EEXIST/)
  assert(existsSync(lock))
})

test('a pre-v2 species stays byte-identical through a mixed-library publish',async t=>{
  const {spec,root,index}=await pack(t)
  const {assetDir,manifest}=await publishKit(spec,root)
  const old=join(root,'assets/temperate/test-tree')
  cpSync(assetDir,old,{recursive:true})
  const legacy={schema:1,kind:'species',id:'test-tree',biome:'temperate',label:'Stored tree',license:'MIT',
    files:manifest.files,fingerprint:'1'.repeat(24)}
  const path=join(old,'manifest.json')
  save(path,legacy)
  const before=fileHash(path)
  rmSync(assetDir,{recursive:true})
  const {files,...row}=legacy
  save(index,{schema:1,count:1,license:'MIT',assets:[{...row,path:'assets/temperate/test-tree'}]})
  assert.equal((await verifyLibrary(root)).count,1)
  await publishKit(spec,root)
  assert.equal((await verifyLibrary(root)).count,2)
  assert.equal(resolveKit(root,'test-tree').manifest.schema,1)
  assert.equal(fileHash(path),before)
  assert.equal(json(index).schema,2)
})

test('semantics must reference actual vehicle sockets, moving parts and street models',async t=>{
  const {spec,root}=await pack(t)
  const {manifest}=await publishKit(spec,root)
  const s={parts:[{model:'crate.glb',socket:'axle',joint:'spin'}],sockets:{axle:[0,0,0]},joints:[{id:'spin',socket:'axle'}]}
  const winch={...manifest,kind:'mechanism',semantics:s}
  checkContract('manifest',winch)
  checkPayloadLinks(winch)
  assert.throws(()=>checkPayloadLinks({...winch,semantics:{...s,seats:['helm']}}),/Unknown socket/)
  assert.throws(()=>checkPayloadLinks({...winch,semantics:{...s,joints:[]}}),/misplaced joint/)
  assert.throws(()=>checkPayloadLinks({...winch,semantics:{...s,parts:[{model:'wheel.glb',socket:'axle'}]}}),/part model/)
  assert.throws(()=>checkPayloadLinks({...manifest,kind:'building',semantics:{doors:[],street:{'shell.glb':{}}}}),/street model/)
  assert.throws(()=>checkPayloadLinks({...manifest,kind:'family',semantics:{members:{a:{model:'crate.glb',triangles:2}}}}),/Stale member/)
  const fixture=extra=>({...manifest,kind:'family',semantics:{members:{
    shelf:{model:'crate.glb',pivot:'wall',bounds_m:[[-.5,-.5,0],[.5,.5,.5]],bearings_m:[[.1,.1,0]],...extra}
  }}})
  checkContract('manifest',fixture({}))
  checkPayloadLinks(fixture({}))
  for(const patch of [{bearings_m:[]},{bearings_m:[[0,1]]},{pivot:'hook'},{size_m:[1,null,1]},
    {footprint_m:[1,0]},{sockets:{top:[0,1]}},{point_light:{position:[0,0,0],color:[1,1,1],intensity:12,range:-1}}]){
    assert.throws(()=>checkContract('manifest',fixture(patch)),/manifest v2/)
  }
  assert.throws(()=>checkPayloadLinks(fixture({bearings_m:[[0,1,.1]]})),/off the support/)
  assert.throws(()=>checkPayloadLinks(fixture({bearings_m:[[0,1,0]]})),/outside member bounds/)
  assert.throws(()=>checkPayloadLinks(fixture({size_m:[1,1,.51]})),/Stale member size/)
})

test('species inputs pin the selected atlas and generator without unrelated registrations',()=>{
  const key=()=>speciesRegistration('salmonberry'),original=key()
  scoped(()=>{
    SPECIES.unknown={id:'unknown'}
    ATLAS_GROUPS.other={file:'other.png'}
    assert.equal(key(),original)
    const [leaf]=SPECIES.salmonberry.atlas
    const old=ATLAS_GROUPS[leaf]
    ATLAS_GROUPS[leaf]={...old,file:'changed.png'}
    assert.notEqual(key(),original)
    ATLAS_GROUPS[leaf]=old
    assert.equal(key(),original)
    SPECIES.salmonberry={...SPECIES.salmonberry,grow(){return 123}}
    assert.notEqual(key(),original)
  })
  assert.equal(key(),original)
})
