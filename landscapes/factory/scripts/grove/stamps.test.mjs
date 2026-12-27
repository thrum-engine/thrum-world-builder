import assert from 'node:assert/strict'
import test from 'node:test'
import {execFileSync} from 'node:child_process'
import {existsSync,mkdirSync,mkdtempSync,readFileSync,renameSync,rmSync,symlinkSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import sharp from 'sharp'
import {json,save,tools,fileHash,verify} from './files.mjs'
import {catalog,inspect} from './catalog.mjs'
import {optionsFor} from './cli.mjs'
import {familySpec,families} from './recipe.mjs'
import {publishAsset} from './release-asset.mjs'
import {checkStampCoverage} from './stamp-source.mjs'
import {cachedStamps,loadPrebuiltStamps} from './stamp-cache.mjs'
import {sourceTile} from './stamp-maps.mjs'
import {makeStamp} from './stamps.mjs'
import {readLibrary} from './read.mjs'
import {snorm16,roundDirections} from './packed-document.mjs'

test('packed directions keep their signed components, omit padding and respect the supplied byte range',()=>{
  const normal=Float32Array.from([-.8,.6,-0,1,-1,.0001])
  const values=Int16Array.from([snorm16(-.8),snorm16(.6),0,99,32767,-32767,snorm16(.0001),-13])
  const buf=Buffer.alloc(32)
  Buffer.from(values.buffer).copy(buf,8)
  const view={buffer:0,byteLength:16,byteStride:8}
  const attr={bufferView:0,componentType:5122,count:2,type:'VEC3',normalized:true}
  const g={bufferViews:[view],accessors:[attr],materials:[{name:'rock'}],
    meshes:[{name:'piece',primitives:[{attributes:{NORMAL:0},indices:0,material:0}]}]}
  const read=()=>readLibrary(g,buf.subarray(8,24)).piece.parts[0].attributes.NORMAL
  const packed=read()
  assert(packed.every((v,i)=>Math.abs(v-normal[i])<=.000016))
  assert.deepEqual(packed,roundDirections({attributes:{NORMAL:normal}}).attributes.NORMAL)
  for(const byteOffset of [-8,8,1.5]){
    view.byteOffset=byteOffset
    assert.throws(read,/library view/)
  }
  view.byteOffset=0
  attr.count=3
  assert.throws(read,/packed direction/)
  attr.componentType=5126
  delete view.byteStride
  assert.throws(read,/library accessor/)
})

function workspace(t){
  const root=mkdtempSync(join(tmpdir(),'grove-stamp-'))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const game=join(root,'game'),assetsRoot=join(root,'library')
  mkdirSync(join(game,'world/species'),{recursive:true})
  writeFileSync(join(game,'world/species/rock.mjs'),'throw Error("private module")')
  const cli=(...args)=>JSON.parse(execFileSync(process.execPath,[join(tools,'cli.mjs'),'--game',game,...args],
    {encoding:'utf8',env:{...process.env,THRUM_ASSETS:assetsRoot}}))
  return {game,assetsRoot,cli}
}

test('a stock stamp has a discoverable selection and never imports game species',async t=>{
  const {game,assetsRoot,cli}=workspace(t)
  assert.deepEqual(cli('describe','assets','rock').stamps[0].variants,families.rock.variants)
  const row=cli('describe','command','stamp')
  assert(!row.game&&!row.mayImportSpecies&&!row.writesProject)
  for(const id of ['../rock','__proto__','cedar','waylamp','toString']){
    await assert.rejects(makeStamp(game,[id],{assetsRoot}),e=>e.diagnostic?.code==='UNKNOWN_FAMILY')
    assert.equal(loadPrebuiltStamps(id,assetsRoot),null)
  }
  for(const value of [['01'],['NaN'],['-1'],['6'],['1','2'],['1.0'],['']])
    await assert.rejects(makeStamp(game,['windthrow',...value],{assetsRoot}),e=>e.diagnostic?.path==='variant')
  for(const arg of ['--as=oak','--size=512','--trial','--world=alpine'])
    assert.throws(()=>optionsFor(['stamp','rock',arg]),e=>e.diagnostic?.path===arg.split('=')[0])
  assert(!existsSync(join(game,'build'))&&!existsSync(assetsRoot))
})

for(const id of ['rock','windthrow'])test(id+' shares raw charts, preserves every level and falls back on damage',async t=>{
  const {game,assetsRoot,cli}=workspace(t)
  const {manifest:m,assetDir}=await publishAsset('family',id,assetsRoot,{panelSize:128})
  const src=json(join(assetDir,id+'.gltf')),stone=id==='rock'
  assert.equal(src.scenes.length,3*m.variants.length)
  assert.equal(src.images.length,stone?3:12)
  assert.deepEqual(src.extensionsRequired,['KHR_mesh_quantization'])
  assert(src.images.every(i=>i.uri.endsWith('.png')))
  const kit=loadPrebuiltStamps(id,assetsRoot)
  assert.deepEqual(kit.manifest,m)
  for(const [key,{levels}] of Object.entries(m.registry)){
    assert.equal(levels.length,3)
    for(const [i,lod] of levels.entries()){
      const {attributes:a}=src.meshes[lod.mesh].primitives[0]
      assert.equal(src.accessors[a.POSITION].componentType,5126)
      for(const field of ['NORMAL','TANGENT']){
        const attr=src.accessors[a[field]]
        assert(attr.normalized&&attr.componentType===5122)
        assert.equal(src.bufferViews[attr.bufferView].byteStride,8)
      }
      if(i)assert(lod.triangles<levels[i-1].triangles&&lod.bytes<levels[i-1].bytes)
      assert.equal(src.scenes[lod.scene].name,lod.name)
    }
    for(const change of m.continuity[key])assert(change.minimum>=.95&&change.scored===11&&!change.capped)
  }
  if(!stone){
    const raw=await sourceTile('drift')
    for(const [key,suffix] of [['normal','.normal'],['orm','.orm'],['rgb','']])
      assert((await sharp(kit.maps.get('textures/drift'+suffix+'.png')).raw().toBuffer()).equals(raw[key]))
  }else assert.equal(await cachedStamps({kind:id,variants:[7]},assetsRoot),null)
  const variants=stone?[...m.variants].reverse():[5,3],spec=familySpec({kind:id,variants})
  const a=await catalog(join(game,'a'),spec,undefined,{assetsRoot:null})
  const b=await catalog(join(game,'b'),spec,undefined,{assetsRoot})
  assert.deepEqual(b.cache.stamps,[id])
  assert.equal(a.report.fallbacks,0)
  assert.deepEqual(a.report,b.report)
  assert.equal(fileHash(join(a.dir,'product.json')),fileHash(join(b.dir,'product.json')))
  assert.equal(cli('describe','assets',id).library.assets[0].cache,'hit')
  const shared=cli('stamp',id)
  assert.equal(shared.cache,'hit')
  assert.deepEqual(json(shared.manifest),m)
  assert.deepEqual(json(shared.gltf),src)
  const variant=variants[0],key=id+'-'+variant,selected=cli('stamp',id,String(variant))
  assert.equal(selected.cache,'hit')
  const family=json(selected.manifest)
  assert.deepEqual(Object.keys(family.registry),[key])
  assert.deepEqual(family.registry[key].levels,verify(selected.directory).levels)
  assert.deepEqual(family.registry[key].ranges,m.ranges)
  assert.equal(fileHash(selected.license),m.files.LICENSE)
  for(const [i,lod] of selected.levels.entries()){
    const file=join(selected.directory,lod.file)
    assert.equal(fileHash(file),m.registry[key].levels[i].sha256)
    assert.equal((await inspect(file)).warnings,0)
  }
  const edited=join(selected.directory,selected.levels[0].file)
  writeFileSync(edited,'game edit')
  await assert.rejects(makeStamp(game,[id,String(variant)],{assetsRoot}),/Changed product/)
  assert.equal(readFileSync(edited,'utf8'),'game edit')
  const path=join(assetDir,'manifest.json')
  const draft=structuredClone(m)
  draft.continuity[key][1].minimum=.94
  assert.throws(()=>checkStampCoverage(draft),/loses its silhouette/)
  for(const edit of [draft,{...m,generator:'stale'},{...m,rights:{...m.rights,source:'private'}}]){
    save(path,edit)
    assert.equal(loadPrebuiltStamps(id,assetsRoot),null)
  }
  save(path,m)
  const file=join(assetDir,'LICENSE'),copy=join(game,'notice')
  renameSync(file,copy)
  symlinkSync(copy,file)
  assert.equal(loadPrebuiltStamps(id,assetsRoot),null)
  renameSync(copy,file)
  assert(loadPrebuiltStamps(id,assetsRoot))
  writeFileSync(join(assetDir,src.images[0].uri),'bad')
  assert.equal(loadPrebuiltStamps(id,assetsRoot),null)
  assert.equal(cli('describe','assets',id).library.assets[0].cache,'fallback')
  const c=await catalog(join(game,'c'),spec,undefined,{assetsRoot})
  assert(!c.cache.stamps)
  assert.deepEqual(c.report,a.report)
  assert.equal(readFileSync(join(assetDir,src.images[0].uri),'utf8'),'bad')
})
