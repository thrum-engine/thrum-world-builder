import test from 'node:test'
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {mkdtempSync,mkdirSync,rmSync,writeFileSync,symlinkSync} from 'node:fs'
import sharp from 'sharp'
import {SPECIES,ATLAS_GROUPS} from './species-registry.mjs'
import {withGameSpecies,withDeliveredSpecies} from './game-species.mjs'
import {planWorldPalette} from './game-data.mjs'
import {families} from './recipe.mjs'
import {catalog} from './catalog.mjs'
import {geography} from './build.mjs'
import {growSpecies} from './archetypes.mjs'
import {speciesFingerprint} from './thrum-assets.mjs'
import {describe} from './gltf.mjs'
import {compilePnwAtlases} from './botanical-atlas.mjs'
import {foliageTransmissions} from './exhibit.mjs'
import {fileHash,json,save,stamp} from './files.mjs'

const id='ashmat'
const spec={id,template:'cushionmoss',label:'Cinder cushion',biome:'badlands',variants:[0],
  forms:[{lobes:6,radius:.28,height:.09}],niche:{dy:[.15,32],trail:.15}}
const request={understory:{[id]:[0]}}
const scope=(root,work)=>withGameSpecies(root,[id],work)
function game(t){
  const root=mkdtempSync(join(tmpdir(),'two games '))
  t.after(()=>rmSync(root,{recursive:true,force:true}))
  const dir=join(root,'world/species')
  mkdirSync(dir,{recursive:true})
  const file=join(dir,id+'.mjs')
  const edit=(changes={},code='')=>writeFileSync(file,'export const spec='+JSON.stringify({...spec,...changes})+'\n'+code)
  edit()
  writeFileSync(join(dir,'unfinished.mjs'),'throw Error("Not selected")')
  return {root,dir,file,edit}
}

test('overlapping game builds and failed bakes never leak names or atlas slots into one another',async t=>{
  const a=game(t),b=game(t)
  b.edit({pitch:.91})
  const pair=Promise.withResolvers(),ready=Promise.withResolvers()
  const first=scope(a.root,async()=>{
    assert.equal(SPECIES.ashmat.pitch,.54)
    assert.equal(SPECIES.ashmat.niche.slope[1],1.15)
    assert.equal(families.ashmat.label,spec.label)
    ready.resolve()
    await pair.promise
    assert.equal(SPECIES.ashmat.pitch,.54)
  })
  await Promise.race([ready.promise,first])
  assert(!SPECIES.ashmat)
  await assert.rejects(scope(b.root,async()=>{
    assert.equal(SPECIES.ashmat.pitch,.91)
    pair.resolve()
    await first
    assert.equal(SPECIES.ashmat.pitch,.91)
    throw Error('failed bake')
  }),/failed bake/)
  assert(!Object.hasOwn(SPECIES,id)&&!(id in families))
  assert(!Object.keys(SPECIES).includes(id))
})

test('source changes distinguish family and world products, while ecology controls area reuse',async t=>{
  const {root,edit,file}=game(t),out=join(root,'build')
  const run=()=>scope(root,async()=>{
    const palette=planWorldPalette(request)
    assert.deepEqual(palette.admitted,[id])
    assert.equal(SPECIES.ashmat.gameModule.sha256,fileHash(file))
    const kit=await catalog(out,{...request,scope:'family'},root)
    const full=await catalog(out,{...request,canopy:'parasol',variants:[0]},root)
    assert.equal(kit.key,full.report.components.ashmat)
    const area=stamp(geography(request,{},{logs:[]},kit))
    return {area,fingerprint:speciesFingerprint(id),key:kit.key,world:full.key,hit:kit.cache.hit}
  })
  const original=await run()
  assert.equal(original.hit,false)
  assert.deepEqual(await run(),{...original,hit:true})
  edit({},'// new growth revision')
  const changed=await run()
  assert.equal(changed.area,original.area)
  for(const name of ['key','world','fingerprint'])assert.notEqual(changed[name],original[name])
  edit({niche:{trail:.51}})
  assert.notEqual((await run()).area,original.area)
  edit()
  assert.deepEqual(await run(),{...original,hit:true})
  save(join(out,'sample.json'),{kit:original.world})
  writeFileSync(file,'throw Error("In progress")')
  await withDeliveredSpecies(out,'sample',async()=>{
    assert.equal(SPECIES.ashmat.niche.trail,.15)
    assert.equal(SPECIES.ashmat.grow,undefined)
    assert.equal(speciesFingerprint(id),original.fingerprint)
  })
  assert(!SPECIES.ashmat)
})

test('a pinned game cutout is counted, exported, checked on a warm kit and restored on replay',async t=>{
  const {root,edit}=game(t),out=join(root,'build')
  const image=join(root,'lichen.png')
  await sharp({create:{width:64,height:64,channels:4,background:'#737c54'}}).png().toFile(image)
  const source={file:'lichen.png',sha256:fileHash(image)}
  edit({atlas:['mats'],foliageMat:'mats'},'export const atlasGroups='+JSON.stringify({mats:{source,windGrid:2}}))
  const kit=await scope(root,async()=>{
    assert.equal(ATLAS_GROUPS.mats.rgba8Mips,21844)
    assert.equal(ATLAS_GROUPS.mats.blockMips,5488)
    const kit=await catalog(out,{...request,scope:'family'},root)
    assert.equal(fileHash(join(kit.dir,'mats.cutout.png')),source.sha256)
    assert.equal(json(join(kit.dir,'inputs.json')).modules[0].groups.mats.source.file,'lichen.png')
    return kit
  })
  assert(!ATLAS_GROUPS.mats)
  save(join(out,'demo.json'),{kit:kit.key})
  writeFileSync(image,'repaint')
  await assert.rejects(scope(root,()=>catalog(out,{...request,scope:'family'},root)),/re-pin lichen.png/)
  withDeliveredSpecies(out,'demo',()=>assert.equal(ATLAS_GROUPS.mats.source.sha256,source.sha256))
  assert(!ATLAS_GROUPS.mats)
})

test('a solid game atlas can downsample a pinned master and count the exact exported mips',async t=>{
  const {root,edit,dir}=game(t)
  const file=join(root,'master.png')
  const pin=async(opaque=true)=>{
    await sharp({create:{width:93,height:93,channels:opaque?3:4,background:{r:170,g:153,b:140,alpha:opaque?1:.63}}})
      .png().toFile(file)
    return {file:'master.png',sha256:fileHash(file)}
  }
  const source=await pin()
  const options={material:'pad',source,side:64,cutout:false,transmission:[.2,.3,.4,.5]}
  const define=extra=>edit({atlas:['skin'],foliageMat:'pad'},'export const atlasGroups='+JSON.stringify({skin:{...options,...extra}}))
  define()
  await scope(root,async()=>{
    const meta=ATLAS_GROUPS.skin
    assert.deepEqual(describe('pad'),{base:'pad.png',sides:true,mask:false,rough:SPECIES.cushionmoss.roughness?.foliage??.92})
    assert.deepEqual(foliageTransmissions().pad,options.transmission)
    assert.deepEqual([meta.blockMips,meta.rgba8Mips],[5488,21844])
    const build=async()=>{
      const {skin}=await compilePnwAtlases(dir,['skin'])
      assert.deepEqual(skin,{width:64,height:64})
      const image=join(dir,meta.file)
      const {width,height,hasAlpha}=await sharp(image).metadata()
      assert.deepEqual([width,height,hasAlpha],[64,64,false])
      return fileHash(image)
    }
    assert.equal(await build(),await build())
  })
  assert.equal(fileHash(file),source.sha256)
  for(const [change,why] of [[{side:128},/power-of-two/],[{side:24},/power-of-two/],
    [{cutout:true},/RGBA/],[{cutout:1},/cutout/],[{traceGrid:2},/traceGrid/],[{material:'cone'},/already used/]]){
    define(change)
    await assert.rejects(scope(root,()=>{}),why)
    assert(!ATLAS_GROUPS.skin)
  }
  define({source:await pin(false)})
  await assert.rejects(scope(root,()=>{}),/transparent pixels/)
})

test('game modules receive the mesh and maths helpers without knowing the installed runtime path',async t=>{
  const {root,edit}=game(t)
  edit({},'export function grow(s,i,lod,env,{Model,math}){return new Model([s.id,math.mix(i,lod,.5)].join("-"))}')
  await scope(root,()=>assert.equal(growSpecies(id,0,2).name,'ashmat-1'))
})

test('local IDs are unambiguous and game species cannot replace stock families',async t=>{
  const {root,dir,edit,file}=game(t)
  for(const bad of [{id:'foreign'},{template:'missing'},{pitch:0},{niche:{sun:[1,.8]}},
    {ranges:[1,6,6]},{forms:[]},{atlas:['absent']},{biome:'../../../escape'}]){
    edit(bad)
    await assert.rejects(scope(root,()=>assert.fail('loaded invalid definition')),e=>!e.message.includes('loaded invalid'))
    assert(!SPECIES.ashmat)
  }
  for(const name of ['fern','cedar','ash-mat']){
    writeFileSync(join(dir,name+'.mjs'),'throw Error("must not execute")')
    await assert.rejects(withGameSpecies(root,[name],()=>{}),/cannot replace|alphanumeric/)
  }
  symlinkSync(file,join(dir,'copy.mjs'))
  await assert.rejects(withGameSpecies(root,['copy'],()=>{}),/linked/)
})
