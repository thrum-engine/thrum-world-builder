#!/usr/bin/env node
// Authoring-side interchange for reviewed, already exported Craft packages.
// The game cache reads the same manifest without this CLI, Ajv or Blender.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {copyFileSync,mkdirSync,mkdtempSync,readFileSync,rmSync,statSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {dirname,join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseArgs} from 'node:util'
import Ajv from 'ajv'
import {json,repo,save,sha,sourceIndex,sources} from './files.mjs'
import {extensionName} from './game-data.mjs'
import {checkPayloadLinks,checkPreview,inspectPayload} from './kit-audit.mjs'
import {catalogue,installKit,kitFiles,kitFingerprint,resolveKit,supportedIndex} from './kit-library.mjs'
import {local} from './project.mjs'
import {verifySoil} from './soil/audit.mjs'

const compile=name=>new Ajv({allErrors:true}).compile(json(join(repo,'../contracts',name+'.v2.schema.json')))
const schemas={manifest:compile('manifest'),index:compile('index')}
export function checkContract(name,data){
  const check=schemas[name]
  if(!check(data))throw new Error(name+' v2 '+JSON.stringify(check.errors.slice(0,4)))
}

function checkStock({rights,license},reviewed=new Map()){
  const hashes=rights.stock??{}
  const needed=Object.keys(hashes).filter(name=>!reviewed.has(name))
  if(needed.length){
    const stock=sourceIndex(needed)
    for(const name of needed)reviewed.set(name,stock[name].sha256)
  }
  for(const [name,digest] of Object.entries(hashes)){
    assert.equal(reviewed.get(name),digest,'Unreviewed source '+name)
    assert.equal(license,'MIT','Retain the MIT notice on Grove stock')
  }
}

function checkSource(kit){
  const {kind,id,biome,payload,entry,rights,license}=kit
  assert(extensionName(id)&&extensionName(biome)&&extensionName(kind),'Use lower-case asset and biome identifiers')
  assert(['MIT','CC0-1.0'].includes(license),'Expected MIT or CC0-1.0')
  assert(Array.isArray(payload)&&payload.includes(entry)&&payload.includes('preview.png')&&
    payload.length===new Set(payload).size,'Declare every runtime file, entry and preview exactly once')
  assert(!['preview.png','LICENSE'].includes(entry),'Expected a runtime entry')
  assert(rights?.decision==='approved'&&['source','generator','rebuild'].every(field=>
    typeof rights[field]==='string'&&rights[field].trim()),'Expected approved provenance, generator and rebuild command')
  assert(!JSON.stringify(kit).match(/\/Users\/|\/private\/|\/home\/|[A-Za-z]:\\\\/),'Remove private absolute paths')
  checkStock(kit)
  for(const name of payload)assert(typeof name==='string'&&name!=='kit.json'&&name!=='manifest.json'&&(
    name==='LICENSE'||/^[\w][\w.-]*\.(?:glb|gltf|bin|json|ron|png|jpe?g)$/.test(name)||
    /^textures\/[\w][\w.-]*\.(?:png|jpe?g)$/.test(name)),'Unexpected runtime path '+name)
}

function validateNotice(pack,license){
  const notice=readFileSync(join(pack,'LICENSE'),'utf8')
  if(license==='MIT'){
    const terms=s=>s.slice(s.indexOf('Permission is hereby granted')).replace(/\s+/g,' ').trim()
    assert(/Copyright/i.test(notice)&&terms(notice).includes(terms(readFileSync(join(sources,'LICENSE'),'utf8'))),
      'Missing MIT terms or copyright')
  }else assert(/CC0 1\.0 Universal/i.test(notice)&&/Waiver/i.test(notice),'Include the full CC0 notice')
}

export async function publishKit(spec,root){
  const kit=json(spec)
  checkSource(kit)
  const {id,label,kind,biome,license,version,entry,semantics,payload,rights:receipt}=kit
  const pack=mkdtempSync(join(tmpdir(),'thrum-kit-'))
  try{
    for(const name of payload){
      const target=local(pack,name)
      mkdirSync(dirname(target),{recursive:true})
      copyFileSync(local(dirname(spec),name),target)
    }
    assert.deepEqual(kitFiles(pack),receipt.files,'Release receipt must cover the exact current payload hashes')
    if(!payload.includes('LICENSE')){
      assert.equal(license,'MIT','Supply an explicit notice for CC0')
      copyFileSync(join(sources,'LICENSE'),join(pack,'LICENSE'))
    }
    validateNotice(pack,license)
    await checkPreview(pack)
    const files=kitFiles(pack)
    const {files:approved,...source}=receipt
    const rights={...source,record:sha(JSON.stringify(receipt))}
    const budgets=await inspectPayload(pack,files)
    const meta={biome,version,entry,semantics}
    const fingerprint=kitFingerprint(kind,id,rights,meta,files)
    const manifest={schema:2,id,label,kind,license,rights,units:'metres',up:'+Y',...meta,fingerprint,files,budgets}
    checkContract('manifest',manifest)
    checkPayloadLinks(manifest)
    if(kind==='soil')await verifySoil(pack,manifest)
    save(join(pack,'manifest.json'),manifest)
    return installKit(root,pack)
  }finally{rmSync(pack,{recursive:true,force:true})}
}

// Read each path directly from the index. A repeated OID for identical
// timber in several kits can be elided by git-lfs ls-files during a scan.
// The hydrated file was already hashed by resolveKit.
function checkLfs(root,expected){
  if(!expected.length)return
  const git=(args,paths)=>execFileSync('git',['-C',root,...args],{
    input:paths.join('\n')+'\n',encoding:'utf8',maxBuffer:16<<20
  }).split('\n')
  const paths=expected.map(({path})=>path)
  const filters=git(['check-attr','--cached','--stdin','filter'],paths)
  const listing=git(['cat-file','--batch'],paths.map(path=>':'+path))
  let i=0
  for(const [n,{path,hash,size}] of expected.entries()){
    assert.equal(filters[n],path+': filter: lfs','Missing Git LFS attributes for '+path)
    const pointer='version https://git-lfs.github.com/spec/v1\noid sha256:'+hash+'\nsize '+size+'\n'
    assert(listing[i++].endsWith(' blob '+pointer.length),'Missing or invalid Git LFS pointer '+path)
    assert.equal(listing.slice(i,i+4).join('\n'),pointer,'Stale Git LFS pointer '+path)
    i+=4
  }
}

export async function verifyLibrary(root,{lfs=false}={}){
  const index=json(local(root,'index.json'))
  assert(supportedIndex(index),'Unsupported index')
  assert.equal(index.count,index.assets.length,'Incorrect index count')
  const rows=JSON.parse(JSON.stringify(catalogue(root)))
  if(index.schema===2){
    checkContract('index',index)
    assert.deepEqual(index,rows,'Unindexed kits or stale catalogue')
  }else{
    assert.deepEqual(index.assets.map(r=>r.path).sort(),rows.assets.map(r=>r.path).sort(),'Unindexed kits or stale catalogue')
  }
  const assets=[],reviewed=new Map()
  const binaries=[]
  for(const row of index.assets){
    const {assetDir,manifest:m}=resolveKit(root,row.id,row)
    if(lfs)for(const [name,hash] of Object.entries(m.files)){
      if(!/\.(?:png|jpe?g|bin|glb|webp|ktx2)$/i.test(name))continue
      const path='assets/'+m.biome+'/'+m.id+'/'+name
      binaries.push({path,hash,size:statSync(local(assetDir,name)).size})
    }
    const budgets=await inspectPayload(assetDir,m.files)
    if(m.schema===2){
      checkContract('manifest',m)
      assert.deepEqual(m.budgets,budgets,'Budget changed in '+row.id)
      checkStock(m,reviewed)
      checkPayloadLinks(m)
      validateNotice(assetDir,m.license)
      if(m.kind==='soil')await verifySoil(assetDir,m)
      if(m.rights.generator){
        await checkPreview(assetDir)
        const {biome,version,entry,semantics}=m
        assert.equal(m.fingerprint,kitFingerprint(m.kind,m.id,m.rights,{biome,version,entry,semantics},m.files))
      }
    }
    assets.push({id:m.id,kind:m.kind??'species',schema:m.schema,files:Object.keys(m.files).length,
      models:Object.keys(budgets.models).length,triangles:budgets.triangles,bytes:budgets.payloadBytes})
  }
  if(lfs)checkLfs(root,binaries)
  return {count:assets.length,models:assets.reduce((n,a)=>n+a.models,0),lfs:lfs?binaries.length:undefined,errors:0,warnings:0,assets}
}

async function main(){
  if(['search','describe'].includes(process.argv[2]))return (await import('./kit-search.mjs')).kitSearchCommand(process.argv.slice(2))
  if(process.argv[2]==='fit')return (await import('./fit-foundation.mjs')).fitCommand(process.argv.slice(3))
  const {values,positionals:[cmd,path,extra]}=parseArgs({
    options:{out:{type:'string'},biome:{type:'string'},kind:{type:'string'},fingerprint:{type:'string'},lfs:{type:'boolean'}},
    allowPositionals:true
  })
  assert(path&&!extra,'Use kit.mjs fit KIT --as ID --survey FILE --out JOB | soil recipe.json --out JOB | publish kit.json --out LIBRARY | verify LIBRARY [--lfs] | resolve ID --out LIBRARY')
  if(cmd==='verify')return verifyLibrary(resolve(path),values)
  assert(!values.lfs,'Use --lfs with verify')
  assert(values.out,'Supply the explicit library directory with --out')
  const root=resolve(values.out)
  if(cmd==='soil')return (await import('./soil/family.mjs')).buildSoil(json(resolve(path)),root)
  if(cmd==='resolve')return resolveKit(root,path,values)
  assert.equal(cmd,'publish','Use fit, soil, publish, resolve or verify')
  const {assetDir,manifest:m}=await publishKit(resolve(path),root)
  return {assetDir,id:m.id,entry:m.entry,fingerprint:m.fingerprint,files:Object.keys(m.files).length,budgets:m.budgets}
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  try{console.log(JSON.stringify(await main(),null,2))}
  catch(error){
    console.error(JSON.stringify({ok:false,code:'KIT_REJECTED',reason:error.message}))
    process.exitCode=1
  }
}
