// Pull a stock fixture into a game without depending on the library at
// runtime. A damaged or incompatible cache is never repaired in place.
import assert from 'node:assert/strict'
import {existsSync,mkdirSync,mkdtempSync,readFileSync,rmdirSync,rmSync,unlinkSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join,resolve} from 'node:path'
import {fileHash,json,publish,sha,sources,stamp} from './files.mjs'
import {local,once} from './project.mjs'
import {defaultAssetsRoot} from './thrum-assets.mjs'
import {extensionName} from './game-data.mjs'
import {kitFiles,kitFingerprint,supportedIndex,supportedKit} from './kit-library.mjs'
import {propLevel} from './prop-level.mjs'
import {propPlan,trailProps} from './props/index.mjs'
import {checkPropCoverage,propSource} from './props/stock.mjs'
import {requireValue} from './problems.mjs'

function stockKit(root,id){
  const prefix='assets/props/'+id,dir=local(root,prefix)
  const index=json(local(root,'index.json'))
  assert(supportedIndex(index))
  const rows=index.assets.filter(r=>r.path===prefix)
  assert.equal(rows.length,1)
  const [row]=rows,m=json(local(dir,'manifest.json'))
  const {kind,biome,files,lods,materials,generator,rights}=m
  assert(row.license==='MIT'&&row.kind===kind&&row.biome===biome&&row.id===id&&
    row.gltf===prefix+'/'+id+'.gltf'&&row.preview===prefix+'/preview.png'&&row.fingerprint===m.fingerprint)
  assert(supportedKit(m)&&m.license==='MIT'&&kind==='prop'&&m.id===id&&biome==='props'&&
    m.label===trailProps[id].label&&m.units==='metres'&&m.up==='+Y')
  assert.deepEqual({generator,stock:rights.stock},propSource(id))
  checkPropCoverage(id,m.continuity)
  const mesh={biome,lods,materials,generator,continuity:m.continuity}
  assert.equal(m.fingerprint,kitFingerprint(kind,id,rights,mesh,files))
  if(index.schema===2)assert.equal(row.manifestSHA256,fileHash(local(dir,'manifest.json')))
  assert.deepEqual(kitFiles(dir),files)
  function read(name){
    assert(Object.hasOwn(files,name),'Missing kit file '+name)
    const bytes=readFileSync(local(dir,name))
    assert.equal(sha(bytes),files[name],'Changed kit file '+name)
    return bytes
  }
  const license=read('LICENSE'),preview=read('preview.png')
  assert.equal(files.LICENSE,fileHash(join(sources,'LICENSE')))
  const src=JSON.parse(read(id+'.gltf')),bin=read(id+'.bin')
  assert.equal(src.buffers[0].uri,id+'.bin')
  assert.equal(src.scenes.length,lods.length)
  assert.deepEqual(lods.map(l=>l.distance),[0,...trailProps[id].distances])
  const levels=lods.map((lod,i)=>{
    assert(lod.scene===i&&lod.name===id+'-lod'+i)
    const glb=propLevel(src,bin,lod,read)
    assert.equal(sha(glb),lod.sha256,'Packed level changed')
    return glb
  })
  return {manifest:m,levels,license,preview}
}

export function loadPrebuiltProp(id,root=defaultAssetsRoot()){
  if(!root||!Object.hasOwn(trailProps,id))return null
  try{return stockKit(root,id)}catch{return null}
}

async function obtain(id,assetsRoot){
  const hit=loadPrebuiltProp(id,assetsRoot)
  if(hit)return {...hit,cache:'hit'}
  const {publishAsset}=await import('./release-asset.mjs')
  const folder=mkdtempSync(join(tmpdir(),'grove-prop-'))
  try{
    await publishAsset('prop',id,folder)
    return {...stockKit(folder,id),cache:'fallback'}
  }finally{rmSync(folder,{recursive:true,force:true})}
}

function products(id,name,kit){
  const plan=propPlan(id,name)
  const files=new Map([[name+'.json',Buffer.from(JSON.stringify(plan,null,2)+'\n')],[name+'.LICENSE.txt',kit.license]])
  for(const [i,key] of [name,...plan.lods.map(l=>l.id)].entries())files.set(key+'.glb',kit.levels[i])
  return files
}

// Check the entire family before adding anything. Roll back only copies
// we just created, never an edited file or a prior successful install.
function install(game,files){
  const base=local(game,'world/props')
  mkdirSync(base,{recursive:true})
  const lock=join(base,'.grove-props')
  mkdirSync(lock)
  const written=[]
  try{
    const rows=[...files].map(([file,data])=>{
      const name='world/props/'+file,path=local(game,name),hash=sha(data)
      if(existsSync(path)){
        const prior=fileHash(path)
        requireValue(prior===hash,'Existing file differs. Keep the original or choose a new name.',
          'PROP_CONFLICT',name,prior,hash,'Use --as with a new name to preserve your edited prop.')
      }
      return {name,data,hash}
    })
    return rows.map(({name,data,hash})=>{
      const copy=once(game,name,data)
      if(!copy.reused)written.push({...copy,hash})
      return copy
    })
  }catch(error){
    for(const {path,hash} of written)if(existsSync(path)&&fileHash(path)===hash)unlinkSync(path)
    throw error
  }finally{rmdirSync(lock)}
}

export async function makeProp(game,args,{as,out,assetsRoot}={}){
  const [id]=args
  requireValue(args.length===1&&Object.hasOwn(trailProps,id),'Choose a stock trail prop.',
    'UNKNOWN_PROP','prop',id,Object.keys(trailProps),'Run describe assets to see the available stock props.')
  if(as!==undefined)requireValue(extensionName(as)&&as.length<=59,'Invalid prop name.',
    'INVALID_ARGUMENT','--as',as,59,'Start with a lowercase letter and use only lowercase letters, digits and hyphens.')
  const kit=await obtain(id,assetsRoot),{manifest:m,cache}=kit
  const entries=products(id,id,kit)
  entries.set('preview.png',kit.preview)
  const files=Object.fromEntries([...entries].map(([name,data])=>[name,sha(data)]))
  const names=[id,...propPlan(id).lods.map(l=>l.id)]
  const levels=m.lods.map(({distance,triangles,bytes,sha256,lights},i)=>({
    file:names[i]+'.glb',distance,triangles,bytes,sha256,lights:lights?.length??0}))
  const report={schema:1,id,label:m.label,license:m.license,generator:m.generator,fingerprint:m.fingerprint,
    levels,continuity:m.continuity,files}
  const base=out?resolve(out):local(game,'build/grove/props')
  const directory=local(base,id+'-'+stamp(report))
  const product=await publish(directory,async dir=>{
    for(const [name,data] of entries)writeFileSync(join(dir,name),data,{flag:'wx'})
    return report
  })
  assert.deepEqual(product,report,'Edited prop receipt in '+directory)
  const installed=as?install(game,products(id,as,kit)):undefined
  return {id,cache,directory,levels,preview:join(directory,'preview.png'),license:join(directory,id+'.LICENSE.txt'),
    report:join(directory,'product.json'),installed,asset:as?'../props/'+as+'.glb':undefined}
}
