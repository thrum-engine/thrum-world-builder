// Publish only an already checked, self-contained directory. Leave the
// previous kit and index intact if the incoming pack or index fails.
import assert from 'node:assert/strict'
import {cpSync,existsSync,lstatSync,mkdirSync,mkdtempSync,readdirSync,renameSync,rmSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {fileHash,json,save,sha} from './files.mjs'
import {extensionName} from './game-data.mjs'
import {local} from './project.mjs'

export function kitFingerprint(kind,id,rights,mesh,files){
  return sha(JSON.stringify({kind,id,rights,mesh,files})).slice(0,24)
}

export function kitFiles(dir){
  const files={}
  for(const name of readdirSync(dir).sort()){
    const path=join(dir,name)
    if(name==='textures'){
      assert(lstatSync(path).isDirectory(),'Invalid texture directory')
      for(const image of readdirSync(path).sort()){
        assert(/^[\w.-]+\.(?:png|jpe?g)$/.test(image)&&lstatSync(join(path,image)).isFile(),'Invalid texture '+image)
        files['textures/'+image]=fileHash(join(path,image))
      }
    }else{
      assert(lstatSync(path).isFile()&&/^[\w.-]+$/.test(name),'Unexpected kit path '+name)
      if(name!=='manifest.json')files[name]=fileHash(path)
    }
  }
  return files
}

export function supportedIndex(index){
  return [1,2].includes(index?.schema)&&index.license==='MIT'&&Array.isArray(index.assets)
}

export function supportedKit(m){
  if(m?.schema===1)return m.license==='MIT'
  return Boolean(m?.schema===2&&['MIT','CC0-1.0'].includes(m.license)&&extensionName(m.kind)&&
    typeof m.entry==='string'&&Object.hasOwn(m.files??{},m.entry)&&m.files.LICENSE&&
    m.version&&m.rights&&m.budgets&&m.semantics)
}

function prior(dir,biome,id){
  const m=json(local(dir,'manifest.json'))
  assert(supportedKit(m)&&m.id===id&&m.biome===biome&&m.files&&m.files['preview.png'],
    'Invalid shared kit '+biome+'/'+id)
  return m
}

function indexRow(path,m){
  const {id,label,scientific,biome,archetype,layer,variants,ranges,license,fingerprint,kind='species',version}=m
  const prefix='assets/'+biome+'/'+id,entry=m.entry??(m.files[id+'.gltf']?id+'.gltf':undefined)
  return {id,label,kind,scientific,biome,archetype,layer,variants,ranges,license,fingerprint,
    schema:m.schema,version,path:prefix,manifest:prefix+'/manifest.json',
    manifestSHA256:fileHash(local(path,'manifest.json')),entry:entry?prefix+'/'+entry:undefined,
    gltf:m.files[id+'.gltf']?prefix+'/'+id+'.gltf':undefined,preview:prefix+'/preview.png'}
}

// Build paths from checked ids. Never follow path hints supplied by the index.
export function resolveKit(root,id,{biome,kind,fingerprint}={}){
  const index=json(local(root,'index.json'))
  assert(supportedIndex(index),'Unsupported asset index')
  const hits=index.assets.filter(r=>r.id===id&&(!biome||r.biome===biome)&&(!kind||r.kind===kind))
  assert(hits.length===1,hits.length?'Specify the biome and kind for '+id:'Missing kit '+id)
  const [row]=hits
  assert(extensionName(id)&&extensionName(row.biome),'Invalid kit name')
  const assetDir=local(root,join('assets',row.biome,id)),manifest=prior(assetDir,row.biome,id)
  const expected=indexRow(assetDir,manifest)
  if(index.schema===2)assert.deepEqual(row,JSON.parse(JSON.stringify(expected)),'Stale index for '+id)
  else assert(row.fingerprint===manifest.fingerprint&&row.license===manifest.license&&row.kind===expected.kind,'Stale index for '+id)
  if(fingerprint)assert.equal(fingerprint,manifest.fingerprint,'Stale kit '+id)
  assert.deepEqual(kitFiles(assetDir),manifest.files,'Changed kit '+id)
  return {assetDir,manifest,entry:expected.entry?local(root,expected.entry):undefined}
}

export function catalogue(assetsRoot){
  const base=local(resolve(assetsRoot),'assets')
  const items=[]
  const folders=dir=>readdirSync(dir,{withFileTypes:true}).filter(e=>e.isDirectory()&&!e.name.startsWith('.')).map(e=>e.name).sort()
  if(existsSync(base))for(const biome of folders(base)){
    const parent=join(base,biome)
    for(const id of folders(parent)){
      const path=join(parent,id)
      if(!existsSync(join(path,'manifest.json')))continue
      assert(extensionName(biome)&&extensionName(id),'Invalid kit name '+biome+'/'+id)
      items.push(indexRow(path,prior(path,biome,id)))
    }
  }
  return {schema:2,license:'MIT',count:items.length,assets:items}
}

export function rebuildAssetsIndex(assetsRoot){
  const root=resolve(assetsRoot),index=local(root,'index.json')
  if(existsSync(index))assert(supportedIndex(json(index)),'Refusing to replace an unrelated index')
  const next=catalogue(root)
  mkdirSync(root,{recursive:true})
  const tmp=mkdtempSync(join(root,'.index-'))
  try{
    save(join(tmp,'index.json'),next)
    renameSync(join(tmp,'index.json'),index)
  }finally{rmSync(tmp,{recursive:true,force:true})}
  return next.assets
}

export function installKit(root,pack){
  root=resolve(root)
  const manifest=json(join(pack,'manifest.json'))
  const {biome,id,kind}=manifest
  assert(extensionName(biome)&&extensionName(id)&&supportedKit(manifest),'Invalid library entry')
  const assetDir=local(root,join('assets',biome,id))
  const parent=join(root,'assets',biome)
  mkdirSync(parent,{recursive:true})
  // Acquire the directory lock only for the local swap. Never remove a
  // competing writer's lock, even on an interrupted or failed publish.
  const lock=join(root,'.grove-publish')
  mkdirSync(lock)
  const saved=join(lock,'previous'),next=join(lock,'incoming')
  let published=false
  try{
    if(existsSync(assetDir)){
      const old=prior(assetDir,biome,id)
      assert.equal(old.kind??'species',kind,'Another asset kind owns this name')
      assert.deepEqual(kitFiles(assetDir),old.files,'Refusing to overwrite an edited kit '+assetDir)
    }
    cpSync(pack,next,{recursive:true,errorOnExist:true,force:false})
    assert.deepEqual(kitFiles(next),manifest.files,'Files changed while publishing '+id)
    assert.deepEqual(prior(next,biome,id),manifest)
    if(existsSync(assetDir))renameSync(assetDir,saved)
    try{
      renameSync(next,assetDir)
      rebuildAssetsIndex(root)
      published=true
    }catch(error){
      if(existsSync(assetDir))renameSync(assetDir,next)
      if(existsSync(saved))renameSync(saved,assetDir)
      throw error
    }
    return {assetDir,manifest}
  }finally{
    // Keep the backup available for recovery if the filesystem also
    // refused to restore a previous kit.
    if(published||!existsSync(saved))rmSync(lock,{recursive:true,force:true})
  }
}
