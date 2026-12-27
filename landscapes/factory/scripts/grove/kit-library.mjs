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

function prior(dir,biome,id){
  const m=json(local(dir,'manifest.json'))
  assert(m.schema===1&&m.license==='MIT'&&m.id===id&&m.biome===biome&&m.files&&m.files['preview.png'],
    'Invalid shared kit '+biome+'/'+id)
  return m
}

export function rebuildAssetsIndex(assetsRoot){
  const root=resolve(assetsRoot),base=local(root,'assets')
  const index=local(root,'index.json')
  if(existsSync(index)){
    const old=json(index)
    assert(old?.schema===1&&old.license==='MIT'&&Array.isArray(old.assets),'Refusing to replace an unrelated index')
  }
  const items=[]
  const folders=dir=>readdirSync(dir,{withFileTypes:true}).filter(e=>e.isDirectory()&&!e.name.startsWith('.')).map(e=>e.name).sort()
  if(existsSync(base))for(const biome of folders(base)){
    const parent=join(base,biome)
    for(const id of folders(parent)){
      const path=join(parent,id)
      if(!existsSync(join(path,'manifest.json')))continue
      assert(extensionName(biome)&&extensionName(id),'Invalid kit name '+biome+'/'+id)
      const m=prior(path,biome,id),prefix='assets/'+biome+'/'+id
      const {label,scientific,archetype,layer,variants,ranges,license,fingerprint,kind='species'}=m
      items.push({id,label,kind,scientific,biome,archetype,layer,variants,ranges,license,fingerprint,
        path:prefix,gltf:m.files[id+'.gltf']?prefix+'/'+id+'.gltf':undefined,preview:prefix+'/preview.png'})
    }
  }
  mkdirSync(root,{recursive:true})
  const tmp=mkdtempSync(join(root,'.index-'))
  try{
    save(join(tmp,'index.json'),{schema:1,license:'MIT',count:items.length,assets:items})
    renameSync(join(tmp,'index.json'),index)
  }finally{rmSync(tmp,{recursive:true,force:true})}
  return items
}

export function installKit(root,pack){
  root=resolve(root)
  const manifest=json(join(pack,'manifest.json'))
  const {biome,id,kind}=manifest
  assert(extensionName(biome)&&extensionName(id)&&manifest.license==='MIT','Invalid library entry')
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
