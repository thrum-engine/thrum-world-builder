// A complete family shares its maps. Only duplicate them when an artist
// asks for one variant as self-contained GLBs for a separate importer.
import assert from 'node:assert/strict'
import {mkdirSync,mkdtempSync,rmSync,writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join,resolve} from 'node:path'
import {publish,sha,stamp} from './files.mjs'
import {local} from './project.mjs'
import {families} from './recipe.mjs'
import {requireValue} from './problems.mjs'
import {loadPrebuiltStamps} from './stamp-cache.mjs'
import {stampKinds} from './stamp-source.mjs'

const record=data=>Buffer.from(JSON.stringify(data,null,2)+'\n')

function product(kit,variant){
  const {manifest:m}=kit
  const {id,label,generator,units,up,license,registry,continuity}=m
  const info={schema:1,id,label,generator,units,up,license}
  if(variant===undefined){
    const manifest=record(m),files={}
    for(const [name,hash] of Object.entries(m.files))files[id+'/'+name]=hash
    files[id+'/manifest.json']=sha(manifest)
    return {report:{...info,variants:m.variants,ranges:m.ranges,files},write(dir){
      const base=join(dir,id)
      mkdirSync(join(base,'textures'),{recursive:true})
      for(const path of Object.keys(m.files))writeFileSync(join(base,path),kit.read(path),{flag:'wx'})
      writeFileSync(join(base,'manifest.json'),manifest,{flag:'wx'})
    }}
  }
  const key=id+'-'+variant,{levels:source,...metadata}=registry[key]
  const files={LICENSE:m.files.LICENSE}
  const levels=source.map(({triangles,bytes,bounds,sha256},i)=>{
    const file=key+'-lod'+i+'.glb'
    files[file]=sha256
    return {file,range:metadata.ranges[i],triangles,bytes,bounds,sha256}
  })
  const family=record({...info,variant,registry:{[key]:{...metadata,levels}},continuity:{[key]:continuity[key]}})
  files['family.json']=sha(family)
  return {report:{...info,variant,levels,files},write(dir){
    writeFileSync(join(dir,'LICENSE'),kit.read('LICENSE'),{flag:'wx'})
    writeFileSync(join(dir,'family.json'),family,{flag:'wx'})
    for(const [i,lod] of source.entries())writeFileSync(join(dir,levels[i].file),kit.level(lod),{flag:'wx'})
  }}
}

export async function makeStamp(game,args,{out,assetsRoot}={}){
  const [id,value]=args
  requireValue(stampKinds.includes(id),'Choose a stock family.','UNKNOWN_FAMILY','stamp',id,stampKinds,
    'Run describe assets to see the available stamp families.')
  const variants=families[id].variants,variant=value===undefined?undefined:Number(value)
  requireValue(args.length<=2&&(variant===undefined||String(variant)===value&&variants.includes(variant)),
    'Choose one variant or omit the variant for a shared kit.','INVALID_ARGUMENT','variant',args.slice(1),variants,
    'Run describe assets '+id+' to list the variant numbers.')
  const base=out?resolve(out):local(game,'build/grove/stamps')
  async function extract(kit,cache){
    const {report,write}=product(kit,variant)
    const directory=local(base,id+'-'+stamp(report))
    const result=await publish(directory,async dir=>{write(dir);return report})
    assert.deepEqual(result,report,'Edited stamp receipt in '+directory)
    const shared=variant===undefined
    const path=shared?join(directory,id):directory
    return {id,variant,directory,cache,report:join(directory,'product.json'),license:join(path,'LICENSE'),
      manifest:join(path,shared?'manifest.json':'family.json'),levels:report.levels,
      gltf:shared?join(path,id+'.gltf'):undefined,preview:shared?join(path,'preview.png'):undefined}
  }
  const hit=loadPrebuiltStamps(id,assetsRoot)
  if(hit)return extract(hit,'hit')
  const {publishAsset}=await import('./release-asset.mjs')
  const folder=mkdtempSync(join(tmpdir(),'grove-stamps-'))
  try{
    await publishAsset('family',id,folder)
    const stock=loadPrebuiltStamps(id,folder)
    assert(stock,'Failed to verify generated stamp family '+id)
    return await extract(stock,'fallback')
  }finally{rmSync(folder,{recursive:true,force:true})}
}
