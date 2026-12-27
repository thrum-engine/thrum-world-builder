import {join,resolve} from 'node:path'
import {readFileSync,writeFileSync,copyFileSync,constants,readdirSync,mkdirSync,statSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {spawnSync} from 'node:child_process'
import assert from 'node:assert/strict'
import {read,asModel} from './read.mjs'
import {record,packageWorld,refinement,lifecycle} from './delivery.mjs'
import {withProducts} from './cook-cache.mjs'
import {checkCook} from './probe.mjs'
import {save,fileHash,stamp,tools} from './files.mjs'
import {Document,describe} from './gltf.mjs'
import {inspect,hashes} from './catalog.mjs'
import {clamp} from './math.mjs'
import {publishStructures} from './thrum-structures.mjs'
import {publishEmbeds} from './thrum-props.mjs'
import {structureFiles} from './structures.mjs'

const packName=s=>'mesh-'+s.replaceAll('/','_')
const rename=uri=>uri.replace('.normal.jpg','-normal.linear.jpg').replace('.orm.jpg','-orm.linear.jpg')
export const keyOf=f=>f.replace(/(\.(cutout|linear))?(\.map)?\.(png|jpg|glb)$/,'')
// V07 requested FLOAT VEC2 bend and tip. Use a linear height field at tree
// joints so interpolation along a parent agrees with the child. Face tips
// can flutter without moving their base. Keep the four-channel master intact.
export function wind2(part,entry){
  const {POSITION:p,_WIND:w}=part.attributes
  const result=new Float32Array(p.length/3*2)
  for(let i=0;i<p.length/3;i++){
    const t=entry.canopy?clamp(p[3*i+1]/entry.height):0
    const base=entry.canopy?t:w[4*i]/255
    const tip=entry.canopy?clamp(t*.29+.71*w[4*i+2]/107):w[4*i+1]/255
    if(p[3*i+1]>0){
      result[i*2]=base;result[i*2+1]=tip
    }
  }
  return result
}
function adapted(part,entry){
  return {...part,attributes:{...part.attributes,_WIND:wind2(part,entry)}}
}
export async function makeThrum(source,base,cooker=process.env.THRUM_COOK){
  const {scene,models,instances,descriptor,maps,registry,kit}=source
  const id=stamp([descriptor,cooker?fileHash(resolve(cooker)):null,fileHash(join(tools,'thrum.mjs')),fileHash(join(tools,'read.mjs')),fileHash(join(tools,'delivery.mjs')),scene.patch,
    ...(scene.construction?[...structureFiles,'thrum-structures.mjs'].map(k=>fileHash(join(tools,k))):[]),
    ...(scene.embeds?['thrum-props','prop-fit','prop','prop-light','embed-plan','basis','geometry-finish','gltf'].map(k=>fileHash(join(tools,k+'.mjs'))):[])])
  const dir=join(base,source.id+'-'+id)
  const now=join(dir,'source'),next=join(dir,'v07')
  for(const path of [now,next])mkdirSync(path,{recursive:true})
  const entries={},levels={},textures={}
  const names=new Set()
  const check=file=>{
    const key=keyOf(file)
    assert(!names.has(key),'Duplicate logical name '+key)
    names.add(key);return key
  }
  for(const [name,meta] of Object.entries(maps.textures)){
    const file=rename(name),key=check(file)
    copyFileSync(join(kit,name),join(now,file),constants.COPYFILE_FICLONE)
    textures[name]={file,key,linear:file.includes('.linear.'),mask:file.includes('.cutout.'),width:meta.width,height:meta.height}
  }
  const civil=await publishStructures(source,dir,check)
  if(civil)textures[civil.swatch.file]=civil.swatch
  const embeds=await publishEmbeds(source,dir,check,textures)
  let warnings=0,windParts=0
  for(const [type,entry] of Object.entries(registry)){
    levels[type]={ranges:entry.ranges,models:entry.levels.map(l=>l.name),...(entry.parent?{parent:entry.parent}:{})}
    for(const level of entry.levels){
      const model=models[level.name]
      entries[model.name]=[]
      for(const part of model.parts){
        const {material}=part,mat=describe(material)
        const file=packName(model.name+'-'+material)+'.glb',key=check(file)
        const single={name:key,tags:{prototype:model.name,material},parts:[{...part,material:'blade'}]}
        const doc=new Document({wind:false})
        const stats=doc.add(asModel(single));doc.place(key)
        doc.glb(join(now,file))
        const validation=await inspect(join(now,file))
        warnings+=validation.warnings
        const hasMotion=entry.canopy||part.attributes._WIND.some((v,i)=>i%4<3&&v)
        if(hasMotion){
          const future=new Document()
          const proposed=adapted(part,entry)
          future.add(asModel({...single,parts:[{...proposed,material:'blade'}]}));future.place(key)
          const prim=future.g.meshes[0].primitives[0],wind=future.g.accessors[prim.attributes._WIND]
          assert(wind.type==='VEC2'&&wind.componentType===5126&&!wind.normalized)
          assert(proposed.attributes._WIND.every(v=>v>=0&&v<=1))
          future.glb(join(next,file))
          warnings+=(await inspect(join(next,file))).warnings
          windParts++
        }
        entries[model.name].push({key,file,material,triangles:stats.triangles,
          color:mat.base?textures[mat.base].key:null,normal:mat.normal?textures[mat.normal].key:null,
          orm:mat.orm?textures[mat.orm].key:null,cutoff:mat.mask?.5:null,doubleSided:!!mat.sides,
          emission:mat.emission,windTexture:material==='fern'?textures['sword-motion.linear.png'].key:undefined,
          proposedWind:hasMotion?'v07/'+file:undefined})
      }
    }
  }
  const [x0,z0,x1,z1]=scene.patch
  const placements=instances.filter(p=>p.x>=x0&&p.x<x1&&p.z>=z0&&p.z<z1).map(record)
  writeFileSync(join(dir,'placements.json'),JSON.stringify(placements))
  const world=packageWorld(source,dir)
  const terrain=refinement(source,join(dir,'world'))
  const rules=lifecycle(source)
  save(join(dir,'bindings.json'),{schema:2,up:'+Y',metres:true,descriptor,heights:source.siteReport.heights,
    levels,entries,textures,world,terrain,rules,civil,embeds,views:scene.views,placements:fileHash(join(dir,'placements.json')),
    sample:{file:'placements.json',bounds:scene.patch,instances:placements.length,solids:scene.solids,pages:source.detail.pages,
      note:'Selected by root. Includes local root geometry. Collision includes the contributing pages.'},
    hashes:hashes(now),proposedHashes:hashes(next)})
  const meshCount=(civil?.draws.length??0)+(embeds?.meshCount??0)+Object.values(entries).flat().length,textureCount=Object.keys(textures).length
  assert.equal(readdirSync(now).length,meshCount+textureCount,'Unexpected cooker input')
  assert.equal(readdirSync(next).length,windParts)
  return {dir,descriptor,meshCount,textureCount,windParts,warnings,expected:meshCount+3*textureCount}
}

export function storeReport(store){
  const profiles={},magic='ab4b5458203230bb0d0a1a0a'
  for(const prefix of readdirSync(join(store,'cas'))){
    const sub=join(store,'cas',prefix)
    for(const file of readdirSync(sub)){
      const buffer=readFileSync(join(sub,file))
      if(buffer.subarray(0,12).toString('hex')!==magic)continue
      const fmt=buffer.readUInt32LE(12),width=buffer.readUInt32LE(20),height=buffer.readUInt32LE(24)
      const levels=buffer.readUInt32LE(40),expected=1+Math.floor(Math.log2(Math.max(width,height)))
      assert.equal(levels,expected,'Incomplete texture mip chain')
      const kind=({37:'RGBA8',43:'RGBA8',145:'BC7',146:'BC7',157:'ASTC4x4',158:'ASTC4x4'})[fmt]
      assert(kind,'Unexpected KTX2 format '+fmt)
      let total=0
      for(let j=0;j<levels;j++){
        const w=Math.max(1,width>>j),h=Math.max(1,height>>j)
        const size=Number(buffer.readBigUInt64LE(88+24*j))
        assert.equal(size,kind==='RGBA8'?w*h*4:Math.ceil(w/4)*Math.ceil(h/4)*16)
        total+=size
      }
      const p=profiles[kind]??={files:0,levels:0,payload:0,bytes:0,srgb:0}
      p.files++;p.levels+=levels;p.payload+=total;p.bytes+=buffer.length
      if([43,146,158].includes(fmt))p.srgb++
    }
  }
  return profiles
}
export function cook(result,cooker,final=false,base){
  const {dir,expected}=result,source=join(dir,'source')
  const store=join(dir,final?'final-store':'store')
  const run=args=>{
    const p=spawnSync(cooker,args,{encoding:'utf8',maxBuffer:8<<20,env:{...process.env,RAYON_NUM_THREADS:'4'}})
    if(p.error)throw p.error
    if(p.status!==0)throw Error(p.stderr.slice(-1400)+' '+p.stdout.split('\n').filter(s=>s.includes('failed')||s.includes('refused')).slice(0,4).join('\n')+' '+p.stdout.slice(-500))
    return p.stdout
  }
  const digest=fileHash(cooker)
  const publication=withProducts(base,dir,store,digest,final,path=>{
    const runs=[]
    let total
    for(let i=0;i<2;i++){
      const counts=checkCook(run(['cook',source,path,...(final?['--final']:[])]))
      const seen=counts.cooked+counts.reused
      assert(seen>=expected,'Expected at least '+expected+' cooked entries, got '+seen)
      if(i===0)total=seen
      else{
        assert.equal(seen,total)
        assert.equal(counts.reused,total)
      }
      runs.push(counts)
    }
    const [generation,head,count]=run(['read-publication',path]).trim().split(/\s+/)
    assert.equal(+count,total)
    return {generation,head,entries:+count,runs}
  })
  const profiles=storeReport(store)
  assert.equal(Object.keys(profiles).length,3)
  for(const meta of Object.values(profiles))assert.equal(meta.files,result.textureCount,'Unexpected unique texture count')
  const receipt={cooker:digest,final,...publication,profiles}
  save(join(dir,final?'final-publication.json':'publication.json'),receipt)
  return receipt
}
if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  assert(process.argv.length>=5,'Usage: node thrum.mjs <products> <site> <output> [cooker] [--final]')
  const result=await makeThrum(read(process.argv[2],process.argv[3]),resolve(process.argv[4]),process.argv[5])
  console.log(result)
  if(process.argv[5])console.log(cook(result,resolve(process.argv[5]),process.argv.includes('--final')))
}

