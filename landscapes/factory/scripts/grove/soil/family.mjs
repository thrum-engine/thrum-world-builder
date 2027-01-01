import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {fileURLToPath} from 'node:url'
import {fileHash,publish,save,sha,sourceIndex,sources} from '../files.mjs'
import {kitFiles} from '../kit-library.mjs'
import {extensionName} from '../game-data.mjs'
import {gameTiles,rawImage} from '../materials.mjs'
import {inspectSoil} from './audit.mjs'
import {courses} from './courses.mjs'
import {encode,maps,sheet,side} from './field.mjs'
import {preview} from './preview.mjs'
import {silt} from './silt.mjs'

const profiles={courses,silt}

export function profile(plan){
  const {id,biome,label,tint}=plan
  assert(extensionName(id)&&extensionName(biome),'Expected lower-case soil and biome names')
  assert(typeof label==='string'&&label.trim()&&label.length<=160,'Expected a soil label')
  assert(Object.hasOwn(profiles,plan.profile),'Use a registered soil profile')
  const family=profiles[plan.profile]
  const controls={seed:[0,2147483647,true],repeat_m:[1.5,4],damp:[0,1],...family.controls}
  for(const name of Object.keys(plan)){
    assert(['id','label','biome','profile','tint'].includes(name)||Object.hasOwn(controls,name),
      'Unknown '+plan.profile+' control '+name)
  }
  assert(Array.isArray(tint)&&tint.length===3&&tint.every(v=>Number.isFinite(v)&&v>=.5&&v<=1.5),
    'Expected three tint gains in [0.5,1.5]')
  for(const [name,[min,max,integer]] of Object.entries(controls)){
    const value=plan[name]
    assert(Number.isFinite(value)&&(!integer||Number.isInteger(value))&&value>=min&&value<=max,
      name+' must be '+(integer?'an integer ':'')+'in ['+min+','+max+']')
  }
  return family
}

export async function buildSoil(plan,out){
  const family=profile(plan)
  const stock=sourceIndex(family.inputs)
  const hashes=Object.fromEntries(Object.entries(stock).map(([name,record])=>[name,record.sha256]))
  const modules=['family','field','preview','audit',plan.profile,'../math','../materials','../../world/terrain']
  const inputs=modules.map(m=>fileHash(fileURLToPath(new URL(m+'.mjs',import.meta.url))))
  const key=sha(JSON.stringify({plan,hashes,inputs}))
  let cached=true
  const report=await publish(out,async dir=>{
    cached=false
    const base={}
    for(const [name,record] of Object.entries(stock)){
      const bytes=readFileSync(join(sources,record.file))
      assert.equal(sha(bytes),hashes[name],'Stock changed during soil preparation')
      const {base:tile}=await gameTiles({base:bytes},{tileable:false},side)
      base[name]=tile
    }
    const surface=sheet()
    const counts=family.paint(surface,plan,base)
    const output=encode(surface,plan)
    for(const [role,name] of Object.entries(maps)){
      const image=rawImage(output[role],side,role==='height'?1:3)
      if(role==='height')image.toColourspace('b-w')
      await image.png().toFile(join(dir,name))
    }
    const {id,label,biome,repeat_m}=plan
    const semantics={maps,side_px:side,repeat_m,normal_space:'OpenGL',relief_mm:32,profile:plan.profile,counts}
    const tile=await inspectSoil(dir,semantics)
    save(join(dir,'tile.json'),tile)
    save(join(dir,'recipe.json'),plan)
    await preview(output,join(dir,'preview.png'))
    const files=kitFiles(dir)
    const rights={
      source:'Procedural surface using approved Grove MIT stock',
      generator:'landscapes/factory/scripts/grove/soil/family.mjs',
      rebuild:'node landscapes/factory/scripts/grove/kit.mjs soil recipe.json --out NEW_JOB',
      decision:'approved',stock:hashes,files
    }
    save(join(dir,'kit.json'),{id,label,biome,kind:'soil',license:'MIT',version:'1.0.0',entry:maps.color,
      semantics,payload:Object.keys(files),rights})
    return {key,files:kitFiles(dir),counts,tile}
  })
  assert.equal(report.key,key,'Soil inputs changed. Keep the existing job and choose a new --out')
  return {kit:join(out,'kit.json'),cached,counts:report.counts,tile:report.tile}
}
