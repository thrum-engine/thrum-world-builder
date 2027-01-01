// Optional, offline inspection of the exported GLBs. Leave the game
// products and their cache keys alone. A file: page can't fetch adjacent
// binaries, so load just the selected model through a local script.
import assert from 'node:assert/strict'
import {join,basename} from 'node:path'
import {mkdirSync,readFileSync,writeFileSync,renameSync} from 'node:fs'
import {repo,tools,sha} from './files.mjs'
import {motionPlant} from './motion-source.mjs'
import {plantPair,plantProfile} from './plant-profile.mjs'
import {SPECIES} from './species-registry.mjs'
import {woodCost} from './sdk/wood-budget.mjs'

const text=path=>readFileSync(path,'utf8')
const moduleURL=src=>'data:text/javascript;base64,'+Buffer.from(src).toString('base64')
const stage=join(repo,'factory/viewers/grove')
const three=join(repo,'factory/node_modules/three')
const addon=path=>text(join(three,'examples/jsm',path))

function entry(input,dir){
  const member=typeof input==='string'?undefined:input
  const path=member?.path??input,bytes=readFileSync(path)
  const {plant,id,variant,lod,sp,role,min,max,height,use,g,bin,mesh}=motionPlant(bytes,member)
  const moving=use.some(Boolean)
  const triangles=plant.parts.reduce((n,p)=>n+p.indices.length/3,0)
  const file=sha(bytes)+'.js'
  writeFileSync(join(dir,'models',file),'document.currentScript.glb="'+bytes.toString('base64')+'"\n')
  const row={id,label:sp.label,latin:sp.scientific,variant,lod,role,
    min,max,height,moving,host:sp.layer==='epiphyte',file,name:basename(path),bytes:bytes.length,triangles,
    ...woodCost(triangles)}
  // The cutout atlas can be cropped independently in the two files.
  // Only share geometry when the actual leaf tiles match.
  if(SPECIES[id]&&(lod===1||lod===2)){
    const surfaces=mesh.primitives.map(p=>{
      const m=g.materials[p.material],tex=m.pbrMetallicRoughness?.baseColorTexture
      const view=tex&&g.bufferViews[g.images[g.textures[tex.index].source].bufferView]
      const start=view?.byteOffset??0
      return {mask:m.alphaMode==='MASK',sides:m.doubleSided,cutoff:m.alphaCutoff,
        map:view&&m.alphaMode==='MASK'?sha(bin.subarray(start,start+view.byteLength)):null}
    })
    row.profile=plantProfile(plant.parts,[min,max],surfaces)
  }
  return row
}

export function motionReview(dir,files){
  assert(files.length,'Select at least one plant')
  mkdirSync(join(dir,'models'),{recursive:true})
  const rows=files.map(file=>entry(file,dir))
  for(const middle of rows)if(middle.lod===1&&middle.profile){
    const far=rows.find(r=>r.id===middle.id&&r.variant===middle.variant&&r.lod===2)
    if(far?.profile)middle.auto=plantPair(middle.profile,far.profile)
  }
  for(const row of rows)delete row.profile
  const imports={
    three:moduleURL(text(join(three,'build/three.module.min.js'))),
    controls:moduleURL(addon('controls/OrbitControls.js')),
    geometry:moduleURL(addon('utils/BufferGeometryUtils.js')),
    loader:moduleURL(addon('loaders/GLTFLoader.js').replace('../utils/BufferGeometryUtils.js','geometry')),
    wind:moduleURL(text(join(tools,'sdk/bend.mjs'))),
    detail:moduleURL(text(join(tools,'plant-lod.mjs')))
  }
  const slots={
    AUTO:rows.some(r=>r.auto)?'<label><input name="lod" type="radio" value="auto"><span>Auto</span></label>':'',
    DISTANT:rows.some(r=>r.lod===3)?'<label><input name="lod" type="radio" value="3"><span>Distant</span></label>':'',
    IMPORTS:JSON.stringify({imports}),
    MODELS:JSON.stringify(rows).replaceAll('<','\\u003c'),
    SCRIPT:text(join(stage,'plant-motion.js')),
    LICENSE:text(join(three,'LICENSE'))
  }
  const html=text(join(stage,'plant-motion.html')).replace(/\{\{(\w+)\}\}/g,(_,name)=>slots[name])
  const file=join(dir,'index.html'),tmp=file+'.'+process.pid
  writeFileSync(tmp,html)
  renameSync(tmp,file)
  return file
}
