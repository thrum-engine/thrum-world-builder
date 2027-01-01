// Generate authoring packages. Publication and auditing use Grove's
// existing kit.mjs so all asset families have one distribution format.
import assert from 'node:assert/strict'
import {copyFileSync,mkdirSync,mkdtempSync,rmSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseArgs} from 'node:util'
import {tmpdir} from 'node:os'
import {fileHash,json,save} from '../files.mjs'
import {makeFinishes,paintOptions} from './finish.mjs'
import {inspectMachine} from './review.mjs'
import {skiff} from './skiff.mjs'
import {deliveryCart} from './cart.mjs'
import {dockWinch} from './winch.mjs'

const recipes={skiff,'delivery-cart':deliveryCart,'dock-winch':dockWinch}
const generator='landscapes/factory/scripts/grove/machines/index.mjs'
export async function generateMachine(id,root,recipe={}){
  assert(Object.hasOwn(recipes,id),'Unknown machine '+id)
  const options={seed:7031,palette:{},lod:0,...recipe}
  assert(Number.isSafeInteger(options.seed)&&paintOptions(options.palette)&&[0,1,2].includes(options.lod)
    &&Object.keys(options).every(k=>['seed','palette','lod'].includes(k)),'Expected seed, palette of #rrggbb finishes or lod 0–2')
  const dir=mkdtempSync(join(tmpdir(),'grove-machine-'))
  try{
    await makeFinishes(dir,options.seed)
    const product=recipes[id](dir,options)
    const {label,semantics,kind}=product
    const {body:entry,parts}=semantics
    const proof=await inspectMachine(dir,product)
    const payload=[...new Set([entry,...parts.map(p=>p.model),'preview.png'])]
    const rebuild='node '+generator+' '+id+' --out landscapes/tmp/machines --recipe \''+JSON.stringify(options)+'\''
    const rights={source:'Original procedural geometry and finishes by Thrum World Builder',generator,rebuild,
      decision:'approved',files:Object.fromEntries(payload.map(name=>[name,fileHash(join(dir,name))]))}
    const destination=join(root,id)
    mkdirSync(destination,{recursive:true})
    for(const file of payload)copyFileSync(join(dir,file),join(destination,file))
    const kit=join(destination,'kit.json')
    save(kit,{kind,id,label,biome:'wetland',license:'MIT',version:'1.0.0',entry,payload,rights,semantics})
    return {id,kit,...proof}
  }finally{rmSync(dir,{recursive:true,force:true})}
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  const {values,positionals}=parseArgs({allowPositionals:true,options:{out:{type:'string'},recipe:{type:'string'}}})
  const [name]=positionals
  assert(values.out&&positionals.length===1,'Use machines/index.mjs '+Object.keys(recipes).join('|')+'|all --out DIR [--recipe JSON]')
  const recipe=values.recipe
  const options=recipe?(recipe.trimStart().startsWith('{')?JSON.parse(recipe):json(recipe)):{}
  for(const id of name==='all'?Object.keys(recipes):[name])
    console.log(JSON.stringify(await generateMachine(id,resolve(values.out),options)))
}
