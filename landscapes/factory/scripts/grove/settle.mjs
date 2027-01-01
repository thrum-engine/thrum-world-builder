#!/usr/bin/env node
// Deterministic local gravity over measured support geometry. Read-only game
// input, explicitly managed proof directory, no editor or simulation daemon.
import assert from 'node:assert/strict'
import {writeFileSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseArgs} from 'node:util'
import Ajv from 'ajv'
import {json,publish,save,sha} from './files.mjs'
import {choice,count,id,list,number,object,oneOf,points,positive,range,sample,tuple} from './schema-types.mjs'

const name={...id,pattern:'^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$'}
const xz=tuple(2)
const plane=object({at:tuple(3),size_m:tuple(2,positive),yaw:number},['at','size_m'])
const surface=oneOf(object({id:name,plane},['id','plane']),object({id:name,deck:name},['id','deck']),
  object({id:name,ground:{const:true}},['id','ground']))
const row=object({count:{...count,maximum:128},step_m:xz,members:list(name,1)},['count','step_m'])
const item=object({id:name,kit:name,member:name,on:name,at:xz,yaw:number,search_m:range(0,8),row},
  ['id','kit','member','on','at'])
const lane=object({points,width_m:{type:'number',minimum:1.2}},['points','width_m'])
export const settlePlanSchema=object({
  schema:{const:1},surfaces:list(surface,1),lanes:list(lane),items:list(item,1),
  check:{...list(name,1),uniqueItems:true,description:'Report measured plan clearance to these SDK items or anchors.'},
  dry_at:choice('mean','high','surge'),
  gap_m:range(0,2),tolerance_m:range(0,.002),drop_m:range(.01,100)
},['schema','surfaces','items'])
export const settleSchema=sample('Upright loads on measured surfaces',settlePlanSchema,{
  schema:1,surfaces:[{id:'pad',plane:{at:[0,1.5,0],size_m:[3,2]}}],
  items:[{id:'base',kit:'wharf',member:'crate',on:'pad',at:[0,0]},
    {id:'line',kit:'wharf',member:'rope',on:'base',at:[0,0]}]
})
const validate=new Ajv({strict:true,ownProperties:true}).compile(settleSchema)

export function describeSettle(){
  return {schema:1,plan:settleSchema,defaults:{gap_m:.01,tolerance_m:.001,drop_m:.75},
    placement:'World [X,Z] on a support or a local [X,Z] offset on an earlier load. Local yaw in degrees. Search is fixed unless search_m is positive.',
    result:'{ok,props,pins,contacts,errors}. Use props and pins together only on success. A proof directory adds preview.png.',
    limits:'Static ground-pivot GLB family members. Fixed yaw and upright gravity. Inventory and recheck walkability, tide and weather in the game.'}
}

async function measured(plan,context){
  if(!validate(plan)){
    const error=validate.errors[0]
    throw new Error('Invalid support layout '+error.instancePath+' '+error.message)
  }
  assert.equal(new Set(plan.surfaces.map(s=>s.id)).size,plan.surfaces.length,'Duplicate support id')
  assert(plan.items.reduce((n,item)=>n+(item.row?.count??1),0)<=256,'Use up to 256 loads per inspection')
  const {solve}=await import('./settle/solve.mjs')
  const result=await solve(plan,context)
  result.report=JSON.parse(JSON.stringify(result.report))
  return result
}

// Called before the first SDK receipt is written. Reuse emitted geometry and
// the compiler's pinned catalogue. Only the caller applies the solved props.
export async function settleStage(plan,stage){
  assert(stage?.stock?.kit&&stage?.source?.id,'Supply the furnished world stage and its stock')
  return (await measured(plan,{stage})).report
}

export async function settleLayout(plan,{assets,game,world,out}={}){
  assets??=(await import('./thrum-assets.mjs')).defaultAssetsRoot()
  assert(assets,'Supply the asset library')
  const result=await measured(plan,{assets,game,world})
  const {report}=result
  if(out){
    const {kitFiles}=await import('./kit-library.mjs')
    const {sheet}=await import('./settle/preview.mjs')
    const key=sha(JSON.stringify({plan,report}))
    const proof=await publish(resolve(out),async dir=>{
      save(join(dir,'plan.json'),plan)
      save(join(dir,'result.json'),report)
      writeFileSync(join(dir,'preview.png'),await sheet(plan,result))
      return {key,files:kitFiles(dir)}
    })
    assert.equal(proof.key,key,'The site, plan or a measurement changed. Choose a new proof directory.')
  }
  return report
}

if(process.argv[1]&&resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  try{
    const options=Object.fromEntries(['assets','game','world','out'].map(k=>[k,{type:'string'}]))
    const {positionals,values}=parseArgs({options,allowPositionals:true})
    assert.equal(positionals.length,1,'Use settle.mjs PLAN.json [--assets LIBRARY] [--game GAME --world ID] [--out JOB]')
    const [arg]=positionals
    const result=arg==='describe'?describeSettle():await settleLayout(json(resolve(arg)),values)
    console.log(JSON.stringify(result))
    if(result.ok===false)process.exitCode=2
  }catch(error){
    console.error(JSON.stringify({ok:false,code:'SETTLE_INPUT',reason:error.message}))
    process.exitCode=1
  }
}
