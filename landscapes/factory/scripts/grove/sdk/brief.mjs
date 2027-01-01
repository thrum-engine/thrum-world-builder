// The harness discusses intent with a human. This inventory answers smaller
// questions: what already fits, what needs a design, and which proof is due?
import assert from 'node:assert/strict'
import {existsSync} from 'node:fs'
import Ajv from 'ajv'
import {json,sha} from '../files.mjs'
import {kitSearchSchema,matchingParts,searchKits} from '../kit-search.mjs'
import {local} from '../project.mjs'
import {defaultAssetsRoot} from '../thrum-assets.mjs'
import {choice,id,list,map,object,sample,text} from '../schema-types.mjs'
import {designInput} from '../planning/schema.mjs'
import {relation} from '../planning/roles.mjs'
import {hash} from '../schema-types.mjs'
import {conceptKit} from './concepts.mjs'
import {referenceLocks} from './dependencies.mjs'

const criteria={...kitSearchSchema}
delete criteria.$schema
delete criteria.examples
const phrase={...text,maxLength:900}
const phrases={...list(phrase),maxItems:18}
const role=object({id,need:phrase,find:criteria,concept:id,place:relation,
  capture:object({archetype:id,view:id,guide:phrase,builder:id},['archetype','view','guide'])},
  ['id','need','find'])
const site=object({experience:phrase,design:designInput,forces:phrases,roles:{...list(role),maxItems:96},
  visits:{...list(id),uniqueItems:true,maxItems:48}},['experience'])
export const briefSchema=sample('World intent and measured sourcing requests',
  object({schema:{const:1},title:phrase,decision:choice('draft','confirmed'),look:phrases,keep:phrases,
    open:phrases,references:map(hash),concepts:map(hash),worlds:map(site)},['schema','title','worlds']),
  {schema:1,title:'Storm crossing',decision:'draft',keep:['A dry refuge through the worst tide'],
    worlds:{estuary:{experience:'Follow the working ferry crew. Read the tide from the piles.',
      forces:['Salt burns on windward leaves','Dark tidemarks on timber'],
      roles:[{id:'landing',need:'Walkable raised service house',
        find:{kind:'building',access:'enterable',foundation:'piles',min_opening_m:[.92,1.9]}}],
      visits:['surge']}}})
const valid=new Ajv({strict:true,ownProperties:true}).compile(briefSchema)

export function validateBrief(request) {
  assert(valid(request),'Check the brief '+JSON.stringify(valid.errors?.slice(0,6)))
  return request
}

function read(root,name,fallback) {
  const file=local(root,name)
  return existsSync(file)?json(file):fallback
}

const details=({id,member,model,size_m,triangles,kind,biome,fingerprint,concept})=>({
  id,member,model,size_m,triangles,...(concept?{concept}:{pin:{kind,biome,fingerprint}})
})

export function brief(root,{world,assets=defaultAssetsRoot(),request,inventory=searchKits}={}) {
  const profile=read(root,'grove.json',request&&{game:request.title,worlds:request.worlds})
  assert(profile,'Start with a brief or an existing game')
  const template={schema:1,title:profile.game,worlds:Object.fromEntries(Object.keys(profile.worlds)
    .map(name=>[name,{experience:profile.intent||profile.game}]))}
  const plan=request??read(root,'world/brief.json',template)
  validateBrief(plan)
  assert(!world||Object.hasOwn(plan.worlds,world),'Add '+world+' to world/brief.json')
  const production=read(root,'world/production.json',{})
  const {visits={}}=read(root,'world/visits.json',{})
  const references=referenceLocks(root,plan.references??production.references)
  const resolved=new Map(),cache=new Map(),sites=[],queue=[]
  for(const [name,site] of Object.entries(plan.worlds)){
    assert(Object.hasOwn(profile.worlds,name),'No registered world '+name)
    if(world&&world!==name)continue
    const file=profile.worlds[name]
    const stand=typeof file==='string'?json(local(root,file)):{hydrology:site.design?.water,weatherHistory:site.design?.weather}
    const used=new Set()
    const roles=(site.roles??[]).map(role=>{
      const {id,find,need,concept}=role
      assert(!used.has(id),'Duplicate role '+id+' in '+name)
      used.add(id)
      assert(!('offset' in find||'limit' in find),'Use the asset command to paginate a role')
      assert(Object.keys(find).length,'Describe at least one measurable constraint for '+id)
      const task={world:name,id}
      const pin=plan.concepts?.[concept]??production.concepts?.[concept]
      const match=(status,total,models)=>{
        const choices=models.slice(0,2).map(details)
        const found={id,need,status,total,choices}
        if(!role.place||!total)return found
        const batch=!!role.place.beside
        const kit=models[0].id
        if(total>models.length||models.some(r=>r.id!==kit)||(!batch&&total!==1)){
          queue.push({...task,action:'select',find,total,choices})
          return {...found,status:'choose one'}
        }
        if(models.some(r=>r.kind!=='family'||batch&&!r.growth)){
          queue.push({...task,action:'revise',find,reason:batch?'Select a family with measured growth.':'Choose an assembled family member.'})
          return {...found,status:'unsupported placement'}
        }
        const {pin,concept}=choices[0]
        return {...found,selection:{kit,members:models.map(m=>m.member),pin,concept}}
      }
      if(concept&&pin){
        const path=local(root,'build/grove/concepts/'+concept+'/'+pin+'/manifest.json')
        if(!existsSync(path)){
          queue.push({...task,action:'restore',concept,pin})
          return {id,need,status:'missing private kit'}
        }
        if(!resolved.has(concept))resolved.set(concept,conceptKit(root,concept,pin))
        const models=matchingParts(resolved.get(concept),find,{concept:pin})
        if(!models.length)queue.push({...task,action:'revise',concept,find})
        return match(models.length?'private':'outside limits',models.length,models)
      }
      const hits=inventory(assets,{...find,limit:role.place?.beside?64:2},cache)
      if(hits.total&&!concept)return match('available',hits.total,hits.results)
      const recipe=concept&&read(root,'world/concepts/'+concept+'.json')
      const pack=concept&&references.find(r=>r.id===concept)
      if(recipe){
        assert(recipe.id===concept,'Recipe has another ID for '+concept)
        queue.push({...task,action:'fit',concept,family:recipe.family})
      }else if(pack){
        queue.push({...task,action:'specify',concept,reference:pack.sha256,builder:role.capture?.builder})
      }else{
        queue.push({...task,action:role.capture?'capture':'design',concept,need,...role.capture})
      }
      return {id,need,status:'requested',...(hits.total?{alternatives:hits.results.slice(0,2).map(details)}:{})}
    })
    for(const visit of site.visits??[])if(!Object.hasOwn(visits,visit))queue.push({world:name,action:'plan visit',visit})
    const weather=stand.weatherHistory
    sites.push({id:name,experience:site.experience,forces:site.forces,hydrology:stand.hydrology,
      exposure:weather&&{gust:weather.gust,years:weather.years,recover:weather.recover},roles,
      visits:site.visits?.filter(id=>Object.hasOwn(visits,id))})
  }
  return {title:plan.title,intent:profile.intent,decision:plan.decision??'draft',revision:sha(JSON.stringify(plan)),
    look:plan.look,keep:plan.keep,open:plan.open,worlds:sites,queue,references,calls:0,
    next:queue.length?'Resolve recorded gaps before adding new generators.':'Choose placements, deliver and inspect the named visits.'}
}
