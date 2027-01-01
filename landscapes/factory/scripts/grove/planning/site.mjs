// Compose specialist recipes over the existing game vocabulary. A designer
// can change the resulting paths, zones and objects with ordinary Grove tools.
import assert from 'node:assert/strict'
import {existsSync} from 'node:fs'
import {join} from 'node:path'
import {json,tools} from '../files.mjs'
import {local} from '../project.mjs'
import {waterSite} from './waterway.mjs'
import {landing} from './landing.mjs'
import {street} from './street.mjs'

const q=v=>+v.toFixed(3)
const registry={landing,street,grove}
function grove(ctx,id,params) {
  const {size,stand,banks}=ctx
  const side=params.bank==='west'?-1:1,mid=banks.reach(params.along??.5)
  const {length=28,depth=9,distance=1,density={},maturity,beside}=params
  assert(Object.keys(density).length||maturity!=null,'Choose a local density or maturity near '+id)
  const radius=depth/2
  const edge=size/2-1
  let path
  if(beside){
    assert(['along','length','bank','distance'].every(k=>params[k]===undefined),'Use beside or a bank location for '+id)
    const line=[...ctx.production.decks,...ctx.terrain.paths].find(row=>row.id===beside)
    assert(line?.points?.length>1,'Choose a deck or path for '+id+' beside '+beside)
    path=line.points
  }else path=banks.follow(Math.max(-edge,mid-length/2),Math.min(edge,mid+length/2),side,distance+radius)
  assert(path.every(([x])=>Math.abs(x)<=edge),'Grove '+id+' is outside this bank. Reduce the distance or choose the other side.')
  const names=new Set(['all',ctx.biome.canopy,...Object.keys(ctx.biome.understory??{})])
  for(const key of Object.keys(density))assert(names.has(key),'Missing '+key+' in biome '+ctx.biome.id)
  stand.zones.push({id,path,radius,feather:q(radius*.56),density,maturity})
  ctx.focus[id]={from:path[0],to:path.at(-1),depth,density,maturity,beside}
}

function library(game,folder,id,optional=false) {
  assert(/^[a-z][a-z0-9-]{0,62}$/.test(id),'Invalid '+folder+' entry '+id)
  const file=folder+'/'+id+'.json'
  const own=local(game,'world/'+file)
  const bundled=join(tools,'planning',file)
  if(existsSync(own))return json(own)
  if(existsSync(bundled))return json(bundled)
  assert(optional,'Add world/'+file+' or choose an installed '+folder+' entry')
}

export function layout(root,id,input,scene) {
  const site=waterSite(id,input)
  const {stand,production,terrain,banks}=site
  const {biome,places={},sound,start}=input
  const palette=library(root,'biomes',biome)
  const settings=library(root,'settings',biome,true)??{}
  const part=id=>library(root,'assemblies',id)
  const town=input.town??settings.town
  const defaults=town?part(town):null
  const routes=[],starts=new Map(),size=terrain.grid.width
  const route=(name,at,points)=>{
    starts.set(name,at)
    if(points)routes.push({schema:1,id:name,points,stage:'surge',freeboard:.08})
  }
  const ctx={...site,id,size,biome:palette,defaults,scene,part,route,routes,journeys:[],focus:{},open:new Map()}
  const ambient=sound??settings.sound
  if(ambient)production.soundscape={preset:ambient}
  if(settings.soils)production.soils=settings.soils
  // Resolve paths before the layers that refer to them, regardless of key order.
  for(const [name,params] of Object.entries(places).sort((a,b)=>Number(!!a[1].beside)-Number(!!b[1].beside))){
    assert(name!=='start'&&name!=='trail','Choose a distinct name for '+name)
    if(['landing','street'].includes(params.kind))
      assert(defaults,'Choose a town or define its construction kit for '+biome)
    registry[params.kind](ctx,name,params)
  }
  for(const [name,{path,width}] of Object.entries(input.clear??{}))
    terrain.features.push({id:name,kind:'sightline',points:path,width})
  if(!starts.size) {
    // An undeveloped site still needs an accessible arrival and an initial
    // view of the water. Keep it clear of full-height vegetation.
    const mark=banks.station(0,1,7)
    const elevation=stand.hydrology.surge+stand.hydrology.freeboard
    terrain.features.push({id:'arrival',kind:'pad',center:mark,size:[4,4],elevation,feather:3})
    route('arrival',mark)
  }
  const first=start??starts.keys().next().value
  assert(starts.has(first),'Start at an authored landing, street or the default arrival')
  const [x,z]=starts.get(first)
  production.marks.push({id:'start',at:[x,z]})
  for(const [name,at] of starts)production.marks.push({id:name+'-arrival',at})
  for(const [name,at] of [[first,[x,z]],...[...starts].filter(([name])=>name!==first)]) {
    terrain.views.push({name:'Approach '+name,x:at[0],z:at[1],height:1.65,pitch:-4,yaw:0})
  }
  terrain.views.push({name:'Bank',x:q(banks.cross(0).center+terrain.river.width*.5+2.8),z:0,height:1.5,pitch:-5,yaw:-63})
  return ctx
}
