import {trailEdge} from './layout.mjs'
// The site contract is shared by the batch placer and the point inspector.
// Filters veto a site, preferences rank peers, forms try actual alternatives.
import assert from 'node:assert/strict'
import {landChannels} from './land.mjs'
import {patchProbe} from './patch.mjs'
import {clamp} from './math.mjs'
import {section} from './survey.mjs'

const terrain=['moisture','sunlight','shelter','debris','elevation','aboveWater','trail','grade',...landChannels]
const patchChannels=['area','coverage','balance','soilVolume','reserve']
const clearName=s=>typeof s==='string'&&s.trim()
function ranges(table,channels,prefer=false){
  assert(table&&typeof table==='object'&&!Array.isArray(table),'Use a table of ranges')
  for(const [name,r] of Object.entries(table)){
    assert(channels.includes(name),'Unknown habitat channel '+name)
    assert(Array.isArray(r)&&r.length===2&&r.every(Number.isFinite)&&(prefer?r[0]!==r[1]:r[0]<=r[1]),
      prefer?'Use distinct poor and ideal values for '+name:'Give an inclusive range for '+name)
  }
}
export function siteRules({filters={},forms=[],prefer={},patch,asset,radius,spacing,waterAccess,near}){
  const list=[...terrain,'rise']
  if(near)list.push('distance')
  if(patch!==undefined){
    assert(patch&&typeof patch==='object'&&Object.keys(patch).every(k=>['filters','radius','rings','clear'].includes(k)),'Unknown patch field')
    assert(Number.isFinite(patch.radius)&&patch.radius>0,'Choose a positive patch radius')
    assert(patch.clear===undefined||typeof patch.clear==='boolean','Clear is a boolean')
    const n=patch.rings??4
    assert(Number.isInteger(n)&&n>=2&&n<=32,'Choose 2–32 intervals per radius')
    ranges(patch.filters??{},terrain)
    list.push(...patchChannels)
  }
  ranges(filters,list)
  ranges(prefer,list,true)
  assert(Array.isArray(forms),'Expected an ordered list of alternatives')
  const ids=new Set([asset])
  for(const form of forms){
    assert(form&&clearName(form.asset)&&!ids.has(form.asset)&&Object.keys(form).every(k=>['asset','filters','radius'].includes(k)),'Each alternative needs a different asset, optional radius and filters')
    ids.add(form.asset)
    const r=form.radius??radius
    assert(Number.isFinite(r)&&r>0&&2*r<=spacing&&(!waterAccess||r<waterAccess.reach),'The footprint of '+form.asset+' exceeds the spacing or reach')
    ranges(form.filters??{},list)
  }
  return {patch,prefer,forms}
}

export function suitability(values,prefer){
  let score=0,n=0
  for(const [k,[poor,ideal]] of Object.entries(prefer)){
    score+=clamp((values[k]-poor)/(ideal-poor))
    n++
  }
  return n?score/n:undefined
}

export function failure(value,conditions,trace){
  let first
  for(const [name,[a,b]] of conditions){
    const v=value[name]
    assert(Number.isFinite(v),'Missing survey value for '+name)
    if(v<a||v>b){
      if(!trace)return name
      trace.failed??=[]
      trace.failed.push({name,value:v,range:[a,b]})
      first??=name
    }
  }
  return first
}

export function observe({world,height,habitat,land},radius,x,z){
  const {width,length,origin:[ax,az]}=world.grid
  const y=height(x,z),r=Math.min(radius||.27,.27)
  const l=Math.max(ax,x-r),t=Math.max(az,z-r)
  const right=Math.min(ax+width-1e-8,x+r),bottom=Math.min(az+length-1e-8,z+r)
  const dx=(height(right,z)-height(l,z))/(right-l)
  const dz=(height(x,bottom)-height(x,t))/(bottom-t)
  const row=section(world,z)
  const [moisture,sunlight,shelter,debris]=habitat(x,z)
  const value={moisture,sunlight,shelter,debris,elevation:y,grade:Math.hypot(dx,dz),...land?.(x,z)}
  if(world.river.enabled!==false)value.aboveWater=y-row.stage
  if(world.trail.enabled!==false||world.paths?.length)value.trail=trailEdge(world,row,x,z)-radius
  return {dx,dz,y,row,value}
}

export function surveyPatch(env,spec,blocked){
  const {world:{grid:{width,length,origin:[l,t]},river,trail},land}=env
  const {patch,forms,filters,prefer,face}=spec
  const channels=new Set([filters,prefer,...forms.map(f=>f.filters),patch?.filters].flatMap(t=>Object.keys(t??{})))
  assert(river.enabled!==false||face!=='water'&&!channels.has('aboveWater'),'Water is disabled in this world')
  assert(trail.enabled!==false||env.world.paths?.length||face!=='trail'&&!channels.has('trail'),'Trail is disabled in this world')
  assert(land||![...landChannels,'soilVolume','reserve'].some(k=>channels.has(k)),'Rebuild the world to sample its land survey')
  if(!patch)return
  const conditions=Object.entries(patch.filters??{})
  const simple=conditions.every(([k])=>landChannels.includes(k))
  return patchProbe(patch.radius,(x,z)=>{
    if(x<l||z<t||x>=l+width||z>=t+length||patch.clear&&blocked(x,z))return
    const site=simple?(land?.(x,z)??{}):observe(env,0,x,z).value
    if(!failure(site,conditions))return site
  },patch.rings)
}
