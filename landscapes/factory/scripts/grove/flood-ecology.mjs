// A field of flood history is useful to plants, fallen timber, wrack and
// foundations. Keep the tolerances in the biome. Scales are relative to the
// local datum, so a falling river works like a coast at a single level.
import assert from 'node:assert/strict'
import {firstConnectedStage} from './water-surface.mjs'
import {sample} from './survey.mjs'
import {clamp,ramp} from './math.mjs'

export function floodHistory(world, data) {
  const {fields,nx,nz}=data
  if(!fields?.wet_fraction)return null
  const get=key=>{
    assert.equal(fields[key]?.length,nx*nz,'Incomplete flood survey '+key)
    const grid={nx,nz,h:fields[key]}
    return (x,z)=>sample(grid,world,x,z)
  }
  const threshold=(x,z,y)=>firstConnectedStage(data,world,x,z,y)
  const high=get('high_water'),surge=get('surge_water')
  const frequency=get('wet_fraction'),drift=get('drift'),scour=get('scour'),deposit=get('accretion')
  const at=(x,z,ground=sample(data,world,x,z))=>{
    const sill=threshold(x,z,ground),ordinary=high(x,z),peak=surge(x,z)
    return {sill,high:ordinary,surge:peak,frequency:sill<=ordinary+1e-6?clamp(frequency(x,z)):0,
      drift:sill<=peak+1e-6?clamp(drift(x,z)):0,
      scour:scour(x,z),deposit:deposit(x,z),highDepth:sill<ordinary?ordinary-ground:0,
      surgeDepth:sill<peak?peak-ground:0}
  }
  return {at,threshold,high,surge,frequency,drift}
}

// [min,max] is the fraction of a normal cycle this population tolerates
// underwater. The endpoints stay selectable for always dry and aquatic sites.
export function establishment(site,profile) {
  if(!site||!profile)return 1
  const {period:[low,high]}=profile
  const k=site.frequency
  if(k<low||k>high)return 0
  const edge=(high-low)*.22
  const safe=(low===0?1:ramp(low,low+edge,k))*(high===1?1:1-ramp(high-edge,high,k))
  const scour=profile.scour??Infinity
  return safe*(Number.isFinite(scour)?1-ramp(scour*.3,scour,site.scour):1)
}

// Prefer the smallest viable change to a seeded species choice. Suppress a
// seedling that would have its growing point drowned. Do not stretch it.
export function viableForm(variants,pick,site,profile,height) {
  if(!site||!profile?.clearance)return variants[pick]
  const [normal,surge]=profile.clearance
  const need=Math.max(site.highDepth/normal,site.surgeDepth/surge)
  for(let n=0;n<variants.length;n++) {
    const id=variants[(pick+n)%variants.length]
    if(height(id)>=need)return id
  }
  return null
}

export function floodProfiles(profiles={}) {
  for(const [name,profile] of Object.entries(profiles)) {
    const message='Invalid inundation settings for '+name
    assert(profile&&Object.keys(profile).every(k=>['period','clearance','scour'].includes(k)),message)
    const pair=a=>Array.isArray(a)&&a.length===2&&a.every(k=>Number.isFinite(k)&&k>=0&&k<=1)
    const {period,clearance,scour}=profile
    assert(pair(period)&&period[1]>period[0],message)
    if(clearance!==undefined)assert(pair(clearance)&&clearance[0]>0&&clearance[1]>=clearance[0],message)
    if(scour!==undefined)assert(Number.isFinite(scour)&&scour>0,message)
  }
  return profiles
}

// Use both strandlines. The distance argument in the old strand solver
// measures height above the lower edge of the band. Shift that edge to
// just below a recorded crest, and exclude unreachable hollows.
export function strandBanks(history,ground,bank) {
  if(!history)return null
  return [history.high,history.surge].map((surface,i)=>{
    const datum=(x,z)=>surface(x,z)-(i?.27:.115)
    return {
      level:z=>x=>ground(x,z)-datum(x,z),
      bank:(x,z)=>{
        const local=bank(x,z),stage=surface(x,z)
        const reached=history.threshold(x,z)<=stage+.025&&local.y<=stage+.025
        return {...local,dy:local.y-datum(x,z),shore:reached?0:Infinity,
          stranding:history.drift(x,z)}
      }
    }
  })
}
