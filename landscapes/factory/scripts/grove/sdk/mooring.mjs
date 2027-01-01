// Bind the entire socket tree to one waterline pivot, including the lights.
// The lowest tide sets the required clearance, regardless of the initial view.
import assert from 'node:assert/strict'
import {modelBounds} from '../machines/site.mjs'
import {decimal,offset,xyz} from './syntax.mjs'

// A vehicle can also be laid as an idle moored object. Use its verified
// hull and attachment points, without making a duplicate family kit.
export function mooredMember(kit,member) {
  const {id,kind,semantics:body}=kit.manifest
  if(kind!=='vehicle'||member!==id||body.type!=='boat')return
  const {beam,hullLength,draft,clearDepth,waterline}=body.physics
  assert(waterline===0&&!body.parts?.length,'Dock a single assembled hull with a waterline origin for '+id)
  return {pivot:'waterline',model:body.body,hull_m:[beam,hullLength],draft_m:draft,clear_depth_m:clearDepth,
    bounds_m:modelBounds(kit.file(body.body)),sockets:body.sockets}
}

export function soundBerth(id,anchor,member,site,grid,ground) {
  const {at,yaw}=anchor
  const {hull_m:hull,draft_m:draft,clear_depth_m:depth}=member
  assert(site.controls?.kind==='coast',id+' needs a surveyed coast')
  assert(hull?.length===2&&hull.every(v=>Number.isFinite(v)&&v>0)&&draft>0&&depth>draft,
    id+' needs measured beam, length, draft and clear depth')
  const [x0,z0,x1,z1]=grid.bounds
  const [beam,length]=hull
  let minimum=Infinity
  const across=Math.ceil(beam/grid.cell),along=Math.ceil(length/grid.cell)
  assert(across*along<=400000,id+' is too large for this berth')
  for(let i=0;i<=along;i++)for(let j=0;j<=across;j++) {
    const [x,,z]=offset(at,yaw,[beam*(j/across-.5),0,length*(i/along-.5)])
    assert(x>=x0&&x<=x1&&z>=z0&&z<=z1,id+' hull crosses the surveyed edge')
    const {low,flood_threshold:sill}=site.sample(x,z)
    const water=low-ground(x,z)
    assert(sill<low&&water>=depth,id+' requires '+depth+' m of connected water at low tide. Found '+
      (sill<low?water:0).toFixed(2)+' m at '+[x,z].map(v=>v.toFixed(2)))
    minimum=Math.min(minimum,water)
  }
  at[1]=site.sample(at[0],at[2]).mean
  return {id,at,yaw,hull,minimum,draft,keel:minimum-draft,samples:(across+1)*(along+1)}
}

export function riding(berth,at,local,yaw=0) {
  const origin=local(berth.at)
  const relative=at.map((v,i)=>v-berth.at[i])
  const phase=(berth.at[0]*.37+berth.at[2]*.633)%1
  const entry='super::Moored { centre: vec3('+xyz(origin)+'), arm: vec3('+xyz(relative)+
    '), phase: num('+decimal(phase)+'), orientation: Rot3::about_y(Angle::degrees('+decimal(yaw)+')) }'
  return ', '+entry
}
