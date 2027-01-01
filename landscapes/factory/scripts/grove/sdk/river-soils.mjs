// The same stages and flood paths used for foundations drive the ground
// materials. Samples are from the signed delivery, so a graded levee changes
// both the safety calculation and the visible high-water line.
import assert from 'node:assert/strict'
import {clamp,ramp} from '../math.mjs'
import {sample} from '../survey.mjs'
import {deliveredSurvey} from '../machines/site.mjs'

export const bankFields=['wetland','alluvium','scour','drift']

// Hydroperiod is a fraction. Scour and accretion are metres of soil lost
// and gained across the event sequence, never heights above sea level.
export function bankCover({bed,sill,high,surge,frequency,drift,scour,deposit}) {
  const ordinary=sill<=high+1e-6
  const flooded=sill<=surge+1e-6
  const damp=ordinary?ramp(0,.35,frequency):0
  const recent=flooded?ramp(0,.16,surge-bed):0
  return {
    wetland:ordinary?.5+.5*damp:recent*(.08+.31*clamp(drift)),
    alluvium:ramp(.001,.09,deposit)*(1-.4*damp),
    scour:ramp(.003,.14,scour),
    drift:flooded?clamp(drift):0
  }
}

export function paintBanks(physical,grid,heights,fields) {
  const channels=bankFields.filter(k=>fields[k])
  if(!channels.length)return
  const controls=physical?.spec?.hydrology
  assert(controls,'Soil maps '+channels.join(', ')+' require a hydrology survey')
  const {world,source}=physical
  const {fine:{data}}=deliveredSurvey(physical,grid,heights,physical.spec.hydrologyReport)
  const {nx=world.grid.width+1,nz=world.grid.length+1}=source
  const at=(h,x,z)=>sample({h,nx,nz},world,x,z)
  const {width:n,x:cx,z:cz,side,cell}=grid
  const totals=Object.fromEntries(channels.map(k=>[k,0]))
  for(let j=0;j<n;j++){
    const z=cz-side/2+j*cell
    const base=controls.kind==='river'?data.rows[j].stage:0
    for(let i=0;i<n;i++){
      const x=cx-side/2+i*cell,k=i+j*n
      const cover=bankCover({bed:data.h[k],sill:data.fields.flood_threshold[k],
        high:base+controls.high,surge:base+controls.surge,frequency:data.fields.wet_fraction[k],
        drift:data.fields.drift[k],scour:at(source.fields.scour,x,z),deposit:at(source.fields.accretion,x,z)})
      for(const key of channels){
        const value=Math.round(255*cover[key])
        fields[key][k]=value
        if(value)totals[key]++
      }
    }
  }
  return totals
}
