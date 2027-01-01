// Sample the same curved centreline that fed the erosion solver. Keep a
// station at each bend needed to stay within a tenth of a delivered cell.
// Endpoints extend across the square skirt of a rectangular SDK terrain.
import assert from 'node:assert/strict'
import {section} from '../survey.mjs'
import {decimal,xyz} from './syntax.mjs'

const maxStations=256

function stations(world,grid){
  const [z0,z1]=[world.grid.origin[1],world.grid.origin[1]+world.grid.length]
  const points=Array.from({length:grid.width},(_,i)=>{
    const localZ=-grid.side/2+i*grid.cell,z=grid.z+localZ
    const {center}=section(world,Math.max(z0,Math.min(z1,z)))
    // The exported Terrain is centred at (0,0) in XZ. The datum remains
    // an absolute elevation, including fall to the project's Z origin.
    return [center-grid.x,(world.river.datum??0)-z*world.river.fall,localZ]
  })
  const keep=new Set([0,points.length-1])
  const open=[[0,points.length-1]]
  while(open.length){
    const [lo,hi]=open.pop(),x=points[lo][0],dx=points[hi][0]-x
    let largest=.1*grid.cell,split=-1
    for(let i=lo+1;i<hi;i++){
      const delta=Math.abs(points[i][0]-(x+dx*(i-lo)/(hi-lo)))
      if(delta>largest){largest=delta;split=i}
    }
    if(split<0)continue
    keep.add(split)
    assert(keep.size<=maxStations,'More than 256 channel stations. Simplify the course or split this reach.')
    open.push([lo,split],[split,hi])
  }
  return points.filter((p,i)=>keep.has(i))
}

export function channel(world,grid,controls,horizon){
  assert(controls.kind==='river'&&world.river&&world.river.enabled!==false,'A surveyed channel needs a river.')
  assert(Number.isFinite(world.river.fall)&&world.river.fall>=0&&world.river.width>0,'Choose a positive width and a level or descending river profile.')
  assert(Number.isSafeInteger(grid.width)&&grid.width>=2&&grid.cell>0,'A surveyed channel needs the delivered terrain grid.')
  const {low,mean,high,surge}=controls
  assert([low,mean,high,surge].every(Number.isFinite)&&low<=mean&&mean<=high&&high<=surge,'Use low ≤ mean ≤ high ≤ surge water stages.')
  const rows=stations(world,grid)
  if(horizon){
    // Keep the original edge stations. Only the renderer uses the short
    // reaches outside these, continuing the surveyed grade into the hills.
    const distance=Math.min(48,horizon.distance??174,grid.side/4)
    if(rows.length+2>maxStations)assert.fail('The horizon needs two spare stations. Simplify the course or split this reach.')
    const beyond=([x,y,z],d)=>[x,y-d*world.river.fall,z+d]
    rows.push(beyond(rows.at(-1),distance))
    rows.unshift(beyond(rows[0],-distance))
  }
  const course=rows.map(p=>'vec3('+xyz(p)+')')
  return 'level.pour(Water::channel(['+course.join(', ')+'], '+xyz([low,mean,surge])+').width('+decimal(world.river.width)+'));'
}
