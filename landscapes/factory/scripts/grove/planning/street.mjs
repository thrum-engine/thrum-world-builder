// A street request describes relationships (follow the water, face the quay,
// keep an arcade open). Grove's grade and parcel solvers own the final lots.
import assert from 'node:assert/strict'
import {arr} from '../math.mjs'

const q=v=>+v.toFixed(3)
export function street(ctx,id,params) {
  const {width=6.2,length=ctx.size*.62,bank='east',along=.5,market=true,
    buildings=ctx.defaults.buildings,openEvery=4}=params
  assert(buildings?.length,'Select buildings for '+id)
  const {stand,size,banks,actors,production}=ctx
  const side=bank==='west'?-1:1,mid=banks.reach(along)
  const a=q(mid+length/2),b=q(mid-length/2)
  assert(a<=size/2-5&&b>=-size/2+5,'Shorten '+id+' or move it along the bank')
  const parcels=buildings.map(kit=>ctx.scene(kit).site)
  const dimension=axis=>Math.max(...parcels.map(({footprint})=>
    Math.max(...footprint.map(p=>p[axis]))-Math.min(...footprint.map(p=>p[axis]))))
  const w=q(dimension(0)),d=q(dimension(1)),frontage=q(w+4.4)
  const lots={id,side:side===1?'right':'left',frontage,depth:q(d+7.5),footprint:[w,d],
    setback:4.3,porch:1.3,kit:buildings}
  // Keep the road grade solver free to move the line. Ease the initial
  // centreline of a port through minor meanders rather than tracing every cove.
  const stations=banks.follow(a,b,side,params.distance??18,22)
  const mean=stations.reduce((sum,[x])=>sum+x,0)/stations.length
  const points=stations.map(([x,z])=>[q(.52*x+.48*mean),z])
  const setup=stand.settlement??={streets:[]}
  setup.streets.push({id:id+'-street',width,speed:6,points,lots})
  ctx.open.set(id,openEvery)
  production.buildings.district??={open:[]}
  stand.zones.push({id:id+'-verge',path:points,radius:14,feather:4,density:{all:.11}})
  const [x,z]=points[Math.floor(points.length/2)]
  if(market) {
    const {keepers,...stall}=ctx.part(ctx.defaults.market)
    const count=Math.max(2,Math.min(10,Math.floor(length*.15/stall.row.step[0])))
    const step=stall.row.step[0]
    const base=[q(x-side*(width/2+4.4)),q(z+side*(count-1)*step/2)]
    const prefix=id+'-shops'
    production.props.push({...stall,id:prefix,row:{...stall.row,count},at:base,yaw:90*side})
    for(const i of arr(count,i=>i)){
      actors.push({id:id+'-merchant-'+i,kit:keepers[i%keepers.length],activity:'stand',
        at:{anchor:prefix+'-'+i+'-vendor',ground:true},yaw:179,greet:5})
    }
  }
  ctx.route(id,[x,q(z+Math.min(7,length*.12))])
  ctx.focus[id]={start:points[0],end:points.at(-1),centre:[x,z],frontage}
}

export function assignDoors({spec},ctx) {
  const lots=spec.settlementReport?.lots
  if(!lots)return
  const {district}=ctx.production.buildings
  for(const [id,every] of ctx.open) {
    const rows=lots.filter(l=>l.id.startsWith(id+'-'))
    assert(rows.length,'No usable lots on '+id+'. Check the slope, shore and frontage.')
    ctx.focus[id].lots=rows.length
    const centre=Math.floor(rows.length/2)
    for(const [i,row] of rows.entries())if((i-centre)%every===0)district.open.push(row.id)
  }
}
