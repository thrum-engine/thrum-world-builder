// Generate survey inputs, never a mesh. A stretch of the coast and a
// mountain stream use the same metre-based station and bank queries.
import assert from 'node:assert/strict'
import {section} from '../../world/terrain.mjs'
import {arr,random} from '../math.mjs'

const q=n=>+n.toFixed(3)
const stages={
  estuary:{kind:'coast',low:-.5,mean:0,high:.62,surge:1.55,freeboard:.38,period:240},
  valley:{kind:'river',low:-.16,mean:0,high:.46,surge:1.25,freeboard:.32,period:360},
  hillside:{kind:'coast',low:-.22,mean:0,high:.37,surge:.84,freeboard:.24,period:300}
}
function waterway(kind,seed,size,water,channel={}) {
  const town=kind==='hillside',plain=kind==='estuary',edge=size/2
  const {width=town?size*.54:plain?13:10,depth=town?8.2:1.9,fall=kind==='valley'?.018:0,
    bends=town?.19:.54,bank=town?1.38:plain?.36:.92,relief=town?42:plain?7:62}=channel
  assert(width<=size*.7,'Channel leaves too little room for banks. Increase size or decrease width.')
  assert(!fall||water.kind==='river','Select river water for a falling course')
  const r=random(seed,'meander'),count=Math.max(5,Math.round(size/Math.max(21,Math.min(width*1.9,39))))
  const shift=town?-edge:0
  const step=Math.min(size/count,size*.17)
  const course=channel.course??arr(count+1,i=>[q(-edge+i*size/count),q(shift+step*bends*r(-.98,.98))])
  function profile(i,n) {
    const z=q(-edge+i*size/(n-1))
    const b=random(seed,'bed',i)
    function rise(sign) {
      // The bank is measured *from* the instantaneous water edge. A low
      // berm, a backswamp and the uphill shoulder are distinct controls.
      const wet=bank*b(.76,1.22)
      const table=town?[[3,wet*.84],[12,wet*1.09],[24,wet*1.57],[43,bank*2.9],[68,relief*.2]]:
        plain?[[3,wet],[9,wet*b(.56,1.22)],[18,wet*b(.82,1.65)],[33,wet*2.15],[49,bank*3.4]]:
        [[4,wet],[10,wet*1.33],[17,bank*2.42],[27,relief*b(.08,.2)],[45,relief*b(.34,.52)]]
      const extent=Math.max(96,edge*(town?1.85:1.12))
      table.push([extent,relief*b(.66,1.35)],[extent*1.6,relief*1.64])
      return table.map(([distance,height])=>[q(sign*distance),q(height)])
    }
    return {z,knots:[...rise(-1).reverse(),[0,0],...rise(1)]}
  }
  const n=Math.max(4,Math.ceil(size/38))
  const profiles=arr(n,i=>profile(i,n))
  const transects={profiles,scale:31,warp:town?1.8:plain?4:6.5,grain:town?.14:plain?.24:.84}
  if(!town&&!plain)transects.beds={interval:5,strength:.43,above:3,strike:34,dip:5}
  const river={width,depth,fall,course,datum:water.kind==='river'?0:water.mean}
  return {river,transects}
}

export function banks(terrain) {
  const {width:size}=terrain.grid
  const shape={...terrain,trail:{side:1,offset:1}}
  const cross=z=>section(shape,z)
  function station(z,side,offset=0) {
    const {center,half}=cross(z)
    return [q(center+side*(half+offset)),q(z)]
  }
  function follow(start,end,side,offset,step=5) {
    const n=Math.max(1,Math.ceil(Math.abs(end-start)/step))
    return arr(n+1,i=>station(start+(end-start)*i/n,side,offset))
  }
  const reach=along=>q(size*(along-.5))
  return {station,follow,reach,cross}
}

export function waterSite(id,design) {
  const {land,seed=1311,size=160,cover=.85,age=.74,biome}=design
  const edge=size/2,wet=land==='estuary'
  const water={...stages[land],...design.water}
  assert(water.low<=water.mean&&water.mean<=water.high&&water.high<=water.surge,'Order low, mean, high and surge in metres')
  const {river,transects}=waterway(land,seed,size,water,design.channel)
  const name=id.replaceAll('-',' ').replace(/\b[a-z]/g,c=>c.toUpperCase())
  const terrain={name,seed,grid:{width:size,length:size,origin:[-edge,-edge],step:1},
    river,transects,trail:false,views:[],paths:[],features:[]}
  const erosion={passes:3,rain:1.1,coast:wet?.18:land==='hillside'?.4:0,
    ...wet&&{floodplain:{width:Math.min(edge*.62,33),relief:.34,braids:3,armWidth:4.7,depth:.64}},
    ...design.erosion}
  const weatherHistory={stage:'surge',years:1.5,recover:12,gust:[16,-6],...design.weather}
  const span=Math.min(edge-2,34)
  const stand={id,name,terrain:'terrain.json',seed:seed+901,biome,hydrology:water,weatherHistory,erosion,
    forest:{density:cover,maturity:age,spacing:5.3},floor:{sediment:'bars'},patch:[-span,-span,span,span],
    ground:{resolution:2,cell:32,drift:.79,outcrops:wet?.37:.56,sweep:.71,wrack:wet?.82:.48,relief:.55,weathering:.94},
    zones:[]}
  const production={marks:[],props:[],decks:[],buildings:{places:[]},paving:{verge:.14,feather:.42},
    horizon:{distance:Math.max(110,Math.min(460,edge*1.55)),relief:wet?6:23,forest:1.18}}
  if(water.kind==='coast')production.water=[{kind:'sea',height:water.mean}]
  return {terrain,stand,production,actors:[],banks:banks(terrain)}
}
