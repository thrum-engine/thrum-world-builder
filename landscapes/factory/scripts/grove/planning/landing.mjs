// A raised entrance is solved as a connection, not a row of XYZ values.
// The door dictates the forecourt, the boat the lower pier and the highest
// water the entirely separate refuge route. Everything fits again on edit.
import assert from 'node:assert/strict'
import {markedFor} from '../sdk/adaptation.mjs'
import {arr} from '../math.mjs'

const q=v=>+v.toFixed(3)
const safe={datum:'safe'},shore={datum:'ground',offset:.105}
function chooseReach(ctx,at,side,approach,front,width) {
  const {size,banks}=ctx,edge=size/2
  const trials=[]
  // Look for a low-cut walk on a comparatively straight bank. Nothing
  // is built during this search. Test only transects near the chosen bend.
  for(const delta of [0,...arr(Math.ceil(size*.075),i=>[i+1,-i-1]).flat()]) {
    const z=q(at+delta),end=q(z+front+approach),p=q(z+front+1.5)
    if(z< -edge+8||end>edge-8)continue
    const x=banks.station(z,side,width/2+4.35)[0]
    if(Math.abs(x)>edge-width/2-4)continue
    const stations=arr(15,i=>z-3+i*(end+5-z)/14)
    const distances=stations.map(k=>(x-banks.station(k,side)[0])*side)
    const clearance=Math.min(...distances)
    if(clearance<1.6)continue
    const {center,half}=banks.cross(p)
    const tip=q(center+side*Math.min(half*.56,half-1.6))
    const span=side*(x-tip)
    if(span<7)continue
    const cost=distances.reduce((m,d)=>m+(d-6)**2,0)/distances.length+Math.abs(delta)*1.6+
      Math.max(0,8.5-span)**2*2
    trials.push({cost,x,z,tip,end,p})
  }
  assert(trials.length,'No suitable stretch of bank near '+at+' m. Shorten the approach, reduce bends or move along the channel.')
  return trials.sort((a,b)=>a.cost-b.cost)[0]
}

function equip(ctx,id,assembly,kit) {
  const packageData=ctx.part(assembly)
  assert(packageData.for===kit,'Choose furnishings measured for '+kit)
  for(const {id:suffix,offset,...prop} of packageData.fixtures) {
    ctx.production.props.push({...prop,id:id+'-'+suffix,at:{anchor:id,offset}})
  }
}

function crew(ctx,id,side,{z,end,p},width,work,roost,assembly) {
  const {actors,stand:{hydrology},banks,defaults:style}=ctx
  const porch=id+'-porch-start',span=id+'-walk-end'
  if(work) {
    actors.push({id:id+'-keeper',kit:style.keeper,activity:'stand',
      at:{anchor:porch,offset:[q(side*(width/2-.62)),0,-.52]},yaw:180+side*22,greet:6},
      {id:id+'-round',kit:style.patrol,activity:'round',at:{anchor:span,offset:[q(side*.57),0,1.25]},
        via:[{anchor:span,offset:[q(side*.57),0,q(Math.min(end-p-1,8.35))]}],rest:3.7,delay:1.6})
  }
  if(!roost)return
  const {center}=banks.cross(z)
  const altitude=hydrology.surge+hydrology.freeboard+11.5
  const start=[q(center),q(altitude),z]
  const shoreSearch=banks.station(p+4,side,-.16)
  const berth=ctx.scene(style.post.kit).members[style.post.member]
  const post=berth.bounds_m[1][1]
  const roof=assembly&&ctx.part(assembly).perch
  const refugium={anchor:id+'-post',offset:[0,post,0]}
  actors.push({id:id+'-wader',kit:style.wader,activity:'wade',at:shoreSearch,radius:18,depth:.078,limit:.16,refuge:refugium,...roof&&{alternates:[{anchor:id,offset:roof}]}},
    {id:id+'-flight',kit:style.flier,activity:'circle',at:start,radii:[8,14],seconds:14.2,phase:.24})
}

export function landing(ctx,id,params) {
  const {terrain,stand,production:scene,banks}=ctx
  const {house=ctx.defaults.house,work=true,roost=true,approach=16,clearWidth=2.56,stores=true}=params
  const site=ctx.scene(house).site
  assert(site?.tide&&site.entrance[0]===0&&site.entrance[2]>0,'Select a centre-entry building on checked piles for '+id)
  const xs=site.footprint.map(v=>v[0]),zs=site.footprint.map(v=>v[1])
  const width=Math.max(...xs)-Math.min(...xs),depth=Math.max(...zs)-Math.min(...zs)
  const water=stand.hydrology
  const side=params.bank==='west'?-1:1,front=site.entrance[2]+2.2
  const choice=chooseReach(ctx,banks.reach(params.along??.43),side,approach,front,width)
  const {x,z,end,p,tip}=choice
  const safeY=water.surge+water.freeboard
  const foot=water.kind==='river'?-z*terrain.river.fall:0
  const neutral=!markedFor(site.tide,water)||water.kind==='river'
  const limits=neutral?site.unmarked_limits:site.tide
  assert(limits,'Supply an unmarked pile assembly for this water table at '+id)
  const base=q(foot+Math.min(safeY+limits.bed_max_m-.06,Math.max(water.mean+.48,safeY+limits.bed_min_m+.22)))
  const head=[x,q(end+2.35)],start=[q(x-side*.26),q(end+3.75)]
  // The ramp meets actual soil one step up. Keep the house pad in flood,
  // rather than raising the entire bank to force a dry approach.
  const pad=id+'-bed'
  terrain.features.push(
    {id:pad,kind:'pad',center:[x,z],size:[q(width+1.62),q(depth+1.35)],elevation:base,feather:2.5},
    {id:id+'-bank',kind:'pad',center:head,size:[q(clearWidth+.42),6.2],elevation:q(safeY-.19-terrain.river.fall*head[1]),feather:3.3})
  const startZ=Math.min(ctx.size/2-2,end+22)
  terrain.paths.push({id:id+'-trail',kind:'footpath',points:[[q(x+side*3.1),startZ],start,head,[x,end]],width:q(clearWidth*.68),shoulder:.85})
  const breaks=stand.weatherHistory.breaks??=[]
  breaks.push({at:[x,z],size:[width,depth],top:q(foot+safeY+4.97)})
  const timber=ctx.part(ctx.defaults.boards),{guard,...boards}=timber
  const apronWidth=q(Math.max(clearWidth,Math.min(width-.5,5.7)))
  const sill=q(z+site.entrance[2]+.01)
  const apron=q(z+front)
  const apronName=id+'-porch',walk=id+'-walk',pier=id+'-pier'
  scene.buildings.places.push({id,kit:house,at:{anchor:pad},foundation:'piles',...neutral&&{model:site.unmarked},enter:true,access:apronName})
  const waterY={datum:'high',offset:.3}
  const join=q(x-side*clearWidth/2),reach=Math.abs(tip-join)
  const step=Math.ceil(Math.abs(safeY-(water.high+.3))/.18)+1
  const run=q(Math.max(step*boards.tread,reach*.32))
  assert(run+2<reach,'Pier is too short to descend to the boarding level. Choose a wider channel.')
  const junction=q(join-side*1.04)
  scene.decks.push(
    {...boards,id:walk,width:clearWidth,points:[[x,end],[x,apron]],levels:[shore,safe],landing:'deck',
      guard:{...guard,side:side===1?'right':'left'}},
    {...boards,id:apronName,width:apronWidth,points:[[x,apron],[x,sill]],elevation:safe,from:'deck',landing:'door'},
    {...boards,id:pier,width:1.82,points:[[join,p],[junction,p],[q(junction-side*run),p],[tip,p]],
      levels:[safe,safe,waterY,waterY],from:'deck',landing:'water'})
  const mooring=id+'-post'
  scene.props.push({id:mooring,...ctx.defaults.post,at:{anchor:pier+'-end',offset:[side*.42,0,-.67]},
    yaw:side===1?180:0})
  const boat=params.boat??ctx.defaults.boat
  if(boat) {
    const vehicle=ctx.scene(boat)
    assert(water.kind==='coast'&&vehicle.type==='boat'&&vehicle.physics?.beam,'Select a boat for a tidal landing.')
    const gap=q(vehicle.physics.beam/2+.24)
    const exit=q(p-side*Math.min(ctx.size*.34,ctx.size/2+side*p-7))
    assert(Math.abs(exit-p)>7,'Move '+id+' away from the limit of navigation')
    ctx.journeys.push({kit:boat,name:id+'-departure',from:id+'-launch',speed:3.8,
      start:[q(tip-side*gap),p],yaw:side===1?0:Math.PI,end:[q(banks.cross(exit).center),exit]})
    scene.props.push({id:id+'-launch',kit:boat,member:boat,at:{anchor:pier+'-end',offset:[-side*gap,0,0]},
      yaw:side===1?0:180,
      ...vehicle.sockets?.cleat&&ctx.defaults.runningLight&&{attach:{cleat:ctx.defaults.runningLight}}})
  }
  const assembly=params.assembly??ctx.defaults.furnishings?.[house]
  if(stores) {
    if(assembly)equip(ctx,id,assembly,house)
    const settle=scene.settle??={schema:1,dry_at:'high',surfaces:[],lanes:[],items:[]}
    settle.surfaces.push({id:apronName,deck:apronName})
    settle.lanes.push({points:[[x,sill],[x,apron]],width_m:1.28})
    for(const [i,load] of ctx.defaults.cargo.entries()){
      settle.items.push({...load,id:id+'-cargo-'+i,on:apronName,search_m:.48,
        at:[q(x+(i%2?1:-1)*side*(apronWidth/2-.96)),q(apron-.62-.65*Math.floor(i/2))]})
    }
  }
  crew(ctx,id,side,choice,apronWidth,work,roost,assembly)
  ctx.route(id,start,[start,[x,end],[x,apron],id+'-door0'])
  ctx.focus[id]={start,end:[x,sill],house:[x,z],pier:[tip,p],turn:side,along:q(.5+z/ctx.size)}
}
