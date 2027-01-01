// Explicit relationships are the only link between a stock match and a
// placement. A name match alone never commits a substitute for a hero.
import assert from 'node:assert/strict'
import {choice,id,number,object,oneOf,range,tuple} from '../schema-types.mjs'
import {patchSchema} from '../sdk/schema.mjs'

const q=v=>+v.toFixed(3)
const {spacing,density,scale,ranges,clumps,clearance,seed,minimum,maximum,flood,solid,lod}=patchSchema.properties
const along=range(0,1)
export const relation=oneOf(
  object({on:id,along,side:choice('left','right'),yaw:number,search_m:range(0,8)},['on']),
  object({attach:id,offset:tuple(3),yaw:number},['attach']),
  object({beside:id,depth:range(.15,420),spacing,density,scale,ranges,clumps,clearance,seed,minimum,maximum,flood,solid,lod},['beside','depth','spacing']))

const length=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1])
function edgePoint({points,width},part,side,inset){
  const spans=points.slice(1).map((b,i)=>length(points[i],b))
  let target=part*spans.reduce((a,b)=>a+b,0)
  for(const [i,l] of spans.entries()){
    if(target>l&&i<spans.length-1){target-=l;continue}
    const [x,z]=points[i],dx=(points[i+1][0]-x)/l,dz=(points[i+1][1]-z)/l
    const a=side*(width/2-inset)
    return [q(x+target*dx+dz*a),q(z+target*dz-dx*a)]
  }
}

function settle(ctx,item,{on,along=.5,side='left',yaw,search_m=.9},size) {
  const decks=ctx.production.decks
  const support=decks.find(d=>d.id===on)
  const plan=ctx.production.settle??={schema:1,dry_at:'high',surfaces:[],lanes:[],items:[]}
  if(!support){
    assert(plan.items.some(load=>load.id===on),'Choose a supporting deck or a prior load for '+item.id)
    plan.items.push({...item,on,yaw,at:[0,0],search_m})
    return
  }
  if(!plan.surfaces.some(s=>s.id===on)){
    plan.surfaces.push({id:on,deck:on})
    plan.lanes.push({points:support.points,width_m:1.28})
  }
  // Request the outer strip. The contact solver owns the final position,
  // support polygon, freight conflicts, dry clearance and the through lane.
  const inset=size?Math.max(size[0],size[2])/2+.13:.46
  const at=edgePoint(support,along,side==='left'?1:-1,inset)
  plan.items.push({...item,on,yaw,at,search_m})
}

function plant(ctx,id,kit,members,{beside,depth,...opts}){
  const path=[...ctx.production.decks,...ctx.terrain.paths].find(p=>p.id===beside)
  const points=path?.points??ctx.stand.zones.find(z=>z.id===beside)?.path
  assert(points?.length>1,'Choose a deck, path or grove for '+id+' beside '+beside)
  const edge=ctx.size/2
  const limit=(axis,dir)=>dir*Math.min(edge,Math.max(...points.map(p=>dir*p[axis]))+depth)
  const bounds=[limit(0,-1),limit(1,-1),limit(0,1),limit(1,1)].map(q)
  const patch={id,kit,members,corridor:{points,radius:depth},bounds,minimum:1,...opts}
  ;(ctx.production.patches??=[]).push(patch)
}

export function assignRoles(ctx,request,site,production){
  const names=new Set()
  const dependencies=[]
  for(const role of request.roles??[]) {
    const {id,place}=role
    if(!place)continue
    const result=site.roles.find(r=>r.id===id)
    const {selection}=result
    if(!selection){dependencies.push({id,missing:true});continue}
    const {kit,members,pin,concept}=selection
    if(pin)(production.pins??={})[kit]=pin
    if(concept)(production.concepts??={})[kit]=concept
    assert(!names.has(id),'Duplicate placement '+id)
    names.add(id)
    const item={id,kit,member:members[0]}
    if(place.beside)plant(ctx,id,kit,members,place)
    else if(place.attach)ctx.production.props.push({...item,at:{anchor:place.attach,offset:place.offset},yaw:place.yaw})
    else settle(ctx,item,place,result.choices[0].size_m)
    dependencies.push({id,kit,members,at:place.on??place.attach??place.beside})
  }
  return dependencies
}
