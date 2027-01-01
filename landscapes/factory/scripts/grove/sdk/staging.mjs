// Resolve game-owned placements into surveyed poses before choosing an SDK
// representation. All pads, street lots, building doors, and prop sockets use
// metres, +Y up, with right-handed rotation about +Y in degrees.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {json,sha} from '../files.mjs'
import {mooredMember,soundBerth,riding} from './mooring.mjs'
import {failure,issue} from '../problems.mjs'
import {settleStage} from '../settle.mjs'
import {makeDeck} from './decks.mjs'
import {connections,exposure,pileMember} from './adaptation.mjs'
import {encroaches,intersects,crossSection} from './headroom.mjs'
import {populate} from './cast.mjs'
import {soundscape} from './soundscape.mjs'
import {machineSpace,checkMachines,obstruction} from '../machines/envelope.mjs'
import {decimal,offset,pose,symbol,word,xyz} from './syntax.mjs'

function layout(source,grid) {
  const {world,spec} = json(join(source.site,'inputs.json'))
  const anchors = new Map(), clear = []
  const [x0,z0,x1,z1]=grid.bounds
  function save(id,at,yaw=0) {
    word(id)
    assert(!anchors.has(id),'Duplicate anchor '+id)
    const [x,y,z] = at
    assert(at.length===3&&[x,y,z,yaw].every(Number.isFinite)&&x>=x0&&x<=x1&&z>=z0&&z<=z1,
      'Anchor outside survey '+id+' at '+at)
    const anchor={at,yaw}
    anchors.set(id,anchor)
    return anchor
  }
  function locate(p) {
    const {at,yaw=0,lift=0}=p
    if (Array.isArray(at)) {
      assert([2,3].includes(at.length),'Use [x,z] or [x,y,z] at '+p.id)
      const [x,z]=[at[0],at.at(-1)]
      const y=at.length===3?at[1]:source.ground(x,z)
      return {at:[x,y+lift,z],yaw}
    }
    const parent=anchors.get(at?.anchor)
    assert(parent,'Missing anchor '+at?.anchor+' for '+p.id)
    const point=offset(parent.at,parent.yaw,at.offset??[0,0,0])
    point[1]=(at.ground?source.ground(point[0],point[2]):point[1])+lift
    return {at:point,yaw:parent.yaw+yaw}
  }
  function reserve(id,{at,yaw},size,top,slab,walk) {
    const [width,depth]=size
    const a=yaw*Math.PI/180
    clear.push({id,x:at[0],z:at[2],cos:Math.cos(a),sin:Math.sin(a),w:width/2,d:depth/2,top,slab,walk})
  }
  for(const f of world.features??[]) {
    if(f.id&&f.center&&!spec.settlementReport?.lots.some(l=>l.id===f.id)) save(f.id,locate({at:f.center}).at)
  }
  return {save,locate,reserve,anchors,clear,lots:spec.settlementReport?.lots??[]}
}

function sites({places=[],district},lots) {
  const rows=[...places]
  if (!district) return rows
  const {open=[],overrides={}}=district
  for(const id of [...open,...Object.keys(overrides)]) assert(lots.some(l=>l.id===id),'Missing lot '+id)
  for(const lot of lots) {
    const {id,center:[x,z],yaw,elevation,kit}=lot
    rows.push({id,kit,at:[x,elevation,z],yaw:-yaw,enter:open.includes(id),lot,...overrides[id]})
  }
  return rows
}

// Thin rendering adapter. The report retains original coordinates for editing.
// Game coordinates are relative to the centre of its terrain.
export async function furnish(source,grid,design,stock,emit,cast,{ground,outputs}={}) {
  const stage = layout(source,grid)
  const {save,locate,reserve}=stage
  const lines=[],items=[],decks=[],entries=[],foundations=[],moorings=[],owners=new Map()
  function owner(id,group,recipe=id) {
    owners.set(lines.length,{world:source.id,id,group,recipe})
  }
  const siteWater=exposure(source)
  const machines=[],objects=[]
  const hasMachines=design.marks?.some(m=>m.machine)
  const local = ([x,y,z])=>[x-grid.x,y,z-grid.z]
  function place(id,model,anchor,solid,berth) {
    if(!owners.has(lines.length))owner(id,'props')
    const {at,yaw}=anchor
    if(berth) {
      const collision=solid?', Collider3d::cuboid('+xyz([berth.hull[0],1.8,berth.hull[1]])+').standing().on(ground)':''
      lines.push('entities.spawn(('+pose(local(at),yaw)+', Model::new('+model+')'+riding(berth,at,local,yaw)+collision+'));')
      items.push({id,...anchor,model,solid,berth:berth.id})
      return
    }
    const body = solid==='box'?'.as_box()':''
    const call = solid?'add':'place'
    lines.push('level.'+call+'(Model::new('+model+')'+body+', '+pose(local(at),yaw)+(solid?', ground':'')+');')
    items.push({id,...anchor,model,solid})
  }
  let lamps=0,doors=0
  function lamp(anchor,light,berth) {
    const {at,yaw}=anchor
    const point=offset(at,yaw,light.position)
    const lumens=light.intensity*4*Math.PI
    lines.push('entities.spawn(('+pose(local(point))+', Light3d::point(Color::rgb('+xyz(light.color)+'), '+decimal(light.range)+').lumens('+decimal(lumens)+')'+(berth?riding(berth,point,local):'')+'));')
    lamps++
  }
  for (const recipe of design.decks??[]) {
    const p=siteWater.resolveDeck(recipe)
    const deck=await makeDeck(p,stock,source.ground,grid,source.scene.game.player)
    const {id,bytes,at,start,end,survey}=deck
    const model='deck-'+id
    emit(model+'.glb',bytes)
    owner(id,'decks')
    place(id,'art::'+symbol(model).toUpperCase(),save(id,at),'mesh')
    save(id+'-start',start)
    save(id+'-end',end)
    for (let i=1;i<p.points.length;i++) {
      const [x,z]=p.points[i-1],[u,v]=p.points[i]
      reserve(id,{at:[(x+u)/2,0,(z+v)/2],yaw:Math.atan2(u-x,v-z)*180/Math.PI},[p.width+0.3,Math.hypot(u-x,v-z)],
        Math.max(p.levels[i-1],p.levels[i])+(p.guard?Math.max(...p.guard.rail.heights)+.12:0),undefined,
        [Math.min(p.levels[i-1],p.levels[i])-.15,Math.max(p.levels[i-1],p.levels[i])+2.12])
    }
    const wet=p.points.map(([x,z],i)=>{
      const h=siteWater.sample(x,z)
      return h?{high:p.levels[i]-h.high,surge:p.levels[i]-h.surge}:null
    })
    decks.push({id,start,end,...survey,wet})
  }
  for (const p of sites(design.buildings??{},stage.lots)) {
    const kit=stock.kit(p.kit), {scene,manifest}=kit
    const site=scene?.site??scene
    assert(manifest.kind==='building'&&site?.footprint,'Expected building '+p.kit)
    const {id,enter=true}=p
    const closed=Object.keys(scene.street??{}).sort()
    const choice=p.foundation==='piles'?pileMember(manifest.semantics,site,siteWater.controls,p.model):null
    const member=choice?.member??p.model??(enter?manifest.entry:closed[parseInt(sha(id).slice(0,8),16)%closed.length])
    assert(enter?manifest.semantics.access?.[member]?.passed:scene.street?.[member]?.enterable===false,
      'Select a checked '+(enter?'open':'street')+' member for '+id)
    const siting=locate({...p,lift:p.lift??0.035})
    const footing=siteWater.foundation(p,choice?.site??site,siting)
    if(footing)foundations.push({...footing,member,...choice&&{marked:!!choice.site.tide.gauge}})
    const {at,yaw}=siting
    const anchor=save(id,at,yaw)
    const width=Math.max(...site.footprint.map(([x])=>Math.abs(x)*2))
    const depth=Math.max(...site.footprint.map(([,z])=>Math.abs(z)*2))
    const front=site.frontage_m
    if (p.lot) {
      const entry=offset(at,yaw,site.entrance)
      const [x,z]=p.lot.entry
      assert(width<=p.lot.size[0]+1e-4 && depth<=p.lot.size[1]+1e-4 &&
        Math.hypot(entry[0]-x,entry[2]-z)<0.02,'Kit no longer fits street frontage '+id)
    }
    reserve(id,{at:offset(at,yaw,[0,0,front/2]),yaw},[width+0.4,depth+front+0.4])
    owner(id,'buildings')
    place(id,kit.model(member),anchor,enter?'mesh':'box')
    if(hasMachines)objects.push(obstruction(id,anchor,kit.file(member)))
    if(!enter) {
      const facade=scene.street[member]
      if(facade.sound)save(id+'-sound',offset(at,yaw,facade.sound),yaw)
      for(const position of facade.lamps??[])lamp(anchor,{position,intensity:12,range:5,color:[1,.61,.29]})
      continue
    }
    for (const [i,door] of scene.doors.entries()) {
      const point=offset(at,yaw,door.at), heading=yaw+door.yaw_radians*180/Math.PI
      const label=id+'-door'+i
      save(label,point,heading)
      const height=source.ground(point[0],point[2])
      const access=door.role==='entry'?p.access:null
      entries.push({id:label,at:point,yaw:heading,access})
      assert(access||Math.abs(height-point[1])<=source.scene.game.player.stepHeight,'Unreachable sill '+label+' at '+point+' over '+height)
      reserve(label,{at:point,yaw:heading},[door.clear_m+0.8,4])
      owner(label,'buildings',id)
      lines.push('entities.spawn(('+pose(local(point),heading)+', Model::new('+kit.model(door.model)+'), Collider3d::cuboid('+xyz(door.collider_m)+').standing().on(ground), Door3d::swings()));')
      doors++
    }
    for (const light of scene.point_lights??[]) lamp(anchor,light)
  }
  const joins=connections(decks,entries,source.scene.game.player.stepHeight)
  function dress(p,parent,group='props',recipe=p.id) {
    const {id,member,kit:kind}=p
    const kit=stock.kit(kind)
    const m=kit.manifest.semantics.members?.[member]??mooredMember(kit,member)
    assert(m,'Missing kit member '+kind+'/'+member)
    const {at,yaw}=locate(p)
    const floats=m.pivot==='waterline'
    assert(!floats||!parent,id+' cannot have two waterline pivots')
    const berth=floats?soundBerth(id,{at,yaw},m,siteWater,grid,ground??source.ground):parent
    if(floats)moorings.push({...berth,kit:kind,member})
    const anchor=save(id,at,yaw)
    const solid=p.solid??(floats?'box':!parent&&m.pivot==='ground'?'mesh':false)
    if(berth)assert(!solid||(floats&&solid==='box'),'Only the hull can carry collision at '+id)
    assert([false,'mesh','box'].includes(solid),'Invalid collision for '+id)
    const model=p.lod?m.lods?.[p.lod-1]:m.model
    assert(model,'Missing LOD '+p.lod+' for '+kind+'/'+member)
    owner(id,group,recipe)
    place(id,kit.model(model),anchor,solid,berth)
    if(hasMachines&&!berth)objects.push(obstruction(id,anchor,kit.file(model)))
    if(floats) reserve(id,anchor,m.hull_m,siteWater.controls.surge+m.bounds_m[1][1])
    else if(solid) reserve(id,anchor,m.footprint_m??[m.size_m[0],m.size_m[2]],at[1]+m.bounds_m[1][1])
    if(m.point_light) lamp(anchor,m.point_light,berth)
    for (const [name,point] of Object.entries(m.sockets??{})) {
      const socket=id+'-'+name
      save(socket,offset(at,yaw,point),yaw)
      const child=p.attach?.[name]
      if(child) dress({...child,id:socket+'-child',kit:child.kit??kind,at:{anchor:socket}},berth,group,recipe)
    }
    for (const name of Object.keys(p.attach??{})) assert(m.sockets?.[name],'Invalid socket '+name+' for '+id)
  }
  for(const prop of design.props??[]) {
    if(!prop.row) { dress(prop); continue }
    const {step,count,members=[prop.member]}=prop.row
    assert(Number.isInteger(count)&&count>=1&&count<=512,'Invalid row count for '+prop.id)
    const origin=locate(prop)
    for(let i=0;i<count;i++) {
      const at=offset(origin.at,origin.yaw,step.map(n=>n*i))
      dress({...prop,id:prop.id+'-'+i,member:members[i%members.length],yaw:origin.yaw,lift:0,at:prop.row.ground?[at[0],at[2]]:at},undefined,'props',prop.id)
    }
  }
  // Game-spawned machines must own their moving space before laying cargo.
  // Refer to existing site, building, deck or fixed prop anchors.
  for(const p of design.marks??[])if(p.machine){
    const pose=locate(p)
    const m=machineSpace(p.id,pose,p.machine,stock)
    const {x,z,w,d}=m.shape
    reserve(p.id,{at:[x,pose.at[1],z],yaw:pose.yaw},[2*w,2*d],m.high,m.shape.slab)
    machines.push(m)
  }
  let settled
  if(design.settle){
    settled=await settleStage(design.settle,{source,grid,stock,stage,items,decks,siteWater,ground,outputs,cast})
    if(!settled.ok) throw failure('No valid support for all loads in '+source.id,
      issue('SETTLE_FAILED','worlds/'+source.id+'/settle',settled.errors,0,
        'Inspect the support, flood clearance and walking lanes for each failed load.'))
    for(const prop of settled.props) dress(prop,undefined,'settle')
  }
  await checkMachines(machines,objects)
  for (const {id,...p} of design.marks??[]) {
    const anchor=locate(p)
    save(id,anchor.at,anchor.yaw)
    lines.push('level.set_mark(Mark::new("'+id+'"), vec3('+xyz(local(anchor.at))+'));')
  }
  stage.decks=decks
  const actors=populate({source,grid,stage,stock,local,lines,owners,tide:siteWater.controls},cast)
  const sounds=await soundscape({source,grid,stage,local,lines,outputs},design.soundscape)
  return {lines,owners,clear:stage.clear,report:{items,lamps,doors,decks,foundations,moorings,joins,actors,settled,machines,sounds,
    anchors:Object.fromEntries(stage.anchors)}}
}

export function blocked(clear,x,z,radius) {
  return clear.find(b=>intersects(b,x,z,radius))
}

export function prune(source,clear,paved) {
  const kept=[],removed={},held=new Set(source.scene.protected)
  for(const p of source.instances) {
    const radius = Math.max(0.06,source.registry[p.asset]?.radius??0)*p.scale[1]
    const occupied=encroaches(clear,p,radius,crossSection(source,p))
    const reason=occupied?.id??(paved?.at(p.x,p.z)>160?'paving':null)
    if (!reason) kept.push(p)
    else {
      assert(!held.has(p.id),'Held placement '+p.id+' conflicts with '+reason+'. Revise the layout or release it.')
      removed[reason]=(removed[reason]??0)+1
    }
  }
  return {kept,removed}
}
