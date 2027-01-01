import assert from 'node:assert/strict'
import {box,clearance} from '../machines/site.mjs'
import {withinSlab} from '../machines/envelope.mjs'
import {offset} from '../sdk/syntax.mjs'
import {drop,faces,rounded,stability} from './contact.mjs'
import {corners,lineShapes,poseBox,stock,supports} from './site.mjs'

// Each trial is deterministic. A successful earlier item becomes a fixed
// obstacle, never a body that another candidate can silently kick aside.
function* candidates([x,z],radius=0){
  yield [x,z]
  if(radius>0)for(let i=1;i<=6;i++){
    const r=radius*i/6
    for(let j=0;j<8*i;j++){
      const a=2*Math.PI*j/(8*i)
      yield [x+r*Math.cos(a),z+r*Math.sin(a)]
    }
  }
}

function* expand(items){
  for(const item of items){
    const {row,at,yaw=0}=item
    if(!row){yield item;continue}
    const {step_m:[u,v],members=[item.member],count}=row
    for(let i=0;i<count;i++){
      const [x,,z]=offset([at[0],0,at[1]],yaw,[i*u,0,i*v])
      yield {...item,id:item.id+'-'+i,member:members[i%members.length],at:[x,z]}
    }
  }
}

function bearing(frame,body){
  if(!body.footprint)return frame
  const [w,d]=body.footprint
  return box('',body.at[0],body.at[2],w,d,body.yaw*Math.PI/180)
}

function placement(item,support,model,origin,yaw,site,built,options){
  const {id}=item
  const {gap_m,tolerance_m,drop_m,dry_at}=options
  const [x,z]=origin.map(rounded),at=[x,0,z]
  const frame=poseBox(id,model,at,yaw)
  const base=support.base??support
  const footing=bearing(frame,{...model,at,yaw})
  if(!corners(footing).every(base.has))return {code:'OFF_EDGE',other:base.id}
  const ancestors=[]
  for(let parent=support;parent.base;parent=parent.parent)ancestors.push(parent)
  for(const shape of site.lanes)if(clearance(frame,shape)<gap_m)return {code:'ROUTE',other:shape.id}
  const machines=[]
  for(const shape of site.solids){
    if(shape.id===base.deck||clearance(frame,shape)>=gap_m)continue
    if(!shape.slab)return {code:'OCCUPIED',other:shape.id}
    machines.push(shape)
  }
  for(const other of built.values()){
    if(!ancestors.includes(other)&&clearance(frame,other.frame)<gap_m)return {code:'COLLISION',other:other.id}
  }
  const body=faces(model.model,at,yaw)
  const hit=drop(body,support.bed(frame),tolerance_m)
  if(!hit)return {code:'NO_CONTACT',other:support.id}
  const {y,rim,pairs,gap_m:gap}=hit
  for(const machine of machines){
    const swept=withinSlab(id,model.model,[x,y,z],yaw,machine.slab,drop_m)
    if(swept&&clearance(swept,machine)<gap_m)return {code:'MACHINE_CLEARANCE',other:machine.id}
  }
  const water=site.flooding(footing,y+model.bounds[0][1])
  if(dry_at){
    assert(water,'dry_at needs SDK hydrology')
    if(water[dry_at]>1e-6)return {code:'WET',stage:dry_at,depth_m:rounded(water[dry_at])}
  }
  const centre=model.centre?offset(at,yaw,model.centre):[frame.x,0,frame.z]
  const load=[centre[0],centre[2]]
  const margin=stability(rim,load)
  if(margin<.002)return {code:'UNSTABLE',other:support.id}
  // Every descendant's load line must be supported independently at every
  // interface, so no guessed mass or centre of pressure can hide a tip.
  for(const ancestor of ancestors){
    if(stability(ancestor.rim,load)<.002)return {code:'STACK_TIP',other:ancestor.id}
  }
  // A load overhanging a smaller support can also hit the floor or an
  // earlier tier. Test its full downward sweep against each lower surface.
  for(const ancestor of ancestors){
    const lower=drop(body,ancestor.parent.bed(frame),tolerance_m)
    if(lower&&lower.y>y)return {code:'STACK_CLIP',other:ancestor.parent.id}
  }
  at[1]=y
  const top=body.map(t=>({...t,y:t.y+y,lo:t.lo+y,hi:t.hi+y}))
  const pose={id,kit:item.kit,member:item.member,at,yaw}
  const contact={id,on:support.id,at,margin_m:rounded(margin),gap_m:gap,polygon_xz_m:rim.map(p=>p.map(rounded)),
    water_over_base_m:water&&Object.fromEntries(Object.entries(water).map(([stage,d])=>[stage,rounded(d)])),
    start_y_m:rounded(y+drop_m),impact_s:rounded(Math.sqrt(2*drop_m/9.81)),triangle_pairs:pairs}
  return {id,at,yaw,base,parent:support,frame,model:model.model,rim,bed:()=>top,pose,contact}
}

export async function solve(plan,context){
  const {gap_m=.01,tolerance_m=.001,drop_m=.75,dry_at}=plan
  const settings={gap_m,tolerance_m,drop_m,dry_at}
  const pins={},concepts={},load=stock(context.assets,pins,context.stage?.stock,context.game,concepts)
  const site=await supports(plan.surfaces,context)
  site.lanes=lineShapes(plan.lanes??[])
  const built=new Map(),errors=[],ids=new Set(site.surfaces.keys()),known=new Map()
  const items=[...expand(plan.items)]
  for(const item of items){
    assert(!ids.has(item.id),'Duplicate id '+item.id)
    ids.add(item.id)
    const installed=site.installed(item,await load(item))
    if(installed)known.set(item.id,installed)
  }
  // A replay can ignore its own delivered colliders only while reconstructing
  // the exact same measured result. Keep any hand-moved or replaced instance.
  site.solids=site.solids.filter(shape=>!known.has(shape.id))
  for(const item of items){
    const {id,on,at,search_m}=item
    const parent=site.surfaces.get(on)??built.get(on)
    if(!parent){
      // These offsets are relative to an unavailable parent. Never treat
      // them as a world target on the inspection plan.
      const code=errors.some(e=>e.id===on)?'SUPPORT_REJECTED':'UNKNOWN_SUPPORT'
      errors.push({id,on,code,offset_m:at})
      continue
    }
    const model=await load(item)
    const [x,,z]=parent.base?offset(parent.at,parent.yaw,[at[0],0,at[1]]):[at[0],0,at[1]]
    const yaw=rounded((item.yaw??0)+(parent.base?parent.yaw:0))
    let attempts=0,first
    for(const trial of candidates([x,z],search_m)){
      attempts++
      const r=placement(item,parent,model,trial,yaw,site,built,settings)
      if(r.code){first??=r;continue}
      const old=known.get(id)
      if(old&&(r.yaw!==old.yaw||r.at.some((v,i)=>Math.abs(v-old.at[i])>1e-6))){
        first={code:'RETAINED_POSE',previous:old.at}
        break
      }
      r.contact.attempts=attempts
      r.contact.move_m=rounded(Math.hypot(x-r.at[0],z-r.at[2]))
      built.set(id,r)
      break
    }
    if(!built.has(id))errors.push({id,on,...first,at:[x,z],attempts})
  }
  const bodies=[...built.values()],ok=!errors.length
  // No incomplete dressing can leak into an SDK build. The evidence still
  // shows each accepted contact and each rejected target.
  const report={schema:1,ok,site:site.site,pins,...(Object.keys(concepts).length?{concepts}:{}),settings,errors,separation:site.separation(bodies,plan.check),
    props:ok?bodies.map(b=>b.pose):[],contacts:bodies.map(b=>b.contact)}
  return {report,bodies,surfaces:[...site.surfaces.values()]}
}
