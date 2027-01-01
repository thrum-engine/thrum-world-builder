// Walk an explicit route over the geometry in the SDK receipt. The
// artist can leave a low pier open to water below a dry upper boardwalk.
import {join} from 'node:path'
import {existsSync,writeFileSync} from 'node:fs'
import Ajv from 'ajv'
import {dryWalkSchema} from './input-schema.mjs'
import {fileHash,json,publish,save,sha,stamp} from './files.mjs'
import {requireValue} from './problems.mjs'
import {treadAt} from './sdk/adaptation.mjs'
import {previous} from './sdk/managed.mjs'
import {sdkSite,surface,box,clearance} from './machines/site.mjs'
import {footing} from './ramble.mjs'
import {deckPoint} from '../world/deck.mjs'
import {drawDryWalk} from './drywalk-chart.mjs'

const valid=new Ajv({strict:true}).compile(dryWalkSchema)
const tolerance=.0002

function check(ok,path,actual,limit,how){
  requireValue(ok,how,'WALK_ROUTE',path,actual,limit,how)
}

function validate(request){
  if(!valid(request)){
    const {instancePath,message,params}=valid.errors[0]
    check(false,instancePath||'points',params,null,'A dry walk '+message+'. See describe schema drywalk.')
  }
}

function distance(x,z,a,b){
  const u=b[0]-a[0],v=b[2]-a[2]
  const t=Math.max(0,Math.min(1,((x-a[0])*u+(z-a[2])*v)/(u*u+v*v||1)))
  return Math.hypot(x-a[0]-u*t,z-a[2]-v*t)
}

// Swept capsules cover railings and any explicitly chosen patrols. A
// moving character's whole route stays clear regardless of its phase.
function avoidance(decks,actors,avoid,radius){
  const lines=[]
  for(const d of decks){
    const g=d.guard
    if(!g)continue
    for(const sign of g.side==='both'?[-1,1]:[g.side==='right'?1:-1]){
      const points=[]
      for(const [index,r] of d.runs.entries()){
        const at=t=>{
          const [x,z]=deckPoint(r,t,sign*(r.half-g.inset))
          return [x,0,z]
        }
        if(!index)points.push(at(.5/r.count))
        points.push(at(index===d.runs.length-1?1-.5/r.count:1))
      }
      lines.push({code:'RAIL',id:d.id,points,limit:radius+g.radius})
    }
  }
  for(const [id,limit] of Object.entries(avoid??{})){
    const actor=actors.find(a=>a.id===id)
    check(actor,'avoid/'+id,id,null,'Use a published actor ID.')
    lines.push({code:'ACTOR',id,points:[actor.at,...actor.posts??[]],limit})
  }
  return lines
}

function prepare(site,stage,player,request){
  const points=request.points.map((value,i)=>{
    const anchor=typeof value==='string'?stage.anchors?.[value]:undefined
    const at=anchor?.at??value
    check(Array.isArray(at),'points/'+i,value,null,'Use a named SDK anchor or [x,z].')
    const [x,z]=[at[0],at.at(-1)]
    check(site.inside(x,z,player.radius),'points/'+i,[x,z],site.bounds,'Keep the player inside the survey.')
    return {xz:[x,z],...(anchor?{id:value,height:at[1]}:{})}
  })
  const decks=stage.decks??[],deckIds=new Set(decks.map(d=>d.id))
  const lines=avoidance(decks,stage.actors??[],request.avoid,player.radius)
  const solids=site.solids.filter(v=>!deckIds.has(v.id))
  // The conservative building box includes eaves. Admit only the
  // approach already joined to that door by the SDK entrance check.
  const doors=[]
  for(const {to,deck} of stage.joins??[]){
    const anchor=stage.anchors?.[to]
    if(!anchor)continue
    const match=/^(.+)-door[0-9]+$/.exec(to)
    if(!match)continue
    const yaw=anchor.yaw*Math.PI/180
    doors.push({deck,id:match[1],at:anchor.at,c:Math.cos(yaw),s:Math.sin(yaw)})
  }
  function inDoor(p,id){
    return doors.some(d=>{
      if(id!==d.id||p.deck!==d.deck)return false
      const x=p.x-d.at[0],z=p.z-d.at[2],outward=x*d.s+z*d.c
      return outward>-.025&&outward<=2&&Math.abs(x*d.c-z*d.s)<=.38
    })
  }
  return {decks,points,lines,solids,inDoor}
}

function localSolids(items,a,b,radius){
  // Cull outside one walked segment, with a reporting margin.
  return items.filter(o=>distance(o.x,o.z,[a[0],0,a[1]],[b[0],0,b[1]])<=
    (o.radius??Math.hypot(o.w,o.d))+Math.SQRT2*radius+4)
}

function groundOrDeck(site,decks,x,z){
  const ground=site.height(x,z)
  let deck,y
  for(const d of decks){
    const p=treadAt(d,[x,0,z],d.landing==='door'?.015:0)
    if(p&&(!deck||p.height>y)){deck=d;y=p.height}
  }
  y??=ground
  const water=site.stage(z)
  const isolated=ground<water&&site.depth(x,z)<=0
  return {x,y,z,ground,water,isolated,deck:deck?.id??null,
    underside:deck?.thickness?y-deck.thickness-ground:null}
}

const at=p=>[p.x,p.y,p.z]
export function auditDryWalk(site,stage,player,request){
  validate(request)
  check(site.tide===(request.stage??'surge'),'stage',site.tide,request.stage??'surge','Sample the site at the requested stage.')
  const {decks,points,lines,solids,inDoor}=prepare(site,stage,player,request)
  const {radius,stepHeight,wadingDepth,maxGrade=1}=player
  const freeboard=request.freeboard??0
  const profile=[],issues=new Map(),used=new Set(),nearest=new Map()
  const origin=[site.bounds[0],site.bounds[1]],step=site.heights?.cell??site.world.grid.step
  const sample=(x,z)=>groundOrDeck(site,decks,x,z)
  const ground=(x,z)=>site.height(x,z)
  ground.deck=(x,z)=>sample(x,z).deck??undefined
  let metres=0,count=0,wetMetres=0,minimum=null,maxStep=null,underside=null
  function flag(code,p,actual,limit,id=p.deck){
    const key=code+'/'+id,prev=issues.get(key)
    if(!prev||Math.abs(actual-limit)>Math.abs(prev.actual-prev.limit)){
      issues.set(key,{code,id,at:at(p),actual,limit})
    }
  }
  function gap(code,id,p,actual,limit){
    const key=code==='SOLID'?code:code+'/'+id
    const prev=nearest.get(key)
    if(!prev||actual<prev.distance)nearest.set(key,{code,id,at:at(p),distance:actual,limit})
    if(actual<limit-tolerance)flag(code,p,actual,limit,id)
  }
  for(const p of points){
    const seat=sample(...p.xz)
    if(p.height!==undefined&&Math.abs(p.height-seat.y)>stepHeight){
      flag('ANCHOR_STEP',seat,Math.abs(p.height-seat.y),stepHeight,p.id)
    }
    p.at=at(seat)
  }
  for(let i=1;i<points.length;i++){
    const a=points[i-1].xz,b=points[i].xz,dx=b[0]-a[0],dz=b[1]-a[1],len=Math.hypot(dx,dz)
    check(len>0,'points/'+i,b,null,'Remove coincident waypoints.')
    const nearby=localSolids(solids,a,b,radius)
    const n=Math.ceil(len/.01),offsets=[0,-radius,radius],prev=[]
    footing(ground,a,b,radius,maxGrade,{step,origin},undefined,(x,z,v)=>flag('GRADE',sample(x,z),v,maxGrade))
    for(let j=0;j<=n;j++){
      const x=a[0]+dx*j/n,z=a[1]+dz*j/n
      let wet=false,centre
      for(const [lane,r] of offsets.entries()){
        const p=sample(x-r*dz/len,z+r*dx/len)
        count++
        if(!lane)centre=p
        else if(p.deck!==centre.deck&&Math.abs(p.y-centre.y)>stepHeight+tolerance){
          flag('SIDE_STEP',p,Math.abs(p.y-centre.y),stepHeight,p.deck??centre.deck)
        }
        if(p.deck)used.add(p.deck)
        if(!p.isolated){
          const margin=p.y-p.water
          if(!minimum||margin<minimum.value)minimum={value:margin,at:at(p),deck:p.deck}
          if(margin<freeboard-tolerance)flag('FREEBOARD',p,margin,freeboard)
          if(margin<-wadingDepth-tolerance)flag('WADE_LIMIT',p,-margin,wadingDepth)
          if(margin<-tolerance)wet=true
        }
        if(p.underside!==null&&(!underside||p.underside<underside.value))
          underside={value:p.underside,at:at(p),deck:p.deck}
        if(p.deck&&p.ground>p.y+tolerance)flag('BURIED_TREAD',p,p.ground-p.y,0)
        if(prev[lane]&&(p.deck||prev[lane].deck)){
          const dy=Math.abs(p.y-prev[lane].y)
          if(!maxStep||dy>maxStep.value)maxStep={value:dy,at:at(p),deck:p.deck}
          if(dy>stepHeight+tolerance)flag('STEP',p,dy,stepHeight)
        }
        prev[lane]=p
        if(lane)continue
        const rect=box('walker',x,z,radius*2,radius*2)
        for(const shape of nearby)if(!inDoor(p,shape.id)){
          const d=clearance(rect,shape)
          if(d<4)gap('SOLID',shape.id,p,d,0)
        }
        for(const {code,id,points:trace,limit} of lines){
          let d=Math.hypot(x-trace[0][0],z-trace[0][2])
          for(let k=1;k<trace.length;k++)d=Math.min(d,distance(x,z,trace[k-1],trace[k]))
          gap(code,id,p,d,limit)
        }
        if(!j||j===n||j%10===0||profile.at(-1)?.deck!==p.deck)profile.push({s:metres+j*len/n,...p})
      }
      if(wet&&j)wetMetres+=len/n
    }
    metres+=len
  }
  const spans=decks.filter(d=>used.has(d.id)).map(d=>({id:d.id,levels:d.levels,
    flights:d.runs.map(r=>({length:r.length,rise:r.rise,grade:r.rise*(r.count-1)/r.length}))}))
  return {schema:1,id:request.id,world:site.id,stage:site.tide,heights:site.heights,ok:!issues.size,
    limits:{radius,stepHeight,maxGrade,wadingDepth,freeboard},minimum,maxStep,underside,metres,wetMetres,
    samples:count,points,spans,nearest:[...nearest.values()],issues:[...issues.values()],profile}
}

export async function checkDryWalk(out,plan,request,preview){
  validate(request)
  const {root,id,profile:{player}}=plan
  const receipt=preview??previous(root),delivery=receipt.report?.worlds.find(w=>w.id===id)
  check(delivery,'world',id,null,'Run grove sdk to deliver the site first.')
  const production=join(root,'world/production.json')
  const design=(existsSync(production)&&json(production).worlds[id])||{}
  const land=sdkSite(root,id,receipt,design,preview?.outputs)
  check(land.spec.hydrology,'hydrology',id,null,'Add hydrology to the site before testing a water stage.')
  const site=surface({...land,tide:request.stage??'surge'})
  const decks=delivery.staging.decks.map(d=>{
    const a=design.decks?.find(p=>p.id===d.id)
    check(a&&a.width===d.width&&JSON.stringify(a.points)===JSON.stringify(d.points),
      'decks/'+d.id,d.id,null,'Rebuild the SDK after changing the decks.')
    return {...d,thickness:a.thickness,guard:a.guard}
  })
  const data=auditDryWalk(site,{...delivery.staging,decks},player,request)
  const image=await drawDryWalk(data)
  const key=stamp([request,data,sha(image)]),dir=join(out,'walks',id+'-'+request.id+'-'+key)
  await publish(dir,async folder=>{
    save(join(folder,'route.json'),request)
    save(join(folder,'report.json'),data)
    writeFileSync(join(folder,'profile.png'),image)
    return {key,files:Object.fromEntries(['route.json','report.json','profile.png'].map(f=>[f,fileHash(join(folder,f))]))}
  })
  const {ok,metres,wetMetres,stage,minimum,maxStep,issues}=data
  return {id:request.id,world:id,ok,stage,metres,wetMetres,minimum,maxStep,issues,
    report:join(dir,'report.json'),map:join(dir,'profile.png')}
}
