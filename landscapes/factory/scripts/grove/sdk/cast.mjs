// Convert work assignments and habitat requests into ordinary SDK entities.
// All siting runs here. At runtime a wader chooses among surveyed places.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {sha} from '../files.mjs'
import {encroaches,intersects,crossSection} from './headroom.mjs'
import {section} from '../survey.mjs'
import {waterHistory} from '../hydrology.mjs'
import {failure,issue} from '../problems.mjs'
import {deckHeight,stationarySeat,treadAt} from './adaptation.mjs'
import {decimal,pose,symbol,word,xyz} from './syntax.mjs'

export function activities() {
  return readFileSync(new URL('./cast.rs.in',import.meta.url),'utf8')
}

const gap=(a,b)=>Math.hypot(a[0]-b[0],a[2]-b[2])
const mix=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t)
const phase=id=>parseInt(sha('activity/'+id).slice(0,8),16)/0x100000000
const vec=p=>'vec3('+xyz(p)+')'
const num=n=>'num('+decimal(n)+')'

function actor(stock,row) {
  const kit=stock.kit(row.kit)
  const {kind,entry,semantics:body}=kit.manifest
  assert(kind==='being' && body.origin==='soles' && ['+Z','-Z'].includes(body.forward),
    row.id+' needs a being with a known footing and forward axis')
  const person=['stand','round'].includes(row.activity)
  const names=person?['Idle','Walk']:row.activity==='circle'?['Fly']:['Watch','Fish','Fly']
  if(row.greet)names.push('Wave')
  for(const name of names) {
    const take=body.motions?.[name]
    assert(take?.loop && take.seconds>0,'Missing checked '+name+' for '+row.kit)
  }
  const pace=body.motions.Walk?.speed_mps
  if(person)assert(pace>0 && Number.isFinite(pace),'Unknown walking pace for '+row.kit)
  const model='Model::new('+kit.cast()+')'+(!person&&body.forward==='+Z'?'.turned_y(Angle::degrees(180))':'')
  const module=kit.art+symbol(entry.slice(0,-4))+'::'
  return {model,clip:name=>module+name.toUpperCase(),pace}
}

// The height grid in the SDK has the final soil and bank detail. Flood from
// the open coast or surveyed river at each stage. A hollow behind a berm
// must stay dry even if it is lower than a connected shoal.
function shoreline({source,grid}) {
  const {bounds:[x0,z0,x1,z1],cell}=grid
  const w=Math.round((x1-x0)/cell)+1,h=Math.round((z1-z0)/cell)+1
  const heights=new Float64Array(w*h), cache=new Map()
  const at=k=>[x0+(k%w)*cell,heights[k],z0+Math.floor(k/w)*cell]
  for(let k=0;k<w*h;k++) {
    const [x,,z]=at(k)
    heights[k]=Math.round(source.ground(x,z)*1e4)/1e4
  }
  const channel=source.physical?.spec?.hydrology?.kind==='river'?source.physical.world:null
  const rows=channel?Array.from({length:h},(_,j)=>section(channel,z0+j*cell)):null
  const level=(k,stage)=>stage+(rows?.[Math.floor(k/w)].stage??0)
  function wet(sea) {
    if(cache.has(sea))return cache.get(sea)
    const cells=new Uint8Array(w*h),queue=new Int32Array(w*h)
    let end=0
    function flood(k) {
      if(!cells[k] && heights[k]<level(k,sea)) {
        queue[end++]=k
        cells[k]=1
      }
    }
    if(rows){
      for(const [j,{center}] of rows.entries()){
        const i=Math.round((center-x0)/cell)
        if(i>=0&&i<w)flood(j*w+i)
      }
    }else{
      for(let i=0;i<w;i++){flood(i);flood((h-1)*w+i)}
      for(let j=0;j<h;j++){flood(j*w);flood(j*w+w-1)}
    }
    for(let cursor=0;cursor<end;cursor++) {
      const k=queue[cursor]
      if(k%w)flood(k-1)
      if((k+1)%w)flood(k+1)
      if(k>=w)flood(k-w)
      if(k<(h-1)*w)flood(k+w)
      if(k%w&&k>=w)flood(k-w-1)
      if((k+1)%w&&k<(h-1)*w)flood(k+w+1)
    }
    cache.set(sea,cells)
    return cells
  }
  const {physical}=source
  const history=(x,z)=>physical?waterHistory(physical.source,physical.world,x,z):null
  return function spots(centre,row,sea,clear) {
    const cells=wet(sea), candidates=[]
    const [x,,z]=centre, radius=row.radius, goal=row.depth??.09
    const ix=Math.round((x-x0)/cell), iz=Math.round((z-z0)/cell), r=Math.ceil(radius/cell)
    for(let j=Math.max(1,iz-r);j<=Math.min(h-2,iz+r);j++) {
      for(let i=Math.max(1,ix-r);i<=Math.min(w-2,ix+r);i++) {
        const k=j*w+i
        if(!cells[k])continue
        const p=at(k),surface=level(k,sea),depth=surface-p[1]
        if(depth<.05||depth>Math.min(goal+.06,(row.limit??.19)-.02)||gap(p,centre)>radius)continue
        const field=history(p[0],p[2])
        if(field && (!field.connected||field.flood_threshold>surface+.025))continue
        const neighbours=[k-w,k-1,k+w,k+1]
        const flat=Math.max(...neighbours.map(n=>Math.abs(p[1]-heights[n])))
        if(flat>cell*.32 || !clear(p,.5))continue
        // Face a wet neighbour. A strike over the bank would peck soil.
        const feeding=neighbours.filter(n=>cells[n]&&level(n,sea)-heights[n]>.05)
        if(!feeding.length)continue
        const aim=feeding.sort((a,b)=>heights[a]-heights[b])[0]
        const [u,,v]=at(aim)
        const yaw=Math.atan2(p[0]-u,p[2]-v)*180/Math.PI
        const score=gap(p,centre)+Math.abs(depth-goal)*25+flat*4+(field?.drift??0)
        candidates.push({at:p,yaw,sea:surface,depth,score,...(field?{sill:field.flood_threshold,wet:field.wet_fraction}:{})})
      }
    }
    return candidates.sort((a,b)=>a.score-b.score)
  }
}

// Query the physical crowns without inspecting or editing any individual tree.
function obstacles({source,stage,grid}) {
  const [x0,z0,x1,z1]=grid.bounds
  const buckets=new Map()
  const bin=v=>Math.floor(v/4)
  for(const p of source.instances) {
    const spec=source.registry[p.asset], scale=p.scale[1]
    const b=spec?.levels?.[0]?.bounds
    const height=scale*(b?.[1][1]??(spec?.radius?12:0))
    if(height<.5&&!spec?.radius)continue
    const radius=scale*(spec.reach??(b?Math.max(...b.flatMap(([x,,z])=>[Math.abs(x),Math.abs(z)])):spec.radius))
    // The staging pass removes these exact trunks on delivery.
    const stem=Math.max(.06,spec.radius??0)*scale
    const profile=crossSection(source,p)
    if(encroaches(stage.clear,p,stem,profile))continue
    // Reserve removes low plants under a foot. Only the core of a soft
    // frond clump excludes a post. A rigid crown still needs its whole span.
    const soft=spec.species&&!spec.radius&&!spec.reach
    if(soft&&height<.92)continue
    const object={id:p.id,x:p.x,z:p.z,profile,radius:soft?radius*.46:radius,top:p.y+height}
    for(let j=bin(p.z-radius-1.25);j<=bin(p.z+radius+1.25);j++) {
      for(let i=bin(p.x-radius-1.25);i<=bin(p.x+radius+1.25);i++) {
        const key=i+','+j
        if(!buckets.has(key))buckets.set(key,[])
        buckets.get(key).push(object)
      }
    }
  }
  function blocked([x,y,z],r,{landing,deck}={}) {
    if(x<x0+r||x>x1-r||z<z0+r||z>z1-r)return 'survey boundary'
    for(const p of buckets.get(bin(x)+','+bin(z))??[]) {
      const radius=deck&&p.profile?p.profile(y-.1,y+2):p.radius
      if(y<p.top+.12&&Math.hypot(x-p.x,z-p.z)<radius+r)return p.id??'plant'
    }
    for(const p of stage.clear) {
      if(y>p.top+.1||!intersects(p,x,z,r))continue
      // An elevated deck supports its occupants. A roof or post is a
      // destination only on an approach that is already above its top.
      if(p.id===deck)continue
      if(landing&&y>=landing[1]-.02&&intersects(p,landing[0],landing[2],.01))continue
      return p.id
    }
    return null
  }
  return Object.assign((...args)=>!blocked(...args),{blocked})
}

function flyable(a,b,source,clear,landing,blocked) {
  const span=Math.hypot(...a.map((v,i)=>v-b[i])), n=Math.ceil(span/.4)
  const lift=Math.min(5,span*.18+1.15)
  for(let i=1;i<n;i++) {
    const t=i/n,p=mix(a,b,t)
    p[1]+=lift*Math.sin(Math.PI*t)
    const hit=p[1]<source.ground(p[0],p[2])-.015?'terrain':clear.blocked(p,.95,{landing})
    if(hit){
      blocked.set(hit,(blocked.get(hit)??0)+1)
      return false
    }
  }
  return true
}

function wade(context,row,being,habitat) {
  const {stage,tide,source,local,lines}=context
  assert(tide && Number.isFinite(tide.mean)&&Number.isFinite(tide.low),'Missing tidal survey for '+row.id)
  assert((row.depth??.09)<(row.limit??.19),'Requested depth meets or exceeds retreat limit for '+row.id)
  const centre=stage.locate(row).at
  const perches=[row.refuge,...row.alternates??[]].map(at=>stage.locate({id:row.id,at}).at)
  const dry=perches.filter(([,height,z])=>{
    const base=tide.kind==='river'?section(source.physical.world,z).stage:0
    return height>=base+Math.max(tide.high,tide.surge)+.025
  })
  assert(dry.length,'Submerged refuge for '+row.id)
  const {spots,clear}=habitat
  const normal=spots(centre,row,tide.mean,clear)
  const low=spots(centre,row,tide.low,clear)
  const blocked=new Map()
  let refuge,shoal,ebb,returns=0
  for(const perch of dry) {
    const reaches=p=>flyable(p.at,perch,source,clear,perch,blocked)
    const returnable=low.filter(reaches)
    returns+=returnable.length
    if(!returnable.length)continue
    for(const place of normal) {
      if(!reaches(place))continue
      ebb=returnable.find(p=>flyable(p.at,place.at,source,clear,null,blocked))
      if(ebb){shoal=place;refuge=perch;break}
    }
    if(shoal)break
  }
  if(!shoal)throw failure('No clear flight from connected shallow water at '+row.id+
    ' ('+normal.length+' mean, '+low.length+' low).',
    issue('HABITAT_ROUTE',row.id,{mean:normal.length,low:low.length,returns,
      blocked:Object.fromEntries([...blocked].sort((a,b)=>b[1]-a[1]).slice(0,6))},1,
      'Widen the search for fishing shelves or select another dry refuge.'))
  const {at,yaw}=shoal
  const home=vec(local(at)), {model,clip}=being
  const flight='super::Wader { ebb: '+vec(local(ebb.at))+', shoal: '+home+', refuge: '+vec(local(refuge))+
    ', limit: '+num(row.limit??.19)+', speed: '+num(row.speed??5.8)+', bearing: Angle::degrees('+decimal(yaw)+
    '), ebb_bearing: Angle::degrees('+decimal(ebb.yaw)+'), phase: '+num(phase(row.id))+
    ', watch: '+clip('Watch')+', fish: '+clip('Fish')+', fly: '+clip('Fly')+
    ', from: '+home+', target: '+home+', progress: Num::ONE }'
  lines.push('entities.spawn(('+pose(local(at),yaw)+', '+model+', '+flight+'));')
  for(const [suffix,point] of [['',at],['-ebb',ebb.at],['-refuge',refuge]]) {
    const id=row.id+suffix
    stage.reserve(id,stage.save(id,point,point===ebb.at?ebb.yaw:yaw),[1.25,1.25],point[1]+1.1)
  }
  return {at,yaw,shoal,ebb,refuge,...row.alternates&&{perchIndex:perches.indexOf(refuge)},limit:row.limit??.19}
}

function circle({stage,lines,local,source},row,{model,clip},clear) {
  const centre=stage.locate(row).at
  const [x,y,z]=centre,[rx,rz]=row.radii, start=row.phase??phase(row.id),direction=row.reverse?-1:1
  const path=t=>[x+rx*Math.cos(t),y+.72*Math.sin(2*t),z+rz*Math.sin(t)]
  const n=Math.ceil(2*Math.PI*Math.max(rx,rz)/.5)
  for(let i=0;i<n;i++) {
    const p=path(i*2*Math.PI/n)
    assert(clear(p,1.05)&&p[1]>source.ground(p[0],p[2])+1.4,'Obstructed flight '+row.id+' at '+p)
  }
  const at=path(start*2*Math.PI)
  stage.save(row.id,at)
  const circuit='super::Circuit { centre: '+vec(local(centre))+', radii: vec2('+row.radii.map(decimal).join(', ')+
    '), period: '+num(row.seconds)+', phase: '+num(start)+', direction: '+num(direction)+' }'
  lines.push('entities.spawn(('+pose(local(at))+', '+model+'.playing('+clip('Fly')+
    '.starting_at('+clip('Fly')+'.length() * '+num(phase(row.id))+')), '+circuit+'));')
  return {at,centre,radii:row.radii,period:row.seconds}
}

function workPost(stage,request,clear) {
  const {at,yaw}=stage.locate(request)
  const anchor=request.at.anchor?.replace(/-(start|end)$/,'')
  const decks=stage.decks??[]
  const fixed=decks.find(d=>d.id===anchor)
  for(const deck of fixed?[fixed]:decks) {
    const tread=request.activity==='stand'?stationarySeat(deck,at):treadAt(deck,at)
    if(!tread || (!fixed&&Math.abs(tread.height-at[1])>.025))continue
    const options=tread.seats.length?tread.seats:[[at[0],tread.height,at[2]]]
    const seat=options.find(p=>clear(p,.29,{deck:deck.id}))
    if(!seat)assert.fail('Occupied post or path for '+request.id+' at '+at+
      ' blocked by '+options.map(p=>clear.blocked(p,.29,{deck:deck.id})).join(', '))
    return {at:seat,yaw,deck}
  }
  assert(!fixed,'Post outside deck for '+request.id+' at '+at)
  return {at,yaw}
}

function crew({stage,lines,local,source},row,{model,clip,pace},clear) {
  const {id,greet}=row
  const stops=[workPost(stage,row,clear),...(row.via??[]).map(at=>workPost(stage,{at,id},clear))]
  const {at,yaw,deck}=stops[0]
  assert(stops.every(p=>p.deck===deck),'Walk mixes different decks for '+id)
  const posts=stops.map(p=>p.at)
  const parts=[pose(local(at),yaw),model,'Figure::new().on(ground)']
  const strips=[]
  for(let i=0;i<posts.length;i++) {
    const a=posts[i],b=posts[(i+1)%posts.length]
    const length=gap(a,b)
    if(posts.length>1)assert(length>=.75,'Short walk at '+id)
    const n=Math.max(1,Math.ceil(length/.25))
    for(let j=0;j<=n;j++) {
      const p=mix(a,b,j/n)
      assert(clear(p,.29,{deck:deck?.id}),'Occupied post or path for '+id+' at '+p)
      if(posts.length>1) {
        const height=deck?deckHeight(deck,p):source.ground(p[0],p[2])
        assert(height!==null&&Math.abs(height-p[1])<.24,'Unsupported walk for '+id+' at '+p)
      }
    }
    strips.push({at:mix(a,b,.5),yaw:Math.atan2(b[0]-a[0],b[2]-a[2])*180/Math.PI,length})
  }
  stage.save(id,at,yaw)
  const top=Math.max(...posts.map(p=>p[1]))+2
  for(const strip of strips)stage.reserve(id,strip,[.78,strip.length+.78],top)
  if(row.activity==='round') {
    const mark='Mark::new("round-'+id+'")'
    for(const post of posts)lines.push('level.set_mark('+mark+', '+vec(local(post))+');')
    parts.push('Collider3d::capsule(0.26, 1.72).standing().on(Layer::new("people"))',
      'Walker3d::new().walks('+decimal(pace)+').on((ground, trunks))',
      'super::Round { posts: '+mark+', delay: seconds('+decimal(row.delay??0)+'), rest: seconds('+decimal(row.rest??3)+') }')
  }
  if(greet)parts.push('super::Greeting { range: '+num(greet)+', wave: '+clip('Wave')+', again: Timer::default(), near: false }')
  lines.push('entities.spawn(('+parts.join(', ')+'));')
  return {at,yaw,posts,pace}
}

export function populate(context,design=[]) {
  if(!design.length)return []
  const clear=obstacles(context)
  const habitat={clear}
  const records=[]
  for(const row of design) {
    const {id,kit,activity}=row
    word(id)
    assert(!context.stage.anchors.has(id),'Duplicate anchor '+id)
    const being=actor(context.stock,row)
    let result
    if(activity==='stand'||activity==='round')result=crew(context,row,being,clear)
    else if(activity==='circle')result=circle(context,row,being,clear)
    else {
      assert.equal(activity,'wade','Unknown activity '+activity)
      habitat.spots??=shoreline(context)
      result=wade(context,row,being,habitat)
    }
    context.owners?.set(context.lines.length-1,{world:context.source.id,id,group:'actors',recipe:id})
    records.push({id,kit,activity,...result})
  }
  return records
}
