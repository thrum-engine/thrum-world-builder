// The navigation graph traces the same centre lines that Grove grades
// and tests. Split a span at every junction and doorway, retaining each
// bend. Crossing an elevated deck does not create an exit over water.
import {clamp} from './math.mjs'
import {featureDistance,layoutFor,walkingSurface} from './layout.mjs'
import {lineOf} from './street-profile.mjs'
import {traverse} from './path-profile.mjs'

const eps=1e-6
const cross=(x,z,u,v)=>x*v-z*u
const distance=([x,z],[a,b])=>Math.hypot(x-a,z-b)

function crossings(routes){
  // Sweep in X. Only compare spans whose plan-view boxes overlap.
  const spans=routes.flatMap(route=>route.line.segments.map((s,i)=>{
    const [x,z]=route.line.points[i+1]
    return {...s,route,i,l:Math.min(s.x,x),r:Math.max(s.x,x),t:Math.min(s.z,z),b:Math.max(s.z,z)}
  })).sort((a,b)=>a.l-b.l)
  let active=[]
  for(const a of spans){
    active=active.filter(b=>b.r+eps>=a.l)
    for(const b of active){
      if(b.b+eps<a.t||a.b+eps<b.t||a.route===b.route&&Math.abs(a.i-b.i)<2)continue
      const d=cross(a.tx,a.tz,b.tx,b.tz)
      if(Math.abs(d)<eps)continue
      const along=s=>s.start+cross(b.x-a.x,b.z-a.z,s===a?b.tx:a.tx,s===a?b.tz:a.tz)/d
      const u=along(a),v=along(b)
      if(u<a.start-eps||u>a.end+eps||v<b.start-eps||v>b.end+eps)continue
      const interior=(s,t)=>s.route.deck&&t>eps&&t<s.route.line.length-eps
      if(interior(a,u)||interior(b,v))continue
      a.route.stops.push(clamp(u,a.start,a.end))
      b.route.stops.push(clamp(v,b.start,b.end))
    }
    active.push(a)
  }
}

function closest({line},[x,z]){
  let best=Infinity,station
  for(const s of line.segments){
    const ux=x-s.x,uz=z-s.z,t=clamp(ux*s.tx+uz*s.tz,0,s.end-s.start)
    const d=Math.hypot(ux-t*s.tx,uz-t*s.tz)
    if(d<best){best=d;station=s.start+t}
  }
  return station
}

function clear(world,layout,a,b,plaza,ground,limit,resolution){
  const len=distance(a,b)
  if(len<eps)return true
  const [x,z]=a,[u,v]=b,dx=(u-x)/len,dz=(v-z)/len
  for(const offset of [0,-.6,.6]){
    const shift=([x,z])=>[x-dz*offset,z+dx*offset]
    let prev,ok=true
    traverse(world.grid,shift(a),shift(b),(x,z,t)=>{
      const y=ground(x,z)
      if(world.river.enabled!==false&&y<=(world.river.datum??0)-z*world.river.fall)ok=false
      if(prev&&Math.abs(y-prev.y)>limit*len*(t-prev.t)+eps)ok=false
      if(layout.reserved(x,z,.1,plaza))ok=false
      prev={y,t}
    },resolution)
    if(!ok)return false
  }
  return true
}

export function pavement(world,lots,ground,player,resolution){
  const layout=layoutFor(world)
  const routes=layout.routes.map(({id,kind,width,points})=>{
    const line=lineOf(points),deck=layout.walkways.some(f=>f.path===id)
    return {id,kind,width,line,deck,stops:[...line.stations]}
  })
  crossings(routes)
  const nodes=[],edges=[],doors={},plazas={},seen=new Map(),sets=[]
  const height=walkingSurface(world,ground)
  function node([x,z]){
    const key=Math.round(x*1e5)+','+Math.round(z*1e5)
    if(!seen.has(key)){
      seen.set(key,nodes.length)
      sets.push(nodes.length)
      nodes.push([x,height(x,z),z])
    }
    return seen.get(key)
  }
  function root(i){
    while(sets[i]!==i)i=sets[i]=sets[sets[i]]
    return i
  }
  function link(id,kind,width,a,b){
    const from=node(a),to=node(b)
    if(from===to)return
    sets[root(from)]=root(to)
    edges.push({id,kind,from,to,width,length:distance(a,b)})
  }
  const streets=new Map(routes.map(route=>[route.id,route]))
  for(const lot of lots){
    if(lot.access.wet||lot.access.grade>(player.maxGrade??1))continue
    const route=streets.get(lot.street)
    route.stops.push(lot.station)
    doors[lot.address]=node(lot.entry)
    link(lot.id,'entry',1.2,lot.entry,lot.approach)
    link(lot.id,'entry',1.2,lot.approach,route.line.at(lot.station))
  }
  for(const plaza of layout.footprints)if(plaza.kind==='plaza'){
    plazas[plaza.id]=node(plaza.center)
    for(const route of routes)if(!route.deck){
      const s=closest(route,plaza.center),target=route.line.at(s)
      if(featureDistance(plaza,...target)>route.width/2+1.2)continue
      if(!clear(world,layout,plaza.center,target,plaza.id,ground,player.maxGrade??1,resolution))continue
      route.stops.push(s)
      link(plaza.id,'plaza',1.2,plaza.center,target)
    }
  }
  for(const {id,line,kind,width,deck,stops} of routes){
    stops.sort((a,b)=>a-b)
    for(let i=1;i<stops.length;i++)link(id,deck?'deck':kind,width,line.at(stops[i-1]),line.at(stops[i]))
  }
  return {nodes,edges,doors,plazas,components:new Set(sets.map(root)).size}
}
