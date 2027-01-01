// A replay is a consequence of the geometry and the public walk controls.
// Keep the original tide sweep and add a single, directed crossing for a
// straight approach. Never invent camera teleports or claim a pass here.
import {waterVisits} from '../sdk/starter.mjs'

const walk=ticks=>({key:['W'],ticks})
const focus=[.5,.51]
export function visitsFor(sites,profile){
  const all=Object.values(sites)
  const result=waterVisits(all.map(({id,stand})=>({id,name:stand.name,tide:!!stand.hydrology})))
  for(const {id,focus:places,production,routes} of all){
    const entry=production.marks.find(m=>m.id==='start')
    const route=routes.find(r=>Array.isArray(r.points[0])&&r.points[0].every((v,i)=>entry.at[i]===v))
    if(!route)continue
    const site=places[route.id]
    const {start,end}=site
    if(!site.pier||Math.abs(start[0]-end[0])>.4||start[1]<=end[1]+6)continue
    const approach=Math.round((start[1]-end[1]-2.08)*60/profile.player.walkMps)
    const stop=Math.round(approach*.72)
    const stepIn=Math.round(4.26*60/profile.player.walkMps)
    if(Math.max(stop,approach-stop,stepIn)>3600)continue
    const sweep=result.visits[id]
    const frames=sweep.frames.slice(0,3)
    const side=site.turn>0?.24:.76
    frames.push(
      {id:'rain',title:'Storm at the head of the path',play:[{key:['R'],ticks:1},{ticks:196,renderEvery:16}]},
      {id:'pier',title:'Above the pier',play:[walk(stop)],points:[[side,.56]]},
      {id:'door',title:'Shelter threshold',play:[walk(approach-stop)],points:[focus]},
      {id:'inside',title:'Inside the shelter',play:[{key:['E'],ticks:1},{ticks:66},walk(stepIn),{ticks:90,renderEvery:6}],points:[focus]})
    result.visits[id+'-shelter']={...sweep,frames}
  }
  return result
}
